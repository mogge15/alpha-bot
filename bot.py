import calendar
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from bs4 import BeautifulSoup
import feedparser
import requests
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.data.enums import DataFeed

# --- CONFIG ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ALPACA_API_KEY = os.environ["ALPACA_API_KEY"]
ALPACA_SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
NTFY_TOPIC = os.environ["NTFY_TOPIC"].strip().rstrip("/").split("/")[-1]
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "AlphaBot user@example.com")

SEEN_FILE = "seen_items.json"
PENDING_FILE = "pending_orders.json"
STATE_FILE = "state.json"

GEMINI_MODEL = "gemini-3.5-flash-lite"  # Free tier (500 reqs/day in AI Studio)
MAX_AGE_HOURS = 24                      # Ignore stale articles/filings older than 24h
CONFLUENCE_DAYS = 30                    # Window to pair Cramer sell + Insider buy
MAX_POSITION_PCT = 0.12                 # Hard 12% cap (also used for confluence)
MIN_TRADE_USD = 250                     # Skip tiny top-ups under $250
WHALE_BUY_USD = 10_000_000              # Market-wide $10M+ Form 4 open-market buy filter

CRAMER_SIZING = {3: 0.03, 4: 0.06, 5: 0.10}
INSIDER_SIZING = {"MEDIUM": 0.05, "HIGH": 0.10}

CRAMER_FEEDS = [
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15838459",
    "https://news.google.com/rss/search?q=%22Jim+Cramer%22+site:cnbc.com+when:1d&hl=en-US&gl=US&ceid=US:en",
]
SEC_FORM4_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company=&dateb=&owner=only&count=40&output=atom"
SEC_13D_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=SCHEDULE%2013D&count=40&output=atom"

# Matches both "First Last" and SEC's "LAST FIRST" formats
PRIORITY_INSIDERS = [
    "thiel", "rivendell", "founders fund",
    "musk", "zuckerberg",
    "jensen huang", "huang jen", "jen-hsun",
    "dimon", "berkshire",
    "elliott", "paul singer", "singer paul",
    "pershing square", "ackman",
    "starboard", "jeffrey smith",
    "corvex", "keith meister", "meister keith",
]

WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AlphaBot/2.0)"}
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT}

# --- CLIENTS ---
ai = genai.Client(api_key=GEMINI_API_KEY)
trading = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)
market_data = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


# --- HELPERS & PERSISTENCE ---
def notify(title: str, message: str):
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    resp = requests.post(
        url,
        data=message.encode("utf-8"),
        headers={"Title": title, "Priority": "high"},
        timeout=15,
    )
    resp.raise_for_status()
    print(f"Notification sent: {title}")


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def is_fresh(entry) -> bool:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return True
    age_hours = (datetime.now(timezone.utc).timestamp() - calendar.timegm(parsed)) / 3600
    return age_hours <= MAX_AGE_HOURS


def get_spy_price() -> float | None:
    try:
        req = StockLatestTradeRequest(symbol_or_symbols="SPY", feed=DataFeed.IEX)
        return float(market_data.get_stock_latest_trade(req)["SPY"].price)
    except Exception as e:
        print(f"SPY price lookup failed: {e}")
        return None


def get_portfolio_state():
    acct = trading.get_account()
    equity = float(acct.equity)
    cash = float(acct.cash)
    positions = {p.symbol: float(p.market_value) for p in trading.get_all_positions()}
    return equity, cash, positions


def market_is_open() -> bool:
    return bool(trading.get_clock().is_open)


def prune_signals(signal_map: dict) -> dict:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=CONFLUENCE_DAYS)).isoformat()
    return {k: v for k, v in signal_map.items() if v >= cutoff}


def record_and_check_confluence(state: dict, ticker: str, source: str) -> bool:
    """Tracks recent Cramer bears & Insider buys; returns True if both overlap within 30 days."""
    ticker = ticker.upper().strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    state["recent_insiders"] = prune_signals(state.get("recent_insiders", {}))
    state["recent_cramer_bears"] = prune_signals(state.get("recent_cramer_bears", {}))

    if source == "cramer":
        state["recent_cramer_bears"][ticker] = now_iso
        return ticker in state["recent_insiders"]
    else:
        state["recent_insiders"][ticker] = now_iso
        return ticker in state["recent_cramer_bears"]


# --- ORDER EXECUTION & AFTER-HOURS QUEUE ---
def execute_buy_now(ticker: str, target_pct: float) -> str:
    ticker = ticker.upper().strip()
    equity, cash, positions = get_portfolio_state()
    capped_pct = min(target_pct, MAX_POSITION_PCT)
    target_usd = equity * capped_pct
    current_usd = positions.get(ticker, 0.0)
    needed_usd = target_usd - current_usd

    if needed_usd < MIN_TRADE_USD:
        return f"Already at {current_usd / equity * 100:.1f}% (target {capped_pct * 100:.0f}%) — skipped."

    buy_usd = min(needed_usd, cash)
    if buy_usd < MIN_TRADE_USD:
        return f"Insufficient cash (${cash:,.0f} left) to buy {ticker}."

    try:
        order = MarketOrderRequest(
            symbol=ticker,
            notional=round(buy_usd, 2),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        trading.submit_order(order)
        verb = "TOP-UP" if current_usd > 0 else "BUY"
        return f"PAPER {verb}: ${buy_usd:,.0f} of {ticker} (target {capped_pct * 100:.0f}% of ${equity:,.0f})"
    except Exception as e:
        return f"Order failed for {ticker}: {e}"


def execute_exit_now(ticker: str, trim_half: bool = False) -> str:
    ticker = ticker.upper().strip()
    _, _, positions = get_portfolio_state()
    if ticker not in positions:
        return f"Not holding {ticker} — skipped."
    try:
        if trim_half:
            sell_usd = round(positions[ticker] * 0.5, 2)
            order = MarketOrderRequest(
                symbol=ticker,
                notional=sell_usd,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            trading.submit_order(order)
            return f"PAPER TRIM (50%): Sold ${sell_usd:,.0f} of {ticker}."
        trading.close_position(ticker)
        return f"PAPER EXIT (100%): Sold all {ticker}."
    except Exception as e:
        return f"Exit failed for {ticker}: {e}"


def submit_or_queue(pending: list, side: str, ticker: str, target_pct: float = 0.0, reason: str = "") -> str:
    ticker = ticker.upper().strip()
    if market_is_open():
        if side == "BUY":
            return execute_buy_now(ticker, target_pct)
        return execute_exit_now(ticker, trim_half=(side == "TRIM"))

    # Market is closed: queue for next open (latest signal per ticker wins)
    pending[:] = [p for p in pending if p.get("ticker") != ticker]
    pending.append({
        "side": side,
        "ticker": ticker,
        "target_pct": target_pct,
        "reason": reason,
        "queued_at": datetime.now(timezone.utc).isoformat(),
    })
    pct_str = f" ({min(target_pct, MAX_POSITION_PCT) * 100:.0f}% target)" if side == "BUY" else ""
    return f"QUEUED FOR MARKET OPEN: {side} {ticker}{pct_str}"


def flush_pending_orders(pending: list):
    if not pending or not market_is_open():
        return
    results = []
    for item in pending:
        side = item["side"]
        ticker = item["ticker"]
        if side == "BUY":
            res = execute_buy_now(ticker, item.get("target_pct", 0.03))
        else:
            res = execute_exit_now(ticker, trim_half=(side == "TRIM"))
        results.append(f"{ticker}: {res}")
    pending.clear()
    notify("Queued Orders Executed at Open", "\n".join(results))


# --- GEMINI HELPER ---
def ask_gemini_json(prompt: str) -> dict:
    try:
        resp = ai.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group(0)) if match else {}
    except Exception as e:
        print(f"Gemini error: {e}")
        return {}


# --- 1. DEEPER CRAMER COVERAGE ---
def fetch_article_text(url: str) -> str:
    try:
        resp = requests.get(url, headers=WEB_HEADERS, timeout=12, allow_redirects=True)
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(p for p in paragraphs if len(p) > 35)
        return text[:4000]
    except Exception:
        return ""


def check_cramer(seen: list, pending: list, state: dict):
    equity, _, positions = get_portfolio_state()
    held_str = ", ".join(f"{k} ({v / equity * 100:.1f}%)" for k, v in positions.items()) or "None"

    for feed_url in CRAMER_FEEDS:
        feed = feedparser.parse(feed_url)
        for entry in feed.entries[:12]:
            uid = entry.get("link") or entry.get("id")
            if not uid or uid in seen:
                continue
            seen.append(uid)
            if not is_fresh(entry):
                continue

            title = entry.get("title", "")
            summary = entry.get("summary", "")
            body = fetch_article_text(uid) if "cnbc.com" in uid else ""

            prompt = f"""Analyze this fresh Jim Cramer article/segment for an Inverse Cramer strategy.
Current holdings: {held_str}
Title: {title}
Summary: {summary}
Article Text: {body}

Extract EVERY distinct U.S. stock/ETF where Cramer makes an actionable call:
1. BEARISH on a stock/ETF -> action="BUY", severity 1-5:
   - 1-2: mild doubt, cautious, or "hold"
   - 3: clear "pass", "avoid", or "stay away"
   - 4: strong "sell", "get out", or heavy bear call
   - 5: extreme rant, "worst mistake", total capitulation
2. Loudly BULLISH ("buy", strong praise) on one of Current holdings -> action="EXIT"
3. Softening to neutral/warming-up on one of Current holdings -> action="TRIM"
Ignore stocks where he is bullish if they are NOT in Current holdings.

Return ONLY valid JSON:
{{"signals": [{{"action": "BUY"|"TRIM"|"EXIT", "ticker": "TICKER", "severity": 1-5, "reason": "1 short sentence"}}]}}
If none apply, return {{"signals": []}}."""

            data = ask_gemini_json(prompt)
            for sig in data.get("signals", []):
                action = sig.get("action", "")
                ticker = (sig.get("ticker") or "").upper().strip()
                severity = int(sig.get("severity", 0) or 0)
                reason = sig.get("reason", "")
                if not ticker or len(ticker) > 5 or not ticker.isalpha():
                    continue

                if action == "BUY" and severity in CRAMER_SIZING:
                    confluence = record_and_check_confluence(state, ticker, "cramer")
                    pct = MAX_POSITION_PCT if confluence else CRAMER_SIZING[severity]
                    tag = " [CONFLUENCE 12%]" if confluence else f" ({severity}/5)"
                    status = submit_or_queue(pending, "BUY", ticker, pct, reason)
                    notify(f"Inverse Cramer{tag}: {ticker}", f"{reason}\n{status}\n{uid}")
                elif action == "TRIM":
                    status = submit_or_queue(pending, "TRIM", ticker, 0.0, reason)
                    notify(f"Cramer Warming Up — Trim {ticker}", f"{reason}\n{status}\n{uid}")
                elif action == "EXIT":
                    status = submit_or_queue(pending, "EXIT", ticker, 0.0, reason)
                    notify(f"Cramer Bullish Flip — Exit {ticker}", f"{reason}\n{status}\n{uid}")


# --- 2. RAW SEC FORM 4 XML PARSING + $10M+ FILTER ---
def parse_form4_xml(index_url: str):
    """Finds and parses the raw Form 4 XML from an SEC filing directory."""
    base_dir = index_url.rsplit("/", 1)[0]
    time.sleep(0.15)
    idx_resp = requests.get(f"{base_dir}/index.json", headers=SEC_HEADERS, timeout=15)
    if idx_resp.status_code != 200:
        return None

    items = idx_resp.json().get("directory", {}).get("item", [])
    xml_candidates = [
        it["name"] for it in items
        if it["name"].lower().endswith(".xml")
        and it["name"].lower() != "filingsummary.xml"
        and not re.match(r"^r\d+\.xml$", it["name"], re.IGNORECASE)
    ]
    if not xml_candidates:
        return None

    for fname in xml_candidates:
        time.sleep(0.15)
        xml_resp = requests.get(f"{base_dir}/{fname}", headers=SEC_HEADERS, timeout=15)
        if xml_resp.status_code != 200 or "<ownershipDocument" not in xml_resp.text:
            continue

        root = ET.fromstring(xml_resp.content)
        ticker = (root.findtext(".//issuer/issuerTradingSymbol") or "").strip().upper()
        ticker = re.sub(r"[^A-Z.\-]", "", ticker)
        if not ticker or ticker in {"NONE", "NA"}:
            return None

        owners, roles = [], []
        is_key_insider = False
        for owner in root.findall(".//reportingOwner"):
            name = (owner.findtext(".//rptOwnerName") or "").strip()
            if name:
                owners.append(name)
            rel = owner.find(".//reportingOwnerRelationship")
            if rel is not None:
                is_dir = (rel.findtext("isDirector") or "").lower() in {"1", "true"}
                is_off = (rel.findtext("isOfficer") or "").lower() in {"1", "true"}
                is_10p = (rel.findtext("isTenPercentOwner") or "").lower() in {"1", "true"}
                title = (rel.findtext("officerTitle") or "").strip()
                if is_dir or is_off or is_10p:
                    is_key_insider = True
                if title:
                    roles.append(title)
                elif is_10p:
                    roles.append("10% Owner")
                elif is_dir:
                    roles.append("Director")

        is_10b5_1 = (root.findtext(".//aff10b5One") or "").strip().lower() in {"1", "true"}

        total_shares = 0.0
        total_usd = 0.0
        for tx in root.findall(".//nonDerivativeTransaction"):
            code = (tx.findtext(".//transactionCoding/transactionCode") or "").strip().upper()
            if code != "P":
                continue
            try:
                shares = float(tx.findtext(".//transactionAmounts/transactionShares/value") or 0)
                price = float(tx.findtext(".//transactionAmounts/transactionPricePerShare/value") or 0)
            except ValueError:
                continue
            if shares > 0 and price > 0:
                total_shares += shares
                total_usd += shares * price

        if total_usd <= 0:
            return None

        return {
            "ticker": ticker,
            "owners": ", ".join(owners) or "Unknown Insider",
            "role": ", ".join(dict.fromkeys(roles)) or "Insider",
            "is_key_insider": is_key_insider,
            "is_10b5_1": is_10b5_1,
            "shares": total_shares,
            "total_usd": total_usd,
            "avg_price": total_usd / total_shares,
        }
    return None


def check_sec_form4(seen: list, pending: list, state: dict):
    resp = requests.get(SEC_FORM4_ATOM, headers=SEC_HEADERS, timeout=15)
    feed = feedparser.parse(resp.text)

    for entry in feed.entries[:40]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)
        if not is_fresh(entry):
            continue

        try:
            f4 = parse_form4_xml(uid)
        except Exception as e:
            print(f"Form 4 parse error ({uid}): {e}")
            continue
        if not f4:
            continue

        owners_lower = f4["owners"].lower()
        is_priority = any(name in owners_lower for name in PRIORITY_INSIDERS)
        is_thiel = any(k in owners_lower for k in ("thiel", "rivendell", "founders fund"))
        is_whale = f4["total_usd"] >= WHALE_BUY_USD and f4["is_key_insider"]

        if not (is_priority or is_whale):
            continue

        plan_label = "10b5-1 plan" if f4["is_10b5_1"] else "Discretionary"
        if is_thiel or (not f4["is_10b5_1"] and (f4["total_usd"] >= 1_000_000 or is_whale)):
            conv = "HIGH"
        else:
            conv = "MEDIUM"

        confluence = record_and_check_confluence(state, f4["ticker"], "insider")
        pct = MAX_POSITION_PCT if confluence else INSIDER_SIZING[conv]
        tag = " [CONFLUENCE 12%]" if confluence else f" ({conv})"
        reason = (
            f"{f4['owners']} ({f4['role']}) bought {f4['shares']:,.0f} shs "
            f"(${f4['total_usd']:,.0f} @ ${f4['avg_price']:.2f}, {plan_label})"
        )
        status = submit_or_queue(pending, "BUY", f4["ticker"], pct, reason)
        notify(f"Form 4 BUY{tag}: {f4['ticker']}", f"{reason}\n{status}\n{uid}")


# --- 3. SCHEDULE 13D ACTIVIST FILINGS ---
def check_sec_13d(seen: list, pending: list, state: dict):
    resp = requests.get(SEC_13D_ATOM, headers=SEC_HEADERS, timeout=15)
    feed = feedparser.parse(resp.text)

    for entry in feed.entries[:30]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)
        if not is_fresh(entry):
            continue

        title = entry.get("title", "")
        summary = entry.get("summary", "")
        combined = f"{title} {summary}".lower()
        if not any(name in combined for name in PRIORITY_INSIDERS):
            continue

        time.sleep(0.15)
        page_text = requests.get(uid, headers=SEC_HEADERS, timeout=15).text[:6000]
        prompt = f"""Check this SEC Schedule 13D filing from a priority investor/activist.
Title: {title}
Summary: {summary}
Index snippet: {page_text}

Is this a NEW or INCREASED activist stake / purchase in a U.S. public stock (NOT a sale or exit)?
Return ONLY valid JSON:
{{"action": "BUY"|"SKIP", "investor": "Name", "ticker": "TICKER", "reason": "1 short sentence"}}"""

        res = ask_gemini_json(prompt)
        ticker = (res.get("ticker") or "").upper().strip()
        if res.get("action") == "BUY" and ticker and ticker.isalpha():
            confluence = record_and_check_confluence(state, ticker, "insider")
            pct = MAX_POSITION_PCT if confluence else INSIDER_SIZING["HIGH"]
            tag = " [CONFLUENCE 12%]" if confluence else ""
            reason = f"{res.get('investor', 'Activist')}: {res.get('reason', 'New 13D stake')}"
            status = submit_or_queue(pending, "BUY", ticker, pct, reason)
            notify(f"Schedule 13D BUY{tag}: {ticker}", f"{reason}\n{status}\n{uid}")


# --- 4. WEEKLY P&L VS. SPY DIGEST ---
def send_weekly_digest(state: dict, force: bool = False):
    now = datetime.now(timezone.utc)
    iso_week = f"{now.isocalendar().year}-W{now.isocalendar().week:02d}"
    bm = state.setdefault("benchmark", {})

    equity, cash, _ = get_portfolio_state()
    spy_now = get_spy_price()

    if "start_equity" not in bm and spy_now:
        bm.update({
            "start_date": now.strftime("%Y-%m-%d"),
            "start_equity": equity,
            "spy_start_price": spy_now,
            "last_week_equity": equity,
            "last_week_spy": spy_now,
            "last_digest_week": "",
        })

    # Auto-send once on Friday after U.S. market close (21:00+ UTC / 22:00+ CET)
    is_friday_close = (now.weekday() == 4 and now.hour >= 21)
    if not force and (not is_friday_close or bm.get("last_digest_week") == iso_week):
        return

    pos_list = list(trading.get_all_positions())
    lines = [f"Equity: ${equity:,.0f} (Cash: ${cash:,.0f} | Positions: {len(pos_list)})"]

    if spy_now and "spy_start_price" in bm:
        tot_ret = (equity / bm["start_equity"] - 1) * 100
        spy_tot = (spy_now / bm["spy_start_price"] - 1) * 100
        wk_ret = (equity / bm["last_week_equity"] - 1) * 100
        spy_wk = (spy_now / bm["last_week_spy"] - 1) * 100
        lines.append(f"Week: {wk_ret:+.2f}% vs SPY {spy_wk:+.2f}%")
        lines.append(f"Since {bm['start_date']}: {tot_ret:+.2f}% vs SPY {spy_tot:+.2f}% (Alpha: {tot_ret - spy_tot:+.2f}%)")

    if pos_list:
        ranked = sorted(pos_list, key=lambda p: float(p.unrealized_plpc), reverse=True)
        best, worst = ranked[0], ranked[-1]
        lines.append(
            f"Best: {best.symbol} ({float(best.unrealized_plpc)*100:+.1f}%) | "
            f"Worst: {worst.symbol} ({float(worst.unrealized_plpc)*100:+.1f}%)"
        )

    notify(f"Weekly P&L Digest ({iso_week})", "\n".join(lines))
    if not force and spy_now:
        bm["last_week_equity"] = equity
        bm["last_week_spy"] = spy_now
        bm["last_digest_week"] = iso_week


# --- MAIN ---
if __name__ == "__main__":
    state = load_json(STATE_FILE, {})
    pending = load_json(PENDING_FILE, [])

    if "--test" in sys.argv:
        equity, cash, positions = get_portfolio_state()
        spy = get_spy_price()
        spy_str = f"${spy:.2f}" if spy else "N/A"
        notify(
            "Alpha Bot v2 Test OK",
            f"Equity: ${equity:,.0f} | Cash: ${cash:,.0f} | Positions: {len(positions)} | "
            f"SPY: {spy_str} | Market Open: {market_is_open()} | Queued: {len(pending)}",
        )
        sys.exit(0)

    if "--digest" in sys.argv:
        send_weekly_digest(state, force=True)
        save_json(STATE_FILE, state)
        sys.exit(0)

    seen = load_json(SEEN_FILE, [])
    if len(seen) == 0:
        for feed_url in CRAMER_FEEDS:
            for e in feedparser.parse(feed_url).entries:
                seen.append(e.get("link") or e.get("id"))
        for sec_url in (SEC_FORM4_ATOM, SEC_13D_ATOM):
            r = requests.get(sec_url, headers=SEC_HEADERS, timeout=15)
            for e in feedparser.parse(r.text).entries:
                seen.append(e.get("link") or e.get("id"))
        send_weekly_digest(state, force=False)
        save_json(SEEN_FILE, seen[-1000:])
        save_json(STATE_FILE, state)
        notify("Alpha Bot v2 Online", "Watching Cramer (full articles), Form 4 XML ($10M+), and 13D.")
    else:
        flush_pending_orders(pending)
        check_cramer(seen, pending, state)
        check_sec_form4(seen, pending, state)
        check_sec_13d(seen, pending, state)
        send_weekly_digest(state, force=False)
        save_json(SEEN_FILE, seen[-1000:])
        save_json(PENDING_FILE, pending)
        save_json(STATE_FILE, state)
