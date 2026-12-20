import calendar
import json
import math
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from bs4 import BeautifulSoup
import feedparser
import requests
import yfinance as yf
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

# --- CONFIG ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ALPACA_API_KEY = os.environ["ALPACA_API_KEY"]
ALPACA_SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
NTFY_TOPIC = os.environ["NTFY_TOPIC"].strip().rstrip("/").split("/")[-1]
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "AlphaBot user@example.com")

SEEN_FILE = "seen_items.json"
PENDING_FILE = "pending_orders.json"
STATE_FILE = "state.json"

GEMINI_MODEL = "gemini-3.5-flash-lite"  # Free tier (no billing needed)
MAX_AGE_HOURS = 24                      # Ignore stale CNBC/SEC items older than 24h
QUIVER_INTERVAL_HOURS = 6               # Check Quiver backup every 6 hours
QUIVER_MAX_AGE_DAYS = 7                 # Allow Quiver's 2-4 day reporting lag
QUIVER_DEDUP_DAYS = 5                   # Skip Quiver if CNBC already logged the ticker recently
MENTION_WINDOW_DAYS = 90                # Quarterly rolling window for Cramer bearish mentions
CONFLUENCE_DAYS = 30                    # Window to pair Cramer hate + Insider buy
MIN_CRAMER_MARKET_CAP = 10_000_000_000  # $10B+ large-cap filter for Cramer calls only
WHALE_BUY_USD = 10_000_000              # Market-wide $10M+ Form 4 open-market buy filter
MIN_TRADE_USD = 250                     # Skip tiny top-ups under $250

# --- TWO-PHASE QUANT SIZING PARAMETERS (NO MAX PORTFOLIO / NO HARD CAP) ---
KELLY_MIN_TRADES = 20                   # Unlock live Quarter-Kelly after 20 logged closed trades
KELLY_FRACTION = 0.25                   # Quarter-Kelly once unlocked
SEVERITY_UNITS = {3: 1.0, 4: 1.5, 5: 2.0}
BASE_UNIT_PCT = 0.035                   # Phase 1: 3.5% * (mention_units ** 0.75)
INSIDER_BASE_PCT = {"MEDIUM": 0.05, "HIGH": 0.085}
CONFLUENCE_MULT = 1.50                  # 1.5x boost when Cramer hate + Insider buy overlap
TARGET_ANNUAL_VOL = 0.25                # 25% baseline annualized volatility
VOL_LOOKBACK_DAYS = 45                  # ~30 trading days of bars
VOL_MULT_MIN, VOL_MULT_MAX = 0.40, 1.50
DD_FLOOR_MULT = 0.50                    # Minimum drawdown throttle multiplier
MIN_POSITION_PCT = 0.015                # 1.5% floor for meaningful positions

CRAMER_FEEDS = [
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15838459",
    "https://news.google.com/rss/search?q=%22Jim+Cramer%22+site:cnbc.com+when:1d&hl=en-US&gl=US&ceid=US:en",
]
QUIVER_CRAMER_URL = "https://www.quiverquant.com/cramertracker/"
SEC_FORM4_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company=&dateb=&owner=only&count=40&output=atom"
SEC_13D_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=SCHEDULE%2013D&count=40&output=atom"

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

WEB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}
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


def get_market_cap(ticker: str) -> float | None:
    try:
        t = yf.Ticker(ticker)
        mcap = t.fast_info.get("market_cap")
        if mcap and mcap > 0:
            return float(mcap)
        mcap = t.info.get("marketCap")
        return float(mcap) if mcap and mcap > 0 else None
    except Exception as e:
        print(f"Market cap lookup failed for {ticker}: {e}")
        return None


def get_portfolio_state():
    acct = trading.get_account()
    equity = float(acct.equity)
    cash = float(acct.cash)
    positions = {p.symbol: float(p.market_value) for p in trading.get_all_positions()}
    return equity, cash, positions


def market_is_open() -> bool:
    return bool(trading.get_clock().is_open)


def log_closed_trade(state: dict, ticker: str, return_pct: float, reason: str):
    history = state.setdefault("trade_history", [])
    history.append(round(return_pct, 4))
    state["trade_history"] = history[-200:]

    log = state.setdefault("closed_trades", [])
    log.append({
        "ticker": ticker,
        "return_pct": round(return_pct, 4),
        "reason": reason,
        "closed_at": datetime.now(timezone.utc).isoformat(),
    })
    state["closed_trades"] = log[-200:]


def sync_tracked_positions(state: dict):
    current = {p.symbol: float(p.unrealized_plpc) for p in trading.get_all_positions()}
    prev = state.get("open_positions_plpc", {})
    for sym, last_plpc in prev.items():
        if sym not in current:
            log_closed_trade(state, sym, last_plpc, "manual_or_external_close")
    state["open_positions_plpc"] = current


# --- SIGNAL TRACKING (90-DAY MENTION COUNT + 30-DAY CONFLUENCE) ---
def prune_signals(signal_map: dict, days: int) -> dict:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    return {k: v for k, v in signal_map.items() if v >= cutoff}


def record_cramer_mention(state: dict, ticker: str, severity: int) -> float:
    ticker = ticker.upper().strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=MENTION_WINDOW_DAYS)).isoformat()

    mentions = state.setdefault("cramer_mentions", {})
    entries = [m for m in mentions.get(ticker, []) if m.get("ts", "") >= cutoff]
    entries.append({"ts": now_iso, "units": SEVERITY_UNITS.get(severity, 1.0)})
    mentions[ticker] = entries
    return sum(m["units"] for m in entries)


def get_cramer_units(state: dict, ticker: str) -> float:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=MENTION_WINDOW_DAYS)).isoformat()
    entries = [m for m in state.get("cramer_mentions", {}).get(ticker.upper(), []) if m.get("ts", "") >= cutoff]
    return sum(m["units"] for m in entries)


def had_recent_cramer_mention(state: dict, ticker: str, days: int) -> bool:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    entries = state.get("cramer_mentions", {}).get(ticker.upper(), [])
    return any(m.get("ts", "") >= cutoff for m in entries)


def record_and_check_confluence(state: dict, ticker: str, source: str) -> bool:
    ticker = ticker.upper().strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    state["recent_insiders"] = prune_signals(state.get("recent_insiders", {}), CONFLUENCE_DAYS)
    state["recent_cramer_bears"] = prune_signals(state.get("recent_cramer_bears", {}), CONFLUENCE_DAYS)

    if source == "cramer":
        state["recent_cramer_bears"][ticker] = now_iso
        return ticker in state["recent_insiders"]
    else:
        state["recent_insiders"][ticker] = now_iso
        return ticker in state["recent_cramer_bears"]


# --- TWO-PHASE QUANT SIZING ENGINE ---
def get_annualized_volatility(ticker: str) -> float:
    try:
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=VOL_LOOKBACK_DAYS)
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start_dt,
            end=end_dt,
            feed=DataFeed.IEX,
            adjustment=Adjustment.SPLIT,
        )
        bars = market_data.get_stock_bars(req).data.get(ticker, [])
        closes = [float(b.close) for b in bars if b.close and b.close > 0]
        if len(closes) < 10:
            return TARGET_ANNUAL_VOL
        log_rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
        ann_vol = statistics.stdev(log_rets) * math.sqrt(252)
        return max(0.08, ann_vol)
    except Exception as e:
        print(f"Volatility lookup failed for {ticker}: {e}")
        return TARGET_ANNUAL_VOL


def compute_empirical_kelly(state: dict) -> tuple[float | None, int, float, float]:
    history = state.get("trade_history", [])
    n = len(history)
    if n < KELLY_MIN_TRADES:
        return None, n, 0.0, 0.0

    wins = [r for r in history if r > 0]
    losses = [abs(r) for r in history if r < 0]
    if len(wins) < 2 or len(losses) < 2:
        return None, n, 0.0, 0.0

    p = len(wins) / n
    b = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
    f_star = (p * b - (1.0 - p)) / b
    return KELLY_FRACTION * f_star, n, p, b


def compute_target_weight(
    ticker: str,
    source: str,
    equity: float,
    state: dict,
    mention_units: float = 1.0,
    insider_tier: str = "HIGH",
    confluence: bool = False,
) -> tuple[float, str]:
    qk, n_trades, p_emp, b_emp = compute_empirical_kelly(state)
    conf_mult = CONFLUENCE_MULT if confluence else 1.0

    if qk is not None:
        if qk <= 0:
            return 0.0, f"Math [Live Kelly]: Edge <= 0 (win {p_emp*100:.0f}%, b={b_emp:.2f} over {n_trades} trades) — paused."
        conv_mult = (max(1.0, mention_units) ** 0.45) if source == "cramer" else (1.25 if insider_tier == "HIGH" else 0.85)
        base_weight = qk * conv_mult * conf_mult
        phase_label = f"Live 0.25-Kelly {qk*100:.1f}% ({n_trades} trades) x Conv {conv_mult*conf_mult:.2f}x"
    else:
        if source == "cramer":
            base_weight = BASE_UNIT_PCT * (max(1.0, mention_units) ** 0.75) * conf_mult
            phase_label = f"Mentions {mention_units:.1f}u ({n_trades}/{KELLY_MIN_TRADES} to Kelly)"
        else:
            base_weight = INSIDER_BASE_PCT.get(insider_tier, 0.05) * conf_mult
            phase_label = f"Insider {insider_tier} ({n_trades}/{KELLY_MIN_TRADES} to Kelly)"
        if confluence:
            phase_label += f" x Conf {conf_mult:.1f}x"

    ann_vol = get_annualized_volatility(ticker)
    vol_mult = max(VOL_MULT_MIN, min(VOL_MULT_MAX, TARGET_ANNUAL_VOL / ann_vol))

    peak = max(float(state.get("peak_equity", equity)), equity)
    state["peak_equity"] = peak
    dd = max(0.0, (peak - equity) / peak) if peak > 0 else 0.0
    dd_mult = max(DD_FLOOR_MULT, 1.0 - 2.0 * dd)

    final_weight = max(MIN_POSITION_PCT, base_weight * vol_mult * dd_mult)
    summary = (
        f"Math: {phase_label} x Vol {vol_mult:.2f}x ({ann_vol*100:.0f}% ann.) "
        f"x DD {dd_mult:.2f}x -> {final_weight*100:.1f}%"
    )
    return final_weight, summary


# --- ORDER EXECUTION & AFTER-HOURS QUEUE ---
def execute_buy_now(
    ticker: str,
    source: str,
    state: dict,
    mention_units: float = 1.0,
    insider_tier: str = "HIGH",
    confluence: bool = False,
) -> str:
    ticker = ticker.upper().strip()
    equity, cash, positions = get_portfolio_state()
    if source == "cramer":
        mention_units = max(mention_units, get_cramer_units(state, ticker))

    target_pct, math_note = compute_target_weight(
        ticker, source, equity, state, mention_units, insider_tier, confluence
    )
    if target_pct <= 0:
        return math_note

    target_usd = equity * target_pct
    current_usd = positions.get(ticker, 0.0)
    needed_usd = target_usd - current_usd

    if needed_usd < MIN_TRADE_USD:
        return f"Already at {current_usd / equity * 100:.1f}% (target {target_pct * 100:.1f}%) — skipped.\n{math_note}"

    buy_usd = min(needed_usd, cash)
    if buy_usd < MIN_TRADE_USD:
        return f"Insufficient cash (${cash:,.0f} left) to buy {ticker}.\n{math_note}"

    try:
        order = MarketOrderRequest(
            symbol=ticker,
            notional=round(buy_usd, 2),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        trading.submit_order(order)
        verb = "TOP-UP" if current_usd > 0 else "BUY"
        return f"PAPER {verb}: ${buy_usd:,.0f} of {ticker} (target {target_pct * 100:.1f}% of ${equity:,.0f})\n{math_note}"
    except Exception as e:
        return f"Order failed for {ticker}: {e}\n{math_note}"


def execute_exit_now(ticker: str, state: dict, trim_half: bool = False) -> str:
    ticker = ticker.upper().strip()
    pos_map = {p.symbol: p for p in trading.get_all_positions()}
    if ticker not in pos_map:
        return f"Not holding {ticker} — skipped."
    pos = pos_map[ticker]
    try:
        if trim_half:
            sell_usd = round(float(pos.market_value) * 0.5, 2)
            order = MarketOrderRequest(
                symbol=ticker,
                notional=sell_usd,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            trading.submit_order(order)
            return f"PAPER TRIM (50%): Sold ${sell_usd:,.0f} of {ticker}."

        realized_ret = float(pos.unrealized_plpc)
        trading.close_position(ticker)
        log_closed_trade(state, ticker, realized_ret, "cramer_bullish_flip")
        state.get("open_positions_plpc", {}).pop(ticker, None)
        state.get("cramer_mentions", {}).pop(ticker, None)
        n_logged = len(state.get("trade_history", []))
        return (
            f"PAPER EXIT (100%): Sold all {ticker} ({realized_ret*100:+.1f}% | "
            f"Kelly log: {n_logged}/{KELLY_MIN_TRADES})."
        )
    except Exception as e:
        return f"Exit failed for {ticker}: {e}"


def submit_or_queue(
    pending: list,
    state: dict,
    side: str,
    ticker: str,
    source: str = "cramer",
    mention_units: float = 1.0,
    insider_tier: str = "HIGH",
    confluence: bool = False,
    reason: str = "",
) -> str:
    ticker = ticker.upper().strip()
    if market_is_open():
        if side == "BUY":
            return execute_buy_now(ticker, source, state, mention_units, insider_tier, confluence)
        return execute_exit_now(ticker, state, trim_half=(side == "TRIM"))

    preview = ""
    if side == "BUY":
        equity, _, _ = get_portfolio_state()
        est_pct, math_note = compute_target_weight(
            ticker, source, equity, state, mention_units, insider_tier, confluence
        )
        preview = f" (~{est_pct * 100:.1f}% est.)\n{math_note}"

    pending[:] = [p for p in pending if p.get("ticker") != ticker]
    pending.append({
        "side": side,
        "ticker": ticker,
        "source": source,
        "mention_units": mention_units,
        "insider_tier": insider_tier,
        "confluence": confluence,
        "reason": reason,
        "queued_at": datetime.now(timezone.utc).isoformat(),
    })
    return f"QUEUED FOR MARKET OPEN: {side} {ticker}{preview}"


def flush_pending_orders(pending: list, state: dict):
    if not pending or not market_is_open():
        return
    results = []
    for item in pending:
        side = item["side"]
        ticker = item["ticker"]
        if side == "BUY":
            res = execute_buy_now(
                ticker,
                item.get("source", "cramer"),
                state,
                item.get("mention_units", 1.0),
                item.get("insider_tier", "HIGH"),
                item.get("confluence", False),
            )
        else:
            res = execute_exit_now(ticker, state, trim_half=(side == "TRIM"))
        results.append(f"{ticker}: {res}")
    pending.clear()
    notify("Queued Orders Executed at Open", "\n".join(results))


# --- GEMINI HELPER (100% FREE TIER, NO SEARCH GROUNDING) ---
def ask_gemini_json(prompt: str) -> dict:
    try:
        resp = ai.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group(0)) if match else {}
    except Exception as e:
        print(f"Gemini error: {e}")
        return {}


def process_cramer_signals(signals: list, source_url: str, label_prefix: str, pending: list, state: dict):
    for sig in signals:
        action = sig.get("action", "")
        ticker = (sig.get("ticker") or "").upper().strip()
        severity = int(sig.get("severity", 0) or 0)
        reason = sig.get("reason", "")
        url = sig.get("url") or source_url
        if not ticker or len(ticker) > 5 or not ticker.isalpha():
            continue

        if action == "BUY" and severity in SEVERITY_UNITS:
            mcap = get_market_cap(ticker)
            if mcap is None or mcap < MIN_CRAMER_MARKET_CAP:
                mcap_b = f"${mcap/1e9:.1f}B" if mcap else "unknown"
                print(f"Skipped {label_prefix} {ticker}: market cap {mcap_b} < $10B large-cap filter.")
                continue

            units = record_cramer_mention(state, ticker, severity)
            confluence = record_and_check_confluence(state, ticker, "cramer")
            tag = " [CONFLUENCE 1.5x]" if confluence else f" ({severity}/5 | {units:.1f}u)"
            status = submit_or_queue(
                pending, state, "BUY", ticker,
                source="cramer", mention_units=units, confluence=confluence, reason=reason,
            )
            notify(
                f"{label_prefix}{tag}: {ticker}",
                f"{reason} (Cap: ${mcap/1e9:.1f}B)\n{status}\n{url}",
            )
        elif action == "TRIM":
            status = submit_or_queue(pending, state, "TRIM", ticker, reason=reason)
            notify(f"{label_prefix} Warming Up — Trim {ticker}", f"{reason}\n{status}\n{url}")
        elif action == "EXIT":
            status = submit_or_queue(pending, state, "EXIT", ticker, reason=reason)
            notify(f"{label_prefix} Bullish Flip — Exit {ticker}", f"{reason}\n{status}\n{url}")


# --- 1A. CRAMER CNBC / GOOGLE NEWS RSS ---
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

            prompt = f"""Analyze this fresh Jim Cramer article/segment for a LONG-ONLY Inverse Cramer strategy.
Current holdings: {held_str}
Title: {title}
Summary: {summary}
Article Text: {body}

Extract EVERY distinct U.S. stock/ETF where Cramer makes an actionable call:
1. BEARISH ("sell", "trim", "avoid", "stay away", "pass") on a stock/ETF -> action="BUY", severity 1-5:
   - 1-2: mild doubt, cautious, or "hold"
   - 3: clear "pass", "avoid", or "trim"
   - 4: strong "sell", "get out", or heavy bear call
   - 5: extreme rant, "worst mistake", total capitulation
2. Loudly BULLISH ("buy", strong praise) on one of Current holdings -> action="EXIT"
3. Softening to neutral/warming-up on one of Current holdings -> action="TRIM"
Ignore bullish calls on stocks NOT in Current holdings.

Return ONLY valid JSON:
{{"signals": [{{"action": "BUY"|"TRIM"|"EXIT", "ticker": "TICKER", "severity": 1-5, "reason": "1 short sentence"}}]}}
If none apply, return {{"signals": []}}."""

            data = ask_gemini_json(prompt)
            process_cramer_signals(data.get("signals", []), uid, "Inverse Cramer", pending, state)


# --- 1B. QUIVER QUANTITATIVE CRAMER TRACKER BACKUP (EVERY 6 HOURS) ---
def parse_quiver_date(text: str) -> datetime | None:
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def scrape_quiver_rows() -> list[dict]:
    """Best-effort HTML table parser for Quiver's free Cramer Tracker page."""
    try:
        resp = requests.get(QUIVER_CRAMER_URL, headers=WEB_HEADERS, timeout=15)
        if resp.status_code != 200:
            print(f"Quiver fetch skipped (HTTP {resp.status_code}).")
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        rows = []
        for tr in soup.select("table tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            row_text = " | ".join(cells)
            ticker, dt, sentiment = "", None, ""
            for c in cells:
                clean = c.strip()
                if not dt:
                    dt = parse_quiver_date(clean)
                    if dt:
                        continue
                low = clean.lower()
                if any(k in low for k in ("sell", "bearish", "avoid", "negative", "trim", "short")):
                    sentiment = "BEARISH"
                elif any(k in low for k in ("buy", "bullish", "positive")):
                    sentiment = "BULLISH"
                if not ticker:
                    m = re.match(r"^\$?([A-Z]{1,5})\b", clean)
                    if m and m.group(1) not in {"BUY", "SELL", "HOLD", "CALL", "PUT", "DATE", "USD"}:
                        ticker = m.group(1)
            if ticker and sentiment:
                rows.append({
                    "ticker": ticker,
                    "date": dt,
                    "sentiment": sentiment,
                    "raw": row_text[:140],
                })
        return rows[:40]
    except Exception as e:
        print(f"Quiver scrape skipped: {e}")
        return []


def check_quiver_cramer(seen: list, pending: list, state: dict):
    now = datetime.now(timezone.utc)
    last_iso = state.get("last_quiver_check")
    if last_iso:
        try:
            elapsed_hrs = (now - datetime.fromisoformat(last_iso)).total_seconds() / 3600
            if elapsed_hrs < QUIVER_INTERVAL_HOURS:
                return
        except Exception:
            pass
    state["last_quiver_check"] = now.isoformat()

    rows = scrape_quiver_rows()
    if not rows:
        return

    _, _, positions = get_portfolio_state()
    cutoff = now - timedelta(days=QUIVER_MAX_AGE_DAYS)
    signals = []

    for r in rows:
        dt = r["date"]
        if dt and dt < cutoff:
            continue
        date_key = dt.strftime("%Y-%m-%d") if dt else now.strftime("%Y-%m-%d")
        uid = f"quiver:{date_key}:{r['ticker']}:{r['sentiment']}"
        if uid in seen:
            continue
        seen.append(uid)

        if r["sentiment"] == "BEARISH":
            if had_recent_cramer_mention(state, r["ticker"], QUIVER_DEDUP_DAYS):
                continue
            signals.append({
                "action": "BUY",
                "ticker": r["ticker"],
                "severity": 3,
                "reason": f"Quiver Cramer Tracker ({date_key}): {r['raw']}",
                "url": QUIVER_CRAMER_URL,
            })
        elif r["sentiment"] == "BULLISH" and r["ticker"] in positions:
            signals.append({
                "action": "EXIT",
                "ticker": r["ticker"],
                "severity": 0,
                "reason": f"Quiver Cramer Tracker bullish flip ({date_key}): {r['raw']}",
                "url": QUIVER_CRAMER_URL,
            })

    if signals:
        process_cramer_signals(signals, QUIVER_CRAMER_URL, "Quiver Cramer", pending, state)


# --- 2. RAW SEC FORM 4 XML (ANY MARKET CAP FOR THIEL / $10M+ INSIDERS) ---
def parse_form4_xml(index_url: str):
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
        is_high = is_thiel or (not f4["is_10b5_1"] and (f4["total_usd"] >= 1_000_000 or is_whale))
        tier = "HIGH" if is_high else "MEDIUM"

        confluence = record_and_check_confluence(state, f4["ticker"], "insider")
        tag = " [CONFLUENCE 1.5x]" if confluence else f" ({tier})"
        reason = (
            f"{f4['owners']} ({f4['role']}) bought {f4['shares']:,.0f} shs "
            f"(${f4['total_usd']:,.0f} @ ${f4['avg_price']:.2f}, {plan_label})"
        )
        status = submit_or_queue(
            pending, state, "BUY", f4["ticker"],
            source="insider", insider_tier=tier, confluence=confluence, reason=reason,
        )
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
            tag = " [CONFLUENCE 1.5x]" if confluence else ""
            reason = f"{res.get('investor', 'Activist')}: {res.get('reason', 'New 13D stake')}"
            status = submit_or_queue(
                pending, state, "BUY", ticker,
                source="insider", insider_tier="HIGH", confluence=confluence, reason=reason,
            )
            notify(f"Schedule 13D BUY{tag}: {ticker}", f"{reason}\n{status}\n{uid}")


# --- 4. WEEKLY P&L VS. SPY DIGEST ---
def send_weekly_digest(state: dict, force: bool = False):
    now = datetime.now(timezone.utc)
    iso_week = f"{now.isocalendar().year}-W{now.isocalendar().week:02d}"
    bm = state.setdefault("benchmark", {})

    equity, cash, _ = get_portfolio_state()
    state["peak_equity"] = max(float(state.get("peak_equity", equity)), equity)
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

    is_friday_close = (now.weekday() == 4 and now.hour >= 21)
    if not force and (not is_friday_close or bm.get("last_digest_week") == iso_week):
        return

    pos_list = list(trading.get_all_positions())
    dd = max(0.0, (state["peak_equity"] - equity) / state["peak_equity"]) * 100
    n_logged = len(state.get("trade_history", []))
    kelly_status = "ACTIVE" if n_logged >= KELLY_MIN_TRADES else f"{n_logged}/{KELLY_MIN_TRADES} trades"

    lines = [
        f"Equity: ${equity:,.0f} (Cash: ${cash:,.0f} | Positions: {len(pos_list)} | DD: -{dd:.1f}%)",
        f"Kelly Engine: {kelly_status}",
    ]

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
        spy_vol = get_annualized_volatility("SPY")
        aapl_cap = get_market_cap("AAPL")
        q_rows = len(scrape_quiver_rows())
        n_logged = len(state.get("trade_history", []))
        spy_str = f"${spy:.2f}" if spy else "N/A"
        cap_str = f"${aapl_cap/1e12:.2f}T" if aapl_cap else "N/A"
        notify(
            "Alpha Bot v4.2 Test OK",
            f"Equity: ${equity:,.0f} | Cash: ${cash:,.0f} | Positions: {len(positions)}\n"
            f"SPY: {spy_str} ({spy_vol*100:.0f}% vol) | Cap AAPL: {cap_str}\n"
            f"Quiver rows: {q_rows} | Kelly: {n_logged}/{KELLY_MIN_TRADES} | Queued: {len(pending)}",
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
        for r in scrape_quiver_rows():
            dt = r["date"]
            date_key = dt.strftime("%Y-%m-%d") if dt else datetime.now(timezone.utc).strftime("%Y-%m-%d")
            seen.append(f"quiver:{date_key}:{r['ticker']}:{r['sentiment']}")
        for sec_url in (SEC_FORM4_ATOM, SEC_13D_ATOM):
            r = requests.get(sec_url, headers=SEC_HEADERS, timeout=15)
            for e in feedparser.parse(r.text).entries:
                seen.append(e.get("link") or e.get("id"))
        sync_tracked_positions(state)
        send_weekly_digest(state, force=False)
        save_json(SEEN_FILE, seen[-1000:])
        save_json(STATE_FILE, state)
        notify("Alpha Bot v4.2 Online", "100% Free: CNBC + Quiver Backup + Form 4/13D + $10B Filter + Auto-Kelly.")
    else:
        sync_tracked_positions(state)
        flush_pending_orders(pending, state)
        check_cramer(seen, pending, state)
        check_quiver_cramer(seen, pending, state)
        check_sec_form4(seen, pending, state)
        check_sec_13d(seen, pending, state)
        send_weekly_digest(state, force=False)
        save_json(SEEN_FILE, seen[-1000:])
        save_json(PENDING_FILE, pending)
        save_json(STATE_FILE, state)
