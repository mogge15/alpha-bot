import calendar
import json
import os
import re
import sys
from datetime import datetime, timezone
import feedparser
import requests
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# --- CONFIG ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ALPACA_API_KEY = os.environ["ALPACA_API_KEY"]
ALPACA_SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
NTFY_TOPIC = os.environ["NTFY_TOPIC"].strip().rstrip("/").split("/")[-1]
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "AlphaBot user@example.com")

STATE_FILE = "seen_items.json"
GEMINI_MODEL = "gemini-3.5-flash-lite"  # 500 free reqs/day in Google AI Studio
MAX_AGE_HOURS = 24                      # Ignore stale articles/filings older than 24h
MAX_POSITION_PCT = 0.12                 # Hard 12% cap per single stock
MIN_TRADE_USD = 250                     # Skip tiny top-ups under $250

CRAMER_SIZING = {3: 0.03, 4: 0.06, 5: 0.10}
INSIDER_SIZING = {"MEDIUM": 0.05, "HIGH": 0.10}

CRAMER_RSS = "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15838459"
SEC_FORM4_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company=&dateb=&owner=only&count=40&output=atom"

PRIORITY_INSIDERS = [
    "thiel", "palantir", "musk", "zuckerberg", "jensen huang",
    "dimon", "berkshire", "elliott", "pershing", "starboard", "corvex"
]

# --- CLIENTS ---
ai = genai.Client(api_key=GEMINI_API_KEY)
trading = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)


def notify(title: str, message: str):
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    resp = requests.post(
        url,
        data=message.encode("utf-8"),
        headers={"Title": title, "Priority": "high"},
        timeout=15,
    )
    resp.raise_for_status()
    print(f"Notification sent to {url}: {title}")


def load_seen() -> list[str]:
    if not os.path.exists(STATE_FILE):
        return []
    with open(STATE_FILE, "r") as f:
        return json.load(f)


def save_seen(seen: list[str]):
    with open(STATE_FILE, "w") as f:
        json.dump(seen[-500:], f, indent=2)


def is_fresh(entry) -> bool:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return True
    age_hours = (datetime.now(timezone.utc).timestamp() - calendar.timegm(parsed)) / 3600
    return age_hours <= MAX_AGE_HOURS


def get_portfolio_state():
    acct = trading.get_account()
    equity = float(acct.equity)
    cash = float(acct.cash)
    positions = {p.symbol: float(p.market_value) for p in trading.get_all_positions()}
    return equity, cash, positions


def allocate_buy(ticker: str, target_pct: float) -> str:
    """Dynamically sizes a buy as % of live equity, topping up if already held."""
    ticker = ticker.upper().strip()
    equity, cash, positions = get_portfolio_state()
    capped_pct = min(target_pct, MAX_POSITION_PCT)
    target_usd = equity * capped_pct
    current_usd = positions.get(ticker, 0.0)
    needed_usd = target_usd - current_usd

    if needed_usd < MIN_TRADE_USD:
        return f"Already at {current_usd / equity * 100:.1f}% of portfolio (target {capped_pct * 100:.0f}%) — skipped."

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
        action_word = "TOP-UP" if current_usd > 0 else "BUY"
        return (
            f"PAPER {action_word}: ${buy_usd:,.0f} of {ticker} "
            f"(target {capped_pct * 100:.0f}% of ${equity:,.0f} equity)"
        )
    except Exception as e:
        return f"Order failed for {ticker}: {e}"


def exit_or_trim(ticker: str, trim_half: bool = False) -> str:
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


def ask_gemini_json(prompt: str) -> dict:
    resp = ai.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {"action": "SKIP"}


def check_cramer(seen: list[str]):
    feed = feedparser.parse(CRAMER_RSS)
    equity, _, positions = get_portfolio_state()
    held_str = ", ".join(f"{k} ({v / equity * 100:.1f}%)" for k, v in positions.items()) or "None"

    for entry in feed.entries[:15]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)
        if not is_fresh(entry):
            continue

        prompt = f"""Analyze this fresh Jim Cramer item for an Inverse Cramer strategy.
Current holdings: {held_str}
Title: {entry.get('title', '')}
Summary: {entry.get('summary', '')}

Rules:
1. If Cramer is BEARISH on a U.S. stock/ETF, set action="BUY" and rate bearish severity 1-5:
   - 1-2: mild doubt, cautious, or "hold"
   - 3: clear "pass", "avoid", or "stay away"
   - 4: strong "sell", "get out", or heavy bear call
   - 5: extreme rant, "worst mistake", total capitulation
2. If Cramer turns loudly BULLISH ("buy", strong praise) on a current holding -> action="EXIT".
3. If Cramer softens to neutral/warming-up on a current holding -> action="TRIM".
4. Otherwise -> action="SKIP".

Return ONLY valid JSON:
{{"action": "BUY"|"TRIM"|"EXIT"|"SKIP", "ticker": "TICKER", "severity": 1-5, "reason": "1 short sentence"}}"""

        res = ask_gemini_json(prompt)
        action = res.get("action", "SKIP")
        ticker = res.get("ticker", "")
        severity = int(res.get("severity", 0) or 0)

        if action == "BUY" and ticker and severity in CRAMER_SIZING:
            status = allocate_buy(ticker, CRAMER_SIZING[severity])
            notify(
                f"Inverse Cramer ({severity}/5): {ticker}",
                f"{res.get('reason')}\n{status}\n{uid}",
            )
        elif action == "TRIM" and ticker:
            status = exit_or_trim(ticker, trim_half=True)
            notify(f"Cramer Warming Up — Trim {ticker}", f"{res.get('reason')}\n{status}\n{uid}")
        elif action == "EXIT" and ticker:
            status = exit_or_trim(ticker, trim_half=False)
            notify(f"Cramer Bullish Flip — Exit {ticker}", f"{res.get('reason')}\n{status}\n{uid}")


def check_sec_form4(seen: list[str]):
    headers = {"User-Agent": SEC_USER_AGENT}
    resp = requests.get(SEC_FORM4_ATOM, headers=headers, timeout=15)
    feed = feedparser.parse(resp.text)

    for entry in feed.entries[:40]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)
        if not is_fresh(entry):
            continue

        title = entry.get("title", "")
        combined = f"{title} {entry.get('summary', '')}".lower()
        if not any(name in combined for name in PRIORITY_INSIDERS):
            continue

        page_text = requests.get(uid, headers=headers, timeout=15).text[:6000]
        prompt = f"""Check this SEC Form 4 filing snippet.
Title: {title}
Page snippet: {page_text}

Is a priority insider (Peter Thiel, Musk, Zuckerberg, Huang, Dimon, Berkshire, Elliott, Ackman, Starboard, Corvex) making an OPEN-MARKET PURCHASE (Code P)?
Set conviction="HIGH" for Peter Thiel or large discretionary buys, "MEDIUM" for scheduled 10b5-1 or smaller buys.
Return ONLY valid JSON:
{{"action": "BUY"|"SKIP", "insider": "Name", "ticker": "TICKER", "conviction": "HIGH"|"MEDIUM", "reason": "1 short sentence"}}"""

        res = ask_gemini_json(prompt)
        if res.get("action") == "BUY" and res.get("ticker"):
            ticker = res["ticker"]
            conv = res.get("conviction", "MEDIUM").upper()
            pct = INSIDER_SIZING.get(conv, 0.05)
            status = allocate_buy(ticker, pct)
            notify(
                f"Form 4 {conv} BUY: {ticker}",
                f"{res.get('insider')}: {res.get('reason')}\n{status}\n{uid}",
            )


if __name__ == "__main__":
    if "--test" in sys.argv:
        equity, cash, positions = get_portfolio_state()
        notify(
            "Alpha Bot Test OK",
            f"Connected! Equity: ${equity:,.0f} | Cash: ${cash:,.0f} | Open positions: {len(positions)}",
        )
        sys.exit(0)

    seen = load_seen()
    if len(seen) == 0:
        for e in feedparser.parse(CRAMER_RSS).entries:
            seen.append(e.get("link") or e.get("id"))
        sec_resp = requests.get(SEC_FORM4_ATOM, headers={"User-Agent": SEC_USER_AGENT}, timeout=15)
        for e in feedparser.parse(sec_resp.text).entries:
            seen.append(e.get("link") or e.get("id"))
        save_seen(seen)
        notify("Alpha Bot Online", "100% cash dynamic mode active. Watching fresh Cramer & Form 4 signals.")
    else:
        check_cramer(seen)
        check_sec_form4(seen)
        save_seen(seen)
