import json
import os
import re
import sys
import feedparser
import requests
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.data.enums import DataFeed

# --- CONFIG ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ALPACA_API_KEY = os.environ["ALPACA_API_KEY"]
ALPACA_SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]
NTFY_TOPIC = os.environ["NTFY_TOPIC"]
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "AlphaBot user@example.com")

STATE_FILE = "seen_items.json"
GEMINI_MODEL = "gemini-4-hydrogen"  # Free tier in Google AI Studio (alt: gemini-3.5-flash-lite)
CRAMER_BUY_USD = 1500               # Dollar size per new Inverse Cramer buy
INSIDER_BUY_USD = 3000              # Dollar size per Peter Thiel / power-player buy
TAKE_PROFIT_PCT = 1.30              # +30% auto profit lock
STOP_LOSS_PCT = 0.82                # -18% hard stop-loss

CRAMER_RSS = "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15838459"
SEC_FORM4_ATOM = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&company=&dateb=&owner=only&count=40&output=atom"

PRIORITY_INSIDERS = [
    "thiel", "palantir", "musk", "zuckerberg", "jensen huang",
    "dimon", "berkshire", "elliott", "pershing", "starboard", "corvex"
]

STARTER_PORTFOLIO = {
    "MU": 3500, "NVDA": 2000, "INTC": 2000,
    "UBER": 4000, "LYFT": 1500, "APP": 2500, "HRL": 1500,
}

# --- CLIENTS ---
ai = genai.Client(api_key=GEMINI_API_KEY)
trading = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)  # Hardcoded PAPER mode
market_data = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


def notify(title: str, message: str):
    requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=message.encode("utf-8"),
        headers={"Title": title, "Priority": "high"},
        timeout=15,
    )


def load_seen() -> list[str]:
    if not os.path.exists(STATE_FILE):
        return []
    with open(STATE_FILE, "r") as f:
        return json.load(f)


def save_seen(seen: list[str]):
    with open(STATE_FILE, "w") as f:
        json.dump(seen[-500:], f, indent=2)


def get_held_tickers() -> set[str]:
    return {p.symbol for p in trading.get_all_positions()}


def get_latest_price(ticker: str) -> float:
    req = StockLatestTradeRequest(symbol_or_symbols=ticker, feed=DataFeed.IEX)
    trade = market_data.get_stock_latest_trade(req)
    return float(trade[ticker].price)


def place_bracket_buy(ticker: str, dollars: float) -> str:
    ticker = ticker.upper().strip()
    if ticker in get_held_tickers():
        return f"Already holding {ticker} — skipped buy."

    try:
        price = get_latest_price(ticker)
        qty = int(dollars // price)
        if qty < 1:
            return f"Price ${price:.2f} exceeds ${dollars} budget — skipped."

        order = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=round(price * TAKE_PROFIT_PCT, 2)),
            stop_loss=StopLossRequest(stop_price=round(price * STOP_LOSS_PCT, 2)),
        )
        trading.submit_order(order)
        return (
            f"PAPER BUY: {qty} {ticker} (~${qty * price:,.0f}) | "
            f"TP: ${price * TAKE_PROFIT_PCT:.2f} | SL: ${price * STOP_LOSS_PCT:.2f}"
        )
    except Exception as e:
        return f"Order failed for {ticker}: {e}"


def close_position(ticker: str) -> str:
    ticker = ticker.upper().strip()
    if ticker not in get_held_tickers():
        return f"Not holding {ticker} — no exit needed."
    try:
        trading.close_position(ticker)
        return f"PAPER EXIT: Closed {ticker} on Cramer bullish flip."
    except Exception as e:
        return f"Close failed for {ticker}: {e}"


def ask_gemini_json(prompt: str) -> dict:
    resp = ai.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {"action": "SKIP"}


def check_cramer(seen: list[str]):
    feed = feedparser.parse(CRAMER_RSS)
    held = sorted(get_held_tickers())

    for entry in feed.entries[:15]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)

        prompt = f"""Analyze this Jim Cramer Mad Money item.
Current holdings: {held}
Title: {entry.get('title', '')}
Summary: {entry.get('summary', '')}

Rules:
- If Cramer is explicitly BEARISH or tells viewers to SELL / AVOID a U.S. stock or ETF -> action: "BUY" (Inverse Cramer).
- If Cramer turns loudly BULLISH / says BUY on one of my current holdings -> action: "EXIT" (Cramer Flip).
- Otherwise -> action: "SKIP".

Return ONLY valid JSON:
{{"action": "BUY"|"EXIT"|"SKIP", "ticker": "TICKER", "reason": "1 short sentence"}}"""

        result = ask_gemini_json(prompt)
        action = result.get("action", "SKIP")
        ticker = result.get("ticker", "")

        if action == "BUY" and ticker:
            trade_status = place_bracket_buy(ticker, CRAMER_BUY_USD)
            notify(f"Inverse Cramer BUY: {ticker}", f"{result.get('reason')}\n{trade_status}\n{uid}")
        elif action == "EXIT" and ticker:
            trade_status = close_position(ticker)
            notify(f"Cramer Flip EXIT: {ticker}", f"{result.get('reason')}\n{trade_status}\n{uid}")


def check_sec_form4(seen: list[str]):
    headers = {"User-Agent": SEC_USER_AGENT}
    resp = requests.get(SEC_FORM4_ATOM, headers=headers, timeout=15)
    feed = feedparser.parse(resp.text)

    for entry in feed.entries[:40]:
        uid = entry.get("link") or entry.get("id")
        if not uid or uid in seen:
            continue
        seen.append(uid)

        title = entry.get("title", "")
        summary = entry.get("summary", "")
        combined = f"{title} {summary}".lower()

        # Pre-filter to priority names to stay well inside free API limits
        if not any(name in combined for name in PRIORITY_INSIDERS):
            continue

        # Fetch filing index page for details
        page_text = requests.get(uid, headers=headers, timeout=15).text[:6000]
        prompt = f"""Check this SEC Form 4 filing snippet.
Title: {title}
Page snippet: {page_text}

Is this a priority insider (Peter Thiel, Musk, Zuckerberg, Huang, Dimon, Berkshire, Elliott, Ackman, Starboard, Corvex) making an OPEN-MARKET STOCK PURCHASE (Code P)?
Return ONLY valid JSON:
{{"action": "BUY"|"SKIP", "insider": "Name", "ticker": "TICKER", "reason": "1 short sentence"}}"""

        result = ask_gemini_json(prompt)
        if result.get("action") == "BUY" and result.get("ticker"):
            ticker = result["ticker"]
            trade_status = place_bracket_buy(ticker, INSIDER_BUY_USD)
            notify(
                f"Form 4 Insider BUY: {ticker}",
                f"{result.get('insider')}: {result.get('reason')}\n{trade_status}\n{uid}",
            )


def seed_starter_portfolio():
    """Run once with `python bot.py --init` to open your 7 initial Inverse Cramer positions."""
    lines = []
    for ticker, dollars in STARTER_PORTFOLIO.items():
        lines.append(place_bracket_buy(ticker, dollars))
    notify("Starter $20K Portfolio Placed", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--init" in sys.argv:
        seed_starter_portfolio()
        sys.exit(0)

    seen = load_seen()
    first_run = len(seen) == 0

    if first_run:
        # Mark current backlog as seen so first run doesn't spam old articles
        for url in [CRAMER_RSS]:
            for e in feedparser.parse(url).entries:
                seen.append(e.get("link") or e.get("id"))
        sec_resp = requests.get(SEC_FORM4_ATOM, headers={"User-Agent": SEC_USER_AGENT}, timeout=15)
        for e in feedparser.parse(sec_resp.text).entries:
            seen.append(e.get("link") or e.get("id"))
        save_seen(seen)
        notify("Alpha Bot Online", "Connected! Watching Cramer RSS & SEC Form 4 every 15 mins.")
    else:
        check_cramer(seen)
        check_sec_form4(seen)
        save_seen(seen)
