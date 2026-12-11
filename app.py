"""
FX & GOLD SIGNAL TERMINAL PRO (Order-Flow + Dual-Groq Edition)
==============================================================
Live trend / bias / BUY-SELL-WAIT signals with Stop-Loss, Take-Profit (TP1/TP2/TP3), Order-Flow
(Buyer vs Seller volume & pressure), VIX & Momentum regime, embedded OANDA live chart (thefreechart.com),
and Dual-Groq AI analysis (`openai/gpt-oss-20b` for fast news/calendar scoring + `openai/gpt-oss-120b`
for deep trade-desk & macro synthesis).

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY="gsk_..."   # optional, or enter in sidebar
    streamlit run app.py

Data Sources:
  * Gold Live Chart ........ Embedded OANDA:XAUUSD via thefreechart.com
  * Gold Order Flow & Ticks. Binance PAXGUSDT spot-gold proxy (real taker buy/sell volume & L2 order book)
                             with automatic fallback to Yahoo Finance (XAUUSD=X / GC=F)
  * FX Prices & Volume ..... Yahoo Finance (1m, 15m, 1h, 4h, 1D) + intrabar buying/selling pressure
  * Macro & VIX ............ DXY, US 10Y yield, VIX, S&P 500, WTI Oil, Copper
  * News & Calendar ........ RSS feeds + Forex Factory weekly JSON + Groq LLM sentiment
"""
import hashlib
import json
import math
import os
import pickle
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from groq import Groq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

UA = "Mozilla/5.0 (compatible; FXSignalTerminalPro/3.0)"
DB_PATH = os.environ.get("FXT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fx_terminal.db"))

GROQ_MODEL_FAST = "openai/gpt-oss-20b"
GROQ_MODEL_DEEP = "openai/gpt-oss-120b"
FREECHART_GOLD_URL = "https://thefreechart.com/chart?layout=l_b2bbd3ba-5da6-4d70-9243-d971b4167e88&symbol=OANDA:XAUUSD"

CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]
ALL_PAIRS = [
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY", "USDCHF", "USDCAD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURNZD", "EURCAD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPNZD", "GBPCAD",
    "AUDJPY", "AUDNZD", "AUDCAD", "AUDCHF", "NZDJPY", "NZDCAD", "NZDCHF",
    "CADJPY", "CADCHF", "CHFJPY",
]
MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD"]
INSTR = {"XAUUSD": dict(tickers=["PAXGUSDT", "XAUUSD=X", "GC=F"], base="XAU", quote="USD")}
for _p in ALL_PAIRS:
    INSTR[_p] = dict(tickers=[_p + "=X"], base=_p[:3], quote=_p[3:])
MACRO = {"DXY": "DX-Y.NYB", "US10Y": "^TNX", "VIX": "^VIX", "SPX": "^GSPC", "OIL": "CL=F", "COPPER": "HG=F"}

STYLES = {
    "Scalp (15m)": ("15m", {"15m": .40, "1h": .35, "4h": .15, "1D": .10}),
    "Intraday (1h)": ("1h", {"15m": .15, "1h": .35, "4h": .30, "1D": .20}),
    "Swing (4h)": ("4h", {"15m": .05, "1h": .20, "4h": .40, "1D": .35}),
    "Position (1D)": ("1D", {"15m": .00, "1h": .10, "4h": .30, "1D": .60}),
}
HORIZON = {"15m": 48, "1h": 24, "4h": 18, "1D": 12}
TF_SEC = {"15m": 900, "1h": 3600, "4h": 14400, "1D": 86400}
TRAIN_SRC = {"15m": ("15m", "60d"), "1h": ("1h", "730d"), "4h": ("1h", "730d"), "1D": ("1d", "10y")}
FEATS = ["score", "d20", "d50", "d200", "s2050", "s50200", "rsi", "adx", "di", "macdh", "k", "pb",
         "r1", "r3", "r10", "r30", "volr", "rng", "htf", "hs", "hc", "dow"]


def feats_for(tf):
    return FEATS if tf != "1D" else [f for f in FEATS if f not in ("htf", "hs", "hc", "dow")]


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def utcnow():
    return datetime.now(timezone.utc)


# =============================================================================== database
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices(ticker TEXT, interval TEXT, ts INTEGER, o REAL, h REAL, l REAL, c REAL,
                                  PRIMARY KEY(ticker, interval, ts));
CREATE TABLE IF NOT EXISTS signals(id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER, symbol TEXT, ticker TEXT,
                                   style TEXT, tf TEXT, side INTEGER, entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL,
                                   rr REAL, score REAL, tech REAL, fund REAL, ml_p REAL, conf TEXT, off REAL,
                                   status TEXT, expiry INTEGER, closed INTEGER, exit_price REAL, r REAL);
CREATE TABLE IF NOT EXISTS models(ticker TEXT, tf TEXT, mult REAL, rr REAL, trained INTEGER, n INTEGER,
                                  metrics TEXT, blob BLOB, PRIMARY KEY(ticker, tf, mult, rr));
CREATE TABLE IF NOT EXISTS news(link TEXT PRIMARY KEY, ts INTEGER, src TEXT, title TEXT, tags TEXT);
"""


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        yield con
        con.commit()
    finally:
        con.close()


@st.cache_resource
def init_db():
    with db() as c:
        c.executescript(SCHEMA)
    return True


def save_prices(ticker, interval, df):
    if df is None or df.empty:
        return
    rows = [(ticker, interval, int(t.timestamp()), float(o), float(h), float(l), float(c))
            for t, o, h, l, c in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"])]
    with db() as c:
        c.executemany("INSERT OR REPLACE INTO prices VALUES(?,?,?,?,?,?,?)", rows)


def load_prices(ticker, interval):
    with db() as c:
        rows = c.execute("SELECT ts,o,h,l,c FROM prices WHERE ticker=? AND interval=? ORDER BY ts", (ticker, interval)).fetchall()
    if not rows:
        return pd.DataFrame()
    a = np.array(rows, dtype=float)
    return pd.DataFrame(a[:, 1:], columns=["Open", "High", "Low", "Close"], index=pd.to_datetime(a[:, 0].astype("int64"), unit="s", utc=True))


def persist_news(tagged):
    rows = [(it["link"] or it["title"], int(it["ts"].timestamp()), it["src"], it["title"], it["tags"]) for it in tagged]
    with db() as c:
        c.executemany("INSERT OR IGNORE INTO news VALUES(?,?,?,?,?)", rows)
    return True


def db_stats():
    with db() as c:
        out = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("prices", "signals", "models", "news")}
        span = c.execute("SELECT MIN(ts), MAX(ts) FROM prices").fetchone()
    out["span"] = span
    return out


# =============================================================================== thread-safe TTL cache
@st.cache_resource
def _store():
    return {}, threading.Lock()


STORE, LOCK = _store()


def cached(key, ttl, fn):
    now = time.time()
    with LOCK:
        hit = STORE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    with LOCK:
        STORE[key] = (now, val)
        if len(STORE) > 800:
            for k in [k for k, (t, _) in STORE.items() if now - t > 3600]:
                STORE.pop(k, None)
    return val


def forget(prefix):
    with LOCK:
        for k in [k for k in STORE if k[0] == prefix]:
            STORE.pop(k, None)


# =============================================================================== Groq Dual-Model AI
def resolve_groq_key(user_key=""):
    if user_key and user_key.strip():
        return user_key.strip()
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def groq_chat(api_key, model, system_prompt, user_prompt, temperature=0.2, max_tokens=800, json_mode=False):
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY.")
    client = Groq(api_key=api_key)
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


def score_news_groq(items, api_key):
    """Fast Tier (openai/gpt-oss-20b): score currency/gold sentiment from recent headlines."""
    if not items or not api_key:
        return None
    sample = items[:30]
    digest = hashlib.sha256("\n".join(it["title"] for it in sample).encode()).hexdigest()[:16]

    def _run():
        lines = [f"{i + 1}. [{it['src']}] {it['title']}" for i, it in enumerate(sample)]
        sys_p = (
            "You are a fast FX & Gold macro news parser. Score the net directional sentiment of the provided "
            "headlines for USD, EUR, GBP, JPY, CHF, AUD, NZD, CAD, XAU. "
            "Return ONLY valid JSON with keys: "
            "'scores' (object mapping each symbol to a float in [-1.0, 1.0]) and "
            "'notes' (object mapping symbols with |score| >= 0.15 to a concise 1-sentence reason)."
        )
        usr_p = "Headlines (newest first):\n" + "\n".join(lines)
        try:
            raw = groq_chat(api_key, GROQ_MODEL_FAST, sys_p, usr_p, temperature=0.1, max_tokens=700, json_mode=True)
            data = json.loads(raw)
            raw_scores = data.get("scores", {})
            scores = {k: clip(float(raw_scores.get(k, 0.0))) for k in TAGS}
            notes = {k: str(v) for k, v in data.get("notes", {}).items() if k in TAGS}
            return {"scores": scores, "notes": notes, "err": None}
        except Exception as exc:
            return {"scores": None, "notes": {}, "err": f"Groq ({GROQ_MODEL_FAST}) fallback: {exc}"}

    return cached(("groq_news", digest), 600, _run)


def groq_signal_brief(a, ctx, cfg, api_key):
    """Deep Tier (openai/gpt-oss-120b): grounded trade-desk briefing combining tech, order flow, VIX & macro."""
    tr = a.get("trade")
    ml = a.get("ml")
    sym = a["sym"]
    of = a["order_flow"]
    vix = ctx["macro"].get("VIX")
    relevant_news = [it["title"] for it in ctx["tagged"] if sym[:3] in it["tags"] or sym[3:] in it["tags"]][:6]
    payload = {
        "symbol": sym,
        "style": cfg["style"],
        "trade_timeframe": a["trade_tf"],
        "signal": a["signal"],
        "confidence": a["conf"],
        "live_price": round(a["price"], 5),
        "feed_source": a["tk"],
        "combined_score": round(a["final"], 1),
        "technical_score": round(a["tech_total"], 1),
        "order_flow": {
            "source_type": of["source_type"],
            "buyer_pct": round(of["buy_pct"], 1),
            "seller_pct": round(of["sell_pct"], 1),
            "buyer_volume": round(of["buy_vol"], 2),
            "seller_volume": round(of["sell_vol"], 2),
            "net_delta": round(of["net_delta"], 2),
            "order_book_bid_pct": round(of["ob_bid_pct"], 1) if of.get("ob_bid_pct") is not None else None,
            "momentum_atr": round(of["momentum"], 2),
        },
        "vix": {"last": round(vix["last"], 2), "chg1_pct": round(vix["chg1"], 2), "regime": a["vix_regime"]} if vix else None,
        "fundamental_score": round(a["fund"], 1),
        "fundamental_parts": {"macro": round(a["parts"][0], 2), "news": round(a["parts"][1], 2), "calendar": round(a["parts"][2], 2)},
        "blocks": a["blocks"],
        "trade_setup": {
            "side": "LONG" if tr["side"] == 1 else "SHORT",
            "entry": tr["entry"], "sl": tr["sl"], "tp1": tr["tps"][0], "tp2": tr["tps"][1], "tp3": tr["tps"][2],
            "rr": tr["rr"], "lots": round(a["lots"], 2) if a["lots"] else None, "risk_usd": round(a["risk_usd"], 2),
        } if tr else None,
        "ml_model": {"p_long": round(ml["pL"], 3), "p_short": round(ml["pS"], 3), "validated": ml["validated"]} if ml else None,
        "recent_headlines": relevant_news,
    }
    sys_p = (
        "You are an institutional FX & Gold trading desk strategist. Write a clear, easy-to-follow 4-bullet briefing: "
        "(1) Verdict & Trend (BUY/SELL/WAIT & why), "
        "(2) Order Flow & Buyer/Seller Volume Dominance, "
        "(3) VIX Volatility & Fundamental/Macro Alignment, "
        "(4) Exact Execution Plan (Entry, SL, TP1/TP2/TP3, or why to stay out). "
        "Cite ONLY the numbers provided in the JSON. Never invent prices or guarantee profits."
    )
    return groq_chat(api_key, GROQ_MODEL_DEEP, sys_p, json.dumps(payload, indent=2), temperature=0.2, max_tokens=700)


def groq_macro_digest(ctx, api_key):
    """Deep Tier (openai/gpt-oss-120b): global macro, VIX & news synthesis."""
    cal = ctx["cal"]
    upcoming = []
    if not cal.empty:
        up = cal[(cal["impact"] == "High") & (cal["time"] >= ctx["now"] - timedelta(hours=1))].head(10)
        upcoming = [{"ccy": r.ccy, "event": r.event, "forecast": r.forecast, "previous": r.previous} for r in up.itertuples()]
    payload = {
        "intermarket": {k: {"last": round(v["last"], 3), "chg1_pct": round(v["chg1"], 2), "chg5_pct": round(v["chg5"], 2)}
                        for k, v in ctx["macro"].items() if v},
        "macro_impulses": ctx["macro_parts"],
        "currency_macro_scores": {k: round(v, 2) for k, v in ctx["cs"].items()},
        "news_scores": {k: round(v, 2) for k, v in ctx["news"].items()},
        "top_headlines": [f"{it['title']} ({it['tags']})" for it in ctx["tagged"][:12]],
        "upcoming_high_impact_events": upcoming,
    }
    sys_p = (
        "You are a global macro FX & Gold strategist. Provide a crisp 4-bullet digest: "
        "(1) Dollar & US 10Y Yield Impulse, (2) VIX Risk Regime & Gold Implications, "
        "(3) Strongest vs Weakest Fundamental Currencies, (4) Top Upcoming Event Risks. "
        "Use ONLY the provided JSON."
    )
    return groq_chat(api_key, GROQ_MODEL_DEEP, sys_p, json.dumps(payload, indent=2), temperature=0.2, max_tokens=650)


# =============================================================================== market data + live Gold order flow
_BINANCE_IV = {"1m": "1m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
_BINANCE_LIM = {"1m": 120, "15m": 250, "1h": 500, "4h": 300, "1d": 500}


def _binance_klines(symbol, interval, limit=300):
    """Fetch near-real-time klines with exact exchange Taker Buy Volume for PAXGUSDT (spot gold proxy)."""
    iv = _BINANCE_IV.get(interval, interval)
    for host in ("https://api.binance.com", "https://api.binance.us"):
        try:
            r = requests.get(f"{host}/api/v3/klines", params={"symbol": symbol, "interval": iv, "limit": limit},
                             headers={"User-Agent": UA}, timeout=6)
            if r.status_code != 200:
                continue
            raw = r.json()
            if not raw or not isinstance(raw, list):
                continue
            rows = []
            for k in raw:
                tot_v = float(k[5])
                buy_v = float(k[9])      # exact taker buy base asset volume
                sell_v = max(0.0, tot_v - buy_v)
                rows.append((int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), tot_v, buy_v, sell_v))
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume", "BuyVol", "SellVol"])
            df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
            return df.drop(columns=["ts"])
        except Exception:
            continue
    return pd.DataFrame()


def _binance_depth(symbol="PAXGUSDT", limit=50):
    """Live L2 Order Book bid vs ask volume."""
    for host in ("https://api.binance.com", "https://api.binance.us"):
        try:
            r = requests.get(f"{host}/api/v3/depth", params={"symbol": symbol, "limit": limit},
                             headers={"User-Agent": UA}, timeout=5)
            if r.status_code != 200:
                continue
            d = r.json()
            bids = sum(float(q) for _, q in d.get("bids", []))
            asks = sum(float(q) for _, q in d.get("asks", []))
            tot = bids + asks
            if tot > 0:
                return {"bids": bids, "asks": asks, "bid_pct": 100.0 * bids / tot, "ask_pct": 100.0 * asks / tot}
        except Exception:
            continue
    return None


def _history(ticker, interval, period):
    if ticker == "PAXGUSDT":
        lim = _BINANCE_LIM.get(interval, 300)
        if period == "10y":
            lim = 1000
        return _binance_klines("PAXGUSDT", interval, limit=lim)
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")]


def fetch(ticker, interval, period, ttl=45):
    return cached(("h", ticker, interval, period), ttl, lambda: _history(ticker, interval, period))


def persist(ticker, interval, df, ttl=600):
    cached(("save", ticker, interval), ttl, lambda: (save_prices(ticker, interval, df), True)[1])


def to_4h(h):
    if h.empty:
        return h
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    for col in ("Volume", "BuyVol", "SellVol"):
        if col in h.columns:
            agg[col] = "sum"
    return h.resample("4h").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])


def live_price(ticker):
    m = fetch(ticker, "1m", "1d", ttl=15)
    if m.empty:
        return None
    return float(m["Close"].iloc[-1]), m.index[-1].to_pydatetime()


def pick_ticker(sym):
    for cand in INSTR[sym]["tickers"]:
        if len(fetch(cand, "1h", "60d", ttl=90)) >= 100:
            return cand
    return None


def quote_to_usd(quote):
    if quote == "USD":
        return 1.0
    if quote in ("JPY", "CHF", "CAD"):
        d = fetch(f"USD{quote}=X", "1d", "5d", ttl=300)
        return 1.0 / float(d["Close"].iloc[-1]) if not d.empty else None
    d = fetch(f"{quote}USD=X", "1d", "5d", ttl=300)
    return float(d["Close"].iloc[-1]) if not d.empty else None


# =============================================================================== indicators & order flow
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    c = df["Close"]
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, dx.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df):
    d = df.copy()
    c = d["Close"]
    d["ema20"], d["ema50"], d["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    d["rsi"] = rsi(c)
    d["atr"] = atr(d)
    d["macd"] = ema(c, 12) - ema(c, 26)
    d["macds"] = ema(d["macd"], 9)
    d["macdh"] = d["macd"] - d["macds"]
    d["pdi"], d["mdi"], d["adx"] = adx(d)
    ll, hh = d["Low"].rolling(14).min(), d["High"].rolling(14).max()
    d["k"] = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bbu"], d["bbl"] = mid + 2 * sd, mid - 2 * sd
    return d


def compute_order_flow(df, ticker, window=20):
    """Compute Buyer vs Seller volume, net delta, CVD, and momentum.
    Uses exact exchange taker buy/sell volume when available (PAXGUSDT), otherwise intrabar
    volume-weighted pressure proxy."""
    w = df.tail(window).copy()
    has_exact = "BuyVol" in w.columns and "SellVol" in w.columns and w["BuyVol"].sum() > 0
    if has_exact:
        buy_s = w["BuyVol"].astype(float)
        sell_s = w["SellVol"].astype(float)
        src_type = "Exchange Taker Volume (PAXGUSDT Spot-Gold)"
    else:
        rng = (w["High"] - w["Low"]).replace(0, np.nan)
        buy_frac = ((w["Close"] - w["Low"]) / rng).fillna(0.5).clip(0.0, 1.0)
        vol = w["Volume"].astype(float) if "Volume" in w.columns and w["Volume"].sum() > 0 else (w["High"] - w["Low"]) * 10000
        buy_s = vol * buy_frac
        sell_s = vol * (1.0 - buy_frac)
        src_type = "Intrabar Buying/Selling Pressure Proxy (OHLC)"

    buy_vol = float(buy_s.sum())
    sell_vol = float(sell_s.sum())
    tot = buy_vol + sell_vol
    buy_pct = 100.0 * buy_vol / tot if tot > 0 else 50.0
    sell_pct = 100.0 - buy_pct
    net_delta = buy_vol - sell_vol
    delta_series = buy_s - sell_s
    cvd = delta_series.cumsum()

    a = atr(df).iloc[-1]
    mom = float((df["Close"].iloc[-1] - df["Close"].iloc[-11]) / (a * 3)) if len(df) > 11 and a > 0 else 0.0

    ob = cached(("ob", ticker), 15, lambda: _binance_depth("PAXGUSDT")) if ticker == "PAXGUSDT" else None
    return {
        "source_type": src_type,
        "has_exact": has_exact,
        "buy_vol": buy_vol,
        "sell_vol": sell_vol,
        "buy_pct": buy_pct,
        "sell_pct": sell_pct,
        "net_delta": net_delta,
        "delta_series": delta_series,
        "cvd": cvd,
        "momentum": clip(mom),
        "ob_bid_pct": ob["bid_pct"] if ob else None,
        "ob_ask_pct": ob["ask_pct"] if ob else None,
        "ob_bids": ob["bids"] if ob else None,
        "ob_asks": ob["asks"] if ob else None,
        "flow_score": clip((buy_pct - 50.0) / 20.0),   # -1..+1
    }


def score_frame(d):
    c = d["Close"]
    stack = ((d["ema20"] > d["ema50"]).astype(float) * 2 - 1 + (d["ema50"] > d["ema200"]).astype(float) * 2 - 1) / 2
    pos = (np.sign(c - d["ema20"]) + np.sign(c - d["ema50"]) + np.sign(c - d["ema200"])) / 3
    trend = 0.5 * stack + 0.5 * pos
    macd_c = 0.6 * np.sign(d["macdh"]) + 0.4 * np.sign(d["macd"])
    di = np.sign(d["pdi"] - d["mdi"]) * ((d["adx"] - 15) / 20).clip(0, 1)
    r = ((d["rsi"] - 50) / 20).clip(-1, 1).where((d["rsi"] < 78) & (d["rsi"] > 22), 0.0)
    s = ((d["k"] - 50) / 50).clip(-1, 1).where((d["k"] < 95) & (d["k"] > 5), 0.0)
    pb = (c - d["bbl"]) / (d["bbu"] - d["bbl"]).replace(0, np.nan)
    bb = ((pb - 0.5) * 2).clip(-1, 1)
    mom = ((c - c.shift(10)) / (d["atr"].replace(0, np.nan) * 3)).clip(-1, 1)
    return (35 * trend + 15 * macd_c + 15 * di + 10 * r + 5 * s + 5 * bb + 15 * mom).fillna(0.0)


def trend_label(r):
    bull, bear, strong = r["ema20"] > r["ema50"] > r["ema200"], r["ema20"] < r["ema50"] < r["ema200"], r["adx"] >= 25
    if bull and r["Close"] > r["ema50"]:
        return "Strong uptrend" if strong else "Uptrend"
    if bear and r["Close"] < r["ema50"]:
        return "Strong downtrend" if strong else "Downtrend"
    if r["Close"] > r["ema50"] and r["ema20"] > r["ema50"]:
        return "Weak uptrend / recovery"
    if r["Close"] < r["ema50"] and r["ema20"] < r["ema50"]:
        return "Weak downtrend / pullback"
    return "Range / no clear trend"


def bias_label(x):
    return ("Strong bullish" if x >= 50 else "Bullish" if x >= 20 else "Strong bearish" if x <= -50
            else "Bearish" if x <= -20 else "Neutral")


def vix_regime_label(vix_dict):
    if not vix_dict:
        return "Unavailable"
    v = vix_dict["last"]
    if v < 15:
        return f"Low Vol ({v:.1f})"
    if v < 22:
        return f"Normal ({v:.1f})"
    if v < 30:
        return f"Elevated ({v:.1f})"
    return f"High Stress ({v:.1f})"


def swing_levels(d, w=5, lookback=300):
    x = d.tail(lookback)
    ph = x["High"][x["High"] == x["High"].rolling(2 * w + 1, center=True).max()]
    pl = x["Low"][x["Low"] == x["Low"].rolling(2 * w + 1, center=True).min()]
    return pl.values, ph.values


# =============================================================================== fundamentals: macro
def get_macro():
    def one(item):
        k, t = item
        d = fetch(t, "1d", "3mo", ttl=120)
        if len(d) < 7:
            return k, None
        c = d["Close"].astype(float)
        if k == "US10Y" and c.iloc[-1] > 20:
            c = c / 10
        last = float(c.iloc[-1])
        return k, {"last": last, "chg1": (last / float(c.iloc[-2]) - 1) * 100, "chg5": (last / float(c.iloc[-6]) - 1) * 100,
                   "bp1": (last - float(c.iloc[-2])) * 100, "bp5": (last - float(c.iloc[-6])) * 100}
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(ex.map(one, MACRO.items()))


def currency_macro(m):
    def g(k, f):
        v = m.get(k)
        return v[f] if v else 0.0
    dxy = clip(g("DXY", "chg5") / 1.0)
    yld = clip(g("US10Y", "bp5") / 15.0)
    risk = 0.5 * clip(g("SPX", "chg5") / 2.0) + 0.5 * clip(-g("VIX", "chg5") / 20.0)
    oil, cu = clip(g("OIL", "chg5") / 6.0), clip(g("COPPER", "chg5") / 4.0)
    cs = {
        "USD": 0.5 * dxy + 0.3 * yld - 0.2 * risk,
        "EUR": -0.3 * dxy + 0.1 * risk,
        "GBP": -0.3 * dxy + 0.15 * risk,
        "JPY": -0.5 * yld - 0.4 * risk,
        "CHF": -0.5 * risk - 0.2 * dxy,
        "AUD": 0.5 * risk + 0.3 * cu - 0.2 * dxy,
        "NZD": 0.5 * risk + 0.2 * cu - 0.2 * dxy,
        "CAD": 0.3 * risk + 0.4 * oil - 0.2 * dxy,
        "XAU": -0.45 * dxy - 0.35 * yld - 0.2 * risk,
    }
    return {k: clip(v) for k, v in cs.items()}, {"dxy": dxy, "yld": yld, "risk": risk}


# =============================================================================== fundamentals: news
FEEDS = {
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "Yahoo Gold": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",
    "Yahoo FX": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X&region=US&lang=en-US",
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
}
_F = re.IGNORECASE
TAGS = {
    "USD": re.compile(r"\b(fed|fomc|powell|dollar|greenback|treasur(?:y|ies)|nonfarm|payrolls?|u\.s\. (?:economy|inflation|jobs)|us (?:cpi|jobs|economy|inflation))\b", _F),
    "EUR": re.compile(r"\b(ecb|euro|eurozone|euro zone|lagarde|bund|germany|german)\b", _F),
    "GBP": re.compile(r"\b(boe|bank of england|sterling|gbp|bailey|gilts?|uk)\b", _F),
    "JPY": re.compile(r"\b(boj|yen|ueda|japan|japanese|jgb)\b", _F),
    "CHF": re.compile(r"\b(snb|swiss|franc|switzerland)\b", _F),
    "AUD": re.compile(r"\b(rba|aussie|australia|australian|aud)\b", _F),
    "NZD": re.compile(r"\b(rbnz|kiwi|new zealand|nzd)\b", _F),
    "CAD": re.compile(r"\b(boc|loonie|canada|canadian|cad|bank of canada)\b", _F),
    "XAU": re.compile(r"\b(gold|bullion|xau|xauusd)\b", _F),
}
PX_UP = re.compile(r"\b(surges?|soars?|rall(?:y|ies)|jumps?|climbs?|gains?|rises?|rising|rebounds?|higher|record high|boost|bid)\b", _F)
PX_DN = re.compile(r"\b(falls?|falling|slumps?|drops?|plunges?|declines?|slides?|tumbles?|lower|sinks?|retreats?|losses|pressure)\b", _F)
POL_UP = re.compile(r"\b(hikes?|hawkish|tightening|hot inflation|sticky|resilient|beats?|stronger|accelerat\w+)\b", _F)
POL_DN = re.compile(r"\b(cuts?|dovish|easing|weaker|misses|missed|slowdown|recession|contraction)\b", _F)


def _pull(name, url):
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=8)
        r.raise_for_status()
        feed = feedparser.parse(r.content)
    except Exception as exc:
        return name, [], f"{name}: {type(exc).__name__}"
    out = []
    for e in feed.entries[:40]:
        ts = None
        for k in ("published_parsed", "updated_parsed"):
            if getattr(e, k, None):
                ts = datetime(*getattr(e, k)[:6], tzinfo=timezone.utc)
                break
        title = re.sub(r"\s+", " ", e.get("title", "")).strip()
        if title and ts:
            out.append({"src": name, "title": title, "link": e.get("link", ""), "ts": ts,
                        "text": title + " " + re.sub(r"<[^>]+>", "", e.get("summary", ""))[:300]})
    return name, out, None


def get_news():
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda kv: _pull(*kv), FEEDS.items()))
    now, seen, items, errs = utcnow(), set(), [], []
    for _, its, err in res:
        if err:
            errs.append(err)
        for it in its:
            key = re.sub(r"\W+", "", it["title"].lower())[:80]
            if key in seen or now - it["ts"] > timedelta(hours=48) or it["ts"] > now + timedelta(hours=1):
                continue
            seen.add(key)
            items.append(it)
    items.sort(key=lambda x: x["ts"], reverse=True)
    return items, errs


def score_news(items):
    now = utcnow()
    acc, cnt, tagged = {k: 0.0 for k in TAGS}, {k: 0 for k in TAGS}, []
    for it in items:
        age_h = max(0.0, (now - it["ts"]).total_seconds() / 3600)
        decay = 0.5 ** (age_h / 12)
        hit = []
        for ccy, rx in TAGS.items():
            if not rx.search(it["text"]):
                continue
            px = len(PX_UP.findall(it["text"])) - len(PX_DN.findall(it["text"]))
            pol = 0 if ccy == "XAU" else len(POL_UP.findall(it["text"])) - len(POL_DN.findall(it["text"]))
            s = clip(px + pol, -2, 2)
            acc[ccy] += s * decay
            cnt[ccy] += 1
            hit.append(f"{ccy} {'+' if s > 0 else '-' if s < 0 else '0'}")
        if hit:
            tagged.append({**it, "tags": ", ".join(hit)})
    return {k: math.tanh(v / 3) for k, v in acc.items()}, cnt, tagged


# =============================================================================== fundamentals: calendar
def get_calendar():
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers={"User-Agent": UA}, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:
        return pd.DataFrame(), f"Calendar unavailable ({type(exc).__name__}); event-risk guard is off."
    rows = []
    for e in data:
        try:
            dt = pd.to_datetime(e["date"], utc=True).to_pydatetime()
        except Exception:
            continue
        rows.append({"time": dt, "ccy": e.get("country"), "event": e.get("title"), "impact": e.get("impact"),
                     "forecast": e.get("forecast"), "previous": e.get("previous"), "actual": e.get("actual")})
    return pd.DataFrame(rows), None


_MULT = {"": 1.0, "%": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_val(x):
    if x is None:
        return None
    s = str(x).strip().replace(",", "")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([%KMBTkmbt]?)", s)
    return float(m.group(1)) * _MULT[m.group(2).upper()] if m else None


def polarity(name):
    n = (name or "").lower()
    if any(k in n for k in ("unemployment rate", "jobless claims", "unemployment claims")):
        return -1
    if any(k in n for k in ("cpi", "ppi", "pce", "non-farm", "nonfarm", "payroll", "earnings", "retail sales", "gdp", "pmi", "ism", "employment change")):
        return 1
    return 0


def calendar_scores(cal, now):
    sc = {c: 0.0 for c in CCYS}
    if cal.empty:
        return sc
    for r in cal.itertuples():
        if r.ccy not in sc or r.impact not in ("High", "Medium"):
            continue
        a, f = parse_val(r.actual), parse_val(r.forecast)
        age = (now - r.time).total_seconds() / 3600
        if a is None or f is None or age < 0 or age > 72 or not polarity(r.event):
            continue
        sc[r.ccy] += polarity(r.event) * np.sign(a - f) * (1.0 if r.impact == "High" else 0.5) * 0.5 ** (age / 24)
    return {k: math.tanh(v / 1.5) for k, v in sc.items()}


def event_risk(cal, ccys, now, before, after):
    if cal.empty:
        return []
    out = []
    for r in cal.itertuples():
        if r.ccy in ccys and r.impact == "High":
            mins = (r.time - now).total_seconds() / 60
            if -after <= mins <= before:
                out.append(f"{r.ccy} {r.event} ({'in %d min' % mins if mins >= 0 else '%d min ago' % -mins})")
    return out


def get_context(groq_key="", use_groq_news=True):
    macro = cached(("macro",), 120, get_macro)
    cs, parts = currency_macro(macro)
    items, news_err = cached(("news",), 300, get_news)
    nscore, ncount, tagged = score_news(items)
    groq_notes, groq_err, news_mode = {}, None, "Keyword lexicon"
    if use_groq_news and groq_key:
        g = score_news_groq(items, groq_key)
        if g and g["scores"] is not None:
            nscore = g["scores"]
            groq_notes = g["notes"]
            news_mode = f"Groq ({GROQ_MODEL_FAST})"
        elif g and g["err"]:
            groq_err = g["err"]
    cached(("newsdb",), 300, lambda: persist_news(tagged))
    cal, cal_err = cached(("cal",), 600, get_calendar)
    now = utcnow()
    return dict(macro=macro, cs=cs, macro_parts=parts, news=nscore, ncount=ncount, tagged=tagged, news_err=news_err,
                groq_notes=groq_notes, groq_err=groq_err, news_mode=news_mode,
                cal=cal, cal_err=cal_err, cal_sc=calendar_scores(cal, now), now=now)


# =============================================================================== machine learning
def daily_score_series(daily):
    if daily is None or len(daily) < 60:
        return None
    return score_frame(indicators(daily)).shift(1)


def make_features(d, dsc, tf):
    c, a = d["Close"], d["atr"].replace(0, np.nan)
    f = pd.DataFrame(index=d.index)
    f["score"] = score_frame(d)
    f["d20"], f["d50"], f["d200"] = (c - d["ema20"]) / a, (c - d["ema50"]) / a, (c - d["ema200"]) / a
    f["s2050"], f["s50200"] = (d["ema20"] - d["ema50"]) / a, (d["ema50"] - d["ema200"]) / a
    f["rsi"], f["adx"], f["di"] = d["rsi"], d["adx"], d["pdi"] - d["mdi"]
    f["macdh"], f["k"] = d["macdh"] / a, d["k"]
    f["pb"] = (c - d["bbl"]) / (d["bbu"] - d["bbl"]).replace(0, np.nan)
    for n in (1, 3, 10, 30):
        f[f"r{n}"] = (c - c.shift(n)) / a
    f["volr"] = a / a.rolling(100, min_periods=30).mean()
    f["rng"] = (d["High"] - d["Low"]) / a
    if tf != "1D":
        f["htf"] = dsc.reindex(d.index, method="ffill") if dsc is not None else np.nan
        hr = d.index.hour + d.index.minute / 60.0
        f["hs"], f["hc"], f["dow"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), d.index.dayofweek
    else:
        f["htf"], f["hs"], f["hc"], f["dow"] = np.nan, 0.0, 0.0, 0
    return f[feats_for(tf)].replace([np.inf, -np.inf], np.nan)


def triple_barrier(d, side, mult, rr, horizon):
    hi, lo, cl, at = d["High"].values, d["Low"].values, d["Close"].values, d["atr"].values
    n = len(d)
    y = np.full(n, np.nan)
    for i in range(n - 1):
        if not (at[i] > 0):
            continue
        j1 = min(n, i + 1 + horizon)
        risk, e = at[i] * mult, cl[i]
        if side == 1:
            hs, ht = lo[i + 1:j1] <= e - risk, hi[i + 1:j1] >= e + rr * risk
        else:
            hs, ht = hi[i + 1:j1] >= e + risk, lo[i + 1:j1] <= e - rr * risk
        fs = int(hs.argmax()) if hs.any() else 10 ** 9
        ft = int(ht.argmax()) if ht.any() else 10 ** 9
        if fs == ft == 10 ** 9:
            y[i] = 0.0 if (j1 - i - 1) >= horizon else np.nan
        else:
            y[i] = 1.0 if ft < fs else 0.0
    return y


def _gb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=80,
                                          l2_regularization=2.0, random_state=7)


def wilson_lo(w, n, z=1.645):
    if n == 0:
        return 0.0
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def evaluate_oos(pL, pS, yL, yS, rr, horizon, ev_min=0.10):
    evL, evS = pL * (rr + 1) - 1, pS * (rr + 1) - 1
    R, i, n = [], 0, len(pL)
    while i < n:
        if max(evL[i], evS[i]) >= ev_min:
            win = yL[i] if evL[i] >= evS[i] else yS[i]
            R.append(rr if win == 1 else -1.0)
            i += horizon
        else:
            i += 1
    R = np.array(R)
    wins = int((R > 0).sum())
    gl = abs(R[R < 0].sum())
    p, y = np.concatenate([pL, pS]), np.concatenate([yL, yS])
    try:
        auc = float(roc_auc_score(y, p))
    except Exception:
        auc = float("nan")
    cal = []
    for q in pd.qcut(pd.Series(p), 5, duplicates="drop").cat.categories if len(p) > 50 else []:
        m = (p > q.left) & (p <= q.right)
        if m.sum():
            cal.append({"pred": float(p[m].mean()), "actual": float(y[m].mean()), "n": int(m.sum())})
    be = 1 / (1 + rr)
    ok = len(R) >= 30 and wilson_lo(wins, len(R)) > be and R.mean() > 0 and auc >= 0.52
    return {"trades": len(R), "win": wins / len(R) if len(R) else 0.0, "avg_r": float(R.mean()) if len(R) else 0.0,
            "pf": float(R[R > 0].sum() / gl) if gl > 0 else float("inf") if wins else 0.0,
            "win_lo": wilson_lo(wins, len(R)), "breakeven": be, "auc": auc, "base_win": float(y.mean()),
            "calibration": cal, "validated": bool(ok), "equity": np.cumsum(R).round(2).tolist()[-400:]}


def training_frame(ticker, tf):
    interval, period = TRAIN_SRC[tf]
    new = fetch(ticker, interval, period, ttl=900)
    if new.empty and period == "730d":
        new = fetch(ticker, interval, "60d", ttl=900)
    save_prices(ticker, interval, new)
    df = load_prices(ticker, interval)
    df = new if df.empty else df
    return to_4h(df) if tf == "4h" else df


def train_model(ticker, tf, mult, rr, ev_min=0.10):
    df = training_frame(ticker, tf)
    if len(df) < 900:
        raise ValueError(f"Only {len(df)} {tf} candles available for {ticker}; need at least 900 to train and validate.")
    daily = fetch(ticker, "1d", "10y", ttl=900)
    d = indicators(df)
    X = make_features(d, daily_score_series(daily), tf)
    H = HORIZON[tf]
    yL, yS = triple_barrier(d, 1, mult, rr, H), triple_barrier(d, -1, mult, rr, H)
    keep = np.isfinite(yL) & np.isfinite(yS) & (np.arange(len(d)) >= 250)
    Xv, yLv, ySv = X.values[keep], yL[keep], yS[keep]
    n = len(Xv)
    if n < 600:
        raise ValueError("Not enough usable rows after indicator warm-up.")
    oos = {k: [] for k in ("pL", "pS", "yL", "yS")}
    for a, b in ((0.40, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.00)):
        tr_end, te0, te1 = int(n * a), int(n * a) + H, int(n * b)
        if te1 - te0 < 30 or len(np.unique(yLv[:tr_end])) < 2 or len(np.unique(ySv[:tr_end])) < 2:
            continue
        mL, mS = _gb().fit(Xv[:tr_end], yLv[:tr_end]), _gb().fit(Xv[:tr_end], ySv[:tr_end])
        oos["pL"].append(mL.predict_proba(Xv[te0:te1])[:, 1])
        oos["pS"].append(mS.predict_proba(Xv[te0:te1])[:, 1])
        oos["yL"].append(yLv[te0:te1])
        oos["yS"].append(ySv[te0:te1])
    if not oos["pL"]:
        raise ValueError("Training data contained a single outcome class; cannot validate.")
    cat = {k: np.concatenate(v) for k, v in oos.items()}
    metrics = evaluate_oos(cat["pL"], cat["pS"], cat["yL"], cat["yS"], rr, H, ev_min)
    metrics.update({"rows": n, "from": str(df.index[0])[:16], "to": str(df.index[-1])[:16], "ev_min": ev_min,
                    "oos_rows": int(len(cat["pL"]))})
    model = {"mL": _gb().fit(Xv, yLv), "mS": _gb().fit(Xv, ySv), "metrics": metrics}
    with db() as c:
        c.execute("INSERT OR REPLACE INTO models VALUES(?,?,?,?,?,?,?,?)",
                  (ticker, tf, round(mult, 2), round(rr, 2), int(time.time()), n, json.dumps(metrics), pickle.dumps(model)))
    forget("model")
    return metrics


def load_model(ticker, tf, mult, rr):
    def _l():
        with db() as c:
            row = c.execute("SELECT trained, blob FROM models WHERE ticker=? AND tf=? AND mult=? AND rr=?",
                            (ticker, tf, round(mult, 2), round(rr, 2))).fetchone()
        if not row:
            return None
        try:
            m = pickle.loads(row[1])
        except Exception:
            return None
        m["trained"] = row[0]
        return m
    return cached(("model", ticker, tf, round(mult, 2), round(rr, 2)), 60, _l)


def ml_predict(model, d, dsc, tf, rr):
    X = make_features(d, dsc, tf).iloc[[-1]]
    pL, pS = float(model["mL"].predict_proba(X.values)[0, 1]), float(model["mS"].predict_proba(X.values)[0, 1])
    return {"pL": pL, "pS": pS, "evL": pL * (rr + 1) - 1, "evS": pS * (rr + 1) - 1,
            "validated": model["metrics"]["validated"], "trained": model["trained"]}


# =============================================================================== signal engine
def build_trade(side, price, atr_v, mult, sup, res, rr, structure=True):
    risk = atr_v * mult
    anchor = sup if side == 1 else res
    if structure and anchor is not None:
        cand = anchor - side * 0.25 * atr_v
        if 0.8 * atr_v <= side * (price - cand) <= 3 * atr_v:
            risk = side * (price - cand)
    mults = (1.5, rr, max(4.0, rr * 1.5))
    return {"side": side, "entry": price, "sl": price - side * risk, "risk": risk, "rr": rr,
            "tps": [price + side * risk * r for r in mults], "mults": mults}


def analyse(sym, ctx, cfg):
    spec = INSTR[sym]
    tk = pick_ticker(sym)
    if tk is None:
        return {"sym": sym, "error": "No hourly data returned (market closed or rate-limited)."}
    h = fetch(tk, "1h", "60d", ttl=90)
    frames = {"15m": fetch(tk, "15m", "5d", ttl=45), "1h": h, "4h": to_4h(h), "1D": fetch(tk, "1d", "2y", ttl=300)}
    persist(tk, "15m", frames["15m"])
    persist(tk, "1h", h)
    persist(tk, "1d", frames["1D"])
    trade_tf, tfw = STYLES[cfg["style"]]
    ind, tech = {}, {}
    for tf, df in frames.items():
        if len(df) < 60:
            continue
        d = indicators(df)
        sc = score_frame(d)
        r = d.iloc[-1]
        ind[tf] = (d, sc)
        tech[tf] = {"score": float(sc.iloc[-1]), "trend": trend_label(r), "bias": bias_label(float(sc.iloc[-1])),
                    "rsi": float(r["rsi"]), "adx": float(r["adx"]), "macdh": float(r["macdh"]), "atr": float(r["atr"])}
    if trade_tf not in ind:
        return {"sym": sym, "error": f"Not enough {trade_tf} data to analyse."}

    lp = live_price(tk)
    if lp:
        price, ts = lp
    else:
        price = float(frames["15m"]["Close"].iloc[-1]) if not frames["15m"].empty else float(h["Close"].iloc[-1])
        ts = h.index[-1].to_pydatetime()
    off = cfg["offset"] if sym == "XAUUSD" else 0.0
    price += off
    age = (utcnow() - ts).total_seconds() / 60

    # Order flow & VIX
    of = compute_order_flow(frames[trade_tf], tk, window=20)
    vix = ctx["macro"].get("VIX")
    vix_regime = vix_regime_label(vix)

    # Technical verdict (blended with order-flow pressure)
    w = {tf: tfw[tf] for tf in tech if tfw.get(tf, 0) > 0}
    wsum = sum(w.values()) or 1.0
    tech_base = sum(tech[tf]["score"] * wt for tf, wt in w.items()) / wsum
    tech_total = 0.85 * tech_base + 0.15 * (of["flow_score"] * 100.0)

    # Fundamental verdict
    b, q = spec["base"], spec["quote"]
    if sym == "XAUUSD":
        m_, n_, c_, ccys = ctx["cs"]["XAU"], ctx["news"]["XAU"], -ctx["cal_sc"]["USD"], ["USD"]
    else:
        m_, n_, c_, ccys = ctx["cs"][b] - ctx["cs"][q], ctx["news"][b] - ctx["news"][q], ctx["cal_sc"][b] - ctx["cal_sc"][q], [b, q]
    m_, n_, c_ = clip(m_), clip(n_), clip(c_)
    fund = 100 * clip(1.5 * (0.60 * m_ + 0.25 * n_ + 0.15 * c_))

    final = cfg["wt"] * tech_total + (1 - cfg["wt"]) * fund
    side = 1 if final >= cfg["thr"] else -1 if final <= -cfg["thr"] else 0
    ref = side or (1 if final >= 0 else -1)

    ml, model = None, load_model(tk, trade_tf, cfg["mult"], cfg["rr"])
    if model:
        try:
            dsc = ind["1D"][1].shift(1) if "1D" in ind else None
            ml = ml_predict(model, ind[trade_tf][0], dsc, trade_tf, cfg["rr"])
        except Exception:
            ml = None

    blocks = []
    if side and np.sign(tech_total) != side:
        blocks.append("Fundamentals and technicals point in opposite directions")
    if side and tech[trade_tf]["score"] * side < 0:
        blocks.append(f"Trade timeframe ({trade_tf}) is against the signal")
    htf = [tech[t]["score"] * side for t in ("4h", "1D") if t in tech]
    if side and len(htf) == 2 and all(x < -20 for x in htf):
        blocks.append("Both 4h and 1D trends are against the signal")
    if age > 30:
        blocks.append(f"Price feed is {age:.0f} min old (market closed or feed delayed)")
    risk_ev = event_risk(ctx["cal"], ccys, ctx["now"], cfg["before"], cfg["after"]) if cfg["guard"] else []
    if risk_ev:
        blocks.append("High-impact news window: " + "; ".join(risk_ev))
    if side and ml and ml["validated"] and cfg["ml_gate"]:
        ev = ml["evL"] if side == 1 else ml["evS"]
        if ev < cfg["ml_ev"]:
            blocks.append(f"Validated model sees no positive expectancy for this side (expected {ev:+.2f}R)")
    final_side = 0 if blocks else side
    signal = "BUY" if final_side == 1 else "SELL" if final_side == -1 else "WAIT"

    agree = sum(1 for tf in tech if np.sign(tech[tf]["score"]) == ref and abs(tech[tf]["score"]) >= 15)
    conf = "—"
    if final_side:
        conf = "High" if abs(final) >= 50 and agree >= 3 else "Medium" if abs(final) >= 35 and agree >= 2 else "Low"
        if ml and ml["validated"] and (ml["evL"] if final_side == 1 else ml["evS"]) >= 0.25 and conf == "Medium":
            conf = "High"

    d_tr = ind[trade_tf][0]
    pl, ph = swing_levels(d_tr)
    sup = max([v for v in pl if v < price - off], default=None)
    res = min([v for v in ph if v > price - off], default=None)
    sup = sup + off if sup is not None else None
    res = res + off if res is not None else None
    atr_v = tech[trade_tf]["atr"]
    trade, lots, risk_usd = None, None, cfg["balance"] * cfg["risk_pct"] / 100
    if final_side:
        trade = build_trade(final_side, price, atr_v, cfg["mult"], sup, res, cfg["rr"], cfg["structure"])
        per_unit = 100.0 if sym == "XAUUSD" else None
        if per_unit is None:
            qusd = quote_to_usd(q)
            per_unit = 100000 * qusd if qusd else None
        lots = risk_usd / (trade["risk"] * per_unit) if per_unit else None

    pro, con = [], []
    for tf in tech:
        line = f"{tf}: {tech[tf]['trend']} (score {tech[tf]['score']:+.0f}, RSI {tech[tf]['rsi']:.0f}, ADX {tech[tf]['adx']:.0f})"
        (pro if np.sign(tech[tf]["score"]) == ref else con).append(line)
    (pro if np.sign(of["flow_score"]) == ref else con).append(
        f"Order Flow ({trade_tf}): {of['buy_pct']:.0f}% Buyers vs {of['sell_pct']:.0f}% Sellers"
    )
    for lbl, val in (("Intermarket/macro", m_), ("News sentiment", n_), ("Calendar surprises", c_)):
        if abs(val) >= 0.05:
            (pro if np.sign(val) == ref else con).append(f"{lbl}: {val:+.2f}")
    return dict(sym=sym, tk=tk, price=price, ts=ts, age=age, tech=tech, tech_total=tech_total, fund=fund, parts=(m_, n_, c_),
                final=final, signal=signal, raw_side=side, conf=conf, agree=agree, ntf=len(tech), blocks=blocks, trade=trade,
                lots=lots, risk_usd=risk_usd, sup=sup, res=res, atr=atr_v, pro=pro, con=con, ind=ind, trade_tf=trade_tf,
                off=off, ml=ml, order_flow=of, vix_regime=vix_regime)


# =============================================================================== signal journal
def log_signal(a, cfg):
    tr = a.get("trade")
    if not tr:
        return
    now = int(time.time())
    with db() as c:
        if c.execute("SELECT 1 FROM signals WHERE symbol=? AND style=? AND status='OPEN'", (a["sym"], cfg["style"])).fetchone():
            return
        ml_p = None
        if a.get("ml"):
            ml_p = a["ml"]["pL"] if tr["side"] == 1 else a["ml"]["pS"]
        c.execute("INSERT INTO signals(created,symbol,ticker,style,tf,side,entry,sl,tp1,tp2,tp3,rr,score,tech,fund,ml_p,conf,off,"
                  "status,expiry) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (now, a["sym"], a["tk"], cfg["style"], a["trade_tf"], tr["side"], tr["entry"], tr["sl"], *tr["tps"], tr["rr"],
                   a["final"], a["tech_total"], a["fund"], ml_p, a["conf"], a["off"], "OPEN",
                   now + HORIZON[a["trade_tf"]] * TF_SEC[a["trade_tf"]]))


def resolve_signals():
    now = int(time.time())
    with db() as c:
        rows = c.execute("SELECT id,created,ticker,side,entry,sl,rr,expiry,off FROM signals WHERE status='OPEN'").fetchall()
    for sid, created, tk, side, entry, sl, rr, expiry, off in rows:
        df = fetch(tk, "15m", "5d", ttl=60) if now - created < 4 * 86400 else fetch(tk, "1h", "60d", ttl=300)
        if df.empty:
            continue
        risk = abs(entry - sl)
        secs = np.array([int(t.timestamp()) for t in df.index])
        bars = df[(secs > created) & (secs <= expiry)]
        status, exit_p, r, closed = None, None, None, None
        for t, hi, lo, cl in zip(bars.index, bars["High"] + off, bars["Low"] + off, bars["Close"] + off):
            hit_sl = lo <= sl if side == 1 else hi >= sl
            hit_tp = hi >= entry + side * rr * risk if side == 1 else lo <= entry - rr * risk
            if hit_sl or hit_tp:
                status, r = ("SL", -1.0) if hit_sl else ("TP", float(rr))
                exit_p, closed = (sl if hit_sl else entry + side * rr * risk), int(t.timestamp())
                break
        if status is None and now > expiry and not bars.empty:
            cl = float(bars["Close"].iloc[-1]) + off
            status, exit_p, closed = "EXPIRED", cl, expiry
            r = float(np.clip((cl - entry) * side / risk, -1.0, rr))
        if status:
            with db() as c:
                c.execute("UPDATE signals SET status=?, closed=?, exit_price=?, r=? WHERE id=?", (status, closed, exit_p, r, sid))


def journal_df():
    with db() as c:
        j = pd.read_sql_query("SELECT * FROM signals ORDER BY created DESC", c)
    for col in ("r", "closed", "exit_price", "ml_p"):
        j[col] = pd.to_numeric(j[col], errors="coerce")
    return j


# =============================================================================== backtest
def backtest(d, score, thr, mult, rr, max_hold=40):
    hi, lo, cl, at, sc = d["High"].values, d["Low"].values, d["Close"].values, d["atr"].values, score.values
    n, i, res = len(d), 60, []
    while i < n - 1:
        if abs(sc[i]) >= thr and abs(sc[i - 1]) < thr and at[i] > 0:
            sd = 1 if sc[i] > 0 else -1
            e, risk = cl[i], at[i] * mult
            sl, tp = e - sd * risk, e + sd * risk * rr
            out, j, end = None, i + 1, min(i + max_hold, n - 1)
            while j <= end:
                hit_sl = lo[j] <= sl if sd == 1 else hi[j] >= sl
                hit_tp = hi[j] >= tp if sd == 1 else lo[j] <= tp
                if hit_sl:
                    out = -1.0
                    break
                if hit_tp:
                    out = rr
                    break
                j += 1
            if out is None:
                j, out = end, (cl[end] - e) * sd / risk
            res.append(out)
            i = j + 1
        else:
            i += 1
    return res


def r_stats(res):
    if not len(res):
        return None
    a = np.array(res, dtype=float)
    losses = a[a <= 0].sum()
    eq = np.cumsum(a)
    return {"n": len(a), "win": float((a > 0).mean()), "exp": float(a.mean()), "total": float(a.sum()),
            "pf": float(a[a > 0].sum() / abs(losses)) if losses < 0 else float("inf"),
            "dd": float((np.maximum.accumulate(eq) - eq).max()), "eq": eq}


# =============================================================================== currency strength
def get_strength():
    tick = [p + "=X" for p in ALL_PAIRS]
    try:
        raw = yf.download(tick, period="5d", interval="1h", group_by="ticker", progress=False, threads=True, auto_adjust=False)
    except Exception:
        return None
    s1, s5, n = {c: 0.0 for c in CCYS}, {c: 0.0 for c in CCYS}, {c: 0 for c in CCYS}
    for p in ALL_PAIRS:
        try:
            c = raw[p + "=X"]["Close"].dropna()
        except Exception:
            continue
        if len(c) < 30:
            continue
        ch1, ch5 = (c.iloc[-1] / c.iloc[-25] - 1) * 100, (c.iloc[-1] / c.iloc[0] - 1) * 100
        b, q = p[:3], p[3:]
        s1[b] += ch1; s1[q] -= ch1; s5[b] += ch5; s5[q] -= ch5; n[b] += 1; n[q] += 1
    if not any(n.values()):
        return None
    return pd.DataFrame({"1d %": {c: s1[c] / max(n[c], 1) for c in CCYS}, "5d %": {c: s5[c] / max(n[c], 1) for c in CCYS}})


# =============================================================================== UI helpers
def fmt_price(sym, x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.{2 if sym == 'XAUUSD' else 3 if sym.endswith('JPY') else 5}f}"


def dist_label(sym, dist):
    if sym == "XAUUSD":
        return f"${dist:,.2f}"
    return f"{dist / (0.01 if sym.endswith('JPY') else 0.0001):,.1f} pips"


def badge(sig):
    col = {"BUY": "#16a34a", "SELL": "#dc2626"}.get(sig, "#6b7280")
    return f"<span style='background:{col};color:#fff;padding:4px 16px;border-radius:6px;font-weight:700;font-size:1.4rem'>{sig}</span>"


def tzfmt(dt, tzname):
    if dt is None:
        return "–"
    z = ZoneInfo(tzname) if (ZoneInfo and tzname != "UTC") else timezone.utc
    return dt.astimezone(z).strftime("%a %d %b %H:%M")


def ts_fmt(ts, tzname):
    return tzfmt(datetime.fromtimestamp(ts, timezone.utc), tzname) if ts else "–"


def make_chart(sym, d, tf, a):
    x = d.tail(160)
    fig = go.Figure(go.Candlestick(x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"], name=sym))
    for col, color in (("ema20", "#f5a623"), ("ema50", "#4a90e2"), ("ema200", "#bd10e0")):
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col.upper(), line=dict(width=1.2, color=color)))
    tr = a.get("trade")
    if tr:
        fig.add_hline(y=tr["entry"] - a["off"], line_dash="dot", line_color="#e5e7eb", annotation_text="Entry")
        fig.add_hline(y=tr["sl"] - a["off"], line_dash="dash", line_color="#ef4444", annotation_text="SL")
        for i, tp in enumerate(tr["tps"], 1):
            fig.add_hline(y=tp - a["off"], line_dash="dash", line_color="#22c55e", annotation_text=f"TP{i}")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] if tf != "1D" else [])
    fig.update_layout(height=480, xaxis_rangeslider_visible=False, template="plotly_dark",
                      margin=dict(l=10, r=10, t=30, b=10), title=f"{sym} · {tf} (SL/TP Levels)", legend=dict(orientation="h"))
    return fig


def make_flow_chart(of, sym, tf):
    fig = go.Figure()
    ds = of["delta_series"]
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in ds.values]
    fig.add_trace(go.Bar(x=ds.index, y=ds.values, name="Net Delta", marker_color=colors))
    fig.add_trace(go.Scatter(x=of["cvd"].index, y=of["cvd"].values, name="Cumulative Delta (CVD)",
                             line=dict(color="#38bdf8", width=2), yaxis="y2"))
    fig.update_layout(
        height=240, template="plotly_dark", margin=dict(l=10, r=10, t=30, b=10),
        title=f"{sym} ({tf}) Buyer vs Seller Volume Delta & CVD",
        yaxis=dict(title="Bar Delta"), yaxis2=dict(title="CVD", overlaying="y", side="right"),
        legend=dict(orientation="h"),
    )
    return fig


def ml_panel(a, cfg):
    ml = a.get("ml")
    if not ml:
        st.info("No trained model for this instrument / timeframe / stop / RR yet. Open **Model & Training** and train it.")
        return
    tag = "✅ validated out-of-sample" if ml["validated"] else "⚠️ NOT validated (shown for information only)"
    c = st.columns(4)
    c[0].metric("Model P(long hits TP)", f"{ml['pL']:.0%}", f"{ml['evL']:+.2f}R expected", delta_color="off")
    c[1].metric("Model P(short hits TP)", f"{ml['pS']:.0%}", f"{ml['evS']:+.2f}R expected", delta_color="off")
    c[2].metric("Break-even win rate", f"{1 / (1 + cfg['rr']):.0%}", f"RR 1:{cfg['rr']:g}", delta_color="off")
    c[3].metric("Model status", "Validated" if ml["validated"] else "Unproven", delta_color="off")
    st.caption(f"{tag} · trained {datetime.fromtimestamp(ml['trained'], timezone.utc):%d %b %Y %H:%M} UTC.")


# =============================================================================== views
def view_signal(sym, ctx, cfg, tzname):
    a = analyse(sym, ctx, cfg)
    if "error" in a:
        st.error(a["error"])
        return
    if cfg["log"] and a["trade"]:
        log_signal(a, cfg)

    of = a["order_flow"]
    c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1, 1, 1, 1, 1])
    c1.markdown(f"**{sym}**<br>{badge(a['signal'])}", unsafe_allow_html=True)
    c2.metric("Live price", fmt_price(sym, a["price"]), f"{a['tk']} · {a['age']:.0f}m old", delta_color="off")
    c3.metric("Combined score", f"{a['final']:+.0f}", f"conf. {a['conf']}", delta_color="off")
    c4.metric("Technical", f"{a['tech_total']:+.0f}", bias_label(a["tech_total"]), delta_color="off")
    c5.metric("Fundamental", f"{a['fund']:+.0f}", bias_label(a["fund"]), delta_color="off")
    c6.metric("VIX & Momentum", a["vix_regime"], f"Mom {of['momentum']:+.2f}", delta_color="off")

    if a["tk"] == "GC=F":
        st.info("Spot Gold feeds were unavailable; using Gold Futures (GC=F). Set XAUUSD offset in the sidebar if needed.")
    if a["blocks"]:
        st.warning("**No trade now:** " + " · ".join(a["blocks"]))
    elif a["raw_side"] == 0:
        st.info(f"Score {a['final']:+.0f} is inside ±{cfg['thr']}: no edge, stay out (WAIT).")

    # Order-Flow Buyer vs Seller Panel
    st.markdown(f"#### Order Flow & Buyer / Seller Volume ({a['trade_tf']} · {of['source_type']})")
    oc1, oc2, oc3, oc4 = st.columns(4)
    oc1.metric("Buyers %", f"{of['buy_pct']:.1f}%", f"Vol {of['buy_vol']:,.1f}", delta_color="off")
    oc2.metric("Sellers %", f"{of['sell_pct']:.1f}%", f"Vol {of['sell_vol']:,.1f}", delta_color="off")
    oc3.metric("Net Volume Delta", f"{of['net_delta']:+,.1f}", "Buyers Leading" if of["net_delta"] >= 0 else "Sellers Leading", delta_color="off")
    if of["ob_bid_pct"] is not None:
        oc4.metric("Live Order Book Bids", f"{of['ob_bid_pct']:.1f}%", f"Asks {of['ob_ask_pct']:.1f}%", delta_color="off")
    else:
        oc4.metric("Trend (Trade TF)", a["tech"][a["trade_tf"]]["trend"], f"ADX {a['tech'][a['trade_tf']]['adx']:.0f}", delta_color="off")
    st.progress(min(max(of["buy_pct"] / 100.0, 0.0), 1.0), text=f"Buyer Pressure {of['buy_pct']:.1f}%  |  Seller Pressure {of['sell_pct']:.1f}%")

    tr = a["trade"]
    if tr:
        side = "LONG" if tr["side"] == 1 else "SHORT"
        st.subheader(f"{a['signal']} setup · {side} · {a['trade_tf']} basis")
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Entry (market)", fmt_price(sym, tr["entry"]))
        t2.metric("Stop-loss", fmt_price(sym, tr["sl"]), f"-{dist_label(sym, tr['risk'])}", delta_color="inverse")
        for col, i in ((t3, 0), (t4, 1), (t5, 2)):
            col.metric(f"TP{i + 1} ({tr['mults'][i]:g}R)", fmt_price(sym, tr["tps"][i]))
        lots_txt = f"{a['lots']:.2f} lots" if a["lots"] else "n/a"
        st.write(f"Risk **${a['risk_usd']:,.2f}** ({cfg['risk_pct']}% of balance) → position size **{lots_txt}**. "
                 f"Reward at TP2 = **${a['risk_usd'] * tr['rr']:,.2f}**. Close half at TP1 and move SL to break-even.")
    ml_panel(a, cfg)

    with st.expander(f"🤖 AI Trade-Desk Briefing ({GROQ_MODEL_DEEP})", expanded=bool(cfg.get("groq_key"))):
        if not cfg.get("groq_key"):
            st.info("Enter your `GROQ_API_KEY` in the sidebar to enable AI trade-desk briefings.")
        else:
            if st.button(f"Generate AI Briefing for {sym}", key=f"brief_btn_{sym}"):
                with st.spinner(f"Querying {GROQ_MODEL_DEEP} via Groq..."):
                    try:
                        st.session_state[f"brief_{sym}"] = groq_signal_brief(a, ctx, cfg, cfg["groq_key"])
                    except Exception as exc:
                        st.error(f"Groq API error: {exc}")
            if f"brief_{sym}" in st.session_state:
                st.markdown(st.session_state[f"brief_{sym}"])

    # Embedded Live OANDA Chart (thefreechart.com)
    chart_url = FREECHART_GOLD_URL if sym == "XAUUSD" else f"https://thefreechart.com/chart?layout=l_b2bbd3ba-5da6-4d70-9243-d971b4167e88&symbol=OANDA:{sym}"
    with st.expander(f"📺 Live OANDA Chart — {sym} (thefreechart.com)", expanded=(sym == "XAUUSD")):
        components.iframe(chart_url, height=540, scrolling=True)
        st.caption(f"Live chart source: [{chart_url}]({chart_url})")

    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(make_chart(sym, a["ind"][a["trade_tf"]][0], a["trade_tf"], a), width="stretch")
        st.plotly_chart(make_flow_chart(of, sym, a["trade_tf"]), width="stretch")
    with right:
        st.markdown("**Multi-timeframe trend & bias**")
        st.dataframe(pd.DataFrame([{"TF": tf, "Trend": v["trend"], "Bias": v["bias"], "Score": round(v["score"]),
                                    "RSI": round(v["rsi"]), "ADX": round(v["adx"]),
                                    "MACD": "+" if v["macdh"] > 0 else "−"} for tf, v in a["tech"].items()]),
                     hide_index=True, width="stretch")
        m_, n_, c_ = a["parts"]
        st.markdown(f"**Fundamental drivers** (−1 … +1 · News: {ctx['news_mode']})")
        st.dataframe(pd.DataFrame({"Driver": ["Intermarket / macro", "News sentiment", "Calendar surprise"],
                                   "Score": [round(m_, 2), round(n_, 2), round(c_, 2)]}), hide_index=True, width="stretch")
        st.markdown("**Nearest levels** · " + f"support {fmt_price(sym, a['sup'])} · resistance {fmt_price(sym, a['res'])} · ATR({a['trade_tf']}) {fmt_price(sym, a['atr'])}")
        st.caption(f"Timeframe agreement: {a['agree']}/{a['ntf']}")

    p1, p2 = st.columns(2)
    p1.markdown("**Supporting the bias**")
    for x in a["pro"] or ["—"]:
        p1.write("• " + x)
    p2.markdown("**Against / caveats**")
    for x in a["con"] or ["—"]:
        p2.write("• " + x)


def view_scanner(ctx, cfg):
    pick = st.multiselect("Instruments", list(INSTR), default=["XAUUSD"] + MAJORS, key="scan_pick")
    if st.checkbox("Scan all 28 pairs + gold (slower)", key="scan_all"):
        pick = list(INSTR)
    if not pick:
        st.info("Pick at least one instrument.")
        return
    with st.spinner("Scanning..."):
        with ThreadPoolExecutor(max_workers=6) as ex:
            out = list(ex.map(lambda s: analyse(s, ctx, cfg), pick))
    rows = []
    for a in out:
        if "error" in a:
            rows.append({"Symbol": a["sym"], "Signal": "n/a", "Note": a["error"]})
            continue
        if cfg["log"] and a["trade"]:
            log_signal(a, cfg)
        tr, ml, of = a["trade"], a.get("ml"), a["order_flow"]
        rows.append({"Symbol": a["sym"], "Signal": a["signal"], "Conf.": a["conf"], "Score": round(a["final"]),
                     "Buyers %": f"{of['buy_pct']:.0f}%", "Sellers %": f"{of['sell_pct']:.0f}%",
                     "Mom": round(of["momentum"], 2), "Tech": round(a["tech_total"]), "Fund": round(a["fund"]),
                     "1h": a["tech"].get("1h", {}).get("trend", "–"), "4h": a["tech"].get("4h", {}).get("trend", "–"),
                     "Model": ("✅ " if ml and ml["validated"] else "⚠️ ") + f"{max(ml['evL'], ml['evS']):+.2f}R {'L' if ml['evL'] >= ml['evS'] else 'S'}" if ml else "–",
                     "Entry": fmt_price(a["sym"], tr["entry"]) if tr else fmt_price(a["sym"], a["price"]),
                     "SL": fmt_price(a["sym"], tr["sl"]) if tr else "", "TP1": fmt_price(a["sym"], tr["tps"][0]) if tr else "",
                     "TP2": fmt_price(a["sym"], tr["tps"][1]) if tr else "", "Note": "; ".join(a["blocks"])[:75]})
    df = pd.DataFrame(rows)
    color = lambda v: ("background-color:#14532d;color:white" if v == "BUY" else "background-color:#7f1d1d;color:white" if v == "SELL" else "")
    st.dataframe(df.style.map(color, subset=["Signal"]), hide_index=True, width="stretch")


def view_strength(ctx):
    s = cached(("strength",), 120, get_strength)
    if s is None:
        st.error("Could not download the 28-pair data from Yahoo Finance right now.")
        return
    rows = []
    for c in CCYS:
        comp = 100 * clip(0.40 * clip(s.loc[c, "5d %"] / 1.0) + 0.20 * clip(s.loc[c, "1d %"] / 0.5) +
                          0.25 * ctx["cs"][c] + 0.10 * ctx["news"][c] + 0.05 * ctx["cal_sc"][c])
        rows.append({"Currency": c, "1d %": round(s.loc[c, "1d %"], 2), "5d %": round(s.loc[c, "5d %"], 2),
                     "Macro": round(ctx["cs"][c], 2), "News": round(ctx["news"][c], 2), "Calendar": round(ctx["cal_sc"][c], 2),
                     "Composite": round(comp), "Bias": bias_label(comp), "Trend": "Up" if comp >= 20 else "Down" if comp <= -20 else "Sideways"})
    tdf = pd.DataFrame(rows).sort_values("Composite", ascending=False)
    fig = go.Figure(go.Bar(x=tdf["Currency"], y=tdf["Composite"], marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in tdf["Composite"]]))
    fig.update_layout(height=320, template="plotly_dark", title="Currency composite score (strength + macro + news + calendar)", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(tdf, hide_index=True, width="stretch")
    strong, weak = tdf.iloc[0]["Currency"], tdf.iloc[-1]["Currency"]
    pair = next((p for p in ALL_PAIRS if {p[:3], p[3:]} == {strong, weak}), None)
    if pair:
        act = "BUY" if pair[:3] == strong else "SELL"
        st.success(f"Strongest **{strong}** vs weakest **{weak}** → candidate: **{act} {pair}**. "
                   f"Select {pair} in the sidebar to see whether the full engine confirms it.")


def view_fundamentals(ctx, cfg, tzname):
    st.markdown(f"#### AI Macro & News Synthesis ({GROQ_MODEL_DEEP})")
    if not cfg.get("groq_key"):
        st.info("Enter your `GROQ_API_KEY` in the sidebar to enable AI macro synthesis and LLM headline scoring.")
    else:
        if st.button("Generate Macro Digest", key="macro_digest_btn"):
            with st.spinner(f"Analyzing macro & news with {GROQ_MODEL_DEEP}..."):
                try:
                    st.session_state["macro_digest"] = groq_macro_digest(ctx, cfg["groq_key"])
                except Exception as exc:
                    st.error(f"Groq API error: {exc}")
        if "macro_digest" in st.session_state:
            st.markdown(st.session_state["macro_digest"])

    if ctx.get("groq_err"):
        st.warning(ctx["groq_err"])
    if ctx.get("groq_notes"):
        with st.expander(f"Groq Fast-Tier News Sentiment Notes ({ctx['news_mode']})", expanded=True):
            for ccy, note in ctx["groq_notes"].items():
                st.write(f"**{ccy} ({ctx['news'][ccy]:+.2f}):** {note}")

    st.markdown("#### Intermarket drivers (daily)")
    rows = [{"Market": k, "Last": round(v["last"], 3), "1d %": round(v["chg1"], 2), "5d %": round(v["chg5"], 2),
             "5d bp": round(v["bp5"], 1) if k == "US10Y" else None} for k, v in ctx["macro"].items() if v]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    p = ctx["macro_parts"]
    st.write(f"Dollar impulse **{p['dxy']:+.2f}** · US-yield impulse **{p['yld']:+.2f}** · risk appetite **{p['risk']:+.2f}** (+1 = risk-on).")
    cols = st.columns(3)
    cols[0].dataframe(pd.DataFrame({"Currency/Metal": list(ctx["cs"]), "Macro tailwind": [round(v, 2) for v in ctx["cs"].values()]}), hide_index=True)
    cols[1].dataframe(pd.DataFrame({"Currency/Metal": list(ctx["news"]), f"News ({ctx['news_mode']})": [round(v, 2) for v in ctx["news"].values()],
                                    "Headlines": list(ctx["ncount"].values())}), hide_index=True)
    cols[2].dataframe(pd.DataFrame({"Currency": CCYS, "Calendar surprise": [round(ctx["cal_sc"][c], 2) for c in CCYS]}), hide_index=True)
    st.markdown("#### Economic calendar - upcoming high/medium impact")
    cal = ctx["cal"]
    if ctx["cal_err"]:
        st.warning(ctx["cal_err"])
    elif not cal.empty:
        up = cal[(cal["impact"].isin(["High", "Medium"])) & (cal["time"] >= ctx["now"] - timedelta(hours=2))].head(40)
        st.dataframe(pd.DataFrame({"Time": [tzfmt(t, tzname) for t in up["time"]], "Ccy": up["ccy"], "Event": up["event"],
                                   "Impact": up["impact"], "Forecast": up["forecast"], "Previous": up["previous"], "Actual": up["actual"]}),
                     hide_index=True, width="stretch")
    st.markdown("#### Tagged headlines (last 48h)")
    for it in ctx["tagged"][:25]:
        st.markdown(f"[{it['title']}]({it['link']})  \n<small>{it['src']} · {tzfmt(it['ts'], tzname)} · {it['tags']}</small>", unsafe_allow_html=True)
    if ctx["news_err"]:
        st.caption("Feed problems: " + "; ".join(ctx["news_err"]))


def show_metrics(m):
    k = st.columns(6)
    k[0].metric("OOS trades", m["trades"])
    k[1].metric("Win rate", f"{m['win']:.0%}", f"BE {m['breakeven']:.0%}", delta_color="off")
    k[2].metric("Win-rate lower bound", f"{m['win_lo']:.0%}", "95% conf.", delta_color="off")
    k[3].metric("Avg R / trade", f"{m['avg_r']:+.2f}")
    k[4].metric("Profit factor", "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}")
    k[5].metric("AUC", f"{m['auc']:.3f}")
    if m["validated"]:
        st.success("**Validated:** lower confidence bound beats break-even, expectancy is positive, and AUC >= 0.52.")
    else:
        st.warning("**Not validated:** shown for information only and has NO influence on signals.")
    if m["calibration"]:
        st.dataframe(pd.DataFrame(m["calibration"]).rename(columns={"pred": "Predicted", "actual": "Actual", "n": "Samples"})
                     .style.format({"Predicted": "{:.1%}", "Actual": "{:.1%}"}), hide_index=True, width="stretch")
    if m["equity"]:
        st.line_chart(pd.DataFrame({"Out-of-sample cumulative R": m["equity"]}))


def view_model(sym, cfg):
    tf = STYLES[cfg["style"]][0]
    st.markdown(f"#### Model & training · {tf} · stop {cfg['mult']}×ATR · target 1:{cfg['rr']:g}")
    sel = st.multiselect("Instruments to train", list(INSTR), default=[sym], key="train_pick")
    if st.button("Train / retrain selected", type="primary") and sel:
        bar = st.progress(0.0)
        for i, s in enumerate(sel):
            bar.progress(i / len(sel), text=f"Training {s} ...")
            try:
                tk = pick_ticker(s)
                if tk is None:
                    st.error(f"{s}: no data available.")
                    continue
                m = train_model(tk, tf, cfg["mult"], cfg["rr"], cfg["ml_ev"])
                st.success(f"{s}: trained - {'VALIDATED' if m['validated'] else 'not validated'} "
                           f"({m['trades']} OOS trades, avg {m['avg_r']:+.2f}R)")
            except Exception as exc:
                st.error(f"{s}: {exc}")
        bar.progress(1.0)
    tk = pick_ticker(sym)
    model = load_model(tk, tf, cfg["mult"], cfg["rr"]) if tk else None
    if not model:
        st.info(f"No saved model for {sym} with these settings yet.")
    else:
        st.markdown(f"**{sym}** · saved {datetime.fromtimestamp(model['trained'], timezone.utc):%d %b %Y %H:%M} UTC")
        show_metrics(model["metrics"])
    with db() as c:
        allm = c.execute("SELECT ticker,tf,mult,rr,trained,n,metrics FROM models ORDER BY trained DESC").fetchall()
    if allm:
        st.markdown("**All saved models**")
        st.dataframe(pd.DataFrame([{"Ticker": t, "TF": f, "SL ×ATR": mu, "RR": r, "Trained (UTC)": f"{datetime.fromtimestamp(tr_, timezone.utc):%d %b %H:%M}",
                                    "Bars": n, "OOS trades": json.loads(me)["trades"], "Avg R": round(json.loads(me)["avg_r"], 2),
                                    "Validated": "✅" if json.loads(me)["validated"] else "⚠️"} for t, f, mu, r, tr_, n, me in allm]),
                     hide_index=True, width="stretch")


def view_journal(tzname):
    resolve_signals()
    j = journal_df()
    st.markdown("#### Signal journal - real forward track record")
    if j.empty:
        st.info("No signals issued yet.")
        return
    closed = j[j["status"] != "OPEN"]
    st_ = r_stats(closed.sort_values("created")["r"].tolist())
    if st_:
        k = st.columns(5)
        k[0].metric("Closed signals", st_["n"]); k[1].metric("Win rate", f"{st_['win']:.0%}")
        k[2].metric("Avg R", f"{st_['exp']:+.2f}"); k[3].metric("Profit factor", "∞" if st_["pf"] == float("inf") else f"{st_['pf']:.2f}")
        k[4].metric("Max drawdown", f"{st_['dd']:.1f} R")
        st.line_chart(pd.DataFrame({"Cumulative R": st_["eq"]}))
    view = pd.DataFrame({"Time": [ts_fmt(t, tzname) for t in j["created"]], "Symbol": j["symbol"], "Side": j["side"].map({1: "BUY", -1: "SELL"}),
                         "TF": j["tf"], "Entry": j["entry"].round(5), "SL": j["sl"].round(5), "TP2": j["tp2"].round(5), "Score": j["score"].round(0),
                         "Conf.": j["conf"], "Status": j["status"], "R": j["r"].round(2), "Closed": [ts_fmt(int(t), tzname) if pd.notna(t) else "–" for t in j["closed"]]})
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download journal (CSV)", j.to_csv(index=False).encode(), file_name="signal_journal.csv")


def view_backtest(sym, ctx, cfg):
    a = analyse(sym, ctx, cfg)
    if "error" in a:
        st.error(a["error"])
        return
    tf = a["trade_tf"]
    st.write(f"Replays the **technical score** of {sym} on {tf} bars: enter when |score| crosses ±{cfg['thr']}, "
             f"SL = {cfg['mult']}×ATR, TP = {cfg['rr']:g}R, max hold 40 bars.")
    if st.button("Run backtest"):
        d, sc = a["ind"][tf]
        st.session_state["bt"] = (sym, tf, r_stats(backtest(d, sc, cfg["thr"], cfg["mult"], cfg["rr"])), len(d))
    bt = st.session_state.get("bt")
    if bt and bt[0] == sym and bt[1] == tf:
        s = bt[2]
        if not s:
            st.info("No trades triggered in the available history.")
        else:
            k = st.columns(5)
            k[0].metric("Trades", s["n"]); k[1].metric("Win rate", f"{s['win']:.0%}")
            k[2].metric("Avg R / trade", f"{s['exp']:+.2f}"); k[3].metric("Profit factor", "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}")
            k[4].metric("Max drawdown", f"{s['dd']:.1f} R")
            st.line_chart(pd.DataFrame({"Cumulative R": s["eq"]}))


def view_about(ctx):
    st.markdown(f"""
**Architecture & Sources**
1. **Live Gold Chart & Spot Order Flow:** Embeds OANDA:XAUUSD via `thefreechart.com` and pulls live spot-gold taker buy/sell volume + L2 order book (`PAXGUSDT`, falling back to `XAUUSD=X` / `GC=F` if unavailable).
2. **Buyer vs. Seller Order Flow:** Displays Buyer %, Seller %, Net Volume Delta, Cumulative Volume Delta (CVD), Momentum, and VIX Volatility Regime.
3. **Dual-Groq AI (`GROQ_API_KEY`):** Uses `{GROQ_MODEL_FAST}` for fast news sentiment scoring and `{GROQ_MODEL_DEEP}` for deep trade-desk & macro briefings.
4. **Honest Signals:** Outputs `BUY`, `SELL`, or `WAIT` with ATR/structure-based SL, TP1/TP2/TP3, position sizing, and a real forward Signal Journal.
""")
    if ctx["news_err"] or ctx["cal_err"]:
        st.warning(" | ".join(ctx["news_err"] + ([ctx["cal_err"]] if ctx["cal_err"] else [])))


# =============================================================================== app
def main():
    st.set_page_config(page_title="FX & Gold Signal Terminal Pro", page_icon="📈", layout="wide")
    init_db()
    st.markdown("<style>.block-container{padding-top:1.4rem}</style>", unsafe_allow_html=True)
    with st.sidebar:
        st.header("Controls")
        sym = st.selectbox("Instrument", list(INSTR), index=0)
        style = st.selectbox("Trading style", list(STYLES), index=1)
        wt = st.slider("Technical + Flow weight (%)", 0, 100, 60) / 100
        thr = st.slider("Signal threshold (|score|)", 10, 60, 25)
        mult = st.slider("Stop-loss distance (× ATR)", 0.8, 3.0, 1.5, 0.1)
        rr = st.slider("Main take-profit (risk:reward)", 1.5, 4.0, 2.5, 0.5)
        structure = st.checkbox("Place stop beyond nearest swing high/low", True)
        st.subheader("AI (Groq Dual-Model)")
        user_groq_key = st.text_input("Groq API Key", value="", type="password",
                                      help=f"Fast: {GROQ_MODEL_FAST} | Deep: {GROQ_MODEL_DEEP}")
        groq_key = resolve_groq_key(user_groq_key)
        use_groq_news = st.checkbox(f"Score news with {GROQ_MODEL_FAST}", True)
        st.subheader("Model")
        ml_gate = st.checkbox("Let a validated model veto weak signals", True)
        ml_ev = st.slider("Minimum expected value (R)", 0.0, 0.5, 0.10, 0.05)
        st.subheader("Risk")
        balance = st.number_input("Account balance (USD)", 100.0, 10_000_000.0, 1000.0, 100.0)
        risk_pct = st.slider("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)
        guard = st.checkbox("Block signals around high-impact news", True)
        before = st.slider("…minutes before event", 5, 120, 30)
        after = st.slider("…minutes after event", 0, 60, 15)
        offset = st.number_input("XAUUSD offset (broker − feed)", -100.0, 100.0, 0.0, 0.5)
        log = st.checkbox("Record signals in the journal", True)
        tzname = st.selectbox("Display timezone", ["Asia/Karachi", "UTC", "Europe/London", "America/New_York"], index=0)
        auto = st.checkbox("Auto-refresh (live)", True)
        every = st.slider("Refresh every (seconds)", 20, 300, 60, 10)

    cfg = dict(style=style, wt=wt, thr=thr, mult=mult, rr=rr, structure=structure, ml_gate=ml_gate, ml_ev=ml_ev, balance=balance,
               risk_pct=risk_pct, guard=guard, before=before, after=after, offset=offset, log=log,
               groq_key=groq_key, use_groq_news=use_groq_news)

    st.title("📈 FX & Gold Signal Terminal Pro")
    view = st.radio("View", ["Signal", "Scanner", "Currency Strength", "Fundamentals", "Model & Training", "Journal", "Backtest", "About"],
                    horizontal=True, label_visibility="collapsed", key="view")
    live = auto and view in ("Signal", "Scanner")

    @st.fragment(run_every=every if live else None)
    def panel():
        st.caption(f"Updated {tzfmt(utcnow(), tzname)} ({tzname}) · Live OANDA chart + Order Flow + Dual Groq AI")
        ctx = get_context(groq_key=groq_key, use_groq_news=use_groq_news)
        if view == "Signal":
            view_signal(sym, ctx, cfg, tzname)
        elif view == "Scanner":
            view_scanner(ctx, cfg)
        elif view == "Currency Strength":
            view_strength(ctx)
        elif view == "Fundamentals":
            view_fundamentals(ctx, cfg, tzname)
        elif view == "Model & Training":
            view_model(sym, cfg)
        elif view == "Journal":
            view_journal(tzname)
        elif view == "Backtest":
            view_backtest(sym, ctx, cfg)
        else:
            view_about(ctx)

    panel()


if __name__ == "__main__":
    main()
