"""
FX & GOLD INSTITUTIONAL SIGNAL TERMINAL PRO
===========================================
Live trend / bias / BUY-SELL / WAIT (NO TRADE) engine with Stop-Loss, Take-Profit (TP1/TP2/TP3),
Order Flow & Institutional Analysis (CME/COMEX Futures Volume, CVD Delta, VWAP, Liquidity Sweeps,
Fair Value Gaps), Technical Multi-Timeframe Scoring, Fundamental & Central-Bank Intelligence,
Walk-Forward Validated ML, and Dual-Model Groq AI:
  * openai/gpt-oss-20b  -> fast, low-latency continuous news & institutional headline scoring
  * openai/gpt-oss-120b -> deep institutional trade-desk briefings & macro/central-bank synthesis

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY="gsk_..."   # optional, or enter in sidebar
    streamlit run app.py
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
import yfinance as yf
from groq import Groq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

UA = "Mozilla/5.0 (compatible; FXInstitutionalTerminal/3.0)"
DB_PATH = os.environ.get("FXT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fx_terminal.db"))

# Dual Groq Models: fast 20B for continuous scoring, deep 120B for institutional briefings
GROQ_MODEL_FAST = "openai/gpt-oss-20b"
GROQ_MODEL_DEEP = "openai/gpt-oss-120b"

CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]
ALL_PAIRS = [
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY", "USDCHF", "USDCAD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURNZD", "EURCAD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPNZD", "GBPCAD",
    "AUDJPY", "AUDNZD", "AUDCAD", "AUDCHF", "NZDJPY", "NZDCAD", "NZDCHF",
    "CADJPY", "CADCHF", "CHFJPY",
]
MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD"]

# CME Futures proxies for genuine volume / order-flow analysis
CME_FUTURES = {
    "XAU": ("GC=F", 1),
    "EUR": ("6E=F", 1),
    "GBP": ("6B=F", 1),
    "JPY": ("6J=F", 1),
    "AUD": ("6A=F", 1),
    "CAD": ("6C=F", 1),
    "CHF": ("6S=F", 1),
    "NZD": ("6N=F", 1),
}

INSTR = {"XAUUSD": dict(tickers=["XAUUSD=X", "GC=F"], base="XAU", quote="USD", fut="GC=F")}
for _p in ALL_PAIRS:
    _b, _q = _p[:3], _p[3:]
    _fut = CME_FUTURES.get(_b, (None, 1))[0] or CME_FUTURES.get(_q, (None, 1))[0]
    INSTR[_p] = dict(tickers=[_p + "=X"], base=_b, quote=_q, fut=_fut)

MACRO = {
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "SPX": "^GSPC",
    "OIL": "CL=F",
    "COPPER": "HG=F",
    "SILVER": "SI=F",
}

STYLES = {
    "Scalp (15m)": ("15m", {"15m": 0.40, "1h": 0.35, "4h": 0.15, "1D": 0.10}),
    "Intraday (1h)": ("1h", {"15m": 0.15, "1h": 0.35, "4h": 0.30, "1D": 0.20}),
    "Swing (4h)": ("4h", {"15m": 0.05, "1h": 0.20, "4h": 0.40, "1D": 0.35}),
    "Position (1D)": ("1D", {"15m": 0.00, "1h": 0.10, "4h": 0.30, "1D": 0.60}),
}
HORIZON = {"15m": 48, "1h": 24, "4h": 18, "1D": 12}
TF_SEC = {"15m": 900, "1h": 3600, "4h": 14400, "1D": 86400}
TRAIN_SRC = {"15m": ("15m", "60d"), "1h": ("1h", "730d"), "4h": ("1h", "730d"), "1D": ("1d", "10y")}
FEATS = [
    "score", "d20", "d50", "d200", "s2050", "s50200", "rsi", "adx", "di", "macdh", "k", "pb",
    "r1", "r3", "r10", "r30", "volr", "rng", "htf", "hs", "hc", "dow",
]

# Official Institutional, Charting, Gold & Central-Bank Reference Directory
REFERENCE_LINKS = {
    "Live Terminals & Charts": [
        ("MacroDesk Pro", "https://macrodeskpro.streamlit.app/", "Macro & FX dashboard"),
        ("Tradfye Terminal", "https://tradfye.com/terminal", "Multi-asset terminal"),
        ("TheFreeChart (XAUUSD)", "https://thefreechart.com/chart?layout=l_80884602-b674-410f-8f9e-47f038ec8d12&symbol=OANDA:XAUUSD", "OANDA XAUUSD live chart"),
        ("HeatCharting (XAUUSDT)", "https://heatcharting.com/chart/XAUUSDT", "Order-flow / heatmap chart"),
        ("TradingView", "https://www.tradingview.com/", "Charts, indicators, technical analysis"),
        ("StockCharts", "https://stockcharts.com/", "Technical & intermarket analysis"),
        ("Koyfin", "https://www.koyfin.com/", "Financial charts & macro dashboards"),
    ],
    "Gold Institutional & Futures": [
        ("CME Group / COMEX", "https://www.cmegroup.com/markets/metals/precious/gold.html", "Gold futures, OI, volume, COT, options"),
        ("World Gold Council (Goldhub)", "https://www.gold.org/goldhub", "Central-bank purchases, ETF flows, demand"),
        ("LBMA", "https://www.lbma.org.uk/prices-and-data/precious-metal-prices", "London bullion benchmarks & standards"),
        ("Kitco News", "https://www.kitco.com/news/gold", "Live gold/silver prices & commentary"),
        ("ICE Connect", "https://www.ice.com/", "Benchmark data & derivatives infrastructure"),
        ("Barchart", "https://www.barchart.com/futures/quotes/GC*0/overview", "Futures, options & market statistics"),
    ],
    "FX News & Macro Calendars": [
        ("FXStreet", "https://www.fxstreet.com/", "Forex & gold analysis and breaking news"),
        ("ForexLive", "https://www.forexlive.com/", "Real-time FX market commentary"),
        ("Investing.com", "https://www.investing.com/economic-calendar/", "Economic calendar, FX & gold analysis"),
        ("Trading Economics", "https://tradingeconomics.com/", "Macroeconomic data & forecasts"),
        ("DailyFX", "https://www.dailyfx.com/", "Forex & commodity analysis"),
        ("MarketWatch", "https://www.marketwatch.com/", "Financial market news"),
    ],
    "Central Banks & Official Intelligence": [
        ("Federal Reserve (FED)", "https://www.federalreserve.gov/", "Interest rates, FOMC decisions, speeches"),
        ("FOMC Calendar", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", "Rate decisions, minutes & statements"),
        ("St. Louis FED (FRED)", "https://fred.stlouisfed.org/", "Inflation, yields, employment & macro data"),
        ("US BLS", "https://www.bls.gov/", "CPI, PPI, NFP & unemployment"),
        ("US BEA", "https://www.bea.gov/", "GDP & PCE inflation"),
        ("US Treasury", "https://home.treasury.gov/", "Treasury yields, auctions & debt"),
        ("ECB", "https://www.ecb.europa.eu/", "Eurozone rates & monetary policy"),
        ("Bank of England (BOE)", "https://www.bankofengland.co.uk/", "GBP monetary policy"),
        ("Bank of Japan (BOJ)", "https://www.boj.or.jp/en/", "JPY monetary policy"),
        ("Swiss National Bank (SNB)", "https://www.snb.ch/en/", "CHF monetary policy"),
        ("Reserve Bank of Australia (RBA)", "https://www.rba.gov.au/", "AUD monetary policy"),
        ("Bank of Canada (BOC)", "https://www.bankofcanada.ca/", "CAD monetary policy"),
    ],
}


def feats_for(tf):
    return FEATS if tf != "1D" else [f for f in FEATS if f not in ("htf", "hs", "hc", "dow")]


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, float(x)))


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
    return pd.DataFrame(a[:, 1:], columns=["Open", "High", "Low", "Close"],
                        index=pd.to_datetime(a[:, 0].astype("int64"), unit="s", utc=True))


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
        if len(STORE) > 1000:
            for k in [k for k, (t, _) in STORE.items() if now - t > 3600]:
                STORE.pop(k, None)
    return val


def forget(prefix):
    with LOCK:
        for k in [k for k in STORE if k[0] == prefix]:
            STORE.pop(k, None)


# =============================================================================== Dual-Model Groq AI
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


# =============================================================================== Broker / MT5 (MetaApi REST)
def resolve_secret(name, user_val=""):
    if user_val and user_val.strip():
        return user_val.strip()
    env_v = os.environ.get(name, "").strip()
    if env_v:
        return env_v
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def get_broker_account(token, account_id, region="singapore"):
    """Fetch live MT5 account balance/equity via MetaApi REST (works on Linux/Streamlit Cloud)."""
    if not token or not account_id:
        return None
    def _run():
        url = f"https://mt-client-api-v1.{region}.agiliumtrade.ai/users/current/accounts/{account_id}/account-information"
        try:
            r = requests.get(url, headers={"auth-token": token}, timeout=5)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return None
    return cached(("mt5_acct", account_id, region), 15, _run)


def get_broker_price(sym, token, account_id, region="singapore"):
    """Fetch live MT5 Bid/Ask/Spread from connected broker (e.g., VantageMarkets-Demo) via MetaApi REST."""
    if not token or not account_id:
        return None
    def _run():
        url = f"https://mt-client-api-v1.{region}.agiliumtrade.ai/users/current/accounts/{account_id}/symbols/{sym}/current-price"
        try:
            r = requests.get(url, headers={"auth-token": token}, timeout=3)
            if r.status_code == 200:
                d = r.json()
                bid, ask = float(d.get("bid", 0)), float(d.get("ask", 0))
                if bid > 0 and ask > 0:
                    return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2.0, "spread": ask - bid, "ts": utcnow()}
        except Exception:
            pass
        return None
    return cached(("mt5_px", sym, account_id, region), 5, _run)


def get_broker_positions(token, account_id, region="singapore"):
    """Fetch open MT5 positions via MetaApi REST."""
    if not token or not account_id:
        return []
    def _run():
        url = f"https://mt-client-api-v1.{region}.agiliumtrade.ai/users/current/accounts/{account_id}/positions"
        try:
            r = requests.get(url, headers={"auth-token": token}, timeout=5)
            if r.status_code == 200 and isinstance(r.json(), list):
                return r.json()
        except Exception:
            pass
        return []
    return cached(("mt5_pos", account_id, region), 8, _run)


def execute_mt5_trade(sym, side, lots, sl, tp, token, account_id, region="singapore", comment="MacroPulseFX"):
    """Execute a live MARKET BUY/SELL order with SL & TP on MT5 via MetaApi REST."""
    if not token or not account_id:
        return {"ok": False, "error": "Missing MetaApi Token or Account ID."}
    digits = 2 if sym.startswith("XAU") else 3 if "JPY" in sym else 5
    vol = max(0.01, round(float(lots), 2))
    payload = {
        "actionType": "ORDER_TYPE_BUY" if side == 1 else "ORDER_TYPE_SELL",
        "symbol": sym,
        "volume": vol,
        "stopLoss": round(float(sl), digits),
        "takeProfit": round(float(tp), digits),
        "comment": comment,
    }
    url = f"https://mt-client-api-v1.{region}.agiliumtrade.ai/users/current/accounts/{account_id}/trade"
    try:
        r = requests.post(url, headers={"auth-token": token, "Content-Type": "application/json"}, json=payload, timeout=10)
        data = r.json() if r.content else {}
        if r.status_code in (200, 201) and data.get("stringCode") in (None, "TRADE_RETCODE_DONE", "ERR_NO_ERROR"):
            forget("mt5_pos")
            forget("mt5_acct")
            return {"ok": True, "data": data, "volume": vol}
        return {"ok": False, "error": data.get("message") or f"HTTP {r.status_code}: {data}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def groq_chat(api_key, system_prompt, user_prompt, model=GROQ_MODEL_DEEP, temperature=0.2, max_tokens=900, json_mode=False):
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY.")
    client = Groq(api_key=api_key)
    models_to_try = [model, GROQ_MODEL_FAST if model == GROQ_MODEL_DEEP else GROQ_MODEL_DEEP]
    last_exc = None
    for m in models_to_try:
        try:
            kwargs = dict(
                model=m,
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
            return (resp.choices[0].message.content or "").strip(), m
        except Exception as exc:
            last_exc = exc
    raise last_exc


def score_news_groq(items, api_key):
    """Use fast Groq openai/gpt-oss-20b to score currency & gold sentiment from breaking headlines."""
    if not items or not api_key:
        return None
    sample = items[:35]
    digest = hashlib.sha256("\n".join(it["title"] for it in sample).encode()).hexdigest()[:16]

    def _run():
        lines = [f"{i + 1}. [{it['src']}] {it['title']}" for i, it in enumerate(sample)]
        sys_p = (
            "You are a fast institutional FX & Gold news-desk engine. Score the net directional sentiment of the "
            "provided headlines for each currency/metal: USD, EUR, GBP, JPY, CHF, AUD, NZD, CAD, XAU. "
            "Weight central-bank policy (FED/ECB/BOE/BOJ/SNB/RBA/BOC), CPI/NFP/GDP, yields, ETF flows, and geopolitical risk. "
            "Return ONLY valid JSON with keys: "
            "'scores' (object mapping each symbol to a float in [-1.0, 1.0], +1 strongly bullish/hawkish, -1 strongly bearish/dovish, 0.0 neutral) and "
            "'notes' (object mapping symbols with |score| >= 0.15 to a concise 1-sentence driver)."
        )
        usr_p = "Headlines (newest first):\n" + "\n".join(lines)
        try:
            raw, used_model = groq_chat(api_key, sys_p, usr_p, model=GROQ_MODEL_FAST, temperature=0.1, max_tokens=750, json_mode=True)
            data = json.loads(raw)
            raw_scores = data.get("scores", {})
            scores = {k: clip(float(raw_scores.get(k, 0.0))) for k in TAGS}
            notes = {k: str(v) for k, v in data.get("notes", {}).items() if k in TAGS}
            return {"scores": scores, "notes": notes, "model": used_model, "err": None}
        except Exception as exc:
            return {"scores": None, "notes": {}, "model": None, "err": f"Groq sentiment fallback ({type(exc).__name__}: {exc})"}

    return cached(("groq_news", digest), 300, _run)


def groq_signal_brief(a, ctx, cfg, api_key):
    """Deep institutional trade-desk briefing using openai/gpt-oss-120b."""
    tr = a.get("trade")
    ml = a.get("ml")
    sym = a["sym"]
    inst = a.get("inst", {})
    relevant_news = [it["title"] for it in ctx["tagged"] if sym[:3] in it["tags"] or sym[3:] in it["tags"]][:8]
    payload = {
        "symbol": sym,
        "style": cfg["style"],
        "trade_timeframe": a["trade_tf"],
        "signal": a["signal"],
        "confidence": a["conf"],
        "live_price": round(a["price"], 5),
        "price_source": a.get("price_src", "Yahoo"),
        "feed_age_sec": round(a["age"] * 60, 1),
        "combined_score": round(a["final"], 1),
        "technical_score": round(a["tech_total"], 1),
        "institutional_orderflow_score": round(a["inst_total"], 1),
        "fundamental_score": round(a["fund"], 1),
        "order_flow_metrics": {
            "futures_proxy": inst.get("fut_ticker"),
            "cvd_bias": round(inst.get("cvd_bias", 0.0), 2),
            "vwap_z": round(inst.get("vwap_z", 0.0), 2),
            "vol_ratio": round(inst["vol_ratio"], 2) if inst.get("vol_ratio") is not None else None,
            "liquidity_sweep": inst.get("sweep", "None"),
            "fvg_bias": inst.get("fvg_label", "Neutral"),
            "futures_spot_basis": round(inst.get("basis", 0.0), 2) if inst.get("basis") is not None else None,
        },
        "fundamental_parts": {"macro": round(a["parts"][0], 2), "news": round(a["parts"][1], 2), "calendar": round(a["parts"][2], 2)},
        "timeframes": {tf: {"trend": v["trend"], "score": round(v["score"], 1), "rsi": round(v["rsi"], 1), "adx": round(v["adx"], 1)}
                       for tf, v in a["tech"].items()},
        "blocks": a["blocks"],
        "levels": {"support": a["sup"], "resistance": a["res"], "vwap": inst.get("vwap"), "atr": round(a["atr"], 5)},
        "trade_setup": {
            "side": "LONG" if tr["side"] == 1 else "SHORT",
            "entry": tr["entry"], "sl": tr["sl"], "tp1": tr["tps"][0], "tp2": tr["tps"][1], "tp3": tr["tps"][2],
            "rr": tr["rr"], "lots": round(a["lots"], 2) if a["lots"] else None, "risk_usd": round(a["risk_usd"], 2),
        } if tr else None,
        "ml_model": {"p_long": round(ml["pL"], 3), "p_short": round(ml["pS"], 3), "ev_long": round(ml["evL"], 2),
                     "ev_short": round(ml["evS"], 2), "validated": ml["validated"]} if ml else None,
        "fred_us_macro": {k: v for k, v in (ctx.get("fred") or {}).items() if v},
        "cftc_cot_positioning": [r for r in (ctx.get("cot") or []) if sym[:3] in r["Asset"] or sym[3:] in r["Asset"] or "XAU" in r["Asset"]],
        "gold_etf_flows": ctx.get("etf_flows") if sym == "XAUUSD" else None,
        "recent_headlines": relevant_news,
    }
    sys_p = (
        "You are a senior institutional FX & Gold trading desk strategist. Summarize the terminal snapshot in 4 crisp "
        "bullet points: (1) Signal Verdict & Conviction, (2) Technical + Institutional Order-Flow Alignment (CVD, VWAP, sweeps, FVG), "
        "(3) Central-Bank / Macro & Event Risk, (4) Execution & Invalidation Plan. "
        "Use ONLY facts and numbers from the JSON. Never fabricate prices or guarantees."
    )
    txt, used_m = groq_chat(api_key, sys_p, json.dumps(payload, indent=2), model=GROQ_MODEL_DEEP, temperature=0.2, max_tokens=750)
    return f"*Generated by `{used_m}`*\n\n{txt}"


def groq_macro_digest(ctx, api_key):
    """Deep macro & central-bank synthesis using openai/gpt-oss-120b."""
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
        "top_headlines": [f"{it['title']} ({it['tags']})" for it in ctx["tagged"][:15]],
        "fred_us_macro": {k: v for k, v in (ctx.get("fred") or {}).items() if v},
        "cftc_cot_positioning": ctx.get("cot") or [],
        "gold_etf_flows": ctx.get("etf_flows") or {},
        "upcoming_high_impact_events": upcoming,
    }
    sys_p = (
        "You are a global macro & central-bank FX strategist. Provide a crisp 4-bullet institutional briefing covering: "
        "(1) USD, DXY & Treasury Yield Regime (FED/FOMC), (2) Gold, Silver & Risk Appetite (COMEX/WGC drivers), "
        "(3) Strongest vs Weakest G8 Currencies (ECB/BOE/BOJ/SNB/RBA/BOC), (4) Top Event Risks. "
        "Stick strictly to the provided JSON."
    )
    txt, used_m = groq_chat(api_key, sys_p, json.dumps(payload, indent=2), model=GROQ_MODEL_DEEP, temperature=0.2, max_tokens=750)
    return f"*Generated by `{used_m}`*\n\n{txt}"


# =============================================================================== live market data (low-latency)
def _history(ticker, interval, period):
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
    else:
        df["Volume"] = df["Volume"].fillna(0.0)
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
    if "Volume" in h.columns:
        agg["Volume"] = "sum"
    return h.resample("4h").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])


def live_price(ticker, sym=None):
    """Near-live FX/COMEX price via Yahoo Finance 1m bars and fast_info (no synthetic or crypto proxies)."""
    def _lp():
        m = fetch(ticker, "1m", "1d", ttl=10)
        yf_price, yf_ts = (float(m["Close"].iloc[-1]), m.index[-1].to_pydatetime()) if not m.empty else (None, None)
        try:
            fi = yf.Ticker(ticker).fast_info
            lp = getattr(fi, "last_price", None) or (fi.get("lastPrice") if isinstance(fi, dict) else None)
            if lp and float(lp) > 0:
                yf_price = float(lp)
                if yf_ts is None or (utcnow() - yf_ts).total_seconds() < 120:
                    yf_ts = utcnow()
        except Exception:
            pass
        if yf_price is not None and yf_ts is not None:
            return yf_price, yf_ts, f"Yahoo ({ticker})"
        return None
    return cached(("lp", ticker, sym), 10, _lp)


def pick_ticker(sym):
    for cand in INSTR[sym]["tickers"]:
        if len(fetch(cand, "1h", "60d", ttl=90)) >= 120:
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


# =============================================================================== indicators (technical)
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


def swing_levels(d, w=5, lookback=300):
    x = d.tail(lookback)
    ph = x["High"][x["High"] == x["High"].rolling(2 * w + 1, center=True).max()]
    pl = x["Low"][x["Low"] == x["Low"].rolling(2 * w + 1, center=True).min()]
    return pl.values, ph.values


# =============================================================================== institutional & order flow engine
def compute_order_flow(sym, d_spot, tf, spot_price):
    """
    Quantitative Order Flow & Institutional Analysis (-100..+100):
      1. CME Futures Volume & Participation (GC=F for Gold, 6E/6J/6B/6A/6C/6S/6N=F for FX)
      2. Cumulative Volume Delta (CVD) Proxy from intrabar buying/selling pressure
      3. Rolling Institutional VWAP & Z-Score Band Position
      4. Liquidity Sweeps / Stop Hunts (piercing prior 20-bar high/low and rejecting)
      5. Fair Value Gaps (FVG) / Institutional Imbalance
      6. Futures-Spot Basis (COMEX GC=F vs XAUUSD Spot)
    """
    spec = INSTR[sym]
    fut_tk = spec.get("fut")
    inv_fut = (sym != "XAUUSD" and spec["base"] == "USD")  # e.g. USDJPY uses 6J=F (JPY/USD), so invert direction
    d_vol = d_spot
    used_fut = None
    basis = None

    if fut_tk:
        interval = "15m" if tf == "15m" else "1h"
        period = "5d" if tf == "15m" else "60d"
        df_f = fetch(fut_tk, interval, period, ttl=60)
        if tf == "4h" and not df_f.empty:
            df_f = to_4h(df_f)
        if tf == "1D":
            df_f = fetch(fut_tk, "1d", "1y", ttl=300)
        if not df_f.empty and (df_f["Volume"] > 0).sum() >= 25:
            d_vol = indicators(df_f)
            used_fut = fut_tk
            if sym == "XAUUSD" and spot_price:
                basis = float(df_f["Close"].iloc[-1]) - float(spot_price)

    x = d_vol.tail(120).copy()
    if len(x) < 30:
        return {"score": 0.0, "fut_ticker": used_fut, "cvd_bias": 0.0, "vwap": None, "vwap_z": 0.0,
                "has_real_vol": False, "vol_ratio": None, "sweep": "None", "fvg_label": "Neutral", "basis": basis}

    rng = (x["High"] - x["Low"]).replace(0, np.nan)
    # Buying vs selling pressure inside each candle: +1 close at high, -1 close at low
    pressure = ((x["Close"] - x["Low"]) - (x["High"] - x["Close"])) / rng
    pressure = pressure.fillna(0.0)
    has_real_vol = bool(used_fut and (x["Volume"] > 0).sum() >= 25)
    vol = x["Volume"].where(x["Volume"] > 0, 1.0)
    delta = pressure * vol
    vol_ma = vol.rolling(20, min_periods=5).mean().replace(0, 1.0)
    vol_ratio = float(vol.iloc[-1] / vol_ma.iloc[-1]) if has_real_vol else None

    # Rolling 14-bar CVD normalized by 14-bar volume
    cvd14 = float(delta.tail(14).sum() / (vol.tail(14).sum() or 1.0))
    cvd_bias = clip(cvd14 * 2.5)
    if inv_fut and used_fut:
        cvd_bias = -cvd_bias

    # Rolling 48-bar Institutional VWAP
    tp = (x["High"] + x["Low"] + x["Close"]) / 3.0
    w_tp = (tp * vol).tail(48).sum()
    w_v = vol.tail(48).sum() or 1.0
    vwap_val = float(w_tp / w_v)
    vwap_sd = float(tp.tail(48).std() or x["atr"].iloc[-1] or 1e-5)
    vwap_z_raw = (float(x["Close"].iloc[-1]) - vwap_val) / max(vwap_sd, 1e-8)
    vwap_z = -vwap_z_raw if (inv_fut and used_fut) else vwap_z_raw
    vwap_score = clip(vwap_z / 1.5)

    # Map VWAP back to spot scale if using spot df
    spot_tp = (d_spot["High"] + d_spot["Low"] + d_spot["Close"]) / 3.0
    spot_vwap = float(spot_tp.tail(48).mean()) if used_fut else vwap_val

    # Liquidity Sweeps on spot chart (last 3 bars vs prior 20-bar range)
    s_tail = d_spot.tail(25)
    prior_hi = float(s_tail["High"].iloc[:-3].max())
    prior_lo = float(s_tail["Low"].iloc[:-3].min())
    rec = s_tail.tail(3)
    bull_sweep = bool((rec["Low"].min() < prior_lo) and (rec["Close"].iloc[-1] > prior_lo))
    bear_sweep = bool((rec["High"].max() > prior_hi) and (rec["Close"].iloc[-1] < prior_hi))
    sweep_score = 1.0 if (bull_sweep and not bear_sweep) else -1.0 if (bear_sweep and not bull_sweep) else 0.0
    sweep_label = "Bullish Stop-Hunt Reversal" if sweep_score > 0 else "Bearish Stop-Hunt Reversal" if sweep_score < 0 else "None"

    # Fair Value Gaps (FVG) on last 12 spot bars
    fvg_b, fvg_s = 0, 0
    s_fvg = d_spot.tail(14)
    for idx in range(2, len(s_fvg)):
        if s_fvg["Low"].iloc[idx] > s_fvg["High"].iloc[idx - 2]:
            fvg_b += 1
        elif s_fvg["High"].iloc[idx] < s_fvg["Low"].iloc[idx - 2]:
            fvg_s += 1
    fvg_score = clip((fvg_b - fvg_s) / 2.0)
    fvg_label = f"Bullish ({fvg_b} vs {fvg_s})" if fvg_score > 0.2 else f"Bearish ({fvg_s} vs {fvg_b})" if fvg_score < -0.2 else "Balanced"

    vol_boost = min(1.3, max(0.7, vol_ratio)) if vol_ratio is not None else 0.85
    inst_raw = 0.40 * cvd_bias * vol_boost + 0.25 * vwap_score + 0.20 * sweep_score + 0.15 * fvg_score
    inst_score = 100.0 * clip(inst_raw)

    return {
        "score": inst_score,
        "fut_ticker": used_fut,
        "has_real_vol": has_real_vol,
        "cvd_bias": cvd_bias,
        "vwap": spot_vwap,
        "vwap_z": vwap_z,
        "vol_ratio": vol_ratio,
        "sweep": sweep_label,
        "fvg_label": fvg_label,
        "basis": basis,
    }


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
        return k, {
            "last": last,
            "chg1": (last / float(c.iloc[-2]) - 1) * 100,
            "chg5": (last / float(c.iloc[-6]) - 1) * 100,
            "bp1": (last - float(c.iloc[-2])) * 100,
            "bp5": (last - float(c.iloc[-6])) * 100,
        }
    with ThreadPoolExecutor(max_workers=7) as ex:
        return dict(ex.map(one, MACRO.items()))


def currency_macro(m):
    def g(k, f):
        v = m.get(k)
        return v[f] if v else 0.0
    dxy = clip(g("DXY", "chg5") / 1.0)
    yld = clip(g("US10Y", "bp5") / 15.0)
    risk = 0.5 * clip(g("SPX", "chg5") / 2.0) + 0.5 * clip(-g("VIX", "chg5") / 20.0)
    oil, cu, ag = clip(g("OIL", "chg5") / 6.0), clip(g("COPPER", "chg5") / 4.0), clip(g("SILVER", "chg5") / 5.0)
    cs = {
        "USD": 0.50 * dxy + 0.30 * yld - 0.20 * risk,
        "EUR": -0.30 * dxy + 0.10 * risk,
        "GBP": -0.30 * dxy + 0.15 * risk,
        "JPY": -0.50 * yld - 0.40 * risk,
        "CHF": -0.50 * risk - 0.20 * dxy,
        "AUD": 0.50 * risk + 0.30 * cu - 0.20 * dxy,
        "NZD": 0.50 * risk + 0.20 * cu - 0.20 * dxy,
        "CAD": 0.30 * risk + 0.40 * oil - 0.20 * dxy,
        "XAU": -0.40 * dxy - 0.30 * yld - 0.15 * risk + 0.15 * ag,
    }
    return {k: clip(v) for k, v in cs.items()}, {"dxy": dxy, "yld": yld, "risk": risk}


# =============================================================================== fundamentals: news (multi-source)
FEEDS = {
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "ForexLive": "https://www.forexlive.com/feed/",
    "Investing.com": "https://www.investing.com/rss/news_1.rss",
    "Kitco Gold": "https://www.kitco.com/rss/KitcoNews.xml",
    "Yahoo Gold": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",
    "Yahoo FX": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X&region=US&lang=en-US",
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
    "ECB": "https://www.ecb.europa.eu/rss/press.html",
    "Bank of England": "https://www.bankofengland.co.uk/rss/news",
    "RBA": "https://www.rba.gov.au/rss/rss-cb-media-releases.xml",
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
    "XAU": re.compile(r"\b(gold|bullion|xau|xauusd|comex|lbma|wgc|world gold council|etf)\b", _F),
}
PX_UP = re.compile(r"\b(surges?|soars?|rall(?:y|ies)|jumps?|climbs?|gains?|rises?|rising|rebounds?|higher|record high|boost|bid)\b", _F)
PX_DN = re.compile(r"\b(falls?|falling|slumps?|drops?|plunges?|declines?|slides?|tumbles?|lower|sinks?|retreats?|losses|pressure)\b", _F)
POL_UP = re.compile(r"\b(hikes?|hawkish|tightening|hot inflation|sticky|resilient|beats?|stronger|accelerat\w+)\b", _F)
POL_DN = re.compile(r"\b(cuts?|dovish|easing|weaker|misses|missed|slowdown|recession|contraction)\b", _F)


def _pull(name, url):
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=6)
        r.raise_for_status()
        feed = feedparser.parse(r.content)
    except Exception as exc:
        return name, [], f"{name}: {type(exc).__name__}"
    out = []
    for e in feed.entries[:35]:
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
    with ThreadPoolExecutor(max_workers=8) as ex:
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
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers={"User-Agent": UA}, timeout=8)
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



# =============================================================================== FRED macro, CFTC COT & Gold ETFs
FRED_SERIES = {
    "DFF": ("Fed Funds Rate (%)", "level"),
    "DFII10": ("US 10Y Real Yield / TIPS (%)", "level"),
    "CPIAUCSL": ("US CPI YoY (%)", "yoy"),
    "PCEPILFE": ("US Core PCE YoY (%)", "yoy"),
    "PAYEMS": ("US Nonfarm Payrolls Δ (K)", "diff"),
}


def get_fred_macro():
    """Fetch key US macro indicators from public FRED CSV endpoints (no API key required)."""
    def _one(item):
        sid, (label, mode) = item
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            r = requests.get(url, headers={"User-Agent": UA}, timeout=6)
            r.raise_for_status()
            lines = [ln.split(",") for ln in r.text.strip().splitlines()[1:] if "," in ln]
            vals = [(dt, float(v)) for dt, v in lines if v not in ("", ".")]
            if not vals:
                return sid, None
            dt_last, last_v = vals[-1]
            if mode == "yoy" and len(vals) >= 13:
                prev_yr = vals[-13][1]
                val = ((last_v / prev_yr) - 1.0) * 100.0 if prev_yr else last_v
                prev_v = ((vals[-2][1] / vals[-14][1]) - 1.0) * 100.0 if len(vals) >= 14 and vals[-14][1] else val
            elif mode == "diff" and len(vals) >= 2:
                val = last_v - vals[-2][1]
                prev_v = vals[-2][1] - vals[-3][1] if len(vals) >= 3 else val
            else:
                val = last_v
                prev_v = vals[-2][1] if len(vals) >= 2 else val
            return sid, {"label": label, "value": round(val, 2), "prev": round(prev_v, 2), "date": dt_last}
        except Exception:
            return sid, None

    with ThreadPoolExecutor(max_workers=5) as ex:
        return dict(ex.map(_one, FRED_SERIES.items()))


COT_FX_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
    "CHF": "092741",
    "AUD": "232741",
    "NZD": "112741",
    "CAD": "090741",
}


def get_cot_data():
    """Fetch public CFTC Commitment of Traders (COT) positioning for Gold (Disaggregated) and FX (Legacy)."""
    rows = []
    # Gold COMEX Disaggregated Futures (Managed Money vs Producer/Commercial)
    try:
        r = requests.get(
            "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
            "?$where=cftc_contract_market_code='088691'&$order=report_date_as_yyyy_mm_dd DESC&$limit=2",
            headers={"User-Agent": UA}, timeout=7,
        )
        if r.status_code == 200 and r.json():
            d = r.json()
            cur = d[0]
            mm_net = float(cur.get("m_money_positions_long_all", 0)) - float(cur.get("m_money_positions_short_all", 0))
            comm_net = float(cur.get("prod_merc_positions_long", 0)) - float(cur.get("prod_merc_positions_short", 0))
            wow = 0.0
            if len(d) > 1:
                prev_mm = float(d[1].get("m_money_positions_long_all", 0)) - float(d[1].get("m_money_positions_short_all", 0))
                wow = mm_net - prev_mm
            rows.append({
                "Asset": "XAU (COMEX Gold)",
                "Spec / MM Net": int(mm_net),
                "WoW Δ": int(wow),
                "Commercial Net": int(comm_net),
                "Report Date": str(cur.get("report_date_as_yyyy_mm_dd", ""))[:10],
            })
    except Exception:
        pass

    # FX Legacy Futures
    def _one_fx(item):
        ccy, code = item
        try:
            r = requests.get(
                f"https://publicreporting.cftc.gov/resource/6dca-aqww.json"
                f"?$where=cftc_contract_market_code='{code}'&$order=report_date_as_yyyy_mm_dd DESC&$limit=2",
                headers={"User-Agent": UA}, timeout=7,
            )
            if r.status_code == 200 and r.json():
                d = r.json()
                cur = d[0]
                nc_net = float(cur.get("noncomm_positions_long_all", 0)) - float(cur.get("noncomm_positions_short_all", 0))
                comm_net = float(cur.get("comm_positions_long_all", 0)) - float(cur.get("comm_positions_short_all", 0))
                wow = 0.0
                if len(d) > 1:
                    prev_nc = float(d[1].get("noncomm_positions_long_all", 0)) - float(d[1].get("noncomm_positions_short_all", 0))
                    wow = nc_net - prev_nc
                return {
                    "Asset": f"{ccy} (CME)",
                    "Spec / MM Net": int(nc_net),
                    "WoW Δ": int(wow),
                    "Commercial Net": int(comm_net),
                    "Report Date": str(cur.get("report_date_as_yyyy_mm_dd", ""))[:10],
                }
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_one_fx, COT_FX_CODES.items()):
            if res:
                rows.append(res)
    return rows


def get_etf_flows():
    """Gold ETF institutional flow proxies (GLD, IAU) via price & relative volume."""
    out = {}
    for tk in ("GLD", "IAU"):
        d = fetch(tk, "1d", "3mo", ttl=300)
        if len(d) >= 25:
            c = d["Close"].astype(float)
            v = d["Volume"].astype(float)
            v_avg = float(v.tail(20).mean() or 1.0)
            out[tk] = {
                "last": round(float(c.iloc[-1]), 2),
                "chg1_pct": round((float(c.iloc[-1]) / float(c.iloc[-2]) - 1.0) * 100.0, 2),
                "chg5_pct": round((float(c.iloc[-1]) / float(c.iloc[-6]) - 1.0) * 100.0, 2),
                "rvol": round(float(v.iloc[-1]) / v_avg, 2),
            }
    return out


def classify_calendar_groq(cal, api_key, now):
    """Use fast Groq openai/gpt-oss-20b to classify high-impact economic surprises."""
    if cal is None or cal.empty or not api_key:
        return None
    rel = cal[(cal["impact"] == "High") & (cal["time"] >= now - timedelta(hours=24)) & (cal["time"] <= now + timedelta(hours=24))].head(15)
    if rel.empty:
        return None
    rows = [
        {"ccy": r.ccy, "event": r.event, "forecast": r.forecast, "previous": r.previous, "actual": r.actual}
        for r in rel.itertuples()
    ]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]

    def _run():
        sys_p = (
            "You are a fast FX macro calendar classifier. Analyze the provided high-impact economic events. "
            "Return ONLY valid JSON with key 'events': a list of objects with keys 'ccy', 'event', 'bias' "
            "('HAWKISH', 'DOVISH', 'PENDING', or 'NEUTRAL'), and 'note' (concise <=12 words)."
        )
        try:
            raw, used_m = groq_chat(api_key, sys_p, json.dumps(rows), model=GROQ_MODEL_FAST, temperature=0.1, max_tokens=600, json_mode=True)
            data = json.loads(raw)
            return {"events": data.get("events", []), "model": used_m}
        except Exception:
            return None

    return cached(("groq_cal", digest), 600, _run)


def get_context(groq_key="", use_groq_news=True):
    macro = cached(("macro",), 90, get_macro)
    fred = cached(("fred",), 3600, get_fred_macro)
    cot = cached(("cot",), 3600, get_cot_data)
    etf_flows = cached(("etf_flows",), 300, get_etf_flows)
    cs, parts = currency_macro(macro)
    # Incorporate FRED 10Y Real Yield (DFII10) into Gold & USD macro tilt if available
    if fred and fred.get("DFII10"):
        ry = fred["DFII10"]
        ry_delta = clip((ry["value"] - ry["prev"]) / 0.25)
        cs["XAU"] = clip(cs["XAU"] - 0.15 * ry_delta)
        cs["USD"] = clip(cs["USD"] + 0.10 * ry_delta)
    items, news_err = cached(("news",), 240, get_news)
    nscore, ncount, tagged = score_news(items)
    groq_notes, groq_err, news_mode = {}, None, "Keyword lexicon"
    if use_groq_news and groq_key:
        g = score_news_groq(items, groq_key)
        if g and g["scores"] is not None:
            nscore = g["scores"]
            groq_notes = g["notes"]
            news_mode = f"Groq ({g['model'] or GROQ_MODEL_FAST})"
        elif g and g["err"]:
            groq_err = g["err"]
    cached(("newsdb",), 300, lambda: persist_news(tagged))
    cal, cal_err = cached(("cal",), 480, get_calendar)
    now = utcnow()
    groq_cal = classify_calendar_groq(cal, groq_key, now) if (use_groq_news and groq_key) else None
    return dict(macro=macro, fred=fred, cot=cot, etf_flows=etf_flows, cs=cs, macro_parts=parts,
                news=nscore, ncount=ncount, tagged=tagged, news_err=news_err,
                groq_notes=groq_notes, groq_err=groq_err, news_mode=news_mode,
                cal=cal, cal_err=cal_err, cal_sc=calendar_scores(cal, now), groq_cal=groq_cal, now=now)


# =============================================================================== machine learning (trained model)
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


# =============================================================================== signal engine (3-pillar)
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
        return {"sym": sym, "error": "No hourly data returned by Yahoo Finance (market closed or rate-limited)."}
    h = fetch(tk, "1h", "60d", ttl=60)
    frames = {"15m": fetch(tk, "15m", "5d", ttl=20), "1h": h, "4h": to_4h(h), "1D": fetch(tk, "1d", "2y", ttl=300)}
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

    mt5_sym = sym + cfg.get("meta_suffix", "")
    bp = get_broker_price(mt5_sym, cfg.get("meta_token", ""), cfg.get("meta_acct", ""), cfg.get("meta_region", "singapore"))
    if bp:
        price, ts, price_src = bp["mid"], bp["ts"], f"MT5 Live (Spread {bp['spread']:.5g})"
    else:
        lp = live_price(tk, sym)
        if lp:
            price, ts, price_src = lp
        else:
            price = float(frames["15m"]["Close"].iloc[-1]) if not frames["15m"].empty else float(h["Close"].iloc[-1])
            ts = h.index[-1].to_pydatetime()
            price_src = f"Yahoo Candle ({tk})"
    off = cfg["offset"] if sym == "XAUUSD" else 0.0
    price += off
    age = max(0.0, (utcnow() - ts).total_seconds() / 60)

    # Pillar 1: Technical Verdict
    w = {tf: tfw[tf] for tf in tech if tfw.get(tf, 0) > 0}
    wsum = sum(w.values()) or 1.0
    tech_total = sum(tech[tf]["score"] * wt for tf, wt in w.items()) / wsum

    # Pillar 2: Institutional & Order Flow Verdict
    inst = compute_order_flow(sym, ind[trade_tf][0], trade_tf, price - off)
    inst_total = inst["score"]

    # Pillar 3: Fundamental Verdict
    b, q = spec["base"], spec["quote"]
    if sym == "XAUUSD":
        m_, n_, c_, ccys = ctx["cs"]["XAU"], ctx["news"]["XAU"], -ctx["cal_sc"]["USD"], ["USD"]
    else:
        m_, n_, c_, ccys = ctx["cs"][b] - ctx["cs"][q], ctx["news"][b] - ctx["news"][q], ctx["cal_sc"][b] - ctx["cal_sc"][q], [b, q]
    m_, n_, c_ = clip(m_), clip(n_), clip(c_)
    fund = 100 * clip(1.5 * (0.55 * m_ + 0.30 * n_ + 0.15 * c_))

    # Combined 3-Pillar Score
    wt, wi, wf = cfg["wt"], cfg["wi"], cfg["wf"]
    w_norm = (wt + wi + wf) or 1.0
    final = (wt * tech_total + wi * inst_total + wf * fund) / w_norm
    side = 1 if final >= cfg["thr"] else -1 if final <= -cfg["thr"] else 0
    ref = side or (1 if final >= 0 else -1)

    ml, model = None, load_model(tk, trade_tf, cfg["mult"], cfg["rr"])
    if model:
        try:
            dsc = ind["1D"][1].shift(1) if "1D" in ind else None
            ml = ml_predict(model, ind[trade_tf][0], dsc, trade_tf, cfg["rr"])
        except Exception:
            ml = None

    # Strict High-Accuracy Trade Gates -> WAIT (NO TRADE) when any gate fails
    blocks = []
    if side and np.sign(tech_total) != side:
        blocks.append("Technicals oppose the combined direction")
    if side and wf >= 0.15 and fund * side < -15:
        blocks.append("Fundamentals strongly oppose technicals")
    if side and cfg.get("inst_gate", True) and inst_total * side < -15:
        blocks.append("Institutional order flow / CVD opposes this direction")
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
            blocks.append(f"Validated model sees negative/low expectancy ({ev:+.2f}R)")

    final_side = 0 if blocks else side
    signal = "BUY" if final_side == 1 else "SELL" if final_side == -1 else "WAIT"

    agree = sum(1 for tf in tech if np.sign(tech[tf]["score"]) == ref and abs(tech[tf]["score"]) >= 15)
    conf = "—"
    if final_side:
        inst_ok = inst_total * final_side >= 10
        conf = "High" if abs(final) >= 48 and agree >= 3 and inst_ok else "Medium" if abs(final) >= 32 and agree >= 2 else "Low"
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
    if abs(inst_total) >= 5:
        (pro if np.sign(inst_total) == ref else con).append(
            f"Order Flow ({inst['fut_ticker'] or 'Spot'}): {inst_total:+.0f} (CVD {inst['cvd_bias']:+.2f}, VWAP z {inst['vwap_z']:+.2f})"
        )
    for lbl, val in (("Intermarket/macro", m_), ("News sentiment", n_), ("Calendar surprises", c_)):
        if abs(val) >= 0.05:
            (pro if np.sign(val) == ref else con).append(f"{lbl}: {val:+.2f}")

    checks = [
        {"Gate": "Live Feed Freshness", "Status": "PASS" if age <= 30 else "BLOCK", "Detail": f"{age:.1f} min old ({price_src})"},
        {"Gate": "Candle Depth", "Status": "PASS" if len(d_tr) >= 120 else "WARN", "Detail": f"{len(d_tr)} bars on {trade_tf}"},
        {"Gate": "Futures Order-Flow Vol", "Status": "PASS" if inst.get("has_real_vol") else "WARN",
         "Detail": f"{inst['fut_ticker']} real volume" if inst.get("has_real_vol") else "Spot price-action proxy (no L2/vol feed)"},
        {"Gate": "Economic Calendar", "Status": "PASS" if not ctx.get("cal_err") else "WARN",
         "Detail": "Live FF JSON" if not ctx.get("cal_err") else ctx["cal_err"]},
        {"Gate": "Event-Risk Blackout", "Status": "BLOCK" if risk_ev else "PASS",
         "Detail": "; ".join(risk_ev) if risk_ev else f"Clear (-{cfg['after']}m / +{cfg['before']}m)"},
        {"Gate": "Pillar & HTF Alignment", "Status": "PASS" if (final_side and not blocks) else ("BLOCK" if blocks else "WAIT"),
         "Detail": "; ".join(blocks) if blocks else (f"Aligned ({agree}/{len(tech)} TFs)" if final_side else f"Score {final:+.0f} inside ±{cfg['thr']}")},
    ]

    return dict(sym=sym, tk=tk, price=price, ts=ts, age=age, price_src=price_src, tech=tech, tech_total=tech_total,
                inst=inst, inst_total=inst_total, fund=fund, parts=(m_, n_, c_), final=final, signal=signal,
                raw_side=side, conf=conf, agree=agree, ntf=len(tech), blocks=blocks, checks=checks, trade=trade, lots=lots,
                risk_usd=risk_usd, sup=sup, res=res, atr=atr_v, pro=pro, con=con, ind=ind, trade_tf=trade_tf,
                off=off, ml=ml)


# =============================================================================== signal journal
def log_signal(a, cfg):
    tr = a.get("trade")
    if not tr:
        return
    now = int(time.time())
    with db() as c:
        if c.execute("SELECT 1 FROM signals WHERE symbol=? AND style=? AND status='OPEN'", (a["sym"], cfg["style"])).fetchone():
            return
        ml_p = (a["ml"]["pL"] if tr["side"] == 1 else a["ml"]["pS"]) if a.get("ml") else None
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


# =============================================================================== backtest & currency strength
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
    col = {"BUY": "#16a34a", "SELL": "#dc2626"}.get(sig, "#4b5563")
    label = "WAIT / NO TRADE" if sig == "WAIT" else sig
    return f"<span style='background:{col};color:#fff;padding:4px 14px;border-radius:6px;font-weight:700;font-size:1.25rem'>{label}</span>"


def tzfmt(dt, tzname):
    if dt is None:
        return "–"
    z = ZoneInfo(tzname) if (ZoneInfo and tzname != "UTC") else timezone.utc
    return dt.astimezone(z).strftime("%a %d %b %H:%M:%S")


def ts_fmt(ts, tzname):
    return tzfmt(datetime.fromtimestamp(ts, timezone.utc), tzname) if ts else "–"


def make_chart(sym, d, tf, a):
    x = d.tail(160)
    fig = go.Figure(go.Candlestick(x=x.index, open=x["Open"], high=x["High"], low=x["Low"], close=x["Close"], name=sym))
    for col, color in (("ema20", "#f5a623"), ("ema50", "#4a90e2"), ("ema200", "#bd10e0")):
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col.upper(), line=dict(width=1.2, color=color)))
    vwap_v = a.get("inst", {}).get("vwap")
    if vwap_v:
        fig.add_hline(y=vwap_v, line_dash="dot", line_color="#38bdf8", annotation_text="Inst. VWAP")
    tr = a.get("trade")
    if tr:
        fig.add_hline(y=tr["entry"] - a["off"], line_dash="dot", line_color="#e5e7eb", annotation_text="Entry")
        fig.add_hline(y=tr["sl"] - a["off"], line_dash="dash", line_color="#ef4444", annotation_text="SL")
        for i, tp in enumerate(tr["tps"], 1):
            fig.add_hline(y=tp - a["off"], line_dash="dash", line_color="#22c55e", annotation_text=f"TP{i}")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] if tf != "1D" else [])
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, template="plotly_dark",
                      margin=dict(l=10, r=10, t=30, b=10), title=f"{sym} · {tf} (with Institutional VWAP & Levels)", legend=dict(orientation="h"))
    return fig


def ml_panel(a, cfg):
    ml = a.get("ml")
    if not ml:
        st.info("No trained ML model for this instrument/TF/SL/RR yet. Train one in **Model & Training**; until then, the 3-pillar rules engine governs.")
        return
    tag = "✅ validated out-of-sample" if ml["validated"] else "⚠️ NOT validated (advisory only)"
    c = st.columns(4)
    c[0].metric("Model P(long hits TP)", f"{ml['pL']:.0%}", f"{ml['evL']:+.2f}R expected", delta_color="off")
    c[1].metric("Model P(short hits TP)", f"{ml['pS']:.0%}", f"{ml['evS']:+.2f}R expected", delta_color="off")
    c[2].metric("Break-even win rate", f"{1 / (1 + cfg['rr']):.0%}", f"RR 1:{cfg['rr']:g}", delta_color="off")
    c[3].metric("Model status", "Validated" if ml["validated"] else "Unproven", delta_color="off")
    st.caption(f"{tag} · trained {datetime.fromtimestamp(ml['trained'], timezone.utc):%d %b %Y %H:%M} UTC.")


# =============================================================================== views

def _event_prediction_hint(event_name, ccy, groq_cal_map):
    if event_name in groq_cal_map:
        g = groq_cal_map[event_name]
        return f"{g.get('bias', 'PENDING')}: {g.get('note', '')}"
    pol = polarity(event_name)
    if pol > 0:
        return f"Above forecast -> Bullish {ccy}" + (" / Bearish XAU" if ccy == "USD" else "")
    if pol < 0:
        return f"Above forecast -> Bearish {ccy}" + (" / Bullish XAU" if ccy == "USD" else "")
    return "High volatility / watch central-bank tone"


def render_news_bar(ctx, tzname):
    """Top High-Impact News, Market Prediction & Live Macro Authenticity Bar."""
    m = ctx.get("macro") or {}
    fred = ctx.get("fred") or {}
    dxy_v = f"{m['DXY']['last']:.2f} ({m['DXY']['chg1']:+.2f}%)" if m.get("DXY") else "n/a"
    us10_v = f"{m['US10Y']['last']:.2f}% ({m['US10Y']['bp1']:+.1f}bp)" if m.get("US10Y") else "n/a"
    ry_v = f"{fred['DFII10']['value']:.2f}%" if fred.get("DFII10") else "n/a"
    vix_v = f"{m['VIX']['last']:.1f}" if m.get("VIX") else "n/a"

    cal = ctx.get("cal", pd.DataFrame())
    now = ctx["now"]
    groq_cal_map = {}
    if ctx.get("groq_cal") and ctx["groq_cal"].get("events"):
        for ev in ctx["groq_cal"]["events"]:
            groq_cal_map[ev.get("event", "")] = ev

    with st.container(border=True):
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("DXY (Dollar)", dxy_v)
        h2.metric("US 10Y Yield", us10_v)
        h3.metric("10Y Real Yield (TIPS)", ry_v)
        h4.metric("VIX", vix_v)
        h5.metric("News Engine", ctx["news_mode"])

        if not cal.empty:
            hi = cal[(cal["impact"] == "High") & (cal["time"] >= now - timedelta(minutes=30))].sort_values("time").head(4)
            if not hi.empty:
                st.markdown("**High-Impact News & Market Prediction Bar**")
                rows = []
                for r in hi.itertuples():
                    mins = int((r.time - now).total_seconds() / 60)
                    when = f"in {mins // 60}h {mins % 60}m" if mins >= 60 else (f"in {mins}m" if mins >= 0 else f"{-mins}m ago")
                    rows.append({
                        "Time": f"{tzfmt(r.time, tzname)} ({when})",
                        "Ccy": r.ccy,
                        "High-Impact Event": r.event,
                        "Forecast": r.forecast or "–",
                        "Previous": r.previous or "–",
                        "Actual": r.actual or "Pending",
                        "Market Prediction / Sensitivity": _event_prediction_hint(r.event, r.ccy, groq_cal_map),
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("No remaining High-Impact events in this week's Forex Factory window.")
        elif ctx.get("cal_err"):
            st.caption(f"Calendar feed notice: {ctx['cal_err']}")

        if ctx.get("tagged"):
            top3 = "  |  ".join(f"**{it['src']}**: {it['title']} ({it['tags']})" for it in ctx["tagged"][:3])
            st.caption(f"📰 Latest Headlines: {top3}")


def view_signal(sym, ctx, cfg, tzname):
    a = analyse(sym, ctx, cfg)
    if "error" in a:
        st.error(a["error"])
        return
    if cfg["log"] and a["trade"]:
        log_signal(a, cfg)

    c1, c2, c3, c4, c5, c6 = st.columns([1.3, 1, 0.9, 0.9, 0.9, 0.9])
    c1.markdown(f"**{sym}**<br>{badge(a['signal'])}", unsafe_allow_html=True)
    c2.metric("Live price", fmt_price(sym, a["price"]), f"{a['age']:.1f}m · {a['price_src'][:14]}", delta_color="off")
    c3.metric("Combined", f"{a['final']:+.0f}", f"conf. {a['conf']}", delta_color="off")
    c4.metric("Technical", f"{a['tech_total']:+.0f}", bias_label(a["tech_total"]), delta_color="off")
    c5.metric("Order Flow", f"{a['inst_total']:+.0f}", bias_label(a["inst_total"]), delta_color="off")
    c6.metric("Fundamental", f"{a['fund']:+.0f}", bias_label(a["fund"]), delta_color="off")

    if a["tk"] == "GC=F":
        st.info("Spot XAUUSD was unavailable; using COMEX Gold Futures (GC=F). Adjust XAUUSD offset in the sidebar if needed.")
    if a["blocks"]:
        st.warning("**WAIT / NO TRADE:** " + " · ".join(a["blocks"]))
    elif a["raw_side"] == 0:
        st.info(f"**WAIT / NO TRADE:** Combined score {a['final']:+.0f} is inside ±{cfg['thr']} (insufficient edge).")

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
        st.write(f"Risk **${a['risk_usd']:,.2f}** ({cfg['risk_pct']}%) → **{lots_txt}** · Reward at TP2 = **${a['risk_usd'] * tr['rr']:,.2f}**.")

        # MT5 Execution Panel (1-Click + Safe Auto-Execution)
        if cfg.get("meta_token") and cfg.get("meta_acct") and a["lots"]:
            mt5_sym = sym + cfg.get("meta_suffix", "")
            positions = get_broker_positions(cfg["meta_token"], cfg["meta_acct"], cfg["meta_region"])
            has_open = any(pos.get("symbol") == mt5_sym for pos in positions)
            exec_key = f"{mt5_sym}_{a['trade_tf']}_{tr['side']}_{a['ts'].strftime('%Y%m%d%H%M')}"
            executed_set = st.session_state.setdefault("mt5_executed", set())

            ex1, ex2 = st.columns([1, 2])
            if ex1.button(f"⚡ Execute {a['signal']} {mt5_sym} ({max(0.01, round(a['lots'], 2)):.2f} lots)",
                          type="primary", key=f"exec_btn_{sym}"):
                res = execute_mt5_trade(mt5_sym, tr["side"], a["lots"], tr["sl"], tr["tps"][1],
                                        cfg["meta_token"], cfg["meta_acct"], cfg["meta_region"])
                if res["ok"]:
                    executed_set.add(exec_key)
                    st.success(f"MT5 Order Executed: {a['signal']} {res['volume']:.2f} lots {mt5_sym} | SL {fmt_price(sym, tr['sl'])} | TP2 {fmt_price(sym, tr['tps'][1])}")
                else:
                    st.error(f"MT5 Execution Failed: {res['error']}")

            if cfg.get("auto_trade"):
                if has_open:
                    ex2.info(f"Auto-Trade Guard: {mt5_sym} already has an open position on MT5.")
                elif exec_key in executed_set:
                    ex2.info("Auto-Trade Guard: Signal already executed for this bar.")
                else:
                    res = execute_mt5_trade(mt5_sym, tr["side"], a["lots"], tr["sl"], tr["tps"][1],
                                            cfg["meta_token"], cfg["meta_acct"], cfg["meta_region"])
                    if res["ok"]:
                        executed_set.add(exec_key)
                        ex2.success(f"🤖 Auto-Executed {a['signal']} {res['volume']:.2f} lots {mt5_sym} on MT5!")
                    else:
                        ex2.error(f"Auto-Execution Error: {res['error']}")

    # Institutional Order-Flow Strip
    inst = a["inst"]
    oc = st.columns(5)
    oc[0].metric("Futures Proxy", inst["fut_ticker"] or "Spot Only")
    vol_lbl = f"RVOL {inst['vol_ratio']:.2f}x" if inst.get("vol_ratio") is not None else "Price Pressure (No Vol)"
    oc[1].metric("CVD / Flow Bias", f"{inst['cvd_bias']:+.2f}", vol_lbl, delta_color="off")
    oc[2].metric("VWAP Z-Score", f"{inst['vwap_z']:+.2f}")
    oc[3].metric("Liquidity Sweep", inst["sweep"])
    oc[4].metric("FVG Imbalance", inst["fvg_label"] + (f" · Basis {inst['basis']:+.2f}" if inst["basis"] is not None else ""))

    with st.expander("🛡️ Mandatory Data Verification & Risk Control Audit", expanded=bool(a["blocks"])):
        st.dataframe(pd.DataFrame(a["checks"]), hide_index=True, width="stretch")

    if cfg.get("meta_token") and cfg.get("meta_acct"):
        pos_list = get_broker_positions(cfg["meta_token"], cfg["meta_acct"], cfg["meta_region"])
        if pos_list:
            with st.expander(f"📊 Live MT5 Open Positions ({len(pos_list)})", expanded=True):
                st.dataframe(pd.DataFrame([{
                    "Symbol": p_.get("symbol"),
                    "Type": p_.get("type"),
                    "Volume": p_.get("volume"),
                    "Open": p_.get("openPrice"),
                    "SL": p_.get("stopLoss"),
                    "TP": p_.get("takeProfit"),
                    "Profit (USD)": p_.get("profit"),
                } for p_ in pos_list]), hide_index=True, width="stretch")

    ml_panel(a, cfg)

    with st.expander(f"🤖 Institutional AI Trade-Desk Briefing ({GROQ_MODEL_DEEP})", expanded=bool(cfg.get("groq_key"))):
        if not cfg.get("groq_key"):
            st.info("Enter your `GROQ_API_KEY` in the sidebar to enable dual-model Groq AI briefings.")
        else:
            if st.button(f"Generate Institutional Briefing for {sym}", key=f"brief_btn_{sym}"):
                with st.spinner(f"Querying {GROQ_MODEL_DEEP} via Groq..."):
                    try:
                        st.session_state[f"brief_{sym}"] = groq_signal_brief(a, ctx, cfg, cfg["groq_key"])
                    except Exception as exc:
                        st.error(f"Groq API error: {exc}")
            if f"brief_{sym}" in st.session_state:
                st.markdown(st.session_state[f"brief_{sym}"])

    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(make_chart(sym, a["ind"][a["trade_tf"]][0], a["trade_tf"], a), width="stretch")
    with right:
        st.markdown("**Multi-timeframe trend & bias**")
        st.dataframe(pd.DataFrame([{"TF": tf, "Trend": v["trend"], "Bias": v["bias"], "Score": round(v["score"]),
                                    "RSI": round(v["rsi"]), "ADX": round(v["adx"]),
                                    "MACD": "+" if v["macdh"] > 0 else "−"} for tf, v in a["tech"].items()]),
                     hide_index=True, width="stretch")
        m_, n_, c_ = a["parts"]
        st.markdown(f"**Fundamental drivers** (News engine: `{ctx['news_mode']}`)")
        st.dataframe(pd.DataFrame({"Driver": ["Intermarket / macro", "News sentiment", "Calendar surprise"],
                                   "Score": [round(m_, 2), round(n_, 2), round(c_, 2)]}), hide_index=True, width="stretch")
        st.markdown(f"**Key Levels:** Support {fmt_price(sym, a['sup'])} · Resistance {fmt_price(sym, a['res'])} · "
                    f"VWAP {fmt_price(sym, inst['vwap'])} · ATR {fmt_price(sym, a['atr'])}")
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
    if st.checkbox("Scan all 28 pairs + gold", key="scan_all"):
        pick = list(INSTR)
    if not pick:
        st.info("Pick at least one instrument.")
        return
    with st.spinner("Scanning Technicals + Order Flow + Fundamentals..."):
        with ThreadPoolExecutor(max_workers=6) as ex:
            out = list(ex.map(lambda s: analyse(s, ctx, cfg), pick))
    rows = []
    for a in out:
        if "error" in a:
            rows.append({"Symbol": a["sym"], "Signal": "n/a", "Note": a["error"]})
            continue
        if cfg["log"] and a["trade"]:
            log_signal(a, cfg)
        tr, ml = a["trade"], a.get("ml")
        rows.append({
            "Symbol": a["sym"],
            "Signal": a["signal"],
            "Conf.": a["conf"],
            "Score": round(a["final"]),
            "Tech": round(a["tech_total"]),
            "OrderFlow": round(a["inst_total"]),
            "Fund": round(a["fund"]),
            "1h": a["tech"].get("1h", {}).get("trend", "–"),
            "4h": a["tech"].get("4h", {}).get("trend", "–"),
            "Model": ("✅ " if ml and ml["validated"] else "⚠️ ") + f"{max(ml['evL'], ml['evS']):+.2f}R" if ml else "–",
            "Entry": fmt_price(a["sym"], tr["entry"]) if tr else fmt_price(a["sym"], a["price"]),
            "SL": fmt_price(a["sym"], tr["sl"]) if tr else "–",
            "TP1": fmt_price(a["sym"], tr["tps"][0]) if tr else "–",
            "TP2": fmt_price(a["sym"], tr["tps"][1]) if tr else "–",
            "Note": "; ".join(a["blocks"])[:80] if a["blocks"] else ("Ready" if tr else "Inside threshold (WAIT)"),
        })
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
        st.success(f"Strongest **{strong}** vs weakest **{weak}** → candidate: **{act} {pair}**.")


def view_fundamentals(ctx, cfg, tzname):
    st.markdown(f"#### AI Macro & Central-Bank Synthesis ({GROQ_MODEL_DEEP})")
    if not cfg.get("groq_key"):
        st.info("Enter your `GROQ_API_KEY` in the sidebar to enable dual-model Groq AI synthesis.")
    else:
        if st.button("Generate Macro & Central-Bank Digest", key="macro_digest_btn"):
            with st.spinner(f"Synthesizing macro, gold & central banks with {GROQ_MODEL_DEEP}..."):
                try:
                    st.session_state["macro_digest"] = groq_macro_digest(ctx, cfg["groq_key"])
                except Exception as exc:
                    st.error(f"Groq API error: {exc}")
        if "macro_digest" in st.session_state:
            st.markdown(st.session_state["macro_digest"])

    if ctx.get("groq_err"):
        st.warning(ctx["groq_err"])
    if ctx.get("groq_notes"):
        with st.expander(f"Fast News Sentiment Notes ({ctx['news_mode']})", expanded=True):
            for ccy, note in ctx["groq_notes"].items():
                st.write(f"**{ccy} ({ctx['news'][ccy]:+.2f}):** {note}")

    st.markdown("#### Intermarket Drivers (Daily)")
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

    st.markdown("#### FRED US Macro & Real Yields (Fed Funds, TIPS, CPI, Core PCE, NFP)")
    fred_rows = [v for v in (ctx.get("fred") or {}).values() if v]
    if fred_rows:
        st.dataframe(pd.DataFrame(fred_rows).rename(columns={"label": "Indicator", "value": "Latest", "prev": "Prior", "date": "As Of"}),
                     hide_index=True, width="stretch")
    else:
        st.caption("FRED CSV feed temporarily unavailable.")

    st.markdown("#### Institutional Positioning: CFTC COT & Gold ETF Flows (`GLD` / `IAU`)")
    ic1, ic2 = st.columns([1.4, 1])
    with ic1:
        cot = ctx.get("cot") or []
        if cot:
            st.dataframe(pd.DataFrame(cot), hide_index=True, width="stretch")
        else:
            st.caption("CFTC COT public JSON temporarily unavailable.")
    with ic2:
        etf = ctx.get("etf_flows") or {}
        if etf:
            st.dataframe(pd.DataFrame([{"ETF": k, **v} for k, v in etf.items()]), hide_index=True, width="stretch")
        else:
            st.caption("ETF flow data unavailable.")

    if ctx.get("groq_cal") and ctx["groq_cal"].get("events"):
        with st.expander(f"⚡ High-Impact Calendar Classification ({ctx['groq_cal']['model']})", expanded=True):
            st.dataframe(pd.DataFrame(ctx["groq_cal"]["events"]), hide_index=True, width="stretch")

    st.markdown("#### Economic Calendar (High & Medium Impact)")
    cal = ctx["cal"]
    if ctx["cal_err"]:
        st.warning(ctx["cal_err"])
    elif not cal.empty:
        up = cal[(cal["impact"].isin(["High", "Medium"])) & (cal["time"] >= ctx["now"] - timedelta(hours=2))].head(40)
        st.dataframe(pd.DataFrame({"Time": [tzfmt(t, tzname) for t in up["time"]], "Ccy": up["ccy"], "Event": up["event"],
                                   "Impact": up["impact"], "Forecast": up["forecast"], "Previous": up["previous"], "Actual": up["actual"]}),
                     hide_index=True, width="stretch")

    st.markdown("#### Tagged Breaking Headlines (Last 48h)")
    for it in ctx["tagged"][:25]:
        st.markdown(f"[{it['title']}]({it['link']})  \n<small>{it['src']} · {tzfmt(it['ts'], tzname)} · {it['tags']}</small>", unsafe_allow_html=True)

    st.markdown("#### Institutional, Gold Futures & Central-Bank Reference Hub")
    ref_cols = st.columns(2)
    for idx, (cat, links) in enumerate(REFERENCE_LINKS.items()):
        with ref_cols[idx % 2]:
            with st.expander(cat, expanded=(idx < 2)):
                for name, url, desc in links:
                    st.markdown(f"• **[{name}]({url})** — {desc}")


def show_metrics(m):
    k = st.columns(6)
    k[0].metric("OOS trades", m["trades"])
    k[1].metric("Win rate", f"{m['win']:.0%}", f"BE {m['breakeven']:.0%}", delta_color="off")
    k[2].metric("Win-rate lower bound", f"{m['win_lo']:.0%}", "95% conf.", delta_color="off")
    k[3].metric("Avg R / trade", f"{m['avg_r']:+.2f}")
    k[4].metric("Profit factor", "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}")
    k[5].metric("AUC", f"{m['auc']:.3f}")
    if m["validated"]:
        st.success("**Validated:** out-of-sample win rate lower bound beats break-even with positive expectancy.")
    else:
        st.warning("**Not validated:** shown for information only; no influence on signals.")
    if m["calibration"]:
        st.dataframe(pd.DataFrame(m["calibration"]).rename(columns={"pred": "Predicted", "actual": "Actual", "n": "Samples"})
                     .style.format({"Predicted": "{:.1%}", "Actual": "{:.1%}"}), hide_index=True, width="stretch")
    if m["equity"]:
        st.line_chart(pd.DataFrame({"Out-of-sample cumulative R": m["equity"]}))


def view_model(sym, cfg):
    tf = STYLES[cfg["style"]][0]
    st.markdown(f"#### Model & Training · {tf} · SL {cfg['mult']}×ATR · TP 1:{cfg['rr']:g}")
    sel = st.multiselect("Instruments to train", list(INSTR), default=[sym], key="train_pick")
    if st.button("Train / retrain selected", type="primary") and sel:
        bar = st.progress(0.0)
        for i, s in enumerate(sel):
            bar.progress(i / len(sel), text=f"Training {s} ...")
            try:
                tk = pick_ticker(s)
                if tk is None:
                    st.error(f"{s}: no data from Yahoo Finance.")
                    continue
                m = train_model(tk, tf, cfg["mult"], cfg["rr"], cfg["ml_ev"])
                st.success(f"{s}: {'VALIDATED' if m['validated'] else 'not validated'} ({m['trades']} OOS trades, avg {m['avg_r']:+.2f}R)")
            except Exception as exc:
                st.error(f"{s}: {exc}")
        bar.progress(1.0)
    tk = pick_ticker(sym)
    model = load_model(tk, tf, cfg["mult"], cfg["rr"]) if tk else None
    if not model:
        st.info(f"No saved model for {sym} with these settings yet.")
    else:
        show_metrics(model["metrics"])
    s = db_stats()
    span = f"{datetime.fromtimestamp(s['span'][0], timezone.utc):%d %b %Y} → {datetime.fromtimestamp(s['span'][1], timezone.utc):%d %b %Y}" if s["span"][0] else "empty"
    st.caption(f"Database `{os.path.basename(DB_PATH)}`: {s['prices']:,} candles ({span}) · {s['signals']} signals · {s['models']} models · {s['news']:,} headlines.")


def view_journal(tzname):
    resolve_signals()
    j = journal_df()
    st.markdown("#### Signal Journal — Forward Track Record")
    if j.empty:
        st.info("No signals logged yet.")
        return
    closed = j[j["status"] != "OPEN"]
    st_ = r_stats(closed.sort_values("created")["r"].tolist())
    if st_:
        k = st.columns(5)
        k[0].metric("Closed", st_["n"]); k[1].metric("Win rate", f"{st_['win']:.0%}")
        k[2].metric("Avg R", f"{st_['exp']:+.2f}"); k[3].metric("Profit factor", "∞" if st_["pf"] == float("inf") else f"{st_['pf']:.2f}")
        k[4].metric("Max DD", f"{st_['dd']:.1f} R")
        st.line_chart(pd.DataFrame({"Cumulative R": st_["eq"]}))
    view = pd.DataFrame({"Time": [ts_fmt(t, tzname) for t in j["created"]], "Symbol": j["symbol"], "Side": j["side"].map({1: "BUY", -1: "SELL"}),
                         "TF": j["tf"], "Entry": j["entry"].round(5), "SL": j["sl"].round(5), "TP2": j["tp2"].round(5), "Score": j["score"].round(0),
                         "Conf.": j["conf"], "Status": j["status"], "R": j["r"].round(2)})
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download journal (CSV)", j.to_csv(index=False).encode(), file_name="signal_journal.csv")


def view_backtest(sym, ctx, cfg):
    a = analyse(sym, ctx, cfg)
    if "error" in a:
        st.error(a["error"])
        return
    tf = a["trade_tf"]
    st.write(f"Replays the **technical score** of {sym} on {tf} bars: SL = {cfg['mult']}×ATR, TP = {cfg['rr']:g}R.")
    if st.button("Run backtest"):
        d, sc = a["ind"][tf]
        st.session_state["bt"] = (sym, tf, r_stats(backtest(d, sc, cfg["thr"], cfg["mult"], cfg["rr"])), len(d))
    bt = st.session_state.get("bt")
    if bt and bt[0] == sym and bt[1] == tf:
        s = bt[2]
        if not s:
            st.info("No trades triggered.")
        else:
            k = st.columns(5)
            k[0].metric("Trades", s["n"]); k[1].metric("Win rate", f"{s['win']:.0%}")
            k[2].metric("Avg R", f"{s['exp']:+.2f}"); k[3].metric("Profit factor", "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}")
            k[4].metric("Max DD", f"{s['dd']:.1f} R")
            st.line_chart(pd.DataFrame({"Cumulative R": s["eq"]}))


def view_about(ctx):
    st.markdown(f"""
**3-Pillar Institutional Architecture**

1. **Technical Analysis (15m / 1h / 4h / 1D):** Multi-timeframe EMA 20/50/200, MACD, ADX/+DI/−DI, RSI, Stochastic, Bollinger %B & ATR momentum.
2. **Order Flow & Institutional Analysis:** Uses CME Futures volume (`GC=F` for Gold, `6E/6J/6B/6A/6C/6S/6N=F` for FX) to compute **CVD Delta**, **Institutional VWAP Z-score**, **Liquidity Sweeps / Stop Hunts**, **Fair Value Gaps (FVG)**, and **COMEX Futures-Spot Basis**.
3. **Fundamental & Dual-Model Groq AI:**
   - **`{GROQ_MODEL_FAST}`** scores breaking headlines from FXStreet, ForexLive, Investing.com, Kitco, MarketWatch, CNBC, FED, ECB, BOE & RBA in real time.
   - **`{GROQ_MODEL_DEEP}`** synthesizes institutional trade-desk briefings & central-bank macro digests.
4. **Honest WAIT / NO TRADE Gate:** A trade is only issued when Technicals, Order Flow, Fundamentals, Higher Timeframes, Feed Freshness, Event-Risk Guard, and Validated ML all align.
""")


# =============================================================================== app
def main():
    st.set_page_config(page_title="MacroPulse FX — XAUUSD & FX Research Terminal", page_icon="📈", layout="wide")
    init_db()
    st.markdown("<style>.block-container{padding-top:1.4rem}</style>", unsafe_allow_html=True)
    with st.sidebar:
        st.header("Controls")
        sym = st.selectbox("Instrument", list(INSTR), index=0)
        style = st.selectbox("Trading style", list(STYLES), index=1)
        wt = st.slider("Technical weight (%)", 0, 100, 45) / 100
        wi = st.slider("Order Flow / Inst. weight (%)", 0, 100, 30) / 100
        wf = st.slider("Fundamental weight (%)", 0, 100, 25) / 100
        thr = st.slider("Signal threshold (|score|)", 10, 60, 25)
        mult = st.slider("Stop-loss distance (× ATR)", 0.8, 3.0, 1.5, 0.1)
        rr = st.slider("Main take-profit (risk:reward)", 1.5, 4.0, 2.5, 0.5)
        structure = st.checkbox("Place stop beyond nearest swing high/low", True)
        inst_gate = st.checkbox("Require Order Flow agreement (WAIT if opposed)", True)

        st.subheader("AI (Groq Dual-Model)")
        user_groq_key = st.text_input("Groq API Key", value="", type="password",
                                      help=f"Uses {GROQ_MODEL_FAST} (fast news) & {GROQ_MODEL_DEEP} (briefings).")
        groq_key = resolve_groq_key(user_groq_key)
        use_groq_news = st.checkbox(f"Fast news scoring ({GROQ_MODEL_FAST})", True)

        st.subheader("Model & Risk")
        ml_gate = st.checkbox("Let validated ML model veto weak signals", True)
        ml_ev = st.slider("Min ML expected value (R)", 0.0, 0.5, 0.10, 0.05)
        st.subheader("Broker / MT5 (VantageMarkets-Demo)")
        meta_token_in = st.text_input("MetaApi Token (optional)", value="", type="password",
                                      help="Connects MT5 account 11446482 (VantageMarkets-Demo) on Streamlit Cloud.")
        meta_acct_in = st.text_input("MetaApi Account ID (optional)", value="")
        meta_region = st.selectbox("MetaApi Region", ["singapore", "london", "new-york", "vint-hill"], index=0)
        meta_suffix = st.text_input("MT5 Symbol Suffix (optional)", value="", help="e.g. '.a' or '+' if your broker uses suffixes")
        auto_trade = st.checkbox("🤖 Auto-Execute valid BUY/SELL on MT5", False,
                                 help="Automatically sends market orders with SL & TP2 when all gates PASS and no position is open on that symbol.")
        meta_token = resolve_secret("METAAPI_TOKEN", meta_token_in)
        meta_acct = resolve_secret("METAAPI_ACCOUNT_ID", meta_acct_in)
        acct_info = get_broker_account(meta_token, meta_acct, meta_region)
        live_bal = float(acct_info["balance"]) if (acct_info and acct_info.get("balance")) else 4833.69
        if acct_info:
            st.success(f"MT5 Connected · Bal ${live_bal:,.2f} · Eq ${float(acct_info.get('equity', live_bal)):,.2f}")
        balance = st.number_input("Account balance (USD)", 100.0, 10_000_000.0, live_bal, 100.0)
        risk_pct = st.slider("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)
        guard = st.checkbox("Block signals around high-impact news", True)
        before = st.slider("…minutes before event", 5, 120, 30)
        after = st.slider("…minutes after event", 0, 60, 15)
        offset = st.number_input("XAUUSD offset (broker − Yahoo)", -100.0, 100.0, 0.0, 0.5)
        log = st.checkbox("Record signals in journal", True)
        tzname = st.selectbox("Timezone", ["Asia/Karachi", "UTC", "Europe/London", "America/New_York"], index=0)
        auto = st.checkbox("Auto-refresh (continuous live)", True)
        every = st.slider("Refresh every (seconds)", 10, 300, 30, 5)

    cfg = dict(style=style, wt=wt, wi=wi, wf=wf, thr=thr, mult=mult, rr=rr, structure=structure,
               inst_gate=inst_gate, ml_gate=ml_gate, ml_ev=ml_ev, balance=balance, risk_pct=risk_pct,
               guard=guard, before=before, after=after, offset=offset, log=log,
               groq_key=groq_key, use_groq_news=use_groq_news,
               meta_token=meta_token, meta_acct=meta_acct, meta_region=meta_region, meta_suffix=meta_suffix, auto_trade=auto_trade)

    st.title("📈 MacroPulse FX — XAUUSD & FX Decision Terminal")
    view = st.radio("View", ["Signal", "Scanner", "Currency Strength", "Fundamentals & Institutional", "Model & Training", "Journal", "Backtest", "About"],
                    horizontal=True, label_visibility="collapsed", key="view")
    live = auto and view in ("Signal", "Scanner")

    @st.fragment(run_every=every if live else None)
    def panel():
        st.caption(f"Updated {tzfmt(utcnow(), tzname)} ({tzname}) · Prices: Yahoo Finance (near-live, not zero-latency broker L2) · Groq {GROQ_MODEL_FAST} & {GROQ_MODEL_DEEP}")
        ctx = get_context(groq_key=groq_key, use_groq_news=use_groq_news)
        if view in ("Signal", "Scanner", "Fundamentals & Institutional"):
            render_news_bar(ctx, tzname)
        if view == "Signal":
            view_signal(sym, ctx, cfg, tzname)
        elif view == "Scanner":
            view_scanner(ctx, cfg)
        elif view == "Currency Strength":
            view_strength(ctx)
        elif view == "Fundamentals & Institutional":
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
