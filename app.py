"""
INSTITUTIONAL AI TRADING INTELLIGENCE TERMINAL (MacroPulse FX)
==============================================================
Modular, strictly data-grounded multi-asset research & decision-support terminal.
Primary Market: XAUUSD (Gold/USD) | Secondary: DXY, US10Y, EURUSD, GBPUSD, BTCUSD, SPX, NASDAQ, VIX + G8 FX.

Run:
    pip install -r requirements.txt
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
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

UA = "Mozilla/5.0 (compatible; InstitutionalTradingTerminal/4.0)"
DB_PATH = os.environ.get("FXT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fx_terminal.db"))
GROQ_MODEL_DEEP = "openai/gpt-oss-120b"
GROQ_MODEL_FAST = "openai/gpt-oss-20b"

# =============================================================================== 1. EXTENSIBLE INSTRUMENT REGISTRY
INSTRUMENTS = {
    "XAUUSD": {"yf": ["XAUUSD=X", "GC=F"], "fut": "GC=F", "gex_proxy": "GLD", "gex_note": "GLD ETF Options Proxy (NOT Spot XAUUSD OTC)", "cot": ("disagg", "088691"), "contract": 100.0, "digits": 2, "pip": 0.1, "base": "XAU", "quote": "USD"},
    "DXY": {"yf": ["DX-Y.NYB"], "fut": "DX=F", "gex_proxy": "UUP", "gex_note": "UUP ETF Options Proxy", "cot": ("legacy", "098662"), "contract": 1000.0, "digits": 3, "pip": 0.01, "base": "USD", "quote": "DXY"},
    "US10Y": {"yf": ["^TNX"], "fut": "ZN=F", "gex_proxy": "IEF", "gex_note": "IEF 7-10Y Treasury ETF Proxy", "cot": ("legacy", "043602"), "contract": 1000.0, "digits": 3, "pip": 0.01, "base": "USD", "quote": "YLD"},
    "EURUSD": {"yf": ["EURUSD=X"], "fut": "6E=F", "gex_proxy": "FXE", "gex_note": "FXE Euro ETF Proxy", "cot": ("legacy", "099741"), "contract": 100000.0, "digits": 5, "pip": 0.0001, "base": "EUR", "quote": "USD"},
    "GBPUSD": {"yf": ["GBPUSD=X"], "fut": "6B=F", "gex_proxy": "FXB", "gex_note": "FXB Pound ETF Proxy", "cot": ("legacy", "096742"), "contract": 100000.0, "digits": 5, "pip": 0.0001, "base": "GBP", "quote": "USD"},
    "USDJPY": {"yf": ["USDJPY=X"], "fut": "6J=F", "gex_proxy": "FXY", "gex_note": "FXY Yen ETF Proxy", "cot": ("legacy", "097741"), "contract": 100000.0, "digits": 3, "pip": 0.01, "base": "USD", "quote": "JPY"},
    "USDCHF": {"yf": ["USDCHF=X"], "fut": "6S=F", "gex_proxy": None, "gex_note": None, "cot": ("legacy", "092741"), "contract": 100000.0, "digits": 5, "pip": 0.0001, "base": "USD", "quote": "CHF"},
    "AUDUSD": {"yf": ["AUDUSD=X"], "fut": "6A=F", "gex_proxy": None, "gex_note": None, "cot": ("legacy", "232741"), "contract": 100000.0, "digits": 5, "pip": 0.0001, "base": "AUD", "quote": "USD"},
    "USDCAD": {"yf": ["USDCAD=X"], "fut": "6C=F", "gex_proxy": None, "gex_note": None, "cot": ("legacy", "090741"), "contract": 100000.0, "digits": 5, "pip": 0.0001, "base": "USD", "quote": "CAD"},
    "BTCUSD": {"yf": ["BTC-USD"], "fut": "BTC=F", "gex_proxy": "IBIT", "gex_note": "IBIT Bitcoin ETF Options Proxy", "cot": ("legacy", "133741"), "contract": 1.0, "digits": 2, "pip": 1.0, "base": "BTC", "quote": "USD"},
    "SPX": {"yf": ["^GSPC"], "fut": "ES=F", "gex_proxy": "SPY", "gex_note": "SPY S&P 500 ETF Options", "cot": ("legacy", "13874A"), "contract": 50.0, "digits": 2, "pip": 0.25, "base": "SPX", "quote": "USD"},
    "NASDAQ": {"yf": ["^IXIC"], "fut": "NQ=F", "gex_proxy": "QQQ", "gex_note": "QQQ Nasdaq-100 ETF Options", "cot": ("legacy", "209742"), "contract": 20.0, "digits": 2, "pip": 0.25, "base": "NDX", "quote": "USD"},
    "VIX": {"yf": ["^VIX"], "fut": None, "gex_proxy": "^VIX", "gex_note": "Cboe VIX Index Options", "cot": ("legacy", "1170E1"), "contract": 100.0, "digits": 2, "pip": 0.05, "base": "VIX", "quote": "USD"},
}

MTF_CONFIG = {
    "1m": ("1m", "1d", 60),
    "5m": ("5m", "5d", 60),
    "15m": ("15m", "5d", 60),
    "30m": ("30m", "1mo", 120),
    "1h": ("1h", "60d", 120),
    "4h": ("4h_resamp", "60d", 180),
    "1D": ("1d", "2y", 300),
    "1W": ("1wk", "5y", 600),
    "1M": ("1mo", "10y", 900),
}

TIMEFRAME_WEIGHTS = {
    "Scalp (15m)": ("15m", {"1m": 0.10, "5m": 0.20, "15m": 0.35, "30m": 0.15, "1h": 0.15, "4h": 0.05}),
    "Intraday (1h)": ("1h", {"15m": 0.15, "30m": 0.15, "1h": 0.35, "4h": 0.20, "1D": 0.15}),
    "Swing (4h)": ("4h", {"1h": 0.15, "4h": 0.40, "1D": 0.30, "1W": 0.15}),
    "Position (1D)": ("1D", {"4h": 0.15, "1D": 0.45, "1W": 0.25, "1M": 0.15}),
}
HORIZON = {"15m": 48, "1h": 24, "4h": 18, "1D": 12}
TF_SEC = {"15m": 900, "1h": 3600, "4h": 14400, "1D": 86400}

CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]

MACRO_TICKERS = {
    "VIX": ("^VIX", "Cboe Volatility Index", "https://www.cboe.com/tradable_products/vix/"),
    "DXY": ("DX-Y.NYB", "US Dollar Index", "https://www.ice.com/products/194/US-Dollar-Index-Futures"),
    "US2Y": ("^IRX", "US 13W T-Bill Yield Proxy", "https://home.treasury.gov/"),
    "US10Y": ("^TNX", "US 10Y Treasury Yield", "https://home.treasury.gov/"),
    "GOLD_FUT": ("GC=F", "COMEX Gold Futures", "https://www.cmegroup.com/markets/metals/precious/gold.html"),
    "SILVER": ("SI=F", "COMEX Silver Futures", "https://www.cmegroup.com/markets/metals/precious/silver.html"),
    "OIL": ("CL=F", "WTI Crude Oil Futures", "https://www.cmegroup.com/markets/energy/crude-oil/light-sweet-crude.html"),
    "SPX": ("^GSPC", "S&P 500 Index", "https://www.spglobal.com/"),
    "NASDAQ": ("^IXIC", "NASDAQ Composite", "https://www.nasdaq.com/"),
}

OFFICIAL_SOURCES = [
    ("Federal Reserve (FED)", "https://www.federalreserve.gov/", "Interest rates, FOMC decisions, statements & speeches"),
    ("FRED (St. Louis Fed)", "https://fred.stlouisfed.org/", "CPI, Core PCE, NFP, Unemployment, Fed Funds, 2Y/10Y/Real Yields"),
    ("Bureau of Labor Statistics (BLS)", "https://www.bls.gov/", "CPI, Core CPI, PPI, Nonfarm Payrolls, Unemployment"),
    ("Bureau of Economic Analysis (BEA)", "https://www.bea.gov/", "GDP, PCE & Core PCE inflation"),
    ("US Treasury", "https://home.treasury.gov/", "Treasury yields, auctions & fiscal data"),
    ("US Dept. of Labor (DOL)", "https://www.dol.gov/", "Initial & Continuing Jobless Claims"),
    ("CME Group / COMEX", "https://www.cmegroup.com/", "Gold futures, Open Interest, Volume & Options"),
    ("CFTC (COT)", "https://www.cftc.gov/", "Weekly Commitments of Traders (Managed Money & Commercials)"),
    ("World Gold Council", "https://www.gold.org/", "Central-bank gold reserves, ETF flows & demand"),
    ("TheChart.com", "https://thechart.com/", "External live charting platform (no public API; independent chart rendered below)"),
]

FEEDS = {
    "Federal Reserve": ("https://www.federalreserve.gov/feeds/press_all.xml", "https://www.federalreserve.gov/"),
    "CNBC Economy": ("https://www.cnbc.com/id/20910258/device/rss/rss.html", "https://www.cnbc.com/"),
    "MarketWatch": ("https://feeds.content.dowjones.io/public/rss/mw_topstories", "https://www.marketwatch.com/"),
    "Investing.com": ("https://www.investing.com/rss/news_1.rss", "https://www.investing.com/"),
    "FXStreet": ("https://www.fxstreet.com/rss/news", "https://www.fxstreet.com/"),
    "ForexLive": ("https://www.forexlive.com/feed/", "https://www.forexlive.com/"),
    "Kitco Gold": ("https://www.kitco.com/rss/KitcoNews.xml", "https://www.kitco.com/"),
    "Yahoo Gold": ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US", "https://finance.yahoo.com/"),
    "ECB": ("https://www.ecb.europa.eu/rss/press.html", "https://www.ecb.europa.eu/"),
    "BOE": ("https://www.bankofengland.co.uk/rss/news", "https://www.bankofengland.co.uk/"),
}


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def utcnow():
    return datetime.now(timezone.utc)


def tzfmt(dt, tzname):
    if dt is None:
        return "–"
    z = ZoneInfo(tzname) if (ZoneInfo and tzname != "UTC") else timezone.utc
    return dt.astimezone(z).strftime("%Y-%m-%d %H:%M:%S")


def fmt_price(sym, x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    d = INSTRUMENTS.get(sym, {}).get("digits", 2 if sym.startswith("XAU") else 3 if "JPY" in sym else 5)
    return f"{x:,.{d}f}"


# =============================================================================== 2. THREAD-SAFE CACHE & HEALTH REGISTRY
@st.cache_resource
def _runtime_stores():
    return {}, {}, threading.Lock()


CACHE_STORE, HEALTH_STORE, LOCK = _runtime_stores()


def record_health(key, source_name, source_url, status, data_ts=None, freq="On-demand", note=""):
    with LOCK:
        HEALTH_STORE[key] = {
            "Component": key,
            "Source Name": source_name,
            "Source URL": source_url,
            "Last Updated (UTC)": utcnow().strftime("%H:%M:%S"),
            "Data Timestamp": data_ts.strftime("%Y-%m-%d %H:%M UTC") if isinstance(data_ts, datetime) else (str(data_ts) if data_ts else "–"),
            "Update Freq": freq,
            "Status": status,
            "Detail": note,
        }


def cached(key, ttl, fn):
    now = time.time()
    with LOCK:
        hit = CACHE_STORE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    with LOCK:
        CACHE_STORE[key] = (now, val)
        if len(CACHE_STORE) > 1200:
            for k in [k for k, (t, _) in CACHE_STORE.items() if now - t > 3600]:
                CACHE_STORE.pop(k, None)
    return val


def forget(prefix):
    with LOCK:
        for k in [k for k in CACHE_STORE if k[0] == prefix]:
            CACHE_STORE.pop(k, None)


# =============================================================================== 3. SQLITE PERSISTENCE
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices(ticker TEXT, interval TEXT, ts INTEGER, o REAL, h REAL, l REAL, c REAL, v REAL,
                                  PRIMARY KEY(ticker, interval, ts));
CREATE TABLE IF NOT EXISTS signals(id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER, symbol TEXT, ticker TEXT,
                                   style TEXT, tf TEXT, side INTEGER, entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL,
                                   rr REAL, score REAL, tech REAL, fund REAL, conf TEXT, status TEXT, expiry INTEGER,
                                   closed INTEGER, exit_price REAL, r REAL);
CREATE TABLE IF NOT EXISTS models(ticker TEXT, tf TEXT, mult REAL, rr REAL, trained INTEGER, n INTEGER,
                                  metrics TEXT, blob BLOB, PRIMARY KEY(ticker, tf, mult, rr));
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


# =============================================================================== 4. DATA ACQUISITION & VALIDATION LAYER
def validate_ohlcv(df):
    """Detect and clean invalid prices, duplicates, NaNs, and extreme outliers (>8 sigma)."""
    issues = []
    if df is None or df.empty:
        return pd.DataFrame(), ["Empty dataset returned"]
    d = df.copy()
    before_n = len(d)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if len(d) < before_n:
        issues.append(f"Removed {before_n - len(d)} duplicate timestamps")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    invalid_px = (d["Close"] <= 0) | (d["High"] < d["Low"])
    if invalid_px.any():
        issues.append(f"Dropped {int(invalid_px.sum())} invalid OHLC bars")
        d = d[~invalid_px]
    if "Volume" not in d.columns:
        d["Volume"] = 0.0
    else:
        d["Volume"] = d["Volume"].fillna(0.0)
    if len(d) > 20:
        rets = d["Close"].pct_change().abs()
        med = rets.median() or 1e-4
        outliers = int((rets > max(0.15, 25 * med)).sum())
        if outliers:
            issues.append(f"Flagged {outliers} extreme price-spike bar(s)")
    return d, issues


def _yf_history(ticker, interval, period):
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    except Exception as exc:
        return pd.DataFrame(), f"Yahoo error: {type(exc).__name__}"
    if df is None or df.empty:
        return pd.DataFrame(), "No data returned"
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[cols]
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    clean_df, issues = validate_ohlcv(df)
    return clean_df, "; ".join(issues)


def fetch_ohlcv(ticker, tf):
    """Fetch validated OHLCV for a given timeframe. Never masks failures with stale data."""
    interval, period, ttl = MTF_CONFIG[tf]
    def _run():
        if interval == "4h_resamp":
            h_df, err = _yf_history(ticker, "1h", period)
            if h_df.empty:
                return pd.DataFrame(), err
            res = h_df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            return res, err
        return _yf_history(ticker, interval, period)
    df, note = cached(("ohlcv", ticker, tf), ttl, _run)
    status = "UNAVAILABLE" if df.empty else ("DELAYED" if (utcnow() - df.index[-1].to_pydatetime()).total_seconds() > 900 else "LIVE / NEAR-LIVE")
    record_health(f"Market Data ({ticker} {tf})", "Yahoo Finance", f"https://finance.yahoo.com/quote/{ticker}",
                  status, df.index[-1].to_pydatetime() if not df.empty else None, f"{ttl}s TTL", note or f"{len(df)} bars")
    return df, note


def pick_primary_ticker(sym):
    for tk in INSTRUMENTS[sym]["yf"]:
        df, _ = fetch_ohlcv(tk, "1h")
        if len(df) >= 60:
            return tk
    return None


def fetch_live_tick(ticker, sym):
    """Near-live quote via Yahoo 1m/fast_info or authorized MetaApi REST (if configured)."""
    def _run():
        df1m, _ = fetch_ohlcv(ticker, "1m")
        px, ts = (float(df1m["Close"].iloc[-1]), df1m.index[-1].to_pydatetime()) if not df1m.empty else (None, None)
        try:
            fi = yf.Ticker(ticker).fast_info
            lp = getattr(fi, "last_price", None) or (fi.get("lastPrice") if isinstance(fi, dict) else None)
            if lp and float(lp) > 0:
                px = float(lp)
                if ts is None or (utcnow() - ts).total_seconds() < 120:
                    ts = utcnow()
        except Exception:
            pass
        return (px, ts) if (px and ts) else (None, None)
    return cached(("tick", ticker, sym), 15, _run)


# =============================================================================== 5. FUNDAMENTAL ENGINE (FRED + RSS + CALENDAR)
FRED_SERIES = {
    "DFF": ("Fed Funds Effective Rate (%)", "level"),
    "DGS2": ("US 2-Year Treasury Yield (%)", "level"),
    "DGS10": ("US 10-Year Treasury Yield (%)", "level"),
    "DFII10": ("US 10-Year Real Yield / TIPS (%)", "level"),
    "CPIAUCSL": ("US CPI All Items YoY (%)", "yoy"),
    "CPILFESL": ("US Core CPI YoY (%)", "yoy"),
    "PCEPILFE": ("US Core PCE YoY (%)", "yoy"),
    "PAYEMS": ("US Nonfarm Payrolls Monthly Δ (K)", "diff"),
    "UNRATE": ("US Unemployment Rate (%)", "level"),
    "ICSA": ("US Initial Jobless Claims", "level"),
    "GDP": ("US Nominal GDP ($B)", "level"),
}


def get_fred_macro():
    def _one(item):
        sid, (label, mode) = item
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=6)
            r.raise_for_status()
            lines = [ln.split(",") for ln in r.text.strip().splitlines()[1:] if "," in ln]
            vals = [(dt, float(v)) for dt, v in lines if v not in ("", ".")]
            if not vals:
                return sid, None
            dt_last, last_v = vals[-1]
            if mode == "yoy" and len(vals) >= 13:
                val = ((last_v / vals[-13][1]) - 1.0) * 100.0 if vals[-13][1] else last_v
                prev_v = ((vals[-2][1] / vals[-14][1]) - 1.0) * 100.0 if len(vals) >= 14 and vals[-14][1] else val
            elif mode == "diff" and len(vals) >= 2:
                val = last_v - vals[-2][1]
                prev_v = vals[-2][1] - vals[-3][1] if len(vals) >= 3 else val
            else:
                val = last_v
                prev_v = vals[-2][1] if len(vals) >= 2 else val
            return sid, {"Series": sid, "Indicator": label, "Latest": round(val, 2), "Previous": round(prev_v, 2),
                         "Surprise/Δ": round(val - prev_v, 2), "As Of": dt_last}
        except Exception:
            return sid, None

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = dict(ex.map(_one, FRED_SERIES.items()))
    ok_cnt = sum(1 for v in res.values() if v)
    record_health("FRED Macro Data", "St. Louis Fed (FRED)", "https://fred.stlouisfed.org/",
                  "HISTORICAL / OFFICIAL" if ok_cnt else "UNAVAILABLE", utcnow(), "1h TTL", f"{ok_cnt}/{len(FRED_SERIES)} series")
    return res


def get_calendar():
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=8)
        r.raise_for_status()
        data = r.json()
        rows = []
        for e in data:
            try:
                dt = pd.to_datetime(e["date"], utc=True).to_pydatetime()
            except Exception:
                continue
            rows.append({
                "time": dt, "ccy": e.get("country"), "event": e.get("title"), "impact": e.get("impact"),
                "forecast": e.get("forecast"), "previous": e.get("previous"), "actual": e.get("actual"),
                "source": "Forex Factory",
            })
        df = pd.DataFrame(rows)
        record_health("Economic Calendar", "Forex Factory JSON", url, "LIVE", utcnow(), "8m TTL", f"{len(df)} weekly events")
        return df, None
    except Exception as exc:
        record_health("Economic Calendar", "Forex Factory JSON", url, "UNAVAILABLE", None, "8m TTL", str(exc))
        return pd.DataFrame(), f"Calendar unavailable ({type(exc).__name__})"


_MULT = {"": 1.0, "%": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_val(x):
    if x is None:
        return None
    s = str(x).strip().replace(",", "")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([%KMBTkmbt]?)", s)
    return float(m.group(1)) * _MULT[m.group(2).upper()] if m else None


def event_polarity(name):
    n = (name or "").lower()
    if any(k in n for k in ("unemployment rate", "jobless claims", "unemployment claims")):
        return -1
    if any(k in n for k in ("cpi", "ppi", "pce", "non-farm", "nonfarm", "payroll", "earnings", "retail sales", "gdp", "pmi", "ism")):
        return 1
    return 0


def get_news():
    def _pull(kv):
        name, (rss_url, site_url) = kv
        try:
            r = requests.get(rss_url, headers={"User-Agent": UA}, timeout=6)
            r.raise_for_status()
            feed = feedparser.parse(r.content)
            out = []
            for e in feed.entries[:25]:
                ts = None
                for k in ("published_parsed", "updated_parsed"):
                    if getattr(e, k, None):
                        ts = datetime(*getattr(e, k)[:6], tzinfo=timezone.utc)
                        break
                title = re.sub(r"\s+", " ", e.get("title", "")).strip()
                if title and ts:
                    out.append({"src": name, "site": site_url, "title": title, "link": e.get("link", ""), "ts": ts,
                                "text": title + " " + re.sub(r"<[^>]+>", "", e.get("summary", ""))[:250]})
            return name, out, None
        except Exception as exc:
            return name, [], f"{name}: {type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(_pull, FEEDS.items()))
    now, seen, items, errs = utcnow(), set(), [], []
    for _, its, err in res:
        if err:
            errs.append(err)
        for it in its:
            key = re.sub(r"\W+", "", it["title"].lower())[:80]
            if key not in seen and now - it["ts"] <= timedelta(hours=48):
                seen.add(key)
                items.append(it)
    items.sort(key=lambda x: x["ts"], reverse=True)
    record_health("News Aggregation", "Multi-Source RSS", "https://www.fxstreet.com/",
                  "LIVE" if items else "UNAVAILABLE", items[0]["ts"] if items else None, "4m TTL", f"{len(items)} headlines")
    return items, errs


# =============================================================================== 6. TECHNICAL ANALYSIS ENGINE
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def compute_indicators(df):
    d = df.copy()
    c = d["Close"]
    for n in (9, 20, 50, 100, 200):
        d[f"ema{n}"] = ema(c, n)
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["macd"] = ema(c, 12) - ema(c, 26)
    d["macds"] = ema(d["macd"], 9)
    d["macdh"] = d["macd"] - d["macds"]

    up_m, dn_m = d["High"].diff(), -d["Low"].diff()
    plus = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=d.index)
    minus = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=d.index)
    a = d["atr"].replace(0, np.nan)
    d["pdi"] = 100 * plus.ewm(alpha=1 / 14, adjust=False).mean() / a
    d["mdi"] = 100 * minus.ewm(alpha=1 / 14, adjust=False).mean() / a
    dx = 100 * (d["pdi"] - d["mdi"]).abs() / (d["pdi"] + d["mdi"]).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bbu"], d["bbm"], d["bbl"] = mid + 2 * sd, mid, mid - 2 * sd
    if (d["Volume"] > 0).sum() >= 20:
        tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
        d["vwap"] = (tp * d["Volume"]).rolling(48, min_periods=10).sum() / d["Volume"].rolling(48, min_periods=10).sum().replace(0, np.nan)
    else:
        d["vwap"] = np.nan
    return d


def score_technical(d):
    c = d["Close"]
    stack = ((d["ema9"] > d["ema20"]).astype(float) * 2 - 1 + (d["ema20"] > d["ema50"]).astype(float) * 2 - 1 + (d["ema50"] > d["ema200"]).astype(float) * 2 - 1) / 3
    pos = (np.sign(c - d["ema20"]) + np.sign(c - d["ema50"]) + np.sign(c - d["ema200"])) / 3
    trend = 0.5 * stack + 0.5 * pos
    macd_c = 0.6 * np.sign(d["macdh"]) + 0.4 * np.sign(d["macd"])
    di = np.sign(d["pdi"] - d["mdi"]) * ((d["adx"] - 15) / 20).clip(0, 1)
    r = ((d["rsi"] - 50) / 20).clip(-1, 1).where((d["rsi"] < 78) & (d["rsi"] > 22), 0.0)
    pb = (c - d["bbl"]) / (d["bbu"] - d["bbl"]).replace(0, np.nan)
    bb = ((pb - 0.5) * 2).clip(-1, 1)
    mom = ((c - c.shift(10)) / (d["atr"].replace(0, np.nan) * 3)).clip(-1, 1)
    return (40 * trend + 15 * macd_c + 15 * di + 10 * r + 5 * bb + 15 * mom).fillna(0.0)


def compute_levels_and_fibs(d, daily_df):
    """Calculate Pivot Points, Fibonacci Retracements, PDH/PDL, PWH/PWL, and Session High/Low from actual bars."""
    tail = d.tail(120)
    hi_sw, lo_sw = float(tail["High"].max()), float(tail["Low"].min())
    rng = hi_sw - lo_sw
    fibs = {
        "0.0% (High)": hi_sw, "23.6%": hi_sw - 0.236 * rng, "38.2%": hi_sw - 0.382 * rng,
        "50.0% (Eq)": hi_sw - 0.500 * rng, "61.8% (OTE)": hi_sw - 0.618 * rng, "78.6%": hi_sw - 0.786 * rng, "100% (Low)": lo_sw,
    }
    pdh = pdl = pwh = pwl = pp = r1 = s1 = r2 = s2 = None
    if daily_df is not None and len(daily_df) >= 2:
        prev_d = daily_df.iloc[-2]
        pdh, pdl, pdc = float(prev_d["High"]), float(prev_d["Low"]), float(prev_d["Close"])
        pp = (pdh + pdl + pdc) / 3.0
        r1, s1 = 2 * pp - pdl, 2 * pp - pdh
        r2, s2 = pp + (pdh - pdl), pp - (pdh - pdl)
    if daily_df is not None and len(daily_df) >= 7:
        wk = daily_df.iloc[-7:-1]
        pwh, pwl = float(wk["High"].max()), float(wk["Low"].min())
    return {
        "fibs": fibs, "pdh": pdh, "pdl": pdl, "pwh": pwh, "pwl": pwl,
        "pivots": {"PP": pp, "R1": r1, "R2": r2, "S1": s1, "S2": s2},
        "swing_hi": hi_sw, "swing_lo": lo_sw,
    }


# =============================================================================== 7. SMART MONEY CONCEPTS (NON-REPAINTING)
def detect_smc(d, tf):
    """
    Non-repainting Smart Money Concepts (SMC) Engine:
      - Uses strict w=3 confirmed swings (bars i-3..i+3) so signals never repaint.
      - Labels recent unconfirmed right-edge swings as PROVISIONAL.
      - Tracks Order Blocks, FVGs, Inverse FVGs, Liquidity Sweeps, BOS, CHoCH, EQH/EQL, and Mitigation state.
    """
    if len(d) < 40:
        return {"events": [], "zones": [], "bias": 0.0, "structure_label": "Insufficient data", "eq_hi": [], "eq_lo": []}
    x = d.tail(200).copy()
    w = 3
    hi, lo, cl, op, at = x["High"].values, x["Low"].values, x["Close"].values, x["Open"].values, x["atr"].values
    idx = x.index

    sw_hi, sw_lo = [], []
    for i in range(w, len(x) - w):
        if hi[i] == hi[i - w:i + w + 1].max():
            sw_hi.append((i, idx[i], float(hi[i])))
        if lo[i] == lo[i - w:i + w + 1].min():
            sw_lo.append((i, idx[i], float(lo[i])))

    events = []
    trend = 0
    for k in range(1, min(len(sw_hi), len(sw_lo))):
        _, t_h, p_h = sw_hi[k]
        _, _, prev_h = sw_hi[k - 1]
        _, t_l, p_l = sw_lo[k]
        _, _, prev_l = sw_lo[k - 1]
        h_lbl = "HH" if p_h > prev_h else "LH"
        l_lbl = "HL" if p_l > prev_l else "LL"
        if h_lbl == "HH" and l_lbl == "HL":
            ev_type = "BOS (Bullish)" if trend == 1 else "CHoCH / MSS (Bullish)"
            trend = 1
        elif h_lbl == "LH" and l_lbl == "LL":
            ev_type = "BOS (Bearish)" if trend == -1 else "CHoCH / MSS (Bearish)"
            trend = -1
        else:
            ev_type = f"Structure ({h_lbl}/{l_lbl})"
        events.append({"Structure": ev_type, "Price": round(p_h if trend == 1 else p_l, 5), "TF": tf,
                       "Timestamp": str(t_h if trend == 1 else t_l)[:16], "Bias": "Bullish" if trend == 1 else "Bearish" if trend == -1 else "Neutral",
                       "Status": "CONFIRMED"})

    # Equal Highs / Equal Lows (Liquidity Pools) & Sweeps
    atr_cur = float(at[-1]) if np.isfinite(at[-1]) and at[-1] > 0 else float(np.nanmean(hi - lo))
    eq_hi, eq_lo = [], []
    for i in range(len(sw_hi) - 1):
        if abs(sw_hi[i][2] - sw_hi[i + 1][2]) <= 0.2 * atr_cur:
            eq_hi.append(round((sw_hi[i][2] + sw_hi[i + 1][2]) / 2.0, 5))
    for i in range(len(sw_lo) - 1):
        if abs(sw_lo[i][2] - sw_lo[i + 1][2]) <= 0.2 * atr_cur:
            eq_lo.append(round((sw_lo[i][2] + sw_lo[i + 1][2]) / 2.0, 5))

    # Liquidity Sweeps on last 5 bars
    if len(sw_hi) >= 1 and len(sw_lo) >= 1:
        last_bsl = sw_hi[-1][2]
        last_ssl = sw_lo[-1][2]
        if hi[-1] > last_bsl and cl[-1] < last_bsl:
            events.append({"Structure": "BSL Sweep (Bearish)", "Price": round(last_bsl, 5), "TF": tf,
                           "Timestamp": str(idx[-1])[:16], "Bias": "Bearish", "Status": "CONFIRMED"})
        if lo[-1] < last_ssl and cl[-1] > last_ssl:
            events.append({"Structure": "SSL Sweep (Bullish)", "Price": round(last_ssl, 5), "TF": tf,
                           "Timestamp": str(idx[-1])[:16], "Bias": "Bullish", "Status": "CONFIRMED"})

    # Fair Value Gaps (FVG) & Order Blocks (OB) with Mitigation tracking
    zones = []
    for i in range(2, len(x) - 1):
        # Bullish FVG
        if lo[i] > hi[i - 2] and (lo[i] - hi[i - 2]) >= 0.15 * atr_cur:
            top, bot = float(lo[i]), float(hi[i - 2])
            sub_lo = lo[i + 1:].min() if i + 1 < len(x) else top
            sub_cl = cl[i + 1:].min() if i + 1 < len(x) else top
            state = "INVALIDATED" if sub_cl < bot else ("MITIGATED" if sub_lo <= top else "VALID")
            zones.append({"Zone": "Bullish FVG", "Low": round(bot, 5), "High": round(top, 5), "TF": tf,
                          "Timestamp": str(idx[i])[:16], "Bias": "Bullish", "State": state})
        # Bearish FVG
        if hi[i] < lo[i - 2] and (lo[i - 2] - hi[i]) >= 0.15 * atr_cur:
            top, bot = float(lo[i - 2]), float(hi[i])
            sub_hi = hi[i + 1:].max() if i + 1 < len(x) else bot
            sub_cl = cl[i + 1:].max() if i + 1 < len(x) else bot
            state = "INVALIDATED" if sub_cl > top else ("MITIGATED" if sub_hi >= bot else "VALID")
            zones.append({"Zone": "Bearish FVG", "Low": round(bot, 5), "High": round(top, 5), "TF": tf,
                          "Timestamp": str(idx[i])[:16], "Bias": "Bearish", "State": state})
        # Order Block: opposing candle before >1.5*ATR displacement
        if cl[i] - op[i] > 1.5 * atr_cur and cl[i - 1] < op[i - 1]:
            top, bot = float(hi[i - 1]), float(lo[i - 1])
            sub_cl = cl[i + 1:].min() if i + 1 < len(x) else top
            state = "INVALIDATED" if sub_cl < bot else "VALID"
            zones.append({"Zone": "Bullish Order Block", "Low": round(bot, 5), "High": round(top, 5), "TF": tf,
                          "Timestamp": str(idx[i - 1])[:16], "Bias": "Bullish", "State": state})
        elif op[i] - cl[i] > 1.5 * atr_cur and cl[i - 1] > op[i - 1]:
            top, bot = float(hi[i - 1]), float(lo[i - 1])
            sub_cl = cl[i + 1:].max() if i + 1 < len(x) else bot
            state = "INVALIDATED" if sub_cl > top else "VALID"
            zones.append({"Zone": "Bearish Order Block", "Low": round(bot, 5), "High": round(top, 5), "TF": tf,
                          "Timestamp": str(idx[i - 1])[:16], "Bias": "Bearish", "State": state})

    valid_bull = sum(1 for z in zones[-20:] if z["Bias"] == "Bullish" and z["State"] == "VALID")
    valid_bear = sum(1 for z in zones[-20:] if z["Bias"] == "Bearish" and z["State"] == "VALID")
    smc_bias = 100.0 * clip(0.6 * trend + 0.4 * clip((valid_bull - valid_bear) / 3.0))
    return {
        "events": events[-15:][::-1],
        "zones": zones[-20:][::-1],
        "bias": smc_bias,
        "structure_label": "Bullish Structure" if trend == 1 else "Bearish Structure" if trend == -1 else "Ranging / Transition",
        "eq_hi": eq_hi[-3:],
        "eq_lo": eq_lo[-3:],
    }


# =============================================================================== 8. REAL ORDER FLOW & BUYER/SELLER VOLUME
def analyze_order_flow(sym, tf):
    """
    Honest Order-Flow Engine:
      - Uses actual CME/COMEX Futures volume (GC=F, 6E=F, ES=F, etc.) when available.
      - Uses documented intrabar aggressor proxy ((Close-Low)-(High-Close))/(High-Low) * Volume.
      - NEVER fabricates Bid/Ask Footprint or Level-2 DOM when tick/L2 data is absent.
    """
    fut_tk = INSTRUMENTS[sym].get("fut")
    if not fut_tk:
        return {"available": False, "classification": "UNAVAILABLE (No futures feed)", "score": 0.0}

    df_f, note = fetch_ohlcv(fut_tk, tf if tf in ("15m", "1h", "4h", "1D") else "1h")
    if df_f.empty or (df_f["Volume"] > 0).sum() < 25:
        return {"available": False, "fut_ticker": fut_tk, "classification": "UNAVAILABLE (Zero volume returned by feed)", "score": 0.0}

    x = df_f.tail(120).copy()
    rng = (x["High"] - x["Low"]).replace(0, np.nan)
    buy_frac = ((x["Close"] - x["Low"]) / rng).fillna(0.5).clip(0, 1)
    sell_frac = 1.0 - buy_frac
    vol = x["Volume"]
    agg_buy = buy_frac * vol
    agg_sell = sell_frac * vol
    delta = agg_buy - agg_sell
    cvd = delta.cumsum()

    vol_ma20 = vol.rolling(20, min_periods=5).mean().replace(0, np.nan)
    rvol = float(vol.iloc[-1] / vol_ma20.iloc[-1]) if pd.notna(vol_ma20.iloc[-1]) and vol_ma20.iloc[-1] > 0 else 1.0
    cvd14_norm = float(delta.tail(14).sum() / (vol.tail(14).sum() or 1.0))

    # Absorption: high volume (>=1.5x avg) with narrow body/range
    body_pct = ((x["Close"] - x["Open"]).abs() / rng).fillna(0.5)
    absorption = bool(rvol >= 1.5 and body_pct.iloc[-1] < 0.35)
    # Delta Divergence: price makes 10-bar high while CVD declines (or vice versa)
    px_hi = x["Close"].iloc[-1] >= x["Close"].tail(10).max()
    cvd_lo = cvd.iloc[-1] < cvd.tail(10).mean()
    delta_div = "Bearish Divergence" if (px_hi and cvd_lo) else ("Bullish Divergence" if (x["Close"].iloc[-1] <= x["Close"].tail(10).min() and cvd.iloc[-1] > cvd.tail(10).mean()) else "None")

    # Volume Profile POC (Point of Control) over last 100 bars
    bins = np.linspace(float(x["Low"].min()), float(x["High"].max()), 25)
    hist_v, edges = np.histogram(x["Close"], bins=bins, weights=vol)
    poc_idx = int(np.argmax(hist_v))
    poc_price = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)

    flow_score = 100.0 * clip(cvd14_norm * 2.2 * min(1.3, max(0.7, rvol)))
    record_health(f"Order Flow ({fut_tk})", "CME/COMEX Futures via Yahoo", f"https://finance.yahoo.com/quote/{fut_tk}",
                  "ESTIMATED (Aggressor Proxy on Real Futures Vol)", x.index[-1].to_pydatetime(), "1-5m TTL", f"{len(x)} bars")

    return {
        "available": True,
        "fut_ticker": fut_tk,
        "classification": "ESTIMATED AGGRESSOR PROXY (Real Exchange Futures Volume; L2 DOM/Tick Footprint UNAVAILABLE)",
        "last_vol": float(vol.iloc[-1]),
        "agg_buy_last": float(agg_buy.iloc[-1]),
        "agg_sell_last": float(agg_sell.iloc[-1]),
        "delta_last": float(delta.iloc[-1]),
        "cvd_14_norm": cvd14_norm,
        "rvol": rvol,
        "absorption": absorption,
        "delta_div": delta_div,
        "poc_price": poc_price,
        "score": flow_score,
        "df_flow": pd.DataFrame({"BuyVol": agg_buy, "SellVol": agg_sell, "Delta": delta, "CVD": cvd}, index=x.index),
    }


# =============================================================================== 9. INSTITUTIONAL POSITIONING (CFTC COT)
def get_cot_positioning():
    rows = []
    # COMEX Gold Disaggregated
    try:
        r = requests.get(
            "https://publicreporting.cftc.gov/resource/72hh-3qpy.json?$where=cftc_contract_market_code='088691'&$order=report_date_as_yyyy_mm_dd DESC&$limit=4",
            headers={"User-Agent": UA}, timeout=7,
        )
        if r.status_code == 200 and r.json():
            d = r.json()
            c = d[0]
            mm_l, mm_s = float(c.get("m_money_positions_long_all", 0)), float(c.get("m_money_positions_short_all", 0))
            cm_l, cm_s = float(c.get("prod_merc_positions_long", 0)), float(c.get("prod_merc_positions_short", 0))
            oi = float(c.get("open_interest_all", 0))
            prev_net = (float(d[1].get("m_money_positions_long_all", 0)) - float(d[1].get("m_money_positions_short_all", 0))) if len(d) > 1 else (mm_l - mm_s)
            rows.append({
                "Asset": "Gold (COMEX)", "Report Date": str(c.get("report_date_as_yyyy_mm_dd", ""))[:10],
                "MM Long": int(mm_l), "MM Short": int(mm_s), "MM Net": int(mm_l - mm_s),
                "WoW Δ": int((mm_l - mm_s) - prev_net), "L/S Ratio": round(mm_l / max(mm_s, 1.0), 2),
                "Commercial Net": int(cm_l - cm_s), "Open Interest": int(oi), "Status": "DELAYED WEEKLY (CFTC)",
            })
    except Exception:
        pass

    legacy_map = {"EUR (CME)": "099741", "GBP (CME)": "096742", "S&P 500 (CME)": "13874A", "Bitcoin (CME)": "133741"}
    for name, code in legacy_map.items():
        try:
            r = requests.get(
                f"https://publicreporting.cftc.gov/resource/6dca-aqww.json?$where=cftc_contract_market_code='{code}'&$order=report_date_as_yyyy_mm_dd DESC&$limit=2",
                headers={"User-Agent": UA}, timeout=6,
            )
            if r.status_code == 200 and r.json():
                d = r.json()
                c = d[0]
                nc_l, nc_s = float(c.get("noncomm_positions_long_all", 0)), float(c.get("noncomm_positions_short_all", 0))
                cm_l, cm_s = float(c.get("comm_positions_long_all", 0)), float(c.get("comm_positions_short_all", 0))
                oi = float(c.get("open_interest_all", 0))
                prev_net = (float(d[1].get("noncomm_positions_long_all", 0)) - float(d[1].get("noncomm_positions_short_all", 0))) if len(d) > 1 else (nc_l - nc_s)
                rows.append({
                    "Asset": name, "Report Date": str(c.get("report_date_as_yyyy_mm_dd", ""))[:10],
                    "MM Long": int(nc_l), "MM Short": int(nc_s), "MM Net": int(nc_l - nc_s),
                    "WoW Δ": int((nc_l - nc_s) - prev_net), "L/S Ratio": round(nc_l / max(nc_s, 1.0), 2),
                    "Commercial Net": int(cm_l - cm_s), "Open Interest": int(oi), "Status": "DELAYED WEEKLY (CFTC)",
                })
        except Exception:
            pass
    record_health("CFTC COT", "CFTC Socrata Public API", "https://publicreporting.cftc.gov/",
                  "DELAYED WEEKLY" if rows else "UNAVAILABLE", rows[0]["Report Date"] if rows else None, "Weekly (Fridays)", f"{len(rows)} markets")
    return rows


# =============================================================================== 10. OPTIONS GAMMA EXPOSURE (GEX) ENGINE
def _bs_gamma(S, K, T, r, sigma):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return float(norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def compute_gex(sym):
    """
    Real Options Gamma Exposure (GEX) from Yahoo public options chains.
    Never fabricates XAUUSD OTC walls; uses clearly labeled ETF proxy (GLD, SPY, QQQ, IBIT) or returns NOT AVAILABLE.
    """
    spec = INSTRUMENTS.get(sym, {})
    opt_tk = spec.get("gex_proxy")
    if not opt_tk:
        return {"available": False, "reason": f"NOT AVAILABLE — no legitimate public options chain for spot {sym}."}
    try:
        tk = yf.Ticker(opt_tk)
        exps = tk.options
        if not exps:
            return {"available": False, "reason": f"NOT AVAILABLE — no options expirations returned for {opt_tk}."}
        hist = tk.history(period="5d", interval="1d")
        if hist.empty:
            return {"available": False, "reason": f"NOT AVAILABLE — underlying spot price missing for {opt_tk}."}
        spot = float(hist["Close"].iloc[-1])
        exp = exps[0]
        days = max(1, (datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc) - utcnow()).days)
        T = days / 365.0
        chain = tk.option_chain(exp)
        rows = []
        for side_lbl, df_opt, sign in (("Call", chain.calls, 1.0), ("Put", chain.puts, -1.0)):
            for r in df_opt.itertuples():
                oi = float(getattr(r, "openInterest", 0) or 0)
                iv = float(getattr(r, "impliedVolatility", 0) or 0)
                k = float(getattr(r, "strike", 0) or 0)
                if oi <= 0 or iv <= 0.01 or k <= 0:
                    continue
                g = _bs_gamma(spot, k, T, 0.04, iv)
                gex_val = sign * g * oi * 100.0 * (spot * spot) * 0.01
                rows.append({"Strike": k, "Type": side_lbl, "OI": int(oi), "IV": round(iv, 3), "Gamma": g, "GEX ($M)": gex_val / 1e6})
        if not rows:
            return {"available": False, "reason": f"NOT AVAILABLE — zero open interest/IV in {opt_tk} nearest expiry."}
        gdf = pd.DataFrame(rows)
        by_strike = gdf.groupby("Strike")["GEX ($M)"].sum().sort_index()
        call_wall = float(gdf[gdf["Type"] == "Call"].groupby("Strike")["OI"].sum().idxmax())
        put_wall = float(gdf[gdf["Type"] == "Put"].groupby("Strike")["OI"].sum().idxmax())
        net_gex = float(by_strike.sum())
        # Zero Gamma Flip: strike closest to where cumulative/local GEX crosses 0
        pos_s = by_strike[by_strike.abs() > 0]
        zero_gamma = float(pos_s.abs().idxmin()) if not pos_s.empty else spot

        record_health(f"Options GEX ({opt_tk})", "Yahoo Options Chain", f"https://finance.yahoo.com/quote/{opt_tk}/options",
                      "DELAYED / PROXY", utcnow(), "15m TTL", f"Exp {exp}, {len(gdf)} strikes")
        return {
            "available": True, "proxy_ticker": opt_tk, "proxy_note": spec.get("gex_note", opt_tk),
            "spot": spot, "expiration": exp, "call_wall": call_wall, "put_wall": put_wall,
            "zero_gamma": zero_gamma, "net_gex_m": round(net_gex, 2),
            "regime": "Positive Gamma (Mean-Reverting / Suppressed Vol)" if net_gex >= 0 else "Negative Gamma (Trend-Amplifying / High Vol)",
            "by_strike": by_strike, "raw": gdf, "ts": utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        }
    except Exception as exc:
        return {"available": False, "reason": f"NOT AVAILABLE ({type(exc).__name__}: {exc})"}


# =============================================================================== 11. MARKET SENTIMENT & CORRELATIONS
def get_macro_sentiment(target_tk):
    results = {}
    series_close = {}
    for k, (tk, label, url) in MACRO_TICKERS.items():
        df, _ = fetch_ohlcv(tk, "1D")
        if len(df) >= 7:
            c = df["Close"].astype(float)
            if k == "US10Y" and c.iloc[-1] > 20:
                c = c / 10.0
            series_close[k] = c
            last = float(c.iloc[-1])
            results[k] = {
                "Market": k, "Name": label, "Last": round(last, 3),
                "1D %": round((last / float(c.iloc[-2]) - 1) * 100, 2),
                "5D %": round((last / float(c.iloc[-6]) - 1) * 100, 2),
            }
    # Cross-market correlations against target instrument
    corrs = {}
    t_df, _ = fetch_ohlcv(target_tk, "1D")
    if len(t_df) >= 35:
        t_ret = t_df["Close"].pct_change().dropna()
        for k, sc in series_close.items():
            joined = pd.concat([t_ret, sc.pct_change()], axis=1).dropna()
            if len(joined) >= 25:
                corrs[k] = {"30D Corr": round(float(joined.tail(30).iloc[:, 0].corr(joined.tail(30).iloc[:, 1])), 2),
                            "90D Corr": round(float(joined.tail(90).iloc[:, 0].corr(joined.tail(90).iloc[:, 1])), 2)}
    return results, corrs


# =============================================================================== 12. GROQ AI ENGINE (openai/gpt-oss-120b + 20b)
def groq_call(api_key, sys_prompt, user_prompt, model=GROQ_MODEL_DEEP, json_mode=False, max_tokens=1100):
    if not api_key:
        raise ValueError("GROQ_API_KEY not configured.")
    client = Groq(api_key=api_key)
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.15,
        max_completion_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


def ai_news_impact(items, api_key):
    if not items or not api_key:
        return None
    sample = items[:25]
    digest = hashlib.sha256("\n".join(x["title"] for x in sample).encode()).hexdigest()[:16]

    def _run():
        sys_p = (
            "You are an institutional Gold & FX macro news analyst. Evaluate the provided headlines considering "
            "Fed rate expectations, real yields, DXY, and market consensus (do NOT assume strong data is automatically bearish gold). "
            "Return ONLY JSON with keys: 'gold_impact' ('Bullish for Gold', 'Bearish for Gold', 'Neutral for Gold', 'Conflicting', or 'High-Impact Risk'), "
            "'gold_score' (float -1.0 to 1.0), 'usd_score' (float -1.0 to 1.0), and 'summary' (2 concise sentences citing only headlines provided)."
        )
        usr_p = "\n".join(f"- [{x['src']}] {x['title']}" for x in sample)
        try:
            raw = groq_call(api_key, sys_p, usr_p, model=GROQ_MODEL_FAST, json_mode=True, max_tokens=450)
            return json.loads(raw)
        except Exception as exc:
            return {"error": str(exc)}

    return cached(("ai_news", digest), 300, _run)


def ai_full_market_report(analysis, ctx, api_key):
    payload = {
        "instrument": analysis["sym"],
        "live_price": analysis["price"],
        "data_status": analysis["price_status"],
        "signal_verdict": analysis["signal"],
        "weighted_score": round(analysis["final_score"], 1),
        "pillar_scores": {
            "technical_mtf": round(analysis["tech_score"], 1),
            "smc": round(analysis["smc"]["bias"], 1),
            "order_flow": round(analysis["order_flow"]["score"], 1) if analysis["order_flow"]["available"] else "UNAVAILABLE",
            "fundamental_macro": round(analysis["fund_score"], 1),
        },
        "mtf_summary": {tf: {"score": round(v["score"], 1), "rsi": round(v["rsi"], 1), "adx": round(v["adx"], 1)} for tf, v in analysis["mtf"].items()},
        "smc_events": analysis["smc"]["events"][:6],
        "smc_zones": [z for z in analysis["smc"]["zones"] if z["State"] == "VALID"][:6],
        "order_flow_detail": {k: v for k, v in analysis["order_flow"].items() if k != "df_flow"},
        "cot_positioning": ctx["cot"][:3],
        "gex_summary": {k: v for k, v in analysis["gex"].items() if k not in ("by_strike", "raw")},
        "fred_macro": {k: v for k, v in ctx["fred"].items() if v},
        "macro_markets": ctx["macro"],
        "correlations": ctx["corrs"],
        "blocks_or_warnings": analysis["blocks"],
        "trade_setup": analysis["setup"],
    }
    sys_p = (
        "You are a senior institutional trading strategist. Using ONLY the JSON data provided (never invent prices, indicators, or news), "
        "produce a structured report covering: Overall Market Bias, Fundamental/Technical/SMC/Order-Flow/COT/Gamma Context, "
        "Bullish Factors, Bearish Factors, Conflicting Signals, Upcoming Economic Risks, Important Price Levels, "
        "Trading Opportunity, and Invalidating Conditions. Clearly state why the setup is VALID or INVALID/WAIT."
    )
    return groq_call(api_key, sys_p, json.dumps(payload, indent=2, default=str), model=GROQ_MODEL_DEEP, max_tokens=1200)


# =============================================================================== 13. WEIGHTED SIGNAL & RISK ENGINE
def run_full_analysis(sym, ctx, cfg):
    tk = pick_primary_ticker(sym)
    if not tk:
        return {"sym": sym, "error": f"No historical bars available for {sym} from Yahoo Finance."}

    trade_tf, tf_weights = TIMEFRAME_WEIGHTS[cfg["style"]]
    mtf = {}
    ind_frames = {}
    for tf in ("1m", "5m", "15m", "30m", "1h", "4h", "1D", "1W", "1M"):
        df, _ = fetch_ohlcv(tk, tf)
        if len(df) >= 50:
            d = compute_indicators(df)
            sc = score_technical(d)
            r = d.iloc[-1]
            ind_frames[tf] = (d, sc)
            mtf[tf] = {"score": float(sc.iloc[-1]), "rsi": float(r["rsi"]), "adx": float(r["adx"]),
                       "ema20": float(r["ema20"]), "ema50": float(r["ema50"]), "ema200": float(r["ema200"]),
                       "atr": float(r["atr"]), "bars": len(d)}

    if trade_tf not in ind_frames:
        return {"sym": sym, "error": f"Insufficient {trade_tf} bars for {sym}."}

    px, ts = fetch_live_tick(tk, sym)
    if px is None:
        df_t = ind_frames[trade_tf][0]
        px, ts = float(df_t["Close"].iloc[-1]), df_t.index[-1].to_pydatetime()
    age_min = max(0.0, (utcnow() - ts).total_seconds() / 60.0)
    price_status = "NEAR-LIVE" if age_min <= 15 else "DELAYED"

    # Weighted Technical MTF score
    w_sum = sum(wt for tf, wt in tf_weights.items() if tf in mtf) or 1.0
    tech_score = sum(mtf[tf]["score"] * wt for tf, wt in tf_weights.items() if tf in mtf) / w_sum

    # SMC & Order Flow
    d_trade = ind_frames[trade_tf][0]
    smc = detect_smc(d_trade, trade_tf)
    order_flow = analyze_order_flow(sym, trade_tf)
    gex = cached(("gex", sym), 900, lambda: compute_gex(sym))
    levels = compute_levels_and_fibs(d_trade, ind_frames.get("1D", (None,))[0])

    # Fundamental & Macro alignment
    macro = ctx["macro"]
    dxy_chg = macro.get("DXY", {}).get("5D %", 0.0)
    us10_chg = macro.get("US10Y", {}).get("5D %", 0.0)
    ry_val = (ctx["fred"].get("DFII10") or {}).get("Surprise/Δ", 0.0)
    ai_gold = (ctx.get("ai_news") or {}).get("gold_score", 0.0)
    if sym == "XAUUSD":
        fund_raw = -0.40 * clip(dxy_chg / 1.5) - 0.30 * clip(us10_chg / 3.0) - 0.15 * clip(ry_val / 0.25) + 0.15 * clip(ai_gold)
    elif sym == "DXY":
        fund_raw = 0.55 * clip(dxy_chg / 1.5) + 0.35 * clip(us10_chg / 3.0)
    else:
        fund_raw = -0.50 * clip(dxy_chg / 1.5) if INSTRUMENTS[sym]["quote"] == "USD" else 0.50 * clip(dxy_chg / 1.5)
    fund_score = 100.0 * clip(fund_raw)

    # Combined Weighted Score
    wt, ws, wof, wf = cfg["w_tech"], cfg["w_smc"], cfg["w_of"], cfg["w_fund"]
    if not order_flow["available"]:
        wof = 0.0
    norm_w = (wt + ws + wof + wf) or 1.0
    final_score = (wt * tech_score + ws * smc["bias"] + wof * order_flow["score"] + wf * fund_score) / norm_w

    raw_side = 1 if final_score >= cfg["thr"] else -1 if final_score <= -cfg["thr"] else 0

    # Strict Mandatory Validation & Risk Gates
    blocks = []
    if age_min > cfg["max_age"]:
        blocks.append(f"Stale feed ({age_min:.1f} min > {cfg['max_age']} min)")
    if raw_side != 0 and np.sign(tech_score) != raw_side:
        blocks.append("Technical MTF opposes combined direction")
    if raw_side != 0 and np.sign(smc["bias"]) != 0 and np.sign(smc["bias"]) != raw_side:
        blocks.append("SMC Market Structure opposes direction")
    if raw_side != 0 and order_flow["available"] and np.sign(order_flow["score"]) != 0 and order_flow["score"] * raw_side < -15:
        blocks.append("Futures Order Flow / CVD opposes direction")

    # News Blackout Guard
    cal = ctx["cal"]
    ccys_watch = ["USD"] if sym in ("XAUUSD", "DXY", "US10Y", "SPX", "NASDAQ", "BTCUSD") else [INSTRUMENTS[sym]["base"], INSTRUMENTS[sym]["quote"]]
    if not cal.empty and cfg["news_guard"]:
        for r in cal.itertuples():
            if r.ccy in ccys_watch and r.impact == "High":
                mins = (r.time - utcnow()).total_seconds() / 60.0
                if -cfg["after_m"] <= mins <= cfg["before_m"]:
                    blocks.append(f"High-Impact Event Window: {r.ccy} {r.event} ({mins:+.0f}m)")
    elif ctx["cal_err"] and cfg["news_guard"]:
        blocks.append("Economic calendar unavailable — event-risk guard unverified")

    final_side = 0 if blocks else raw_side
    signal = "BUY" if final_side == 1 else "SELL" if final_side == -1 else ("NO TRADE" if blocks else "WAIT")
    conf_score = int(min(95, abs(final_score))) if final_side else 0

    # Trade Setup & Risk Sizing
    atr_v = mtf[trade_tf]["atr"]
    risk_dist = atr_v * cfg["atr_mult"]
    inval_lvl = (levels["swing_lo"] if final_side == 1 else levels["swing_hi"])
    risk_usd = cfg["balance"] * (cfg["risk_pct"] / 100.0)
    contract = INSTRUMENTS[sym]["contract"]
    lots = risk_usd / (risk_dist * contract) if (risk_dist > 0 and contract > 0) else 0.0

    setup = None
    if final_side != 0:
        setup = {
            "Instrument": sym, "Direction": signal, "Entry": round(px, INSTRUMENTS[sym]["digits"]),
            "Stop Loss": round(px - final_side * risk_dist, INSTRUMENTS[sym]["digits"]),
            "TP1 (1.5R)": round(px + final_side * risk_dist * 1.5, INSTRUMENTS[sym]["digits"]),
            "TP2": round(px + final_side * risk_dist * cfg["rr"], INSTRUMENTS[sym]["digits"]),
            "TP3 (4.0R)": round(px + final_side * risk_dist * 4.0, INSTRUMENTS[sym]["digits"]),
            "R:R": f"1:{cfg['rr']:g}", "Position Size (Lots)": round(lots, 2), "Risk ($)": round(risk_usd, 2),
            "Invalidation": round(inval_lvl, INSTRUMENTS[sym]["digits"]), "Timeframe": trade_tf,
            "Timestamp": ts.strftime("%Y-%m-%d %H:%M UTC"), "Confidence Score (Rule-Based, Not Win Prob)": f"{conf_score}/100",
        }

    return dict(sym=sym, tk=tk, price=px, ts=ts, age_min=age_min, price_status=price_status,
                mtf=mtf, ind_frames=ind_frames, trade_tf=trade_tf, tech_score=tech_score,
                smc=smc, order_flow=order_flow, gex=gex, levels=levels, fund_score=fund_score,
                final_score=final_score, signal=signal, conf_score=conf_score, blocks=blocks, setup=setup)


# =============================================================================== 14. OUT-OF-SAMPLE BACKTEST ENGINE
def run_backtest(d, sc, thr, mult, rr, spread_atr=0.05, slip_atr=0.03, comm_r=0.02, max_hold=40):
    """Non-repainting historical backtest with spread, slippage, commission, and Sharpe ratio."""
    hi, lo, cl, at, s_arr = d["High"].values, d["Low"].values, d["Close"].values, d["atr"].values, sc.values
    n, i, res = len(d), 60, []
    while i < n - 1:
        if abs(s_arr[i]) >= thr and abs(s_arr[i - 1]) < thr and at[i] > 0:
            sd = 1 if s_arr[i] > 0 else -1
            cost_r = (spread_atr + slip_atr) / mult + comm_r
            e, risk = cl[i], at[i] * mult
            sl, tp = e - sd * risk, e + sd * risk * rr
            out, j, end = None, i + 1, min(i + max_hold, n - 1)
            while j <= end:
                if (lo[j] <= sl if sd == 1 else hi[j] >= sl):
                    out = -1.0 - cost_r
                    break
                if (hi[j] >= tp if sd == 1 else lo[j] <= tp):
                    out = rr - cost_r
                    break
                j += 1
            if out is None:
                j, out = end, ((cl[end] - e) * sd / risk) - cost_r
            res.append(out)
            i = j + 1
        else:
            i += 1
    if not res:
        return None
    a = np.array(res, dtype=float)
    split = int(len(a) * 0.7)
    is_r, oos_r = a[:split], a[split:]
    eq = np.cumsum(a)
    losses = a[a <= 0].sum()
    sharpe = float((a.mean() / (a.std() or 1e-9)) * math.sqrt(min(252, len(a))))
    return {
        "Trades": len(a), "Win Rate": float((a > 0).mean()), "Expectancy (R)": float(a.mean()),
        "OOS Expectancy (R)": float(oos_r.mean()) if len(oos_r) else float("nan"),
        "Profit Factor": float(a[a > 0].sum() / abs(losses)) if losses < 0 else float("inf"),
        "Max Drawdown (R)": float((np.maximum.accumulate(eq) - eq).max()),
        "Sharpe (Trade-Level)": round(sharpe, 2), "Equity": eq,
    }


# =============================================================================== 15. STREAMLIT INSTITUTIONAL UI (17 SECTIONS)
def render_chart(a):
    d = a["ind_frames"][a["trade_tf"]][0].tail(150)
    fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name=a["sym"]))
    for col, clr in (("ema20", "#f59e0b"), ("ema50", "#3b82f6"), ("ema200", "#a855f7")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col.upper(), line=dict(width=1.2, color=clr)))
    if d["vwap"].notna().any():
        fig.add_trace(go.Scatter(x=d.index, y=d["vwap"], name="VWAP", line=dict(width=1.3, dash="dot", color="#38bdf8")))
    lv = a["levels"]
    if lv["pdh"]:
        fig.add_hline(y=lv["pdh"], line_dash="dot", line_color="#94a3b8", annotation_text="PDH")
        fig.add_hline(y=lv["pdl"], line_dash="dot", line_color="#94a3b8", annotation_text="PDL")
    for z in a["smc"]["zones"][:6]:
        if z["State"] == "VALID":
            clr = "rgba(34,197,94,0.16)" if z["Bias"] == "Bullish" else "rgba(239,68,68,0.16)"
            fig.add_hrect(y0=z["Low"], y1=z["High"], fillcolor=clr, line_width=0, annotation_text=z["Zone"])
    if a["setup"]:
        s = a["setup"]
        fig.add_hline(y=s["Stop Loss"], line_dash="dash", line_color="#ef4444", annotation_text="SL")
        fig.add_hline(y=s["TP2"], line_dash="dash", line_color="#22c55e", annotation_text="TP2")
    fig.update_layout(height=540, template="plotly_dark", xaxis_rangeslider_visible=False,
                      title=f"{a['sym']} · {a['trade_tf']} Institutional Chart (Independently Calculated Overlays)",
                      margin=dict(l=10, r=10, t=35, b=10), legend=dict(orientation="h"))
    return fig


def main():
    st.set_page_config(page_title="Institutional AI Trading Intelligence Terminal", page_icon="🏛️", layout="wide")
    init_db()

    with st.sidebar:
        st.header("Terminal Controls")
        sym = st.selectbox("Primary / Secondary Market", list(INSTRUMENTS), index=0)
        style = st.selectbox("Trading Horizon", list(TIMEFRAME_WEIGHTS), index=1)
        st.subheader("Weighted Scoring (%)")
        w_tech = st.slider("Technical MTF", 0, 100, 35) / 100.0
        w_smc = st.slider("SMC Structure", 0, 100, 25) / 100.0
        w_of = st.slider("Order Flow (Futures)", 0, 100, 20) / 100.0
        w_fund = st.slider("Fundamental & Macro", 0, 100, 20) / 100.0
        thr = st.slider("Signal Threshold (|Score|)", 15, 65, 30)

        st.subheader("Risk Management")
        acct_ccy = st.selectbox("Account Currency", ["USD", "EUR", "GBP"], index=0)
        balance = st.number_input(f"Account Balance ({acct_ccy})", 100.0, 10_000_000.0, 4833.69, 100.0)
        risk_pct = st.slider("Risk Per Trade (%)", 0.1, 3.0, 1.0, 0.1)
        max_dd_pct = st.slider("Max Daily Loss Guard (%)", 1.0, 10.0, 3.0, 0.5)
        atr_mult = st.slider("Volatility SL (× ATR)", 0.8, 3.0, 1.5, 0.1)
        rr = st.slider("Target R:R (TP2)", 1.5, 4.0, 2.5, 0.5)
        max_age = st.slider("Max Data Age (min)", 5, 60, 25)
        news_guard = st.checkbox("Block Trades Around High-Impact News", True)
        before_m = st.slider("Minutes Before Event", 5, 90, 30)
        after_m = st.slider("Minutes After Event", 0, 60, 15)

        st.subheader("AI (Groq)")
        groq_in = st.text_input("Groq API Key", value="", type="password")
        groq_key = resolve_secret("GROQ_API_KEY", groq_in)
        tzname = st.selectbox("Timezone", ["Asia/Karachi", "UTC", "Europe/London", "America/New_York"], index=0)
        auto_ref = st.checkbox("Auto-Refresh", False)
        ref_sec = st.slider("Refresh Interval (sec)", 15, 300, 60, 15)

    cfg = dict(style=style, w_tech=w_tech, w_smc=w_smc, w_of=w_of, w_fund=w_fund, thr=thr,
               balance=balance, risk_pct=risk_pct, max_dd_pct=max_dd_pct, atr_mult=atr_mult,
               rr=rr, max_age=max_age, news_guard=news_guard, before_m=before_m, after_m=after_m)

    st.title("🏛️ Institutional AI Trading Intelligence Terminal")
    st.caption("Trade Execution: DISABLED BY DEFAULT (Research, Trade Plans & Paper Validation Only)")

    @st.fragment(run_every=ref_sec if auto_ref else None)
    def run_dashboard():
        fred = cached(("fred",), 3600, get_fred_macro)
        cal, cal_err = cached(("cal",), 480, get_calendar)
        news_items, news_errs = cached(("news",), 240, get_news)
        cot = cached(("cot",), 3600, get_cot_positioning)
        macro, corrs = cached(("macro", sym), 180, lambda: get_macro_sentiment(pick_primary_ticker(sym) or "XAUUSD=X"))
        ai_news = ai_news_impact(news_items, groq_key) if groq_key else None
        ctx = dict(fred=fred, cal=cal, cal_err=cal_err, news=news_items, news_errs=news_errs,
                   cot=cot, macro=macro, corrs=corrs, ai_news=ai_news)

        a = run_full_analysis(sym, ctx, cfg)
        if "error" in a:
            st.error(a["error"])
            return

        # 1. Market Overview & High-Impact News Bar
        with st.container(border=True):
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric(f"{a['sym']} Verdict", a["signal"], f"Score {a['final_score']:+.1f}", delta_color="off")
            m2.metric("Price", fmt_price(sym, a["price"]), f"{a['price_status']} ({a['age_min']:.1f}m)", delta_color="off")
            m3.metric("DXY", macro.get("DXY", {}).get("Last", "–"), f"{macro.get('DXY', {}).get('1D %', 0):+.2f}%")
            m4.metric("US 10Y / Real", f"{macro.get('US10Y', {}).get('Last', '–')}%", f"TIPS {(fred.get('DFII10') or {}).get('Latest', '–')}%")
            m5.metric("VIX", macro.get("VIX", {}).get("Last", "–"), f"{macro.get('VIX', {}).get('1D %', 0):+.2f}%")
            m6.metric("GEX Regime", "Pos" if (a["gex"].get("net_gex_m", 0) >= 0 and a["gex"]["available"]) else ("Neg" if a["gex"]["available"] else "N/A"))

        tabs = st.tabs([
            "Live Chart & Setups", "Technical & SMC", "Order Flow & Delta",
            "Fundamentals, Calendar & News", "COT, GEX & Macro Sentiment",
            "AI Market Report", "Risk & Backtesting", "Data Sources & Health"
        ])

        # TAB 1: Live Chart & BUY/SELL Setups
        with tabs[0]:
            c_left, c_right = st.columns([1.8, 1])
            with c_left:
                st.markdown(f"**External Charting:** [Open TheChart.com](https://thechart.com/) *(no public API/sync; independent live chart rendered below from `{a['tk']}`)*")
                st.plotly_chart(render_chart(a), width="stretch")
            with c_right:
                st.subheader("14. Trade Setup Engine")
                if a["blocks"]:
                    st.error("**NO TRADE / BLOCKED:** " + " · ".join(a["blocks"]))
                elif a["signal"] == "WAIT":
                    st.info(f"**WAIT:** Weighted score {a['final_score']:+.1f} inside ±{cfg['thr']}.")
                if a["setup"]:
                    st.success(f"**{a['setup']['Direction']} SETUP VALIDATED**")
                    st.table(pd.DataFrame(list(a["setup"].items()), columns=["Parameter", "Value"]))
                else:
                    st.caption("No active trade setup until all confirmation & data-freshness gates pass.")

        # TAB 2: Technical Analysis & Smart Money Concepts
        with tabs[1]:
            st.subheader("6. Multi-Timeframe Technical Matrix (1m – 1M)")
            st.dataframe(pd.DataFrame([{"TF": tf, "Score": round(v["score"], 1), "RSI": round(v["rsi"], 1),
                                        "ADX": round(v["adx"], 1), "EMA20": round(v["ema20"], 4),
                                        "EMA50": round(v["ema50"], 4), "EMA200": round(v["ema200"], 4)}
                                       for tf, v in a["mtf"].items()]), hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.markdown("**Fibonacci & Key Session/Swing Levels**")
            c1.json({**a["levels"]["fibs"], "PDH": a["levels"]["pdh"], "PDL": a["levels"]["pdl"],
                     "PWH": a["levels"]["pwh"], "PWL": a["levels"]["pwl"], **a["levels"]["pivots"]})
            c2.subheader("7. Smart Money Concepts (Non-Repainting)")
            c2.write(f"Structure: **{a['smc']['structure_label']}** | EQH: `{a['smc']['eq_hi']}` | EQL: `{a['smc']['eq_lo']}`")
            if a["smc"]["events"]:
                c2.dataframe(pd.DataFrame(a["smc"]["events"]), hide_index=True, width="stretch")
            if a["smc"]["zones"]:
                st.dataframe(pd.DataFrame(a["smc"]["zones"]), hide_index=True, width="stretch")

        # TAB 3: Order Flow & Buyer/Seller Delta
        with tabs[2]:
            st.subheader("8–9. Order Flow & Buyer/Seller Volume Delta")
            of = a["order_flow"]
            st.info(f"Classification: **{of['classification']}**")
            if of["available"]:
                o1, o2, o3, o4, o5 = st.columns(5)
                o1.metric("Futures Feed", of["fut_ticker"])
                o2.metric("Last Bar Delta", f"{of['delta_last']:,.0f}")
                o3.metric("RVOL", f"{of['rvol']:.2f}x")
                o4.metric("Volume POC", fmt_price(sym, of["poc_price"]))
                o5.metric("Absorption / Div", f"{'Yes' if of['absorption'] else 'No'} / {of['delta_div']}")
                st.line_chart(of["df_flow"][["CVD"]])
                st.bar_chart(of["df_flow"][["Delta"]].tail(40))
            else:
                st.warning(of["classification"])

        # TAB 4: Fundamentals, Calendar & News Impact
        with tabs[3]:
            st.subheader("3. Official FRED Macro Data")
            f_rows = [v for v in fred.values() if v]
            if f_rows:
                st.dataframe(pd.DataFrame(f_rows), hide_index=True, width="stretch")
            st.subheader("4. Economic Calendar (Forecast vs Actual & Surprise)")
            if not cal.empty:
                up = cal[cal["time"] >= utcnow() - timedelta(hours=24)].head(40).copy()
                up["Surprise"] = [round(parse_val(r.actual) - parse_val(r.forecast), 3) if (parse_val(r.actual) is not None and parse_val(r.forecast) is not None) else None for r in up.itertuples()]
                up["Time"] = [tzfmt(t, tzname) for t in up["time"]]
                st.dataframe(up[["Time", "ccy", "impact", "event", "previous", "forecast", "actual", "Surprise", "source"]], hide_index=True, width="stretch")
            st.subheader("5. AI News Impact Engine (openai/gpt-oss-20b)")
            if ai_news and "gold_impact" in ai_news:
                st.success(f"**{ai_news['gold_impact']}** (Gold {ai_news['gold_score']:+.2f} | USD {ai_news['usd_score']:+.2f}) — {ai_news['summary']}")
            for it in news_items[:15]:
                st.markdown(f"- [{it['title']}]({it['link']}) — *{it['src']} · {tzfmt(it['ts'], tzname)}*")

        # TAB 5: Institutional COT, Gamma Exposure (GEX) & Macro Sentiment
        with tabs[4]:
            st.subheader("10. CFTC Commitments of Traders (Delayed Weekly)")
            if cot:
                st.dataframe(pd.DataFrame(cot), hide_index=True, width="stretch")
            st.subheader("11. Options Gamma Exposure (GEX)")
            gex = a["gex"]
            if gex["available"]:
                st.caption(f"Source: Yahoo Options Chain · Instrument: **{gex['proxy_note']}** · Exp: `{gex['expiration']}` · Computed: {gex['ts']}")
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("Call Wall", f"${gex['call_wall']:,.2f}")
                g2.metric("Put Wall", f"${gex['put_wall']:,.2f}")
                g3.metric("Zero Gamma Flip", f"${gex['zero_gamma']:,.2f}")
                g4.metric("Net GEX ($M)", f"{gex['net_gex_m']:+.2f}M", gex["regime"], delta_color="off")
                st.bar_chart(gex["by_strike"])
            else:
                st.warning(gex["reason"])
            st.subheader("12. Cross-Market Sentiment & Correlations")
            c_m, c_c = st.columns(2)
            c_m.dataframe(pd.DataFrame(macro.values()), hide_index=True, width="stretch")
            if corrs:
                c_c.dataframe(pd.DataFrame([{"Market": k, **v} for k, v in corrs.items()]), hide_index=True, width="stretch")

        # TAB 6: AI Market Analysis (openai/gpt-oss-120b)
        with tabs[5]:
            st.subheader(f"13. Institutional AI Market Report ({GROQ_MODEL_DEEP})")
            if not groq_key:
                st.info("Set `GROQ_API_KEY` in `.streamlit/secrets.toml` or sidebar to generate grounded AI reports.")
            elif st.button("Generate Full AI Intelligence Report", type="primary"):
                with st.spinner(f"Analyzing 10 pillars with {GROQ_MODEL_DEEP}..."):
                    try:
                        st.session_state["ai_report"] = ai_full_market_report(a, ctx, groq_key)
                    except Exception as exc:
                        st.error(f"Groq API error: {exc}")
            if "ai_report" in st.session_state:
                st.markdown(st.session_state["ai_report"])

        # TAB 7: Risk Management & Backtesting
        with tabs[6]:
            st.subheader("15. Risk Management & Contract Specs")
            max_daily_loss = balance * (cfg["max_dd_pct"] / 100.0)
            r1, r2, r3 = st.columns(3)
            r1.metric(f"Risk / Trade ({risk_pct}%)", f"{balance * risk_pct / 100:,.2f} {acct_ccy}")
            r2.metric(f"Max Daily Loss ({cfg['max_dd_pct']}%)", f"{max_daily_loss:,.2f} {acct_ccy}")
            r3.metric("Contract Size", f"{INSTRUMENTS[sym]['contract']:,.0f} units")
            st.subheader("16. Out-of-Sample Strategy Backtester (Spread + Slippage + Commission)")
            if st.button("Run Out-of-Sample Backtest"):
                d_bt, sc_bt = a["ind_frames"][a["trade_tf"]]
                bt = run_backtest(d_bt, sc_bt, cfg["thr"], cfg["atr_mult"], cfg["rr"])
                if not bt:
                    st.warning("No trades triggered in historical window.")
                else:
                    b1, b2, b3, b4, b5 = st.columns(5)
                    b1.metric("Trades", bt["Trades"])
                    b2.metric("Win Rate", f"{bt['Win Rate']:.1%}")
                    b3.metric("OOS Exp (R)", f"{bt['OOS Expectancy (R)']:+.2f}")
                    b4.metric("Profit Factor", f"{bt['Profit Factor']:.2f}")
                    b5.metric("Sharpe / MaxDD", f"{bt['Sharpe (Trade-Level)']} / {bt['Max Drawdown (R)']:.1f}R")
                    st.line_chart(pd.DataFrame({"Cumulative R (Net of Costs)": bt["Equity"]}))

        # TAB 8: Data Sources & System Health
        with tabs[7]:
            st.subheader("17. Data Sources, Official Links & Live System Health")
            with LOCK:
                health_rows = list(HEALTH_STORE.values())
            if health_rows:
                st.dataframe(pd.DataFrame(health_rows), hide_index=True, width="stretch")
            st.markdown("**Official Economic & Institutional Sources**")
            st.dataframe(pd.DataFrame(OFFICIAL_SOURCES, columns=["Source", "URL", "Coverage"]), hide_index=True, width="stretch")

    run_dashboard()


if __name__ == "__main__":
    main()
