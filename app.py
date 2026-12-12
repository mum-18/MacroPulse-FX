"""
Live Trading Terminal - single file.   Run:  streamlit run app.py

DATA HONESTY
  * Binance instruments: real exchange trades over WebSocket, each with the real aggressor side
    (buyer or seller). Per-second updates. Delta / CVD / footprint come from these real trades.
  * Yahoo instruments (DXY, US10Y, VIX, SPX, NASDAQ): polled and delayed. No order flow.
Sections: 1 data feed + helpers | 2 analysis engines | 3 Streamlit UI
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

try:
    import websocket  # websocket-client
except Exception:  # pragma: no cover
    websocket = None

REST_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision", "https://api1.binance.com"]
WS_HOSTS = ["wss://stream.binance.com:9443", "wss://data-stream.binance.vision"]

INSTRUMENTS = {
    "XAUUSD": dict(name="Gold / USD", src="binance", sym="PAXGUSDT", digits=2, fp_bin=1.0, unit="oz", lot=100,
                   note="Live ticks come from PAXG/USDT on Binance (a token backed 1:1 by physical gold). "
                        "It follows spot gold closely but can differ from your broker's XAUUSD by a few dollars. "
                        "Always confirm your broker's price before entering."),
    "BTCUSD": dict(name="Bitcoin / USD", src="binance", sym="BTCUSDT", digits=2, fp_bin=10.0, unit="BTC", lot=1,
                   note="BTC/USDT on Binance, real trades."),
    "ETHUSD": dict(name="Ethereum / USD", src="binance", sym="ETHUSDT", digits=2, fp_bin=1.0, unit="ETH", lot=1,
                   note="ETH/USDT on Binance, real trades."),
    "EURUSD": dict(name="Euro / USD", src="binance", sym="EURUSDT", digits=5, fp_bin=0.0005, unit="EUR", lot=100000,
                   note="EUR/USDT on Binance. A crypto-market proxy for EURUSD with thin volume; treat as a guide only."),
    "GBPUSD": dict(name="Pound / USD", src="binance", sym="GBPUSDT", digits=5, fp_bin=0.0005, unit="GBP", lot=100000,
                   note="GBP/USDT on Binance. A crypto-market proxy for GBPUSD with thin volume; treat as a guide only."),
    "DXY": dict(name="US Dollar Index", src="yf", tk="DX-Y.NYB", digits=3, note="Yahoo Finance, polled and delayed. No order flow."),
    "US10Y": dict(name="US 10Y Yield", src="yf", tk="^TNX", digits=3, note="Yahoo Finance, polled and delayed. No order flow."),
    "VIX": dict(name="VIX", src="yf", tk="^VIX", digits=2, note="Yahoo Finance, polled and delayed. No order flow."),
    "SPX": dict(name="S&P 500", src="yf", tk="^GSPC", digits=2, note="Yahoo Finance, polled and delayed. No order flow."),
    "NASDAQ": dict(name="NASDAQ Comp.", src="yf", tk="^IXIC", digits=2, note="Yahoo Finance, polled and delayed. No order flow."),
}

TFS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
YF_MAP = {"1m": ("1m", "2d"), "5m": ("5m", "5d"), "15m": ("15m", "5d"), "30m": ("30m", "1mo"),
          "1h": ("60m", "3mo"), "4h": ("60m", "6mo"), "1d": ("1d", "2y"), "1w": ("1wk", "5y")}

MACRO = {"DXY": "DX-Y.NYB", "US10Y": "^TNX", "VIX": "^VIX", "GC=F": "GC=F", "SPX": "^GSPC"}


# ----------------------------------------------------------------------------- helpers
_cache: dict = {}


def cached(key, ttl, fn):
    """TTL cache. Returns stale data if the refresh fails; raises only if nothing cached."""
    now = time.time()
    e = _cache.get(key)
    if e and now - e[0] < ttl:
        return e[1]
    try:
        v = fn()
        _cache[key] = (now, v)
        return v
    except Exception:
        if e:
            return e[1]
        raise


def http_get(path, params=None, timeout=6):
    err = None
    for h in REST_HOSTS:
        try:
            r = requests.get(h + path, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as ex:  # try next host
            err = ex
    raise RuntimeError(f"All Binance REST hosts failed: {err}")


def fetch_klines(symbol, tf, limit=500):
    raw = http_get("/api/v3/klines", {"symbol": symbol, "interval": tf, "limit": limit})
    d = pd.DataFrame(raw, columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "x"])
    d["time"] = pd.to_datetime(d["t"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "tb"):
        d[c] = d[c].astype(float)
    d["delta"] = 2 * d["tb"] - d["volume"]  # real taker-buy minus taker-sell volume
    return d[["time", "open", "high", "low", "close", "volume", "delta"]].reset_index(drop=True)


def fetch_yf(ticker, tf):
    import yfinance as yf
    interval, period = YF_MAP[tf]
    h = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if h is None or h.empty:
        raise RuntimeError("Yahoo returned no data")
    h = h.reset_index()
    tcol = h.columns[0]
    h["time"] = pd.to_datetime(h[tcol], utc=True)
    h = h.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    h = h[["time", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    if tf == "4h":
        h = h.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                    "volume": "sum"}).dropna().reset_index()
    h["delta"] = np.nan
    return h.reset_index(drop=True)


def get_candles(inst, tf, limit=500):
    if inst["src"] == "binance":
        return cached(f"k:{inst['sym']}:{tf}", 3, lambda: fetch_klines(inst["sym"], tf, limit))
    return cached(f"y:{inst['tk']}:{tf}", 20, lambda: fetch_yf(inst["tk"], tf))


def apply_live(d, price, tf_sec, now=None):
    """Move the forming candle with the live price (and open a new one if its time has passed)."""
    if price is None or d.empty:
        return d
    d = d.copy()
    now = now or time.time()
    last_open = d["time"].iloc[-1].timestamp()
    if now >= last_open + tf_sec and tf_sec < 2_000_000:
        t = pd.to_datetime(int(now // tf_sec * tf_sec), unit="s", utc=True)
        row = dict(time=t, open=d["close"].iloc[-1], high=price, low=price, close=price, volume=0.0,
                   delta=0.0 if d["delta"].notna().any() else np.nan)
        d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
    else:
        i = d.index[-1]
        d.loc[i, "close"] = price
        d.loc[i, "high"] = max(d.loc[i, "high"], price)
        d.loc[i, "low"] = min(d.loc[i, "low"], price)
    return d


def day_change(inst):
    """(pct change, label). Binance: rolling 24h. Yahoo: vs previous close."""
    if inst["src"] == "binance":
        j = cached(f"24h:{inst['sym']}", 10, lambda: http_get("/api/v3/ticker/24hr", {"symbol": inst["sym"]}))
        return float(j["priceChangePercent"]), "24h"
    q = macro_quote(inst["tk"])
    return q["chg"], "vs prev close"


def macro_quote(tk):
    def f():
        import yfinance as yf
        fi = yf.Ticker(tk).fast_info
        last, prev = float(fi["last_price"]), float(fi["previous_close"])
        return dict(last=last, prev=prev, chg=(last / prev - 1) * 100, ts=time.time())
    return cached(f"mq:{tk}", 60, f)


def macro_snapshot():
    out = {}
    for k, tk in MACRO.items():
        try:
            out[k] = macro_quote(tk)
        except Exception:
            out[k] = None
    return out


def calendar_events():
    """Free weekly calendar feed. Returns list of USD high-impact events with minutes-until."""
    def f():
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=6)
        r.raise_for_status()
        return r.json()
    raw = cached("cal", 600, f)
    now = datetime.now(timezone.utc)
    ev = []
    for e in raw:
        if e.get("country") != "USD" or e.get("impact") != "High":
            continue
        try:
            t = datetime.fromisoformat(e["date"]).astimezone(timezone.utc)
        except Exception:
            continue
        ev.append(dict(title=e.get("title", ""), time=t, mins=(t - now).total_seconds() / 60,
                       forecast=e.get("forecast", ""), previous=e.get("previous", "")))
    ev.sort(key=lambda x: x["time"])
    return ev


def session_info(now=None):
    now = now or datetime.now(timezone.utc)
    h = now.hour + now.minute / 60
    active = []
    if h >= 23 or h < 8:
        active.append("Asia")
    if 7 <= h < 16:
        active.append("London")
    if 12 <= h < 21:
        active.append("New York")
    if not active:
        active = ["Quiet"]
    tip = "Best liquidity for gold and FX (London + New York overlap)." if set(["London", "New York"]) <= set(active) \
        else "Thinner liquidity. Moves can be choppy; be selective." if active in (["Asia"], ["Quiet"]) \
        else "Good liquidity."
    return " + ".join(active), tip


# ----------------------------------------------------------------------------- live feed
class Feed:
    """Persistent background worker: Binance WebSocket with auto-reconnect and a REST fallback."""

    def __init__(self, symbols, autostart=True):
        self.symbols = list(symbols)
        self.trades = {s: deque(maxlen=80000) for s in self.symbols}  # (ts, price, qty, side +1/-1)
        self.quote = {s: {} for s in self.symbols}
        self.last = {s: None for s in self.symbols}  # (ts, price, source)
        self.lock = threading.Lock()
        self.status = dict(ws="starting", host="-", msgs=0, last_msg=0.0, err="", reconnects=0, rest_polls=0)
        if autostart:
            threading.Thread(target=self._ws_loop, daemon=True).start()
            threading.Thread(target=self._poll_loop, daemon=True).start()
            threading.Thread(target=self._seed, daemon=True).start()

    # --- ingestion
    def _on_msg(self, raw):
        try:
            j = json.loads(raw)
            d = j.get("data", j)
            s = d.get("s")
            if s not in self.trades:
                return
            now = time.time()
            if d.get("e") == "aggTrade":
                price, qty = float(d["p"]), float(d["q"])
                side = -1 if d["m"] else 1  # buyer is maker => seller was the aggressor
                with self.lock:
                    self.trades[s].append((d["T"] / 1000, price, qty, side))
                    self.last[s] = (d["T"] / 1000, price, "ws")
            elif "b" in d and "a" in d:
                self.quote[s] = dict(bid=float(d["b"]), ask=float(d["a"]), bq=float(d["B"]), aq=float(d["A"]), ts=now)
            self.status["msgs"] += 1
            self.status["last_msg"] = now
        except Exception:
            pass

    def _ws_loop(self):
        if websocket is None:
            self.status["ws"] = "websocket-client not installed"
            return
        i = 0
        streams = "/".join(f"{s.lower()}@aggTrade/{s.lower()}@bookTicker" for s in self.symbols)
        while True:
            host = WS_HOSTS[i % len(WS_HOSTS)]
            i += 1
            st = self.status

            def on_open(ws, host=host):
                st.update(ws="connected", host=host, err="")

            def on_error(ws, e):
                st["err"] = str(e)[:160]

            def on_close(ws, c, m):
                st["ws"] = "disconnected"

            app = websocket.WebSocketApp(f"{host}/stream?streams={streams}", on_open=on_open,
                                         on_message=lambda ws, m: self._on_msg(m), on_error=on_error, on_close=on_close)
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as ex:
                st["err"] = str(ex)[:160]
            st["ws"] = "reconnecting"
            st["reconnects"] += 1
            time.sleep(min(30, 2 + st["reconnects"]))

    def _poll_loop(self):
        """REST fallback: only active while the WebSocket is silent for more than 5 seconds."""
        while True:
            time.sleep(1)
            if time.time() - self.status["last_msg"] < 5:
                continue
            try:
                arr = http_get("/api/v3/ticker/price", {"symbols": json.dumps(self.symbols, separators=(",", ":"))})
                now = time.time()
                with self.lock:
                    for r in arr:
                        self.last[r["symbol"]] = (now, float(r["price"]), "rest")
                self.status["rest_polls"] += 1
            except Exception as ex:
                self.status["err"] = str(ex)[:160]

    def _seed(self):
        """Back-fill recent trades so the footprint is not empty at start-up."""
        for s in self.symbols:
            try:
                arr = http_get("/api/v3/aggTrades", {"symbol": s, "limit": 1000})
                rows = [(a["T"] / 1000, float(a["p"]), float(a["q"]), -1 if a["m"] else 1) for a in arr]
                with self.lock:
                    old = list(self.trades[s])
                    first = old[0][0] if old else 1e18
                    seed = [r for r in rows if r[0] < first]
                    self.trades[s].extendleft(reversed(seed))
            except Exception:
                pass

    # --- reads
    def price(self, s):
        with self.lock:
            return self.last.get(s)

    def since(self, s, seconds):
        cut = time.time() - seconds
        out = []
        with self.lock:
            for t in reversed(self.trades[s]):
                if t[0] < cut:
                    break
                out.append(t)
        out.reverse()
        return out

    def tape(self, s, n=14):
        with self.lock:
            return list(self.trades[s])[-n:][::-1]

    def all_trades(self, s):
        with self.lock:
            return list(self.trades[s])

    def flow_window(self, s, seconds):
        tr = self.since(s, seconds)
        buy = sum(t[2] for t in tr if t[3] > 0)
        sell = sum(t[2] for t in tr if t[3] < 0)
        tot = buy + sell
        return dict(buy=buy, sell=sell, delta=buy - sell, ratio=(buy - sell) / tot if tot else 0.0, n=len(tr))


# ----------------------------------------------------------------------------- analysis
def indicators(df):
    d = df.copy()
    c = d["close"]
    for n in (9, 20, 50, 200):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    ch = c.diff()
    up = ch.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    pc = c.shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    tp = (d["high"] + d["low"] + c) / 3
    day = d["time"].dt.floor("D")
    vv = d["volume"].replace(0, np.nan)
    d["vwap"] = (tp * d["volume"]).groupby(day).cumsum() / vv.groupby(day).cumsum()
    d["cvd"] = d["delta"].fillna(0).cumsum()
    return d


def find_swings(d, n=3):
    hi, lo = d["high"].values, d["low"].values
    sh, sl = [], []
    for i in range(n, len(d) - n):  # only confirmed pivots -> never repaints
        w = hi[i - n:i + n + 1]
        if hi[i] == w.max() and int(np.argmax(w)) == n:
            sh.append((i, float(hi[i])))
        w = lo[i - n:i + n + 1]
        if lo[i] == w.min() and int(np.argmin(w)) == n:
            sl.append((i, float(lo[i])))
    return sh, sl


def label_swings(sh, sl):
    out = []
    for lst, kind in ((sh, "H"), (sl, "L")):
        for k, (i, p) in enumerate(lst):
            if k == 0:
                continue
            up = p > lst[k - 1][1]
            out.append((i, p, ("HH" if up else "LH") if kind == "H" else ("HL" if up else "LL"), kind))
    return sorted(out)


def _first_break(closes, level, idx, up):
    seg = closes[idx + 1:]
    hit = np.where(seg > level)[0] if up else np.where(seg < level)[0]
    return int(idx + 1 + hit[0]) if len(hit) else None


def market_structure(d, sh, sl):
    res = dict(trend="range", event=None, bars_ago=None, break_idx=None, level=None, origin=None)
    if len(sh) >= 2 and len(sl) >= 2:
        hh, hl = sh[-1][1] > sh[-2][1], sl[-1][1] > sl[-2][1]
        res["trend"] = "bull" if hh and hl else "bear" if (not hh and not hl) else "range"
    closes = d["close"].values
    cands = []
    if sh:
        b = _first_break(closes, sh[-1][1], sh[-1][0], True)
        if b is not None:
            cands.append((b, "up", sh[-1]))
    if sl:
        b = _first_break(closes, sl[-1][1], sl[-1][0], False)
        if b is not None:
            cands.append((b, "down", sl[-1]))
    if cands:
        b, way, (oi, lv) = max(cands)
        kind = ("BOS" if res["trend"] != "bear" else "CHoCH") if way == "up" else ("BOS" if res["trend"] != "bull" else "CHoCH")
        res.update(event=f"{kind} {'up' if way == 'up' else 'down'}", bars_ago=len(d) - 1 - b, break_idx=b, level=lv, origin=oi)
    return res


def find_fvgs(d, atr, keep=4):
    h, l, c = d["high"].values, d["low"].values, d["close"].values
    bulls, bears = [], []
    for i in range(2, len(d)):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) > 0.1 * atr:
            if not (l[i + 1:] <= h[i - 2]).any():  # unfilled
                bulls.append((i - 2, float(h[i - 2]), float(l[i])))
        if h[i] < l[i - 2] and (l[i - 2] - h[i]) > 0.1 * atr:
            if not (h[i + 1:] >= l[i - 2]).any():
                bears.append((i - 2, float(h[i]), float(l[i - 2])))
    return bulls[-keep:], bears[-keep:]


def find_order_blocks(d, atr, lookback=80, keep=2):
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    bull, bear = [], []
    start = max(2, len(d) - lookback)
    for i in range(start, len(d) - 1):
        rng = h[i] - l[i]
        if rng < 1.5 * atr:
            continue
        if c[i] > o[i] and c[i] - l[i] > 0.7 * rng:  # strong up displacement
            for j in range(i - 1, max(i - 6, 0), -1):
                if c[j] < o[j]:
                    if not (c[i + 1:] < l[j]).any():
                        bull.append((j, float(l[j]), float(h[j])))
                    break
        if c[i] < o[i] and h[i] - c[i] > 0.7 * rng:
            for j in range(i - 1, max(i - 6, 0), -1):
                if c[j] > o[j]:
                    if not (c[i + 1:] > h[j]).any():
                        bear.append((j, float(l[j]), float(h[j])))
                    break
    return bull[-keep:], bear[-keep:]


def liquidity(d, sh, sl, atr):
    bsl = [(i, p) for i, p in sh[-4:]]
    ssl = [(i, p) for i, p in sl[-4:]]
    sweep = None
    for k in range(1, 4):
        i = len(d) - k
        if i < 1:
            break
        for _, p in bsl:
            if d["high"].iloc[i] > p and d["close"].iloc[i] < p and i > _:
                sweep = ("bear", p, k - 1)
        for _, p in ssl:
            if d["low"].iloc[i] < p and d["close"].iloc[i] > p and i > _:
                sweep = ("bull", p, k - 1)
        if sweep:
            break
    eqh = [p for a, (_, p) in enumerate(bsl) for _, q in bsl[a + 1:] if abs(p - q) < 0.1 * atr]
    eql = [p for a, (_, p) in enumerate(ssl) for _, q in ssl[a + 1:] if abs(p - q) < 0.1 * atr]
    return dict(bsl=bsl, ssl=ssl, sweep=sweep, eqh=eqh, eql=eql)


def volume_profile(d, bins=48, window=300):
    w = d.tail(window)
    lo, hi = w["low"].min(), w["high"].max()
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for h_, l_, v_ in zip(w["high"].values, w["low"].values, w["volume"].values):
        a = max(0, np.searchsorted(edges, l_, "right") - 1)
        b = min(bins - 1, np.searchsorted(edges, h_, "right") - 1)
        vol[a:b + 1] += v_ / (b - a + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    poc = int(vol.argmax())
    tot, acc, a, b = vol.sum(), vol[poc], poc, poc
    while acc < 0.7 * tot and (a > 0 or b < bins - 1):
        up = vol[b + 1] if b < bins - 1 else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1
            acc += vol[b]
        else:
            a -= 1
            acc += vol[a]
    pk = [i for i in range(1, bins - 1) if vol[i] > vol[i - 1] and vol[i] >= vol[i + 1] and vol[i] > 0.6 * vol.max() and i != poc]
    lv = [i for i in range(1, bins - 1) if vol[i] < vol[i - 1] and vol[i] <= vol[i + 1] and vol[i] < 0.35 * vol.max()]
    return dict(mid=mid, vol=vol, poc=float(mid[poc]), vah=float(mid[b]), val=float(mid[a]),
                hvn=[float(mid[i]) for i in pk[:3]], lvn=[float(mid[i]) for i in lv[:3]], step=float(edges[1] - edges[0]))


def order_flow(d, feed_stats):
    """Real order-flow metrics. feed_stats: dict window->flow_window result (live trades) or None."""
    res = dict(available=False, notes=[], pts=0.0, ratio10=0.0, div=None, absorb=None)
    if not d["delta"].notna().any():
        return res
    res["available"] = True
    r = d.tail(10)
    vs = r["volume"].sum()
    res["ratio10"] = float(r["delta"].sum() / vs) if vs else 0.0
    w = d.tail(20)
    if len(w) >= 10:
        last3 = w.tail(3)
        prev = w.iloc[:-3]
        if last3["high"].max() >= w["high"].max() and last3["cvd"].max() < prev["cvd"].max():
            res["div"] = "bear"
        elif last3["low"].min() <= w["low"].min() and last3["cvd"].min() > prev["cvd"].min():
            res["div"] = "bull"
    avgv = d["volume"].tail(20).mean()
    for k in range(1, 4):
        c = d.iloc[-k]
        if c["volume"] > 1.5 * avgv and (c["high"] - c["low"]) < 0.7 * c["atr"] and c["volume"] > 0:
            rt = c["delta"] / c["volume"]
            if rt < -0.2:
                res["absorb"] = "bull"
                break
            if rt > 0.2:
                res["absorb"] = "bear"
                break
    pts = np.clip(res["ratio10"] * 20, -6, 6)
    if feed_stats and feed_stats.get("60"):
        pts += float(np.clip(feed_stats["60"]["ratio"] * 14, -8, 8))
    pts += {"bull": 4, "bear": -4}.get(res["div"], 0) + {"bull": 4, "bear": -4}.get(res["absorb"], 0)
    res["pts"] = float(np.clip(pts, -20, 20))
    return res


def footprint(trades, bin_size, minutes=12):
    if not trades:
        return None
    a = np.array(trades)
    start = (a[-1, 0] // 60) * 60 - (minutes - 1) * 60
    a = a[a[:, 0] >= start]
    if len(a) == 0:
        return None
    df = pd.DataFrame(dict(m=(a[:, 0] // 60 * 60).astype(int), lvl=np.round(a[:, 1] / bin_size) * bin_size,
                           q=a[:, 2], side=a[:, 3].astype(int)))
    g = df.groupby(["m", "lvl", "side"])["q"].sum().unstack("side", fill_value=0).reindex(columns=[1, -1], fill_value=0)
    g.columns = ["ask", "bid"]  # ask = buyers lifting the offer, bid = sellers hitting the bid
    return g.reset_index()


def stacked_imbalances(fp, bin_size, ratio=3.0, run=3):
    out = []
    if fp is None:
        return out
    for m, g in fp.groupby("m"):
        g = g.sort_values("lvl").reset_index(drop=True)
        buy = [False] * len(g)
        sell = [False] * len(g)
        for i in range(len(g)):
            if i > 0 and abs(g.lvl[i] - g.lvl[i - 1] - bin_size) < bin_size / 10 and g.ask[i] > 0 and g.ask[i] >= ratio * max(g.bid[i - 1], 1e-12):
                buy[i] = True
            if i < len(g) - 1 and abs(g.lvl[i + 1] - g.lvl[i] - bin_size) < bin_size / 10 and g.bid[i] > 0 and g.bid[i] >= ratio * max(g.ask[i + 1], 1e-12):
                sell[i] = True
        for flags, side in ((buy, "buy"), (sell, "sell")):
            i = 0
            while i < len(flags):
                if flags[i]:
                    j = i
                    while j + 1 < len(flags) and flags[j + 1]:
                        j += 1
                    if j - i + 1 >= run:
                        out.append((int(m), side, float(g.lvl[i]), float(g.lvl[j])))
                    i = j + 1
                else:
                    i += 1
    return out


def analyze(d, inst, feed_stats=None, macro=None, name="XAUUSD"):
    """Full analysis -> dict with score, reasons, levels. d must already include indicators + live candle."""
    n = len(d)
    last = d.iloc[-1]
    price, atr = float(last["close"]), float(last["atr"])
    A = dict(price=price, atr=atr, n=n)
    sh, sl = find_swings(d)
    A.update(sh=sh, sl=sl, swings=label_swings(sh, sl))
    A["struct"] = st = market_structure(d, sh, sl)
    A["fvg_bull"], A["fvg_bear"] = find_fvgs(d, atr)
    A["ob_bull"], A["ob_bear"] = find_order_blocks(d, atr)
    A["liq"] = lq = liquidity(d, sh, sl, atr)
    A["vp"] = vp = volume_profile(d)
    A["flow"] = fl = order_flow(d, feed_stats)

    reasons = []

    def add(pts, text):
        reasons.append((float(pts), text))

    # 1 trend (EMA stack) +-20
    e20, e50, e200 = last["ema20"], last["ema50"], last["ema200"]
    t = 0
    t += 6 if price > e50 else -6
    t += 6 if e20 > e50 else -6
    t += 4 if e50 > e200 else -4
    t += 4 if d["ema20"].iloc[-1] > d["ema20"].iloc[-6] else -4
    add(t, ("Price is above the 50 EMA and the averages are stacked bullish." if t >= 12 else
            "Price is below the 50 EMA and the averages are stacked bearish." if t <= -12 else
            "Moving averages lean up." if t > 0 else "Moving averages lean down."))
    # 2 structure +-22
    s = 0
    if st["trend"] == "bull":
        s += 10
    elif st["trend"] == "bear":
        s -= 10
    if st["event"] and st["bars_ago"] is not None and st["bars_ago"] <= 8:
        up = "up" in st["event"]
        s += (12 if "CHoCH" in st["event"] else 10) * (1 if up else -1)
        add(s, f"Structure: {st['event']} {st['bars_ago']} candles ago (trend was {st['trend']}).")
    else:
        add(s, f"Structure is a {st['trend']} sequence (higher highs/lows)" if st["trend"] == "bull" else
            f"Structure is a {st['trend']} sequence (lower highs/lows)" if st["trend"] == "bear" else
            "Structure is ranging, no clear break.")
    # 3 value area +-8
    v = (4 if price > last["vwap"] else -4) if not np.isnan(last["vwap"]) else 0
    if vp:
        v += 4 if price > vp["poc"] else -4
    add(v, ("Price is above VWAP and the volume POC (buyers in control of value)." if v >= 8 else
            "Price is below VWAP and the volume POC (sellers in control of value)." if v <= -8 else
            "Price is mixed around VWAP/POC."))
    # 4 RSI +-5
    r = float(last["rsi"]) if not np.isnan(last["rsi"]) else 50
    rp = 5 if 55 <= r < 72 else -5 if 28 < r <= 45 else -5 if r >= 78 else 5 if r <= 22 else 0
    add(rp, f"RSI {r:.0f}: " + ("momentum up." if rp > 0 and r >= 55 else "momentum down." if rp < 0 and r <= 45 else
                                 "overbought, a bounce back down is likely." if r >= 78 else "oversold, a bounce is likely." if r <= 22 else "neutral."))
    # 5 zones +-10
    z = 0
    near = 0.45 * atr
    zone_note = None
    for _, lo, hi in A["fvg_bull"] + A["ob_bull"]:
        if lo - near <= price <= hi + near:
            z += 10
            zone_note = "Price is sitting on a bullish demand zone (order block / fair value gap)."
            break
    for _, lo, hi in A["fvg_bear"] + A["ob_bear"]:
        if lo - near <= price <= hi + near:
            z -= 10
            zone_note = "Price is sitting on a bearish supply zone (order block / fair value gap)."
            break
    z = float(np.clip(z, -10, 10))
    if zone_note:
        add(z, zone_note)
    # 6 liquidity sweep +-10
    if lq["sweep"]:
        way, lvl, ago = lq["sweep"]
        add(10 if way == "bull" else -10,
            f"Liquidity sweep {ago} candles ago: price grabbed stops {'below' if way == 'bull' else 'above'} {lvl:.{inst['digits']}f} and closed back "
            f"{'above' if way == 'bull' else 'below'} it (reversal {'up' if way == 'bull' else 'down'}).")
    # 7 order flow +-20
    if fl["available"]:
        bits = [f"candle delta {'buy' if fl['ratio10'] > 0 else 'sell'}-heavy ({fl['ratio10'] * 100:+.0f}%)"]
        w60 = (feed_stats or {}).get("60")
        if w60 and w60["n"]:
            bits.append(f"last 60s buyers {w60['buy']:.2f} vs sellers {w60['sell']:.2f}")
        if fl["div"]:
            bits.append(f"{fl['div']}ish delta divergence")
        if fl["absorb"]:
            bits.append("buyers absorbing selling" if fl["absorb"] == "bull" else "sellers absorbing buying")
        add(fl["pts"], "Order flow (real trades): " + "; ".join(bits) + ".")
    # 8 macro (gold only) +-5
    if name == "XAUUSD" and macro:
        m = 0
        for k, sign in (("DXY", -1), ("US10Y", -1)):
            q = macro.get(k)
            if q:
                m += sign * np.sign(q["chg"]) * 2.5 if abs(q["chg"]) > 0.05 else 0
        if m:
            add(m, "Macro: " + ("a weaker dollar / lower yields support gold." if m > 0 else "a stronger dollar / higher yields pressure gold."))

    score = float(np.clip(sum(p for p, _ in reasons), -100, 100))
    A["score"], A["reasons"] = score, sorted(reasons, key=lambda x: -abs(x[0]))

    # support / resistance map for the trade plan
    sup, res_ = [], []
    for _, lo, hi in A["fvg_bull"]:
        sup.append(("bullish fair value gap", lo, hi))
    for _, lo, hi in A["ob_bull"]:
        sup.append(("bullish order block", lo, hi))
    for _, lo, hi in A["fvg_bear"]:
        res_.append(("bearish fair value gap", lo, hi))
    for _, lo, hi in A["ob_bear"]:
        res_.append(("bearish order block", lo, hi))
    for _, p in sl[-3:]:
        sup.append(("swing low", p, p))
    for _, p in sh[-3:]:
        res_.append(("swing high", p, p))
    if vp:
        (sup if vp["val"] < price else res_).append(("value-area low", vp["val"], vp["val"]))
        (sup if vp["poc"] < price else res_).append(("volume POC", vp["poc"], vp["poc"]))
        (sup if vp["vah"] < price else res_).append(("value-area high", vp["vah"], vp["vah"]))
    for nm, val in (("20 EMA", e20), ("50 EMA", e50), ("VWAP", last["vwap"])):
        if not np.isnan(val):
            (sup if val < price else res_).append((nm, float(val), float(val)))
    A["support"], A["resist"] = sup, res_
    return A


def trade_plan(side, A, inst):
    """side: 'BUY' or 'SELL'. Returns concrete entry / stop / targets."""
    s = 1 if side == "BUY" else -1
    price, atr = A["price"], A["atr"]
    strong = abs(A["score"]) >= 55
    pool = A["support"] if s > 0 else A["resist"]
    cands = []
    for nm, lo, hi in pool:
        edge = hi if s > 0 else lo  # near edge of the zone
        dist = (price - edge) * s
        if -0.1 * atr <= dist <= 1.5 * atr:
            cands.append((dist, nm, lo, hi, edge))
    cands.sort()
    ref = cands[0] if cands else None
    if ref and (ref[0] <= 0.35 * atr or strong):
        etype, entry = "MARKET", price
    elif ref:
        etype, entry = "LIMIT", ref[4]
    else:
        etype, entry = "MARKET", price
    far = ref[2] if (ref and s > 0) else ref[3] if ref else None
    swing = [p for _, p in (A["sl"] if s > 0 else A["sh"])]
    base = far if far is not None else (max([p for p in swing if p < entry], default=entry - 1.2 * atr) if s > 0
                                       else min([p for p in swing if p > entry], default=entry + 1.2 * atr))
    sl_ = base - s * 0.3 * atr
    risk = (entry - sl_) * s
    note = ""
    if risk < 0.8 * atr:
        sl_, risk = entry - s * 0.8 * atr, 0.8 * atr
    if risk > 2.5 * atr:
        sl_, risk, note = entry - s * 2.5 * atr, 2.5 * atr, "Stop capped at 2.5 ATR (structure stop is further away)."
    tp1 = entry + s * 1.5 * risk
    targets = [p for nm, lo, hi in (A["resist"] if s > 0 else A["support"]) for p in [lo if s > 0 else hi]
               if (p - entry) * s >= 2 * risk]
    tp2 = (min(targets) if s > 0 else max(targets)) if targets else entry + s * 3 * risk
    tp2 = entry + s * min(abs(tp2 - entry), 4 * risk)
    return dict(side=side, etype=etype, entry=entry, sl=sl_, tp1=tp1, tp2=tp2, risk=risk,
                rr1=abs(tp1 - entry) / risk, rr2=abs(tp2 - entry) / risk, ref=ref[1] if ref else "current price", note=note)


def position_size(balance, risk_pct, plan, inst):
    amt = balance * risk_pct / 100
    units = amt / plan["risk"] if plan["risk"] else 0
    return dict(risk_amt=amt, units=units, lots=units / inst["lot"] if inst.get("lot") else None)


# =============================================================================
# 3. STREAMLIT UI
# =============================================================================
st.set_page_config(page_title="Live Trading Terminal", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

BUY, SELL, WAIT, INK, PANEL, LINE, MUTED = "#2BC48A", "#F0605D", "#E3B341", "#0E1419", "#151D25", "#243039", "#8A9AA8"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');
html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}
.stApp {{ background: {INK}; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1700px; }}
section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
.mono {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
.bar {{ display:flex; gap:28px; align-items:flex-end; flex-wrap:wrap; padding:10px 16px; background:{PANEL};
        border:1px solid {LINE}; border-radius:6px; margin-bottom:10px; }}
.bar .k {{ font-size:12px; color:{MUTED}; }}
.bar .v {{ font-size:15px; color:#E6EDF3; }}
.bar .price {{ font-size:34px; line-height:1; font-weight:600; }}
.sig {{ border-radius:6px; padding:16px 18px; border:1px solid; margin-bottom:10px; }}
.sig .big {{ font-size:34px; font-weight:600; line-height:1.1; }}
.sig .sub {{ font-size:14px; color:#C5D0DA; margin-top:4px; }}
.panel {{ background:{PANEL}; border:1px solid {LINE}; border-radius:6px; padding:12px 14px; margin-bottom:10px; }}
.panel h4 {{ margin:0 0 8px 0; font-size:14px; font-weight:600; color:#E6EDF3; }}
.step {{ display:flex; gap:10px; padding:6px 0; border-top:1px solid {LINE}; font-size:14px; color:#D5DEE6; }}
.step:first-of-type {{ border-top:none; }}
.step b {{ color:#fff; }}
.lv {{ display:flex; justify-content:space-between; padding:3px 0; font-size:14px; }}
.lv span:first-child {{ color:{MUTED}; }}
.why {{ font-size:13.5px; color:#C5D0DA; padding:3px 0; }}
.why i {{ font-style:normal; font-family:'IBM Plex Mono'; display:inline-block; width:46px; }}
.dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }}
.small {{ font-size:12px; color:{MUTED}; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
@st.cache_resource
def get_feed():
    return Feed([v["sym"] for v in INSTRUMENTS.values() if v["src"] == "binance"])


feed = get_feed()

with st.sidebar:
    st.markdown("### Live Trading Terminal")
    name = st.selectbox("Instrument", list(INSTRUMENTS), format_func=lambda k: f"{k}  ·  {INSTRUMENTS[k]['name']}")
    tf = st.select_slider("Timeframe", list(TFS), value="15m",
                          help="15m–1h is a good balance for guided entries. 1m–5m is faster and noisier.")
    refresh = st.select_slider("Screen refresh (seconds)", [1, 2, 3, 5], value=1)
    n_show = st.slider("Candles shown", 60, 300, 140, 10)
    tzname = st.text_input("Display timezone", "Asia/Karachi")
    st.markdown("---")
    st.markdown("**Your risk**")
    balance = st.number_input("Account balance ($)", 50.0, 10_000_000.0, 1000.0, 50.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 3.0, 1.0, 0.25, help="Most professionals risk 0.5–1% per trade.")
    st.markdown("---")
    with st.expander("Chart layers", expanded=False):
        L = dict(
            ema=st.checkbox("EMAs + VWAP", True), smc=st.checkbox("Structure (HH/HL/LH/LL, BOS/CHoCH)", True),
            fvg=st.checkbox("Fair value gaps", True), ob=st.checkbox("Order blocks", True),
            liq=st.checkbox("Liquidity levels", True), vp=st.checkbox("POC / VAH / VAL", True),
            plan=st.checkbox("Trade plan lines", True),
        )
    inst = INSTRUMENTS[name]
    st.caption(inst["note"])

dg = inst["digits"]
fmt = lambda x: f"{x:,.{dg}f}"


# ------------------------------------------------------------------ chart
def build_chart(d, A, plan, flow_ok):
    start = max(0, len(d) - n_show)
    v = d.iloc[start:]
    x = v["time"].dt.tz_convert(tzname).dt.tz_localize(None)
    tx = lambda i: x.iloc[max(0, min(len(x) - 1, i - start))]
    rows = 3 if flow_ok else 2
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.62, 0.13, 0.25] if flow_ok else [0.8, 0.2],
                        specs=[[{}], [{}], [{"secondary_y": True}]][:rows])
    fig.add_trace(go.Candlestick(x=x, open=v.open, high=v.high, low=v.low, close=v.close, name="Price",
                                 increasing_line_color=BUY, decreasing_line_color=SELL,
                                 increasing_fillcolor=BUY, decreasing_fillcolor=SELL), row=1, col=1)
    if L["ema"]:
        for col, c in (("ema20", "#6EA8FE"), ("ema50", "#C792EA"), ("ema200", "#E6EDF3")):
            fig.add_trace(go.Scatter(x=x, y=v[col], name=col.upper(), line=dict(width=1.2, color=c)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=v.vwap, name="VWAP", line=dict(width=1.2, color=WAIT, dash="dot")), row=1, col=1)
    xe = x.iloc[-1]

    def zone(i, lo, hi, color, text):
        if i < start - 40:
            return
        fig.add_shape(type="rect", x0=tx(i), x1=xe, y0=lo, y1=hi, fillcolor=color, opacity=0.16, line_width=0, row=1, col=1)
        fig.add_annotation(x=xe, y=(lo + hi) / 2, text=text, showarrow=False, xanchor="right", font=dict(size=10, color=MUTED), row=1, col=1)

    if L["fvg"]:
        for i, lo, hi in A["fvg_bull"]:
            zone(i, lo, hi, BUY, "FVG")
        for i, lo, hi in A["fvg_bear"]:
            zone(i, lo, hi, SELL, "FVG")
    if L["ob"]:
        for i, lo, hi in A["ob_bull"]:
            zone(i, lo, hi, "#4C9AFF", "OB demand")
        for i, lo, hi in A["ob_bear"]:
            zone(i, lo, hi, "#FF8A4C", "OB supply")
    if L["smc"]:
        for i, p, lab, kind in A["swings"][-10:]:
            if i >= start:
                fig.add_annotation(x=tx(i), y=p, text=lab, showarrow=False, yshift=11 if kind == "H" else -11,
                                   font=dict(size=10, color=SELL if lab in ("LH", "LL") else BUY), row=1, col=1)
        st_ = A["struct"]
        if st_["event"] and st_["break_idx"] is not None and st_["break_idx"] >= start:
            fig.add_shape(type="line", x0=tx(st_["origin"]), x1=tx(st_["break_idx"]), y0=st_["level"], y1=st_["level"],
                          line=dict(color=WAIT, width=1.2, dash="dash"), row=1, col=1)
            fig.add_annotation(x=tx(st_["break_idx"]), y=st_["level"], text=st_["event"], showarrow=False, yshift=10,
                               font=dict(size=11, color=WAIT), row=1, col=1)
    if L["liq"]:
        for i, p in A["liq"]["bsl"][-2:]:
            fig.add_shape(type="line", x0=tx(i), x1=xe, y0=p, y1=p, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
            fig.add_annotation(x=xe, y=p, text="buy-side liquidity", showarrow=False, xanchor="right", yshift=8, font=dict(size=9, color=MUTED), row=1, col=1)
        for i, p in A["liq"]["ssl"][-2:]:
            fig.add_shape(type="line", x0=tx(i), x1=xe, y0=p, y1=p, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
            fig.add_annotation(x=xe, y=p, text="sell-side liquidity", showarrow=False, xanchor="right", yshift=-8, font=dict(size=9, color=MUTED), row=1, col=1)
    if L["vp"] and A["vp"]:
        for k, c in (("poc", "#E6EDF3"), ("vah", "#6EA8FE"), ("val", "#6EA8FE")):
            fig.add_hline(y=A["vp"][k], line=dict(color=c, width=1, dash="dash" if k == "poc" else "dot"), row=1, col=1,
                          annotation_text=k.upper(), annotation_position="left", annotation_font=dict(size=10, color=c))
    if L["plan"] and plan:
        for k, c, lab in (("entry", "#E6EDF3", "ENTRY"), ("sl", SELL, "STOP"), ("tp1", BUY, "TP1"), ("tp2", BUY, "TP2")):
            fig.add_hline(y=plan[k], line=dict(color=c, width=1.4), row=1, col=1, annotation_text=f"{lab} {fmt(plan[k])}",
                          annotation_position="right", annotation_font=dict(size=11, color=c))
    fig.add_hline(y=A["price"], line=dict(color=WAIT, width=1, dash="dot"), row=1, col=1)

    vc = np.where(v.close >= v.open, BUY, SELL)
    fig.add_trace(go.Bar(x=x, y=v.volume, marker_color=vc, opacity=0.55, name="Volume"), row=2, col=1)
    if flow_ok:
        fig.add_trace(go.Bar(x=x, y=v.delta, marker_color=np.where(v.delta >= 0, BUY, SELL), name="Delta"), row=3, col=1)
        fig.add_trace(go.Scatter(x=x, y=v.cvd - v.cvd.iloc[0], name="CVD", line=dict(color=WAIT, width=1.5)), row=3, col=1, secondary_y=True)
    fig.update_layout(height=760, margin=dict(l=8, r=70, t=8, b=8), paper_bgcolor=INK, plot_bgcolor=INK,
                      font=dict(color="#C5D0DA", family="IBM Plex Sans"), xaxis_rangeslider_visible=False, showlegend=False,
                      hovermode="x unified", dragmode="pan", uirevision=f"{name}{tf}")
    fig.update_xaxes(showgrid=False, linecolor=LINE, showspikes=True, spikethickness=1, spikecolor=MUTED)
    fig.update_yaxes(gridcolor="#1A242D", linecolor=LINE, side="right")
    fig.update_yaxes(showgrid=False, secondary_y=True, row=3, col=1) if flow_ok else None
    return fig


# ------------------------------------------------------------------ guidance
def decide(A, plan_by_side, news, key):
    """Hysteresis so the signal does not flicker each second."""
    score = A["score"]
    prev = st.session_state.get(key, "WAIT")
    up_t, dn_t = (22 if prev == "BUY" else 32), (-22 if prev == "SELL" else -32)
    side = "BUY" if score >= up_t else "SELL" if score <= dn_t else "WAIT"
    st.session_state[key] = side
    return side


def signal_html(side, A, plan, news_block, size):
    color = {"BUY": BUY, "SELL": SELL, "WAIT": WAIT}[side]
    conf = min(100, abs(A["score"]))
    strength = "strong" if conf >= 55 else "moderate" if conf >= 35 else "weak"
    if news_block:
        title, sub, color = "WAIT", f"High-impact USD news: {news_block}. Stay out until it has passed and the first candles settle.", WAIT
    elif side == "WAIT":
        title, sub = "WAIT", "The evidence is mixed. No trade is a valid position. Look again when the score moves beyond ±30."
    else:
        title = "BUY (go long)" if side == "BUY" else "SELL (go short)"
        sub = f"{strength.capitalize()} setup · score {A['score']:+.0f}/100 · reward-to-risk {plan['rr1']:.1f} to {plan['rr2']:.1f}"
    return f"""<div class="sig" style="border-color:{color};background:{color}1A">
      <div class="small">Signal for {name} on {tf}</div><div class="big" style="color:{color}">{title}</div>
      <div class="sub">{sub}</div>
      <div style="margin-top:10px;height:6px;background:{LINE};border-radius:3px"><div style="width:{conf}%;height:6px;background:{color};border-radius:3px"></div></div>
      <div class="small" style="margin-top:4px">Confidence {conf:.0f}%</div></div>"""


def steps_html(side, plan, size, A):
    if side == "WAIT":
        return ""
    buy = side == "BUY"
    verb, opp = ("buy", "below") if buy else ("sell", "above")
    gt = "falls to" if buy else "rises to"
    if plan["etype"] == "MARKET":
        s1 = f"<b>1. Enter now:</b> {verb} at market around <span class='mono'>{fmt(plan['entry'])}</span>. Price is already near a {plan['ref']}."
    else:
        s1 = (f"<b>1. Do not chase.</b> Place a {verb} <u>limit</u> order at <span class='mono'>{fmt(plan['entry'])}</span> "
              f"(the {plan['ref']}). Enter only if price {gt} that level. Cancel it if price moves {2 * A['atr']:.{dg}f} away without touching.")
    size_txt = (f"{size['units']:.2f} {inst['unit']}" + (f" (≈ {size['lots']:.2f} lots)" if inst["name"].startswith("Gold") else "")) if size["units"] else "-"
    rows = [
        s1,
        f"<b>2. Stop loss:</b> <span class='mono'>{fmt(plan['sl'])}</span>. Set it the moment you enter. If price reaches it, the idea is wrong; take the small loss. {plan['note']}",
        f"<b>3. Take profit 1:</b> <span class='mono'>{fmt(plan['tp1'])}</span> ({plan['rr1']:.1f}R). Close about half and move your stop to your entry price.",
        f"<b>4. Take profit 2:</b> <span class='mono'>{fmt(plan['tp2'])}</span> ({plan['rr2']:.1f}R). Close the rest, or trail the stop under each new swing.",
        f"<b>5. Size:</b> risking ${size['risk_amt']:.0f} ({risk_pct}% of balance) means about <span class='mono'>{size_txt}</span>.",
        f"<b>6. Exit early if</b> the signal flips to {'SELL' if buy else 'BUY'} or a candle closes {opp} <span class='mono'>{fmt(plan['sl'])}</span>.",
    ]
    return "<div class='panel'><h4>What to do</h4>" + "".join(f"<div class='step'>{r}</div>" for r in rows) + "</div>"


def tab_footprint(bin_size):
    tr = feed.all_trades(inst["sym"])
    fp = footprint(tr, bin_size)
    if fp is None:
        st.info("Waiting for live trades. The footprint fills in as trades arrive.")
        return
    piv_d = fp.assign(d=fp.ask - fp.bid).pivot(index="lvl", columns="m", values="d").sort_index()
    piv_a = fp.pivot(index="lvl", columns="m", values="ask").reindex(piv_d.index)
    piv_b = fp.pivot(index="lvl", columns="m", values="bid").reindex(piv_d.index)
    txt = [[("" if pd.isna(piv_a.iat[r, c]) else f"{piv_b.iat[r, c]:.2f}×{piv_a.iat[r, c]:.2f}") for c in range(piv_d.shape[1])] for r in range(piv_d.shape[0])]
    cols = [pd.to_datetime(c, unit="s", utc=True).tz_convert(tzname).strftime("%H:%M") for c in piv_d.columns]
    lim = float(np.nanmax(np.abs(piv_d.values))) or 1
    fig = go.Figure(go.Heatmap(z=piv_d.values, x=cols, y=piv_d.index, text=txt, texttemplate="%{text}", textfont=dict(size=9),
                               colorscale=[[0, SELL], [0.5, INK], [1, BUY]], zmin=-lim, zmax=lim, showscale=False, xgap=1, ygap=1))
    fig.update_layout(height=520, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=INK, plot_bgcolor=INK, font=dict(color="#C5D0DA"),
                      xaxis=dict(type="category"), yaxis=dict(side="right"))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption("Each cell is sellers × buyers traded at that price in that minute (real aggressor side). Green = buyers dominated, red = sellers dominated.")
    imb = stacked_imbalances(fp, bin_size)
    if imb:
        for m, sd, lo, hi in imb[-6:]:
            t = pd.to_datetime(m, unit="s", utc=True).tz_convert(tzname).strftime("%H:%M")
            st.write(f"• {t} stacked **{sd}** imbalance from {fmt(lo)} to {fmt(hi)} (3+ levels in a row at 3:1 or more)")
    else:
        st.write("No stacked imbalances in the last 12 minutes.")


# ------------------------------------------------------------------ terminal (refreshes every second)
def terminal():
    now = time.time()
    try:
        raw = get_candles(inst, tf)
    except Exception as ex:
        st.error(f"Could not load market data: {ex}")
        st.markdown("**How to fix:** check your internet connection. If Binance is blocked on your network, use a VPN or another network, then rerun. "
                    "Yahoo instruments (DXY, VIX, SPX…) work without Binance.")
        return
    live = feed.price(inst["sym"]) if inst["src"] == "binance" else None
    price = live[1] if live else float(raw["close"].iloc[-1])
    tick_age = now - live[0] if live else None
    d = indicators(apply_live(raw, price, TFS[tf]))
    flow_ok = bool(d["delta"].notna().any())

    stats = {}
    if inst["src"] == "binance":
        stats = {"60": feed.flow_window(inst["sym"], 60), "300": feed.flow_window(inst["sym"], 300)}
    macro = cached("macro", 60, macro_snapshot) if name == "XAUUSD" else None
    A = analyze(d, inst, stats, macro, name)
    try:
        events = calendar_events()
    except Exception:
        events = []
    news_block = next((f"{e['title']} in {e['mins']:.0f} min" if e["mins"] > 0 else f"{e['title']} {abs(e['mins']):.0f} min ago"
                       for e in events if -15 <= e["mins"] <= 30), None)
    side = decide(A, None, news_block, f"sig:{name}:{tf}")
    plan = trade_plan(side if side != "WAIT" else ("BUY" if A["score"] >= 0 else "SELL"), A, inst)
    size = position_size(balance, risk_pct, plan, inst)

    # ---- top bar
    try:
        chg, chg_lbl = day_change(inst)
    except Exception:
        chg, chg_lbl = 0.0, ""
    col = BUY if chg >= 0 else SELL
    if inst["src"] == "binance":
        ws_ok = feed.status["ws"] == "connected" and tick_age is not None and tick_age < 15
        stat = (f"<span class='dot' style='background:{BUY if ws_ok else SELL}'></span>"
                + ("Live · real trades" if ws_ok else "Stale or reconnecting"))
        upd = f"last trade {tick_age:.1f}s ago" if tick_age is not None else "no trade yet"
    else:
        stat, upd = f"<span class='dot' style='background:{WAIT}'></span>Delayed (polled)", "Yahoo, refreshed about every 20s"
    sess, sess_tip = session_info()
    q = feed.quote.get(inst["sym"], {}) if inst["src"] == "binance" else {}
    spread = f"{(q['ask'] - q['bid']):.{dg}f}" if q else "-"
    st.markdown(f"""<div class="bar">
      <div><div class="k">{name} · {inst['name']}</div><div class="price mono" style="color:{col}">{fmt(price)}</div></div>
      <div><div class="k">{chg_lbl} change</div><div class="v mono" style="color:{col}">{chg:+.2f}%</div></div>
      <div><div class="k">Spread (bid–ask)</div><div class="v mono">{spread}</div></div>
      <div><div class="k">Session (UTC)</div><div class="v">{sess}</div></div>
      <div><div class="k">Data</div><div class="v">{stat}</div></div>
      <div><div class="k">Updated</div><div class="v">{upd} · screen {datetime.now().strftime('%H:%M:%S')}</div></div>
    </div>""", unsafe_allow_html=True)

    main, right = st.columns([3.1, 1.25], gap="medium")
    with main:
        st.plotly_chart(build_chart(d, A, plan if side != "WAIT" else None, flow_ok), width="stretch",
                        config={"displaylogo": False, "scrollZoom": True})
    with right:
        st.markdown(signal_html(side, A, plan, news_block, size), unsafe_allow_html=True)
        st.markdown(steps_html(side, plan, size, A), unsafe_allow_html=True)
        if side == "WAIT" or news_block:
            lv = "".join(f"<div class='lv'><span>{k}</span><span class='mono'>{fmt(v_)}</span></div>" for k, v_ in
                         (("Nearest support", max([lo for _, lo, hi in A['support'] if hi <= price], default=np.nan)),
                          ("Nearest resistance", min([hi for _, lo, hi in A['resist'] if lo >= price], default=np.nan))) if not np.isnan(v_))
            st.markdown(f"<div class='panel'><h4>Watch these levels</h4>{lv}<div class='small'>A buy idea gets stronger on a bounce from support; a sell idea on a rejection at resistance.</div></div>",
                        unsafe_allow_html=True)
        why = "".join(f"<div class='why'><i style='color:{BUY if p > 0 else SELL if p < 0 else MUTED}'>{p:+.0f}</i>{t}</div>" for p, t in A["reasons"])
        st.markdown(f"<div class='panel'><h4>Why this signal</h4>{why}<div class='small' style='margin-top:6px'>Each line adds to (green) or subtracts from (red) the score.</div></div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='panel'><h4>Session</h4><div class='why'>{sess}. {sess_tip}</div></div>", unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["Order flow", "Trade tape", "Volume profile", "News & macro", "Data health"])
    with t1:
        if not flow_ok:
            st.info("This instrument has no order-flow data (Yahoo feed). Pick XAUUSD, BTCUSD, ETHUSD, EURUSD or GBPUSD.")
        else:
            c = st.columns(4)
            w = stats["60"]
            c[0].metric("Buyers, last 60s", f"{w['buy']:.2f}")
            c[1].metric("Sellers, last 60s", f"{w['sell']:.2f}")
            c[2].metric("Net delta, 60s", f"{w['delta']:+.2f}")
            c[3].metric("Net delta, 5 min", f"{stats['300']['delta']:+.2f}")
            fl = A["flow"]
            st.write(f"**Divergence:** {fl['div'] or 'none'} · **Absorption:** {fl['absorb'] or 'none'} · **Delta, last 10 candles:** {fl['ratio10'] * 100:+.0f}% of volume")
            tab_footprint(inst["fp_bin"])
    with t2:
        if inst["src"] != "binance":
            st.info("No trade tape for this instrument.")
        else:
            tp = pd.DataFrame([(datetime.fromtimestamp(t[0]).strftime("%H:%M:%S"), t[1], t[2], "BUY" if t[3] > 0 else "SELL") for t in feed.tape(inst["sym"], 18)],
                              columns=["Time", "Price", "Size", "Aggressor"])
            st.dataframe(tp.style.map(lambda s: f"color:{BUY if s == 'BUY' else SELL}" if s in ("BUY", "SELL") else "", subset=["Aggressor"]),
                         hide_index=True, width="stretch")
    with t3:
        vp = A["vp"]
        if vp:
            fig = go.Figure(go.Bar(y=vp["mid"], x=vp["vol"], orientation="h", marker_color="#4C6A85", width=vp["step"] * 0.9))
            for k in ("poc", "vah", "val"):
                fig.add_hline(y=vp[k], line=dict(color="#E6EDF3" if k == "poc" else "#6EA8FE", dash="dash"), annotation_text=k.upper())
            fig.add_hline(y=price, line=dict(color=WAIT, dash="dot"))
            fig.update_layout(height=480, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=INK, plot_bgcolor=INK, font=dict(color="#C5D0DA"), yaxis=dict(side="right"))
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
            where = "inside the value area (fair value, expect balance)" if vp["val"] <= price <= vp["vah"] else "above the value area (acceptance higher = bullish)" if price > vp["vah"] else "below the value area (acceptance lower = bearish)"
            st.write(f"Price is **{where}**. High-volume nodes: {', '.join(fmt(x) for x in vp['hvn']) or '-'} · low-volume nodes (fast-move areas): {', '.join(fmt(x) for x in vp['lvn']) or '-'}")
            st.caption("Volume is spread across each candle's range, so this is an approximation built from exchange volume, not tick-by-tick.")
    with t4:
        if events:
            st.markdown("**High-impact USD events this week** (times in " + tzname + ")")
            ev = pd.DataFrame([dict(Event=e["title"], Time=e["time"].astimezone(__import__("zoneinfo").ZoneInfo(tzname)).strftime("%a %H:%M"),
                                    In=f"{e['mins']:.0f} min" if e["mins"] > 0 else "done", Forecast=e["forecast"], Previous=e["previous"]) for e in events])
            st.dataframe(ev, hide_index=True, width="stretch")
        else:
            st.info("Economic calendar unavailable right now. Check a calendar manually before trading around CPI, NFP or FOMC.")
        m = cached("macro", 60, macro_snapshot)
        cc = st.columns(len(m))
        for c_, (k, qv) in zip(cc, m.items()):
            c_.metric(k, f"{qv['last']:.2f}" if qv else "n/a", f"{qv['chg']:+.2f}%" if qv else None)
        st.caption("Macro quotes are from Yahoo Finance, polled and delayed.")
    with t5:
        s = feed.status
        st.write(f"**WebSocket:** {s['ws']} ({s['host']}) · messages received: {s['msgs']:,} · reconnects: {s['reconnects']} · REST fallback polls: {s['rest_polls']}")
        st.write(f"**Last message:** {now - s['last_msg']:.1f}s ago" if s["last_msg"] else "**Last message:** none yet")
        if s["err"]:
            st.warning(f"Last error: {s['err']}")
        st.write(f"**Candles:** {len(raw)} loaded · latest candle opened {raw['time'].iloc[-1].tz_convert(tzname):%Y-%m-%d %H:%M}")
        st.caption("If the WebSocket cannot connect, the terminal polls the REST price every second as a fallback; candles and price keep updating but trade-level order flow pauses.")

    st.markdown("<div class='small'>Decision support only, not financial advice. Signals are rule-based scores, not predictions, and no setup is guaranteed. "
                "Practise on a demo account first and never risk money you cannot afford to lose. Confirm your broker's live price before placing any order.</div>",
                unsafe_allow_html=True)


st.fragment(run_every=refresh)(terminal)()
