"""
शेअर मार्केट सहाय्यक / Share Market Assistant – Intraday + Long term
- 9-point checklist, calls only on completed candles, 30-day real accuracy per stock
- Live chart (Angel One, every 3 s) with BUY / SELL / Exit marks and candle patterns
- My Positions: HOLD / CAUTION / SELL NOW for shares you already bought
- News from 6 sources (every 5 min) · Marathi / English

Disclaimer: for learning only, not investment advice.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import angel
import auth
import engine
import news
import positions
from i18n import L, set_lang

IST = ZoneInfo("Asia/Kolkata")
GREEN, RED, BLUE, PURPLE, AMBER = "#16a34a", "#dc2626", "#2563eb", "#a855f7", "#f59e0b"
PATTERNS = engine.PATTERNS

WATCHLIST = {
    "RELIANCE": "Reliance Industries", "TCS": "TCS", "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank", "INFY": "Infosys", "SBIN": "State Bank of India",
    "BHARTIARTL": "Bharti Airtel", "ITC": "ITC", "LT": "Larsen & Toubro",
    "HINDUNILVR": "Hindustan Unilever", "KOTAKBANK": "Kotak Mahindra Bank",
    "AXISBANK": "Axis Bank", "BAJFINANCE": "Bajaj Finance", "MARUTI": "Maruti Suzuki",
    "SUNPHARMA": "Sun Pharma", "TITAN": "Titan", "NTPC": "NTPC", "ONGC": "ONGC",
    "TATASTEEL": "Tata Steel", "WIPRO": "Wipro", "ADANIENT": "Adani Enterprises",
    "HCLTECH": "HCL Technologies", "M&M": "Mahindra and Mahindra",
    "POWERGRID": "Power Grid", "ULTRACEMCO": "UltraTech Cement",
}
GLOBAL = ["^GSPC", "^IXIC", "^DJI", "^N225", "^HSI", "^FTSE", "^GDAXI"]
MACRO = ["CL=F", "GC=F", "USDINR=X", "^TNX"]
INDIA = ["^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX"]


def idx_name(t):
    return {
        "^GSPC": L("S&P 500 (अमेरिका)", "S&P 500 (US)"), "^IXIC": L("Nasdaq (अमेरिका)", "Nasdaq (US)"),
        "^DJI": L("Dow Jones (अमेरिका)", "Dow Jones (US)"), "^N225": L("Nikkei (जपान)", "Nikkei (Japan)"),
        "^HSI": L("Hang Seng (हाँगकाँग)", "Hang Seng (HK)"), "^FTSE": "FTSE (UK)",
        "^GDAXI": L("DAX (जर्मनी)", "DAX (Germany)"), "CL=F": L("क्रूड ऑइल", "Crude oil"),
        "GC=F": L("सोने (Gold)", "Gold"), "USDINR=X": L("डॉलर/रुपया", "USD/INR"), "^TNX": "US 10Y Yield",
        "^NSEI": "Nifty 50", "^NSEBANK": "Bank Nifty", "^BSESN": "Sensex", "^INDIAVIX": "India VIX",
    }[t]


# ================================================================ data
def yf_symbol(s):
    if s == "NIFTY":
        return "^NSEI"
    return s if any(c in s for c in "^=.") else s + ".NS"


def _split_yf(raw, symbols, tickers, min_rows):
    out = {}
    for s, t in zip(symbols, tickers):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                df = raw[t]
            else:
                df = raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).astype(float)
            if len(df) < min_rows:
                continue
            idx = df.index
            df.index = idx.tz_convert(IST) if idx.tz is not None else idx.tz_localize(IST)
            out[s] = df
        except Exception:
            continue
    return out


def yahoo_intraday(symbols, interval, period):
    tickers = [yf_symbol(s) for s in symbols]
    raw = yf.download(tickers, period=period, interval=interval, group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    return _split_yf(raw, symbols, tickers, 1)


def yahoo_daily(symbols):
    tickers = [yf_symbol(s) for s in symbols]
    raw = yf.download(tickers, period="2y", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = _split_yf(raw, symbols, tickers, 210)
    for df in out.values():
        df.index = df.index.normalize()
    return out


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def angel_session():
    cfg = angel.load_config()
    return angel.login(cfg) if cfg else None


def _fetch(src, symbols, iv, today_only):
    d = {}
    if src == "angel":
        try:
            d, _ = angel.get_intraday(angel_session(), symbols, iv, days=0 if today_only else None,
                                      min_rows=1 if today_only else 30)
        except Exception:
            angel_session.clear()
            d = {}
    missing = tuple(s for s in symbols if s not in d)
    if missing and (src != "angel" or not today_only):
        yiv = "5m" if iv == "3m" else iv
        period = "1d" if today_only else ("7d" if yiv == "1m" else "1mo")
        try:
            d.update(yahoo_intraday(missing, yiv, period))
        except Exception:
            pass
    return d


@st.cache_data(ttl=3600, show_spinner=False)
def hist_data(src, symbols, iv):
    return _fetch(src, symbols, iv, False)


@st.cache_data(ttl=120, show_spinner=False)
def today_data(src, symbols, iv):
    return _fetch(src, symbols, iv, True)


@st.cache_data(ttl=30, show_spinner=False)
def today_one(src, sym, iv):
    return _fetch(src, (sym,), iv, True)


def combine(h, t):
    out = {}
    for s in set(h) | set(t):
        parts = [x for x in (h.get(s), t.get(s)) if x is not None and len(x)]
        df = pd.concat(parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) >= 60:
            out[s] = df
    return out


def one_stock(sym, iv):
    """एका शेअरचा पूर्ण intraday डेटा + Nifty."""
    h = hist_data(SRC, ("NIFTY", sym), iv)
    t = today_one(SRC, sym, iv)
    tn = today_data(SRC, ("NIFTY",), iv)
    return combine(h, {**tn, **t})


@st.cache_data(ttl=2, show_spinner=False)
def live_quotes(src, symbols):
    if src != "angel":
        return {}
    try:
        return angel.quotes(angel_session(), symbols)
    except Exception:
        return {}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def daily_data(src, symbols):
    d = {}
    if src == "angel":
        try:
            d = angel.get_daily(angel_session(), symbols)
        except Exception:
            d = {}
    missing = tuple(s for s in symbols if s not in d)
    if missing:
        try:
            d.update(yahoo_daily(missing))
        except Exception:
            pass
    return d


@st.cache_data(ttl=300, show_spinner=False)
def get_daily_change(tickers):
    raw = yf.download(list(tickers), period="10d", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    rows = []
    for t in tickers:
        try:
            c = raw[t]["Close"].dropna()
            if len(c) >= 2:
                rows.append({"ticker": t, "price": float(c.iloc[-1]), "chg": float((c.iloc[-1] / c.iloc[-2] - 1) * 100)})
        except Exception:
            continue
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame(columns=["price", "chg"])


@st.cache_data(ttl=300, show_spinner=False)
def market_news():
    return news.market_news()


@st.cache_data(ttl=300, show_spinner=False)
def stock_news(sym):
    return news.stock_news(WATCHLIST.get(sym, sym), sym, market_news())


def show_news(items, limit=12):
    if not items:
        st.info(L("बातम्या मिळाल्या नाहीत.", "No news found."))
        return
    now = dt.datetime.now(IST)
    for it in items[:limit]:
        icon = "🟢" if it["score"] > 0 else "🔴" if it["score"] < 0 else "⚪"
        age = (now - it["time"]).total_seconds() / 60
        new = " 🆕" if age <= 60 else ""
        if age < 60:
            ago = L(f"{int(age)} मि. पूर्वी", f"{int(age)} min ago")
        elif age < 1440:
            ago = L(f"{int(age // 60)} तास पूर्वी", f"{int(age // 60)} h ago")
        else:
            ago = it["time"].strftime("%d-%b %H:%M")
        st.markdown(f"{icon}{new} [{it['title']}]({it['link']})  \n<small>{it['source']} · {ago}</small>",
                    unsafe_allow_html=True)


def market_phase(now):
    if now.weekday() >= 5:
        return L("🔴 मार्केट बंद (शनि/रवि) – शेवटच्या दिवसाचा डेटा", "🔴 Market closed (weekend) – last session data"), False, False
    t = now.time()
    if t < dt.time(9, 15):
        return L("🟡 मार्केट 9:15 ला उघडेल", "🟡 Market opens at 9:15"), False, False
    if t < dt.time(9, 30):
        return L("🟠 पहिली 15 मिनिटे – खूप चढ-उतार, नवीन ट्रेड घेऊ नका",
                 "🟠 First 15 minutes – very volatile, no new trades"), False, True
    if t < dt.time(14, 30):
        return L("🟢 ट्रेडिंग वेळ चालू आहे", "🟢 Trading time"), True, True
    if t < dt.time(15, 30):
        return L("🟠 2:30 नंतर नवीन ट्रेड नको – चालू ट्रेड 3:15 पर्यंत बंद करा",
                 "🟠 No new trades after 2:30 – close open trades by 3:15"), False, True
    return L("🔴 आजचे मार्केट बंद", "🔴 Market closed for today"), False, False


# ================================================================ UI helpers
def call_card(a, ltp=None):
    t, s = a["active"], a["stats"]
    word = L("BUY (खरेदी)", "BUY") if a["side"] == 1 else "SELL (short)"
    px = ltp or a["price"]
    move = (px / t["entry"] - 1) * 100 * a["side"]
    st.markdown(f"**{a['label']} {a['sym']}** · {word} · {L('विश्वास', 'Confidence')} **{s['conf']}**")
    st.markdown(f"Entry **₹{t['entry']:.2f}** · Stoploss **₹{t['sl']:.2f}** · Target **₹{t['tgt']:.2f}** · Qty **{a['qty']}**")
    st.caption(L(f"सिग्नल {t['sig_t'].strftime('%H:%M')} · आत्ता ₹{px:.2f} ({move:+.2f}% Entry पासून) · "
                 f"मागील 30 दिवस: {s['n']} ट्रेड, {s['win']:.0f}% जिंकले, PF {s['pf']:.2f}",
                 f"Signal {t['sig_t'].strftime('%H:%M')} · now ₹{px:.2f} ({move:+.2f}% from entry) · "
                 f"last 30 days: {s['n']} trades, {s['win']:.0f}% won, PF {s['pf']:.2f}"))
    for w in a["warn"]:
        st.caption(w)


def missing_text(a, side):
    miss = [name for name, _, ok, _ in a["check"][side] if not ok]
    return ", ".join(miss) if miss else "—"


def plan_md(a):
    t = a["active"]
    if t is None:
        bs, ss = a["score"][1], a["score"][-1]
        side = 1 if bs >= ss else -1
        sname = "BUY" if side == 1 else "SELL"
        return L(f"### ⏸ थांबा – {a['sym']}\nआत्ता सर्व अटी पूर्ण नाहीत. BUY साठी **{bs}/9**, SELL साठी **{ss}/9** अटी पूर्ण.\n\n"
                 f"{sname} साठी अजून बाकी: **{missing_text(a, side)}**\n\n"
                 f"सर्व 6 अनिवार्य + 3 पैकी 2 अटी पूर्ण झाल्या की कॉल येईल. **तोपर्यंत ट्रेड घेऊ नका.**",
                 f"### ⏸ Wait – {a['sym']}\nNot all conditions met. BUY **{bs}/9**, SELL **{ss}/9**.\n\n"
                 f"Still missing for {sname}: **{missing_text(a, side)}**\n\n"
                 f"A call comes when all 6 must-have + 2 of 3 optional conditions are met. **Don't trade until then.**")
    risk = abs(t["entry"] - t["sl"])
    q = a["qty"]
    if a["side"] == 1:
        txt = L(f"### 🟢 BUY – {a['sym']}\n"
                f"1. **₹{t['entry']:.2f}** च्या आसपास **खरेदी** करा (Qty **{q}**)\n"
                f"2. भाव **₹{t['sl']:.2f}** च्या **खाली** गेला → लगेच **विका** (Stoploss)\n"
                f"3. भाव **₹{t['tgt']:.2f}** ला पोहोचला → **विकून नफा** घ्या\n"
                f"4. SuperTrend लाल झाला किंवा 3:15 वाजले → **विका**\n",
                f"### 🟢 BUY – {a['sym']}\n"
                f"1. **Buy** around **₹{t['entry']:.2f}** (Qty **{q}**)\n"
                f"2. If price falls **below ₹{t['sl']:.2f}** → **sell immediately** (Stoploss)\n"
                f"3. When price reaches **₹{t['tgt']:.2f}** → **sell and book profit**\n"
                f"4. If SuperTrend turns red or it is 3:15 → **sell**\n")
    else:
        txt = L(f"### 🔴 SELL (Short) – {a['sym']}\n"
                f"1. **₹{t['entry']:.2f}** च्या आसपास **आधी विका** (इंट्राडे short, Qty **{q}**)\n"
                f"2. भाव **₹{t['sl']:.2f}** च्या **वर** गेला → लगेच **परत खरेदी** (Stoploss)\n"
                f"3. भाव **₹{t['tgt']:.2f}** ला आला → **परत खरेदी करून नफा**\n"
                f"4. SuperTrend हिरवा झाला किंवा 3:15 वाजले → **परत खरेदी**\n\n_नवशिक्यांनी short sell टाळावे._\n",
                f"### 🔴 SELL (Short) – {a['sym']}\n"
                f"1. **Sell first** around **₹{t['entry']:.2f}** (intraday short, Qty **{q}**)\n"
                f"2. If price rises **above ₹{t['sl']:.2f}** → **buy back immediately** (Stoploss)\n"
                f"3. When price reaches **₹{t['tgt']:.2f}** → **buy back and book profit**\n"
                f"4. If SuperTrend turns green or it is 3:15 → **buy back**\n\n_Beginners should avoid short selling._\n")
    txt += L(f"\nजोखीम ₹{risk:.2f}/शेअर · संभाव्य नफा ₹{2 * risk:.2f}/शेअर (1:2) · विश्वास **{a['stats']['conf']}**",
             f"\nRisk ₹{risk:.2f}/share · potential profit ₹{2 * risk:.2f}/share (1:2) · confidence **{a['stats']['conf']}**")
    for w in a["warn"]:
        txt += f"\n\n{w}"
    return txt


def color_cell(v):
    s = str(v)
    if "BUY" in s or s.startswith("🟢"):
        return "background-color:#dcfce7;color:#14532d;font-weight:600"
    if "SELL" in s or s.startswith("🔴"):
        return "background-color:#fee2e2;color:#7f1d1d;font-weight:600"
    if s.startswith("🟡"):
        return "background-color:#fef9c3;color:#713f12"
    return ""


# ================================================================ charts
def intraday_chart(a, days, ltp, revision, extra=None, height=880):
    df = a["df"]
    sessions = sorted(set(df.index.date))[-days:]
    d = df[np.isin(df.index.date, sessions)].copy()
    d.index = d.index.tz_localize(None)
    start = d.index[0]

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.58, 0.1, 0.14, 0.18])
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name=a["sym"],
                                 increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.VWAP, name="VWAP", line=dict(color=PURPLE, width=1.6)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.EMA9, name="EMA 9", line=dict(color="#0ea5e9", width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.EMA21, name="EMA 21", line=dict(color=AMBER, width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.ST.where(d.ST_dir > 0), name="SuperTrend ↑",
                             line=dict(color=GREEN, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.ST.where(d.ST_dir < 0), name="SuperTrend ↓",
                             line=dict(color=RED, dash="dot")), 1, 1)

    p = d[d.PATTERN != ""]
    if len(p):
        bias = p.PATTERN.map(lambda x: PATTERNS[x][0])
        fig.add_trace(go.Scatter(
            x=p.index, y=np.where(bias >= 0, p.Low - 0.25 * p.ATR, p.High + 0.25 * p.ATR), mode="markers",
            name=L("कँडल पॅटर्न", "Candle pattern"),
            marker=dict(symbol="diamond", size=6, color=np.where(bias > 0, GREEN, np.where(bias < 0, RED, "#9ca3af"))),
            hovertext=[f"{x}: {PATTERNS[x][1]}" for x in p.PATTERN], hoverinfo="text"), 1, 1)

    tr = [t for t in a["trades"] if t["t"].tz_localize(None) >= start]
    for side, name, sym_, col, pos in ((1, "BUY", "triangle-up", GREEN, "bottom center"),
                                       (-1, "SELL", "triangle-down", RED, "top center")):
        tt = [t for t in tr if t["side"] == side]
        if tt:
            xs = [t["t"].tz_localize(None) for t in tt]
            ys = [d.loc[x, "Low"] - 0.6 * d.loc[x, "ATR"] if side == 1 else d.loc[x, "High"] + 0.6 * d.loc[x, "ATR"]
                  for x in xs]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers+text", text=[name] * len(xs), textposition=pos,
                textfont=dict(color=col, size=11), name=name, marker=dict(symbol=sym_, size=14, color=col),
                hovertext=[f"{name} @ ₹{t['entry']:.2f}<br>SL ₹{t['sl']:.2f} · Target ₹{t['tgt']:.2f}" for t in tt],
                hoverinfo="text"), 1, 1)
    ex = [t for t in tr if t["exit_t"] is not None]
    if ex:
        fig.add_trace(go.Scatter(
            x=[t["exit_t"].tz_localize(None) for t in ex], y=[t["exit"] for t in ex], mode="markers",
            name="Exit", marker=dict(symbol="x", size=11, line=dict(width=2),
                                     color=[GREEN if t["pnl"] > 0 else RED for t in ex]),
            hovertext=[f"Exit: {t['why']} @ ₹{t['exit']:.2f}<br>"
                       + L(f"{'नफा' if t['pnl'] > 0 else 'तोटा'} ₹{t['pnl']:+.2f}/शेअर (खर्च वजा)",
                           f"{'Profit' if t['pnl'] > 0 else 'Loss'} ₹{t['pnl']:+.2f}/share (after costs)")
                       for t in ex], hoverinfo="text"), 1, 1)

    lines = extra
    if lines is None and a["active"]:
        t = a["active"]
        lines = [(t["entry"], "Entry", BLUE), (t["sl"], "Stoploss", RED), (t["tgt"], "Target", GREEN)]
    for y, txt, col in lines or []:
        fig.add_hline(y=y, line_dash="dash", line_color=col, row=1, col=1,
                      annotation_text=f"{txt} ₹{y:.2f}", annotation_position="right", annotation_font_color=col)
    if ltp:
        fig.add_hline(y=ltp, line_dash="dot", line_color="#6b7280", row=1, col=1,
                      annotation_text=f"LIVE ₹{ltp:.2f}", annotation_position="left")

    fig.add_trace(go.Bar(x=d.index, y=d.Volume, marker_color=np.where(d.Close >= d.Open, GREEN, RED),
                         name="Volume", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.VOL20 * 1.2, name=L("Volume 1.2× सरासरी", "Volume 1.2× avg"),
                             line=dict(color="#6b7280", width=1, dash="dot")), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.RSI, name="RSI", line=dict(color="#6366f1")), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.ADX, name="ADX", line=dict(color="#78716c", width=1)), 3, 1)
    fig.add_hline(y=70, line_dash="dash", line_color=RED, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=GREEN, row=3, col=1)
    fig.add_hline(y=20, line_dash="dot", line_color="#78716c", row=3, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d.MACD_hist, marker_color=np.where(d.MACD_hist >= 0, GREEN, RED),
                         name="MACD hist", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.MACD, name="MACD", line=dict(color="#0ea5e9", width=1)), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.MACD_sig, name="Signal", line=dict(color=AMBER, width=1)), 4, 1)

    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")])
    fig.update_layout(height=height, xaxis_rangeslider_visible=False, margin=dict(l=10, r=90, t=30, b=10),
                      legend=dict(orientation="h", y=1.05), hovermode="closest", uirevision=revision)
    for i, ttl in enumerate([L("भाव", "Price"), "Vol", "RSI/ADX", "MACD"], 1):
        fig.update_yaxes(title_text=ttl, row=i, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig


def daily_chart(d, sym, extra=None):
    d = d.copy()
    d["DMA50"], d["DMA200"] = d.Close.rolling(50).mean(), d.Close.rolling(200).mean()
    d = d.iloc[-260:]
    d.index = d.index.tz_localize(None)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.8, 0.2])
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name=sym,
                                 increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.DMA50, name="50 DMA", line=dict(color=BLUE, width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d.DMA200, name="200 DMA", line=dict(color=AMBER, width=2)), 1, 1)
    cross = np.sign(d.DMA50 - d.DMA200).diff().fillna(0)
    gc, dc = d[cross > 0], d[cross < 0]
    fig.add_trace(go.Scatter(x=gc.index, y=gc.DMA50, mode="markers+text", text=["Golden Cross"] * len(gc),
                             textposition="bottom center", name=L("Golden Cross (खरेदी)", "Golden Cross (buy)"),
                             marker=dict(symbol="star", size=14, color=GREEN)), 1, 1)
    fig.add_trace(go.Scatter(x=dc.index, y=dc.DMA50, mode="markers+text", text=["Death Cross"] * len(dc),
                             textposition="top center", name=L("Death Cross (विक्री)", "Death Cross (sell)"),
                             marker=dict(symbol="x", size=12, color=RED)), 1, 1)
    for y, txt, col in extra or []:
        fig.add_hline(y=y, line_dash="dash", line_color=col, row=1, col=1,
                      annotation_text=f"{txt} ₹{y:.2f}", annotation_position="right", annotation_font_color=col)
    fig.add_trace(go.Bar(x=d.index, y=d.Volume, marker_color=np.where(d.Close >= d.Open, GREEN, RED),
                         showlegend=False), 2, 1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=560, xaxis_rangeslider_visible=False, margin=dict(l=10, r=90, t=30, b=10),
                      legend=dict(orientation="h", y=1.06))
    return fig


# ================================================================ page
st.set_page_config(page_title="Share Assistant", page_icon="📈", layout="wide")

with st.sidebar:
    lang = st.radio("भाषा / Language", ["मराठी", "English"], horizontal=True, key="lang")
    set_lang("en" if lang == "English" else "mr")

auth.gate()  # मोबाइल / internet वरून आल्यास password

with st.sidebar:
    st.header(L("⚙️ सेटिंग्ज", "⚙️ Settings"))
    chosen = st.multiselect(L("वॉचलिस्ट (Nifty शेअर्स)", "Watchlist (Nifty stocks)"), list(WATCHLIST),
                            default=list(WATCHLIST)[:15])
    extra = st.text_input(L("इतर NSE शेअर (स्वल्पविराम देऊन, उदा. TATAPOWER, IRCTC)",
                            "Other NSE stocks (comma separated, e.g. TATAPOWER, IRCTC)"))
    symbols = tuple(dict.fromkeys(chosen + [x.strip().upper() for x in extra.split(",") if x.strip()]))
    angel_ready = angel.load_config() is not None
    source = st.radio(L("शेअर डेटा कुठून?", "Stock data source"), ["Angel One (live)", "Yahoo (delayed)"],
                      index=0 if angel_ready else 1, horizontal=True)
    if source.startswith("Angel") and not angel_ready:
        st.error(L("angel_config.toml भरलेली नाही – Yahoo वापरत आहे.", "angel_config.toml not filled – using Yahoo."))
    SRC = "angel" if source.startswith("Angel") and angel_ready else "yahoo"
    scan_iv = st.radio(L("स्कॅनर कँडल वेळ", "Scanner candle size"), ["5m", "15m"], horizontal=True)
    capital = st.number_input(L("तुमचे भांडवल (₹)", "Your capital (₹)"), min_value=1000, value=100000, step=5000)
    risk_pct = st.slider(L("एका ट्रेडमध्ये जास्तीत जास्त तोटा (% भांडवल)", "Max loss per trade (% of capital)"),
                         0.25, 3.0, 1.0, 0.25)
    only_trusted = st.checkbox(L("फक्त 🟢/🟡 विश्वासाचे कॉल दाखवा", "Show only 🟢/🟡 confidence calls"), value=True)
    auto = st.checkbox(L("स्कॅनर दर 60 सेकंदाला आपोआप refresh", "Auto-refresh scanner every 60 s"), value=True)
    if st.button(L("🔄 सर्व डेटा आत्ता refresh करा", "🔄 Refresh all data now"), width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption(L("शेअर: ", "Stocks: ") + ("Angel One" if SRC == "angel" else "Yahoo Finance")
               + L(" · बातम्या: ET, Livemint, Business Standard, NDTV Profit, Google News (दर 5 मि.)",
                   " · News: ET, Livemint, Business Standard, NDTV Profit, Google News (every 5 min)"))
    if auth.is_local():
        st.divider()
        st.subheader(L("📱 मोबाइलवर उघडा", "📱 Open on mobile"))
        auth.password_box()
        url_file = Path(__file__).parent / "tunnel_url.txt"
        if url_file.exists() and auth.has_password():
            import segno
            url = url_file.read_text(encoding="utf-8").strip()
            st.markdown(L("मोबाइलच्या कॅमेऱ्याने हा QR स्कॅन करा (कुठल्याही WiFi / 4G वरून चालेल):",
                          "Scan this QR with your phone camera (works on any WiFi / 4G):"))
            st.html(segno.make(url, error="m").svg_inline(scale=4, dark="#111", light="#fff"))
            st.code(url, language=None)
            st.caption(L("संगणक / ॲप restart केल्यावर ही link बदलते – परत स्कॅन करा. मोबाइलवर उघडल्यावर "
                         "ब्राउझर मेनू → 'Add to Home screen' करा.",
                         "This link changes when the PC/app restarts – scan again. On the phone use "
                         "browser menu → 'Add to Home screen'."))
        with st.expander(L("☁️ Cloud (लॅपटॉपशिवाय मोबाइल ॲप)", "☁️ Cloud (mobile app without laptop)")):
            st.caption(L("Streamlit Cloud च्या Secrets मध्ये paste करायचा मजकूर तयार करते. "
                         "GitHub token (फक्त 'gist' परवानगी) टाकल्यास 'माझे शेअर्स' कायम साठवले जातात.",
                         "Creates the text to paste into Streamlit Cloud Secrets. "
                         "With a GitHub token ('gist' scope only) 'My positions' are stored permanently."))
            with st.form("cloud_secrets", clear_on_submit=True):
                gtok = st.text_input("GitHub token (gist)", type="password")
                if st.form_submit_button(L("📄 Secrets फाईल बनवा", "📄 Create secrets file")):
                    import cloud
                    ok, msg = cloud.make_secrets(gtok)
                    if ok:
                        st.success(L("Notepad मध्ये उघडली – Ctrl+A, Ctrl+C करून Cloud Secrets मध्ये paste करा.",
                                     "Opened in Notepad – Ctrl+A, Ctrl+C and paste into Cloud Secrets."))
                    elif msg == "password":
                        st.error(L("आधी वर 🔐 मोबाइल password ठरवा.", "Set the 🔐 mobile password above first."))
                    else:
                        st.error(L("angel_config.toml सापडली नाही.", "angel_config.toml not found."))

st.title(L("📈 शेअर मार्केट सहाय्यक – इंट्राडे + दीर्घकालीन", "📈 Share Market Assistant – Intraday + Long term"))
now = dt.datetime.now(IST)
phase, trade_ok, market_live = market_phase(now)
st.markdown(f"**{now.strftime('%d %b %Y, %I:%M %p')} IST** — {phase}")
st.warning(L("⚠️ फक्त अभ्यास/माहितीसाठी. कोणताही कॉल 100% अचूक नसतो – प्रत्येक शेअरची खरी अचूकता % दाखवली आहे. "
             "नेहमी Stoploss लावा, आधी काही दिवस कागदावर (paper trading) सराव करा.",
             "⚠️ For learning only. No call is 100% accurate – each stock's real accuracy % is shown. "
             "Always use a stoploss and paper-trade for a few days first."))

with st.spinner(L("ग्लोबल मार्केट व बातम्या आणत आहे...", "Loading global markets and news...")):
    allidx = get_daily_change(tuple(GLOBAL + MACRO + INDIA))
    mkt_news = market_news()


def chg(t):
    return float(allidx.loc[t, "chg"]) if t in allidx.index else 0.0


eq = [chg(t) for t in GLOBAL if t in allidx.index]
g = (np.mean(eq) / 0.75) if eq else 0.0
g -= 0.5 if chg("CL=F") > 1.5 else 0
g -= 0.5 if chg("USDINR=X") > 0.3 else 0
g -= 0.5 if chg("^INDIAVIX") > 5 else 0
news_m = news.mood(mkt_news, 24)
global_score = float(np.clip(g + news_m, -1.5, 1.5))
mood = (L("🟢 सकारात्मक", "🟢 Positive") if global_score > 0.4 else
        L("🔴 नकारात्मक", "🔴 Negative") if global_score < -0.4 else L("🟡 संमिश्र", "🟡 Mixed"))

fresh = news.fresh(mkt_news, 60)
if fresh:
    with st.container(border=True):
        st.markdown(L(f"**🆕 मागील 1 तासातील बातम्या ({len(fresh)})**", f"**🆕 News in the last hour ({len(fresh)})**"))
        show_news(fresh, 4)

tabs = st.tabs([L("🎯 आज काय घ्यावे", "🎯 What to buy today"), L("💼 माझे शेअर्स (कधी विकायचे)", "💼 My positions (when to sell)"),
                L("📈 Live चार्ट", "📈 Live chart"), L("📅 दीर्घकालीन", "📅 Long term"),
                L("🌍 मार्केट मूड व बातम्या", "🌍 Market mood & news"), L("📚 शिका", "📚 Learn")])


def analyse_all(syms, iv):
    h = hist_data(SRC, ("NIFTY",) + syms, iv)
    t = today_data(SRC, ("NIFTY",) + syms, iv)
    data = combine(h, t)
    nifty = data.pop("NIFTY", None)
    with ThreadPoolExecutor(max_workers=8) as ex:
        nmap = dict(zip(data, ex.map(stock_news, data)))
    tnow = dt.datetime.now(IST)
    return {s: engine.analyse(s, df, iv, nifty, tnow, news.mood(nmap[s]), global_score, capital, risk_pct)
            for s, df in data.items()}


# ---------------------------------------------------------------- tab 1: picks
@st.fragment(run_every=60 if auto and market_live else None)
def picks_tab():
    if not symbols:
        st.info(L("डाव्या बाजूला वॉचलिस्टमध्ये शेअर निवडा.", "Pick stocks in the watchlist on the left."))
        return
    with st.spinner(L("शेअर्सचा डेटा, बातम्या व 30 दिवसांचा हिशोब तयार करत आहे (पहिल्यांदा ~1 मिनिट)...",
                      "Loading stock data, news and 30-day accuracy (first time ~1 minute)...")):
        res = analyse_all(symbols, scan_iv)
        daily = daily_data(SRC, symbols)
    lt = [engine.long_term(s, d) for s, d in daily.items()]
    quotes = live_quotes(SRC, tuple(res))

    st.caption(L("मार्केट मूड", "Market mood") + f" **{mood}** · " + L("अपडेट", "Updated") + " "
               + dt.datetime.now(IST).strftime("%H:%M:%S")
               + (L(" · दर 60 सेकंदाला आपोआप", " · auto every 60 s") if auto and market_live else ""))
    if not trade_ok:
        st.info(L("आत्ता नवीन इंट्राडे ट्रेडची वेळ नाही (9:30–2:30 मध्येच नवीन कॉल). खाली शेवटच्या स्थितीवर आधारित.",
                  "Not a time for new intraday trades (new calls only 9:30–2:30). Below is based on the last state."))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(L("⚡ इंट्राडे कॉल (आजच घ्या-आजच विका)", "⚡ Intraday calls (buy & sell same day)"))
        act = [a for a in res.values() if a["active"]]
        weak = [a for a in act if a["stats"]["conf"].startswith(("🔴", "⚪"))]
        show = [a for a in act if a not in weak] if only_trusted else act
        order = {"🟢": 0, "🟡": 1, "⚪": 2, "🔴": 3}
        show.sort(key=lambda a: (order.get(a["stats"]["conf"][0], 4), -a["stats"]["pf"]))
        if not show:
            st.info(L("आत्ता एकाही शेअरमध्ये सर्व अटी पूर्ण झालेला कॉल नाही. **थांबा** – हाही योग्य निर्णय आहे.",
                      "No stock meets all conditions right now. **Wait** – that is also a good decision."))
        for a in show[:8]:
            with st.container(border=True):
                q = quotes.get(a["sym"])
                call_card(a, q["ltp"] if q else None)
        if weak and only_trusted:
            st.caption(L("कमी विश्वासाचे (लपवले): ", "Low confidence (hidden): ")
                       + ", ".join(f"{a['sym']} {a['label']}" for a in weak))
        st.markdown(L("**👀 जवळचे उमेदवार (कॉल येऊ शकतो):**", "**👀 Close candidates (a call may come):**"))
        near = sorted([a for a in res.values() if not a["active"]],
                      key=lambda a: -max(a["score"][1], a["score"][-1]))[:5]
        for a in near:
            side = 1 if a["score"][1] >= a["score"][-1] else -1
            st.markdown(f"- **{a['sym']}** – {'BUY' if side == 1 else 'SELL'} {a['score'][side]}/9 · "
                        + L("बाकी: ", "missing: ") + missing_text(a, side) + " · "
                        + L("विश्वास ", "confidence ") + a["stats"]["conf"])
    with c2:
        st.subheader(L("🏦 दीर्घकालीन (महिने-वर्षे ठेवा)", "🏦 Long term (hold for months/years)"))
        good = sorted([x for x in lt if x["verdict"].startswith("🟢")], key=lambda x: -x["score"])
        if not good:
            st.info(L("आत्ता कोणताही शेअर दीर्घकालीन निकषांत पूर्ण बसत नाही.", "No stock fully meets long-term rules right now."))
        for x in good[:6]:
            with st.container(border=True):
                st.markdown(f"**{x['verdict']} – {x['sym']}** · ₹{x['price']} · " + L("स्कोअर", "score") + f" {x['score']}/6")
                st.markdown(L(f"खरेदी पातळी ~**₹{x['buy_lvl']}** · बाहेर पडा: बंद भाव **₹{x['exit_lvl']}** खाली गेल्यास",
                              f"Buy level ~**₹{x['buy_lvl']}** · Exit if close goes below **₹{x['exit_lvl']}**"))
                st.caption(x["why"])
        avoid = [x["sym"] for x in lt if x["verdict"].startswith("🔴")]
        if avoid:
            st.markdown(L("🔴 **दीर्घकालीन टाळा:** ", "🔴 **Avoid for long term:** ") + ", ".join(avoid))

    with st.expander(L("📒 प्रत्येक शेअरची अचूकता (मागील ~30 दिवस, याच नियमांनी, खर्च वजा)",
                       "📒 Accuracy per stock (last ~30 days, same rules, after costs)"), expanded=True):
        rows = [{L("शेअर", "Stock"): a["sym"], L("आत्ता", "Now"): a["label"], L("विश्वास", "Confidence"): a["stats"]["conf"],
                 L("ट्रेड", "Trades"): a["stats"]["n"], L("जिंकले %", "Win %"): round(a["stats"]["win"], 1),
                 "Profit Factor": round(min(a["stats"]["pf"], 99), 2),
                 L("एकूण नफा %", "Total profit %"): round(a["stats"]["total_pct"], 2),
                 L("BUY अटी", "BUY checks"): f"{a['score'][1]}/9", L("SELL अटी", "SELL checks"): f"{a['score'][-1]}/9",
                 L("बातमी मूड", "News mood"): round(a["news"], 2), L("भाव", "Price"): round(a["price"], 2),
                 L("आज %", "Today %"): round(a["day_chg"], 2)} for a in res.values()]
        if rows:
            t = pd.DataFrame(rows).sort_values(L("एकूण नफा %", "Total profit %"), ascending=False)
            st.dataframe(t.style.map(color_cell, subset=[L("आत्ता", "Now"), L("विश्वास", "Confidence")]).format(precision=2),
                         width="stretch", hide_index=True)
            tot = sum(a["stats"]["n"] for a in res.values())
            wins = sum(a["stats"]["wins"] for a in res.values())
            st.caption(L(f"सर्व मिळून: {tot} ट्रेड, {wins / max(tot, 1) * 100:.1f}% जिंकले. Target जोखमीच्या 2 पट असल्याने "
                         "~35-40% जिंकले तरी एकूण नफा होऊ शकतो. Profit Factor > 1 = नफा, < 1 = तोटा. भूतकाळ भविष्याची हमी नाही.",
                         f"Overall: {tot} trades, {wins / max(tot, 1) * 100:.1f}% won. Since target is 2× risk, "
                         "even ~35-40% wins can be profitable. Profit Factor > 1 = profit, < 1 = loss. Past is no guarantee."))
    with st.expander(L("📊 दीर्घकालीन पूर्ण तक्ता", "📊 Long-term full table")):
        if lt:
            t = pd.DataFrame([{L("शेअर", "Stock"): x["sym"], L("भाव", "Price"): x["price"], L("निर्णय", "Verdict"): x["verdict"],
                               L("स्कोअर", "Score"): x["score"], L("खरेदी पातळी (50 DMA)", "Buy level (50 DMA)"): x["buy_lvl"],
                               L("Exit: बंद भाव याखाली", "Exit: close below"): x["exit_lvl"],
                               L("1 वर्ष %", "1 year %"): x["ret1y"], L("6 महिने %", "6 months %"): x["ret6m"],
                               L("उच्चांकापासून %", "From high %"): x["from_hi"], "RSI": x["rsi"],
                               L("कारणे", "Reasons"): x["why"]} for x in lt]).sort_values(L("स्कोअर", "Score"), ascending=False)
            st.dataframe(t.style.map(color_cell, subset=[L("निर्णय", "Verdict")]).format(precision=2),
                         width="stretch", hide_index=True)
    missing = [s for s in symbols if s not in res]
    if missing:
        st.caption(L("डेटा न मिळालेले: ", "No data for: ") + ", ".join(missing))


with tabs[0]:
    picks_tab()

# ---------------------------------------------------------------- tab 2: my positions
with tabs[1]:
    st.markdown(L("तुम्ही घेतलेले शेअर्स इथे टाका – ॲप live सांगेल **🟢 HOLD / 🟡 सावध / 🔴 आत्ताच विका**, "
                  "trailing Stoploss आणि Target सह.",
                  "Add shares you bought – the app tells you live **🟢 HOLD / 🟡 CAUTION / 🔴 SELL NOW** "
                  "with trailing stoploss and targets."))
    st.caption(L("साठवण: तुमच्या GitHub मधील खाजगी gist (कायम राहते)", "Storage: private gist in your GitHub (permanent)")
               if positions.storage() == "github" else
               L("साठवण: याच संगणकावर positions.json", "Storage: positions.json on this computer"))
    with st.expander(L("➕ नवीन शेअर जोडा", "➕ Add a position"), expanded=not positions.load()):
        with st.form("add_pos", clear_on_submit=True):
            c = st.columns(3)
            psym = c[0].selectbox(L("शेअर", "Stock"), list(dict.fromkeys(list(symbols) + list(WATCHLIST))))
            pother = c[0].text_input(L("किंवा इतर NSE शेअर", "or another NSE symbol"))
            pkind = c[1].radio(L("प्रकार", "Type"), ["intraday", "long"], horizontal=True,
                               format_func=lambda k: L("इंट्राडे", "Intraday") if k == "intraday" else L("दीर्घकालीन (delivery)", "Long term (delivery)"))
            pside = c[1].radio(L("दिशा", "Side"), ["long", "short"], horizontal=True,
                               format_func=lambda s: L("खरेदी (Buy)", "Buy") if s == "long" else L("Short sell (फक्त इंट्राडे)", "Short sell (intraday only)"))
            pprice = c[2].number_input(L("खरेदी भाव ₹", "Buy price ₹"), min_value=0.0, step=0.05, format="%.2f")
            pqty = c[2].number_input("Qty", min_value=1, step=1, value=1)
            c2 = st.columns(4)
            pdate = c2[0].date_input(L("तारीख", "Date"), value=now.date())
            ptime = c2[1].time_input(L("वेळ (इंट्राडे साठी)", "Time (for intraday)"), value=now.time().replace(second=0, microsecond=0))
            psl = c2[2].number_input(L("तुमचा SL ₹ (ऐच्छिक, 0 = ॲप ठरवेल)", "Your SL ₹ (optional, 0 = auto)"), min_value=0.0, step=0.05)
            ptgt = c2[3].number_input(L("तुमचे Target ₹ (ऐच्छिक)", "Your target ₹ (optional)"), min_value=0.0, step=0.05)
            if st.form_submit_button(L("➕ जोडा", "➕ Add"), type="primary"):
                sym_ = (pother.strip().upper() or psym)
                if pprice <= 0:
                    st.error(L("खरेदी भाव टाका.", "Enter the buy price."))
                elif pkind == "long" and pside == "short":
                    st.error(L("दीर्घकालीनमध्ये short sell करता येत नाही.", "Short selling is not allowed for long term."))
                else:
                    positions.add({"sym": sym_, "kind": pkind, "side": pside, "price": float(pprice), "qty": int(pqty),
                                   "time": dt.datetime.combine(pdate, ptime).replace(tzinfo=IST).isoformat(),
                                   "sl": float(psl) or None, "target": float(ptgt) or None})
                    st.success(L(f"{sym_} जोडला.", f"{sym_} added."))
                    st.rerun()


@st.fragment(run_every=5 if market_live else None)
def positions_view():
    items = positions.load()
    if not items:
        st.info(L("अजून एकही शेअर जोडलेला नाही. वर ➕ मधून जोडा.", "No positions yet. Add one above with ➕."))
        return
    qs = live_quotes(SRC, tuple({p["sym"] for p in items}))
    tnow = dt.datetime.now(IST)
    total = 0.0
    for p in items:
        sym = p["sym"]
        q = qs.get(sym)
        with st.container(border=True):
            try:
                if p["kind"] == "intraday":
                    data = one_stock(sym, "5m")
                    raw = engine.merge_live(data[sym], q, 5)
                    a = engine.analyse(sym, raw, "5m", data.get("NIFTY"), tnow, news.mood(stock_news(sym)),
                                       global_score, capital, risk_pct)
                    ltp = q["ltp"] if q else a["price"]
                    adv = positions.intraday(p, a, ltp, tnow)
                else:
                    dd = daily_data(SRC, (sym,))
                    ltp = q["ltp"] if q else float(dd[sym].Close.iloc[-1])
                    adv = positions.long_term(p, dd[sym], ltp)
            except Exception as e:
                st.error(L(f"{sym}: डेटा मिळाला नाही ({e})", f"{sym}: could not load data ({e})"))
                if st.button(L("🗑 काढा", "🗑 Remove"), key=f"del_{p['id']}"):
                    positions.remove(p["id"])
                    st.rerun()
                continue
            total += adv["pnl"]
            kind = L("इंट्राडे", "Intraday") if p["kind"] == "intraday" else L("दीर्घकालीन", "Long term")
            side = L("खरेदी", "Buy") if p["side"] == "long" else "Short"
            h1, h2 = st.columns([5, 1])
            h1.markdown(f"### {adv['label']} — {sym}")
            h1.caption(f"{kind} · {side} · Qty {p['qty']} · " + L("घेतले", "Entered") + " "
                       + pd.Timestamp(p["time"]).strftime("%d-%b %H:%M"))
            if h2.button(L("🗑 काढा", "🗑 Remove"), key=f"del_{p['id']}"):
                positions.remove(p["id"])
                st.rerun()
            m = st.columns(5)
            m[0].metric(L("खरेदी भाव", "Buy price"), f"₹{p['price']:.2f}")
            m[1].metric(L("आत्ताचा भाव", "Current price"), f"₹{adv['ltp']:.2f}")
            m[2].metric(L("नफा / तोटा", "P&L"), f"₹{adv['pnl']:+,.0f}", f"{adv['pnl_pct']:+.2f}%")
            if p["kind"] == "intraday":
                m[3].metric(L("Stoploss (आत्ता)", "Stoploss (now)"), f"₹{adv['sl']:.2f}")
                m[4].metric("Target 1 / 2", f"₹{adv['t1']:.2f} / ₹{adv['t2']:.2f}")
            else:
                m[3].metric(L("Exit: बंद भाव याखाली", "Exit: close below"), f"₹{adv['exit_lvl']:.2f}")
                m[4].metric(L("आणखी घेण्याची पातळी (50 DMA)", "Add-more level (50 DMA)"), f"₹{adv['add_lvl']:.2f}")
            for x in adv["sell"]:
                st.markdown(f"🔴 {x}")
            for x in adv["caution"]:
                st.markdown(f"🟡 {x}")
            if adv["good"]:
                st.markdown("🟢 " + " · ".join(adv["good"]))
            if p["kind"] == "intraday" and adv.get("trail"):
                st.caption("🔒 " + adv["trail"])
            with st.expander(L("📈 चार्ट पाहा", "📈 Show chart")):
                if p["kind"] == "intraday":
                    lines = [(p["price"], L("खरेदी", "Entry"), BLUE), (adv["sl"], "SL", RED),
                             (adv["t1"], "T1", GREEN), (adv["t2"], "T2", GREEN)]
                    st.plotly_chart(intraday_chart(a, 1, adv["ltp"] if q else None, f"pos-{p['id']}", lines, 640),
                                    width="stretch", key=f"pc_{p['id']}")
                else:
                    lines = [(p["price"], L("खरेदी", "Entry"), BLUE), (adv["exit_lvl"], "Exit", RED)]
                    st.plotly_chart(daily_chart(dd[sym], sym, lines), width="stretch", key=f"pc_{p['id']}")
    st.metric(L("एकूण नफा / तोटा", "Total P&L"), f"₹{total:+,.0f}")
    st.caption(L("अपडेट ", "Updated ") + tnow.strftime("%H:%M:%S")
               + (L(" · दर 5 सेकंदाला", " · every 5 s") if market_live else ""))
    with st.expander(L("ℹ️ विकायचे नियम", "ℹ️ Selling rules")):
        st.markdown(L("""
**इंट्राडे:**
- **SL** = खरेदी − 1.5 × ATR (किंवा तुमचा). खरेदी ते SL अंतर = **1R**.
- भाव **+1R** झाला → SL खरेदी भावावर (आता तोटा नाही). नंतर SL **SuperTrend सोबत वर सरकतो** (trailing).
- **Target 1 (+1R)** → अर्धे शेअर्स विका · **Target 2 (+2R)** → सर्व विका.
- **🔴 आत्ताच विका:** SL तुटला · Target 2 · SuperTrend उलटला · VWAP व EMA दोन्ही तुटले · 3:15 वाजले.
- **🟡 सावध:** Target 1 · RSI 75+ · विरोधी कँडल पॅटर्न · SL अगदी जवळ · बातम्या/Nifty विरोधात.

**दीर्घकालीन:**
- **🔴 विका:** बंद भाव 200 DMA च्या 2% खाली · Death Cross · तुमचा SL.
- **🟡 सावध:** 20%+ नफ्यात आणि 50 DMA तुटला (अर्धे विका) · RSI 78+ (थोडा नफा घ्या).
- 20%+ नफा झाल्यावर Exit पातळी 50 DMA जवळ सरकते – नफा सुरक्षित राहतो.
""", """
**Intraday:**
- **SL** = entry − 1.5 × ATR (or yours). Entry-to-SL distance = **1R**.
- Price reaches **+1R** → SL moves to entry (no loss now). Then SL **trails with SuperTrend**.
- **Target 1 (+1R)** → sell half · **Target 2 (+2R)** → sell all.
- **🔴 SELL NOW:** SL hit · Target 2 · SuperTrend reversed · both VWAP and EMA broken · 3:15.
- **🟡 CAUTION:** Target 1 · RSI 75+ · opposite candle pattern · SL very close · news/Nifty against you.

**Long term:**
- **🔴 SELL:** close 2% below 200 DMA · Death Cross · your SL.
- **🟡 CAUTION:** 20%+ profit and 50 DMA broken (sell half) · RSI 78+ (book some profit).
- After 20%+ profit the exit level moves up near the 50 DMA – locking in profit.
"""))


with tabs[1]:
    positions_view()

# ---------------------------------------------------------------- tab 3: live chart
with tabs[2]:
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    chart_sym = c1.selectbox(L("शेअर निवडा", "Choose stock"), list(symbols) or ["SBIN"])
    iv_opts = ["1m", "3m", "5m", "15m"] if SRC == "angel" else ["1m", "5m", "15m"]
    chart_iv = c2.radio(L("कँडल वेळ", "Candle size"), iv_opts, index=iv_opts.index("5m"), horizontal=True)
    chart_days = c3.radio(L("किती दिवस दाखवायचे", "Days to show"), [1, 2, 5], index=0, horizontal=True)
    live_on = c4.toggle(L("🔴 Live (दर 3 सेकंद)", "🔴 Live (every 3 s)"), value=True, disabled=SRC != "angel")
    if SRC != "angel":
        st.caption(L("Live साठी Angel One निवडा.", "Choose Angel One for live updates."))


@st.fragment(run_every=3 if (live_on and SRC == "angel" and market_live) else None)
def live_chart():
    data = one_stock(chart_sym, chart_iv)
    if chart_sym not in data:
        st.error(L(f"{chart_sym} चा डेटा मिळाला नाही.", f"No data for {chart_sym}."))
        return
    q = live_quotes(SRC, (chart_sym,)).get(chart_sym) if live_on else None
    raw = engine.merge_live(data[chart_sym], q, engine.IV_MIN[chart_iv])
    items = stock_news(chart_sym)
    a = engine.analyse(chart_sym, raw, chart_iv, data.get("NIFTY"), dt.datetime.now(IST),
                       news.mood(items), global_score, capital, risk_pct)

    ltp = q["ltp"] if q else a["price"]
    pc = q["prev_close"] if q else None
    s = a["stats"]
    m = st.columns(6)
    m[0].metric(L("LIVE भाव", "LIVE price") if q else L("भाव", "Price"), f"₹{ltp:,.2f}",
                f"{(ltp / pc - 1) * 100:+.2f}%" if pc else f"{a['day_chg']:+.2f}%")
    m[1].metric(L("कॉल", "Call"), a["label"])
    m[2].metric(L("BUY अटी", "BUY checks"), f"{a['score'][1]}/9")
    m[3].metric(L("SELL अटी", "SELL checks"), f"{a['score'][-1]}/9")
    m[4].metric(L("विश्वास (30 दिवस)", "Confidence (30 days)"), s["conf"],
                L(f"{s['win']:.0f}% जिंकले · {s['n']} ट्रेड", f"{s['win']:.0f}% won · {s['n']} trades"), delta_color="off")
    m[5].metric(L("बातमी मूड", "News mood"), f"{a['news']:+.2f}")
    st.caption(L("अपडेट ", "Updated ") + dt.datetime.now(IST).strftime("%H:%M:%S")
               + (L(" · एक्सचेंज वेळ ", " · exchange time ") + q["time"].strftime("%H:%M:%S") if q else "")
               + (" · 🔴 LIVE" if live_on and SRC == "angel" and market_live else L(" · मार्केट बंद/Live बंद", " · market closed/live off"))
               + L(f" · अटी शेवटच्या पूर्ण कँडलवर ({a['last_t'].strftime('%H:%M')})",
                   f" · checks on last completed candle ({a['last_t'].strftime('%H:%M')})"))

    left, right = st.columns([3, 1])
    with left:
        st.plotly_chart(intraday_chart(a, chart_days, ltp if q else None, f"{chart_sym}-{chart_iv}-{chart_days}"),
                        width="stretch", key="live_chart")
    with right:
        with st.container(border=True):
            st.markdown(plan_md(a))
        side = a["side"] or (1 if a["score"][1] >= a["score"][-1] else -1)
        st.markdown(f"**✅ {'BUY' if side == 1 else 'SELL'} checklist:**")
        for name, meaning, ok, must in a["check"][side]:
            st.markdown(f"{'✅' if ok else '❌'} {meaning}" + ("" if must else L(" _(3 पैकी 2)_", " _(2 of 3)_")))
        st.markdown(L(f"**📒 या शेअरवर मागील ~30 दिवस:**  \n{s['n']} ट्रेड · ✅ {s['wins']} · ❌ {s['n'] - s['wins']}  \n"
                      f"एकूण **{s['total_pct']:+.2f}%** (खर्च वजा) · PF {min(s['pf'], 99):.2f}",
                      f"**📒 This stock, last ~30 days:**  \n{s['n']} trades · ✅ {s['wins']} · ❌ {s['n'] - s['wins']}  \n"
                      f"Total **{s['total_pct']:+.2f}%** (after costs) · PF {min(s['pf'], 99):.2f}"))
        recent_p = a["df"][a["df"].PATTERN != ""].tail(3)
        if len(recent_p):
            st.markdown(L("**🕯 अलीकडील कँडल पॅटर्न:**", "**🕯 Recent candle patterns:**"))
            for ts, row in recent_p.iterrows():
                st.markdown(f"- {ts.strftime('%H:%M')} **{row.PATTERN}** – {PATTERNS[row.PATTERN][1]}")

    with st.expander(L("ℹ️ चार्ट कसा वाचायचा?", "ℹ️ How to read the chart")):
        st.markdown(L("""
- **▲ BUY / ▼ SELL** – सर्व अटी पूर्ण झाल्यावर, **पुढच्या कँडलच्या सुरुवातीला** घेतलेला ट्रेड
- **✕ Exit** – Target / Stoploss / ट्रेंड उलटला / 3:15. हिरवा ✕ = नफा, लाल ✕ = तोटा (माउस नेल्यास तपशील)
- **◆** कँडल पॅटर्न (माउस नेल्यास अर्थ) · **निळी/लाल/हिरवी रेषा** = चालू कॉलचे Entry/Stoploss/Target · **राखाडी** = LIVE भाव
- **Volume मधील ठिपक्यांची रेषा** = सरासरीच्या 1.2 पट; त्यावर गेलेली कँडल = खरी हालचाल
- **RSI/ADX** – ADX (राखाडी) 20 च्या वर = ट्रेंड मजबूत; खाली = भाव बाजूला सरकत आहे, ट्रेड टाळा
- कॉल **फक्त पूर्ण झालेल्या कँडलवर** येतो – चालू कँडल हलत असताना कॉल बदलत नाही
""", """
- **▲ BUY / ▼ SELL** – trade taken at the **start of the next candle** after all conditions are met
- **✕ Exit** – Target / Stoploss / trend reversed / 3:15. Green ✕ = profit, red ✕ = loss (hover for details)
- **◆** candle pattern (hover for meaning) · **blue/red/green lines** = current call's Entry/Stoploss/Target · **grey** = LIVE price
- **Dotted line in Volume** = 1.2× average; candles above it = real moves
- **RSI/ADX** – ADX (grey) above 20 = strong trend; below = sideways, avoid trading
- Calls come **only on completed candles** – they don't change while the current candle is moving
"""))
    with st.expander(f"📰 {WATCHLIST.get(chart_sym, chart_sym)} – " + L("बातम्या", "news") + f" ({len(items)})"):
        show_news(items, 12)
    dd = daily_data(SRC, (chart_sym,))
    if chart_sym in dd:
        x = engine.long_term(chart_sym, dd[chart_sym])
        st.info(L(f"🏦 **दीर्घकालीन दृष्टिकोन:** {x['verdict']} (स्कोअर {x['score']}/6) · खरेदी पातळी ~₹{x['buy_lvl']} · Exit < ₹{x['exit_lvl']}",
                  f"🏦 **Long-term view:** {x['verdict']} (score {x['score']}/6) · buy level ~₹{x['buy_lvl']} · exit < ₹{x['exit_lvl']}"))


with tabs[2]:
    live_chart()

# ---------------------------------------------------------------- tab 4: long term
with tabs[3]:
    if symbols:
        lsym = st.selectbox(L("शेअर निवडा ", "Choose stock "), list(symbols), key="lt_sym")
        dd = daily_data(SRC, (lsym,))
        if lsym in dd:
            x = engine.long_term(lsym, dd[lsym])
            c = st.columns(4)
            c[0].metric(L("निर्णय", "Verdict"), x["verdict"])
            c[1].metric(L("भाव", "Price"), f"₹{x['price']}",
                        L(f"1 वर्ष {x['ret1y']}%", f"1 year {x['ret1y']}%") if x["ret1y"] is not None else None)
            c[2].metric(L("खरेदी पातळी (50 DMA)", "Buy level (50 DMA)"), f"₹{x['buy_lvl']}")
            c[3].metric(L("Exit (बंद भाव याखाली)", "Exit (close below)"), f"₹{x['exit_lvl']}")
            st.plotly_chart(daily_chart(dd[lsym], lsym), width="stretch")
            st.markdown(L("**कारणे:** ", "**Reasons:** ") + x["why"])
            st.markdown(L("""
**दीर्घकालीन नियम (सोपे):**
- **कधी घ्यायचे:** भाव 200 DMA (नारिंगी) च्या वर, 50 DMA (निळी) 200 DMA च्या वर, आणि भाव **50 DMA जवळ** परत आला की टप्प्याटप्प्याने (2-3 हप्त्यांत) घ्या.
- **कधी विकायचे:** आठवड्याचा **बंद भाव 200 DMA च्या 2% खाली** गेला, किंवा **Death Cross (✕)** झाला तर बाहेर पडा/कमी करा.
- **⭐ Golden Cross** = 50 DMA ने 200 DMA ला खालून वर ओलांडले – दीर्घ तेजीची सुरुवात मानली जाते.
- दीर्घकालीन गुंतवणुकीसाठी कंपनीचा नफा, कर्ज, व्यवस्थापन हेही तपासा – हे ॲप फक्त भावाचा अभ्यास करते.
""", """
**Long-term rules (simple):**
- **When to buy:** price above the 200 DMA (orange), 50 DMA (blue) above the 200 DMA, and price pulls back **near the 50 DMA** – buy in 2-3 parts.
- **When to sell:** weekly **close 2% below the 200 DMA**, or a **Death Cross (✕)** – exit or reduce.
- **⭐ Golden Cross** = 50 DMA crosses above 200 DMA – often the start of a long uptrend.
- For long-term investing also check company profits, debt and management – this app studies price only.
"""))
        else:
            st.error(L("दैनिक डेटा मिळाला नाही.", "Daily data not available."))

# ---------------------------------------------------------------- tab 5: market mood
with tabs[4]:
    st.subheader(L(f"आजचा एकूण मूड: {mood}  (स्कोअर {global_score:+.2f} · बातम्यांचा मूड {news_m:+.2f})",
                   f"Overall mood today: {mood}  (score {global_score:+.2f} · news mood {news_m:+.2f})"))
    for title, group in ((L("🇮🇳 भारत", "🇮🇳 India"), INDIA), (L("🌍 जागतिक बाजार", "🌍 Global markets"), GLOBAL),
                         (L("💰 कमोडिटी / चलन", "💰 Commodities / currency"), MACRO)):
        st.markdown(f"#### {title}")
        cols = st.columns(len(group))
        for c, tk in zip(cols, group):
            if tk in allidx.index:
                c.metric(idx_name(tk), f"{allidx.loc[tk, 'price']:,.2f}", f"{chg(tk):+.2f}%",
                         delta_color="inverse" if tk in ("^INDIAVIX", "CL=F", "USDINR=X", "^TNX") else "normal")
            else:
                c.metric(idx_name(tk), "—")
    st.markdown(L("**याचा अर्थ:** अमेरिका/आशियाचे बाजार वर → भारताला आधार. क्रूड वाढले, डॉलर महाग झाला, "
                  "किंवा VIX (भीती निर्देशांक) वाढला → भारतासाठी नकारात्मक.",
                  "**What it means:** US/Asia markets up → support for India. Crude up, dollar stronger, "
                  "or VIX (fear index) up → negative for India."))
    st.markdown(L("#### 📰 ताज्या मार्केट बातम्या (दर 5 मिनिटांनी अपडेट)", "#### 📰 Latest market news (updated every 5 min)"))
    srcs = sorted({i["source"] for i in mkt_news if i["source"]})
    f1, f2 = st.columns([2, 3])
    hrs = f1.radio(L("किती जुन्या", "How recent"), [1, 6, 24], index=2, horizontal=True,
                   format_func=lambda h: L(f"{h} तास", f"{h} h"))
    pick = f2.multiselect(L("स्रोत", "Sources"), srcs, default=srcs)
    sel = [i for i in news.fresh(mkt_news, hrs * 60) if i["source"] in pick]
    st.caption(L(f"{len(sel)} बातम्या · 🟢 सकारात्मक {sum(i['score'] > 0 for i in sel)} · 🔴 नकारात्मक {sum(i['score'] < 0 for i in sel)}",
                 f"{len(sel)} stories · 🟢 positive {sum(i['score'] > 0 for i in sel)} · 🔴 negative {sum(i['score'] < 0 for i in sel)}"))
    show_news(sel, 40)

# ---------------------------------------------------------------- tab 6: learn
with tabs[5]:
    st.subheader(L("🕯 कँडल म्हणजे काय?", "🕯 What is a candle?"))
    lab = {k: L(mr, en) for k, mr, en in [
        ("hi", "High – सर्वात जास्त भाव", "High – highest price"), ("cl", "Close – बंद भाव (वर)", "Close (top)"),
        ("op", "Open – उघडण्याचा भाव", "Open (bottom)"), ("lo", "Low – सर्वात कमी भाव", "Low – lowest price"),
        ("g", "हिरवी", "Green"), ("r", "लाल", "Red"), ("op2", "Open (वर)", "Open (top)"),
        ("cl2", "Close (खाली)", "Close (bottom)"), ("body", "Body = शरीर", "Body"), ("wick", "Wick = शेपटी", "Wick / shadow")]}
    st.html(f"""
<svg viewBox="0 0 560 230" style="max-width:560px;width:100%;font-family:sans-serif;font-size:13px">
  <line x1="110" y1="15" x2="110" y2="215" stroke="#16a34a" stroke-width="3"/>
  <rect x="85" y="60" width="50" height="100" fill="#16a34a"/>
  <text x="145" y="20" fill="#888">{lab['hi']}</text>
  <text x="145" y="65" fill="#888">{lab['cl']}</text>
  <text x="145" y="160" fill="#888">{lab['op']}</text>
  <text x="145" y="215" fill="#888">{lab['lo']}</text>
  <text x="60" y="115" fill="#16a34a" font-weight="bold" text-anchor="end">{lab['g']}</text>
  <line x1="400" y1="15" x2="400" y2="215" stroke="#dc2626" stroke-width="3"/>
  <rect x="375" y="60" width="50" height="100" fill="#dc2626"/>
  <text x="435" y="65" fill="#888">{lab['op2']}</text>
  <text x="435" y="160" fill="#888">{lab['cl2']}</text>
  <text x="435" y="115" fill="#888">{lab['body']}</text>
  <text x="435" y="30" fill="#888">{lab['wick']}</text>
  <text x="350" y="115" fill="#dc2626" font-weight="bold" text-anchor="end">{lab['r']}</text>
</svg>""")
    st.markdown(L("""
- प्रत्येक कँडल = ठराविक वेळ (उदा. **5 मिनिटे**) मधील भावाचा प्रवास.
- **हिरवी** = त्या वेळेत भाव **वाढला**. **लाल** = भाव **कमी** झाला.
- **मोठे शरीर** = जोरदार हालचाल. **लांब शेपटी** = त्या दिशेला भाव गेला पण टिकला नाही.

### 🕯 महत्त्वाचे कँडल पॅटर्न
""", """
- Each candle = the price journey over a fixed time (e.g. **5 minutes**).
- **Green** = price **rose** in that period. **Red** = price **fell**.
- **Big body** = strong move. **Long wick** = price went that way but could not stay there.

### 🕯 Important candle patterns
"""))
    st.table(pd.DataFrame([{L("पॅटर्न", "Pattern"): k,
                            L("संकेत", "Signal"): {1: L("🟢 तेजी", "🟢 Bullish"), -1: L("🔴 मंदी", "🔴 Bearish"),
                                                   0: L("⚪ अनिश्चित", "⚪ Neutral")}[v[0]],
                            L("अर्थ", "Meaning"): v[1]} for k, v in PATTERNS.items()]))
    st.markdown(L("""
### 📏 इंडिकेटर – सोप्या भाषेत
| इंडिकेटर | काय सांगतो | BUY कडे | SELL कडे |
|---|---|---|---|
| **VWAP** | आजची सरासरी किंमत (volume सह) | भाव VWAP च्या **वर** | भाव VWAP च्या **खाली** |
| **EMA 9 / 21** | छोटा आणि मध्यम ट्रेंड | EMA9 **वर** EMA21 | EMA9 **खाली** EMA21 |
| **SuperTrend** | ट्रेंड + stoploss रेषा | **हिरवा** | **लाल** |
| **RSI** | किती जोरात चढला/पडला (0-100) | 50-72 | 28-50 |
| **ADX** | ट्रेंड किती मजबूत | **20 च्या वर** व +DI वर | **20 च्या वर** व −DI वर |
| **MACD** | जोर (momentum) | हिस्टोग्राम **हिरवा** | हिस्टोग्राम **लाल** |
| **Volume** | किती लोक व्यवहार करत आहेत | सरासरीच्या **1.2 पट** | सरासरीच्या **1.2 पट** |
| **मोठा टाइमफ्रेम** | 15 मिनिटांच्या चार्टवरचा ट्रेंड | वर | खाली |
| **Nifty** | पूर्ण बाजाराची दिशा | वर | खाली |

### 🎯 कॉल कसा ठरतो? (अचूकतेसाठी कडक नियम)
1. **6 अनिवार्य अटी:** VWAP, EMA, SuperTrend, RSI पट्टा, ADX, मोठा टाइमफ्रेम – **सगळ्या** पूर्ण हव्यात
2. **3 पैकी किमान 2:** MACD, Volume, Nifty
3. **फक्त पूर्ण झालेल्या कँडलवर** – चालू कँडल हलत असताना कॉल बदलत नाही
4. वेळ **9:30 ते 2:30** · Entry **पुढच्या कँडलच्या सुरुवातीला**
5. **Stoploss** = 1.5 × ATR (किंवा जवळचा SuperTrend) · **Target** = जोखमीच्या 2 पट
6. **बातम्या:** शेअरच्या ताज्या बातम्या कॉलच्या विरोधात असतील तर **⚠️ इशारा**
7. **विश्वास:** याच नियमांनी त्या शेअरवर मागील ~30 दिवसांत काय झाले – 🟢 उच्च · 🟡 मध्यम · 🔴 कमी (टाळा)

**Profit Factor (PF)** = एकूण नफा ÷ एकूण तोटा. 1 पेक्षा जास्त म्हणजे नियम नफ्यात.

### 💼 घेतलेला शेअर कधी विकायचा?
**💼 माझे शेअर्स** टॅबमध्ये शेअर जोडा. ॲप सांगेल: **🟢 HOLD**, **🟡 सावध** (अर्धे विका) किंवा **🔴 आत्ताच विका**,
trailing Stoploss सह. नियम त्या टॅबमध्ये "ℹ️ विकायचे नियम" मध्ये आहेत.

### 🛡 इंट्राडेचे सोनेरी नियम
1. **Stoploss शिवाय ट्रेड नाही.** Stoploss लागला तर स्वीकारा, सरासरी (averaging) करू नका.
2. दिवसात **जास्तीत जास्त 2-3 ट्रेड**. सलग 2 तोटे झाले तर त्या दिवशी थांबा.
3. **9:15–9:30** आणि **2:30 नंतर** नवीन ट्रेड नको. **3:15 पर्यंत** सर्व बंद.
4. एका ट्रेडमध्ये भांडवलाच्या **1% पेक्षा जास्त जोखीम** नको.
5. फक्त **🟢/🟡 विश्वासाचे** कॉल घ्या.
6. आधी **किमान 2 आठवडे paper trading**.
""", """
### 📏 Indicators – in simple words
| Indicator | What it tells | Towards BUY | Towards SELL |
|---|---|---|---|
| **VWAP** | Today's average price (volume-weighted) | Price **above** VWAP | Price **below** VWAP |
| **EMA 9 / 21** | Short and medium trend | EMA9 **above** EMA21 | EMA9 **below** EMA21 |
| **SuperTrend** | Trend + stoploss line | **Green** | **Red** |
| **RSI** | How strongly it rose/fell (0-100) | 50-72 | 28-50 |
| **ADX** | How strong the trend is | **Above 20** and +DI on top | **Above 20** and −DI on top |
| **MACD** | Momentum | Histogram **green** | Histogram **red** |
| **Volume** | How many people are trading | **1.2×** average | **1.2×** average |
| **Higher timeframe** | Trend on the 15-min chart | Up | Down |
| **Nifty** | Whole-market direction | Up | Down |

### 🎯 How a call is made (strict rules for accuracy)
1. **6 must-have conditions:** VWAP, EMA, SuperTrend, RSI band, ADX, higher timeframe – **all** must be true
2. **At least 2 of 3:** MACD, Volume, Nifty
3. **Only on completed candles** – the call does not change while the current candle moves
4. Time **9:30 to 2:30** · entry at the **start of the next candle**
5. **Stoploss** = 1.5 × ATR (or nearby SuperTrend) · **Target** = 2× the risk
6. **News:** if the stock's latest news is against the call you get a **⚠️ warning**
7. **Confidence:** what these same rules did on that stock in the last ~30 days – 🟢 High · 🟡 Medium · 🔴 Low (avoid)

**Profit Factor (PF)** = total profit ÷ total loss. Above 1 means the rules made money.

### 💼 When to sell a share you bought?
Add it in the **💼 My positions** tab. The app shows **🟢 HOLD**, **🟡 CAUTION** (sell half) or **🔴 SELL NOW**
with a trailing stoploss. The rules are under "ℹ️ Selling rules" in that tab.

### 🛡 Golden rules of intraday
1. **No trade without a stoploss.** Accept it when hit – never average down.
2. **Max 2-3 trades a day.** Stop for the day after 2 losses in a row.
3. No new trades **9:15–9:30** and **after 2:30**. Close everything **by 3:15**.
4. Never risk more than **1% of capital** on one trade.
5. Take only **🟢/🟡 confidence** calls.
6. **Paper-trade for at least 2 weeks** first.
"""))
