"""
माझे शेअर्स – घेतलेल्या शेअरसाठी HOLD / सावध / आत्ताच विका.
positions.json मध्ये (याच फोल्डरमध्ये) साठवले जाते.

इंट्राडे नियम:
  SL = Entry − 1.5×ATR (किंवा तुमचा). 1R = Entry ते SL अंतर.
  +1R झाल्यावर SL Entry वर (breakeven), मग SuperTrend सोबत SL वर सरकतो (trailing).
  Target 1 = +1R (अर्धे विका), Target 2 = +2R (सर्व विका).
  विका: SL तुटला / Target 2 / SuperTrend उलटला / VWAP व EMA दोन्ही तुटले / 3:15.
दीर्घकालीन नियम:
  विका: बंद भाव 200 DMA च्या 2% खाली / Death Cross / तुमचा SL.
  सावध: 20%+ नफ्यात असताना 50 DMA तुटला (अर्धे विका) / RSI > 78 (थोडा नफा घ्या).
"""
import datetime as dt
import json
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from i18n import L

FILE = Path(__file__).parent / "positions.json"
SELL, CAUTION, HOLD = "sell", "caution", "hold"
GIST_DESC = "share-assistant-positions (private)"
_cache = {"t": 0.0, "items": None, "gist": None}


# ---------------------------------------------------------------- साठवण
def _token():
    """Cloud वर: Secrets मधील github_token (फक्त 'gist' परवानगी). नसेल तर स्थानिक फाईल."""
    try:
        import streamlit as st
        return st.secrets.get("github_token") or None
    except Exception:
        return None


def _gh(method, url, token, body=None):
    import urllib.request
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "User-Agent": "share-assistant"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read() or b"null")


def _gist_id(token):
    if _cache["gist"]:
        return _cache["gist"]
    for page in range(1, 6):
        gists = _gh("GET", f"https://api.github.com/gists?per_page=100&page={page}", token)
        for g in gists:
            if g.get("description") == GIST_DESC and "positions.json" in g.get("files", {}):
                _cache["gist"] = g["id"]
                return g["id"]
        if len(gists) < 100:
            break
    g = _gh("POST", "https://api.github.com/gists", token,
            {"description": GIST_DESC, "public": False, "files": {"positions.json": {"content": "[]"}}})
    _cache["gist"] = g["id"]
    return g["id"]


def storage() -> str:
    return "github" if _token() else "local"


def load() -> list:
    token = _token()
    if not token:
        try:
            return json.loads(FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    if _cache["items"] is not None and time.time() - _cache["t"] < 20:
        return list(_cache["items"])
    try:
        g = _gh("GET", f"https://api.github.com/gists/{_gist_id(token)}", token)
        items = json.loads(g["files"]["positions.json"]["content"] or "[]")
    except Exception:
        items = _cache["items"] or []
    _cache.update(t=time.time(), items=items)
    return list(items)


def save(items: list):
    token = _token()
    text = json.dumps(items, ensure_ascii=False, indent=2)
    if not token:
        FILE.write_text(text, encoding="utf-8")
        return
    _gh("PATCH", f"https://api.github.com/gists/{_gist_id(token)}", token,
        {"files": {"positions.json": {"content": text}}})
    _cache.update(t=time.time(), items=list(items))


def add(p: dict):
    items = load()
    p["id"] = uuid.uuid4().hex[:8]
    items.append(p)
    save(items)


def remove(pid: str):
    save([p for p in load() if p.get("id") != pid])


def decision_label(d: str) -> str:
    return {SELL: L("🔴 आत्ताच विका", "🔴 SELL NOW"),
            CAUTION: L("🟡 सावध – अर्धा नफा घ्या / लक्ष ठेवा", "🟡 CAUTION – book partial / watch"),
            HOLD: L("🟢 HOLD – ठेवा", "🟢 HOLD")}[d]


def intraday(p: dict, a: dict, ltp: float, now: dt.datetime) -> dict:
    """a = engine.analyse() चा निकाल (5m)."""
    df = a["df"]
    side = 1 if p["side"] == "long" else -1
    entry, qty = float(p["price"]), int(p["qty"])
    et = pd.Timestamp(p["time"])
    since = df[df.index >= et.floor("5min")]
    if since.empty:
        since = df.tail(1)
    atr_e = float(since.ATR.iloc[0])
    sl0 = float(p["sl"]) if p.get("sl") else entry - side * 1.5 * atr_e
    R = abs(entry - sl0) or atr_e
    t1 = entry + side * R
    t2 = float(p["target"]) if p.get("target") else entry + side * 2 * R

    best = max(float(since.High.max()), ltp) if side == 1 else min(float(since.Low.min()), ltp)
    row = df.loc[a["last_t"]]
    sl, trail_note = sl0, ""
    if (best - entry) * side >= R:
        sl = entry
        trail_note = L("+1R झाले → SL Entry वर (आता तोटा नाही)", "+1R reached → SL moved to entry (no-loss)")
        if row.ST_dir == side and not np.isnan(row.ST):
            st_line = float(row.ST)
            if (st_line - sl) * side > 0:
                sl = st_line
                trail_note = L("SL SuperTrend सोबत वर सरकत आहे (trailing)", "SL trailing with SuperTrend")

    sell, caution, good = [], [], []
    if (ltp - sl) * side <= 0:
        sell.append(L(f"भाव SL ₹{sl:.2f} च्या पलीकडे गेला – लगेच बाहेर पडा", f"Price crossed SL ₹{sl:.2f} – exit now"))
    if (ltp - t2) * side >= 0:
        sell.append(L(f"Target 2 ₹{t2:.2f} पूर्ण – सर्व नफा घ्या", f"Target 2 ₹{t2:.2f} hit – take full profit"))
    if row.ST_dir == -side:
        sell.append(L("SuperTrend तुमच्या विरोधात उलटला", "SuperTrend turned against you"))
    if side == 1 and row.Close < row.VWAP and row.EMA9 < row.EMA21:
        sell.append(L("भाव VWAP खाली आणि EMA9 < EMA21 – तेजी तुटली", "Below VWAP and EMA9 < EMA21 – uptrend broken"))
    if side == -1 and row.Close > row.VWAP and row.EMA9 > row.EMA21:
        sell.append(L("भाव VWAP वर आणि EMA9 > EMA21 – मंदी तुटली", "Above VWAP and EMA9 > EMA21 – downtrend broken"))
    if et.date() == now.date() and now.time() >= dt.time(15, 15):
        sell.append(L("3:15 – इंट्राडे पोझिशन बंद करा", "3:15 – square off intraday position"))

    if (ltp - t1) * side >= 0 and not sell:
        caution.append(L(f"Target 1 ₹{t1:.2f} गाठले – अर्धे शेअर्स विका, बाकी trailing SL सोबत ठेवा",
                         f"Target 1 ₹{t1:.2f} reached – sell half, trail the rest"))
    if side == 1 and row.RSI > 75:
        caution.append(L(f"RSI {row.RSI:.0f} – खूप चढलेला, थोडा नफा घ्या", f"RSI {row.RSI:.0f} – overbought, book some profit"))
    if side == -1 and row.RSI < 25:
        caution.append(L(f"RSI {row.RSI:.0f} – खूप पडलेला, थोडा नफा घ्या", f"RSI {row.RSI:.0f} – oversold, book some profit"))
    pat = row.PATTERN
    if pat and ((side == 1 and pat in ("Bearish Engulfing", "Shooting Star")) or
                (side == -1 and pat in ("Bullish Engulfing", "Hammer"))):
        caution.append(L(f"विरोधी कँडल पॅटर्न: {pat}", f"Opposite candle pattern: {pat}"))
    if abs(ltp - sl) < 0.3 * float(row.ATR) and not sell:
        caution.append(L("भाव SL च्या अगदी जवळ", "Price very close to SL"))
    if a["news"] * side <= -0.4:
        caution.append(L("शेअरच्या बातम्या तुमच्या विरोधात", "Stock news against your position"))
    if row.NIFTY == -side:
        caution.append(L("Nifty तुमच्या विरोधी दिशेला", "Nifty moving against you"))

    if row.ST_dir == side:
        good.append(L("SuperTrend तुमच्या बाजूने", "SuperTrend in your favour"))
    if (row.Close - row.VWAP) * side > 0:
        good.append(L("VWAP तुमच्या बाजूने", "VWAP in your favour"))
    if (row.EMA9 - row.EMA21) * side > 0:
        good.append(L("EMA ट्रेंड तुमच्या बाजूने", "EMA trend in your favour"))

    dec = SELL if sell else CAUTION if caution else HOLD
    pnl = (ltp - entry) * side * qty
    return {"decision": dec, "label": decision_label(dec), "sell": sell, "caution": caution, "good": good,
            "sl": sl, "t1": t1, "t2": t2, "trail": trail_note, "pnl": pnl,
            "pnl_pct": (ltp / entry - 1) * 100 * side, "ltp": ltp, "R": R}


def long_term(p: dict, d: pd.DataFrame, ltp: float) -> dict:
    entry, qty = float(p["price"]), int(p["qty"])
    c = d.Close
    d50s, d200s = c.rolling(50).mean(), c.rolling(200).mean()
    d50, d200 = float(d50s.iloc[-1]), float(d200s.iloc[-1])
    last_close = float(c.iloc[-1])
    from engine import rsi
    r = float(rsi(c).iloc[-1])
    gain = (ltp / entry - 1) * 100
    exit_lvl = d200 * 0.98
    if gain >= 20:
        exit_lvl = max(exit_lvl, d50 * 0.97)
    if p.get("sl"):
        exit_lvl = max(exit_lvl, float(p["sl"]))

    sell, caution, good = [], [], []
    if last_close < d200 * 0.98:
        sell.append(L(f"बंद भाव 200 DMA (₹{d200:.0f}) च्या 2% खाली – दीर्घ ट्रेंड तुटला",
                      f"Close 2% below 200 DMA (₹{d200:.0f}) – long trend broken"))
    cross = np.sign(d50s - d200s).diff().iloc[-10:]
    if (cross < 0).any():
        sell.append(L("मागील 10 दिवसांत Death Cross (50 DMA ने 200 DMA खाली ओलांडले)",
                      "Death Cross in last 10 days (50 DMA crossed below 200 DMA)"))
    if p.get("sl") and ltp <= float(p["sl"]):
        sell.append(L(f"तुमचा SL ₹{float(p['sl']):.2f} तुटला", f"Your SL ₹{float(p['sl']):.2f} hit"))
    if p.get("target") and ltp >= float(p["target"]):
        caution.append(L(f"तुमचे Target ₹{float(p['target']):.2f} पूर्ण – नफा घ्या",
                         f"Your target ₹{float(p['target']):.2f} hit – book profit"))
    if gain >= 20 and last_close < d50:
        caution.append(L(f"{gain:.0f}% नफ्यात, पण 50 DMA तुटला – अर्धे विकून नफा सुरक्षित करा",
                         f"{gain:.0f}% in profit but 50 DMA broken – sell half to lock profit"))
    if r > 78:
        caution.append(L(f"RSI {r:.0f} – खूप चढलेला, थोडा नफा घ्या", f"RSI {r:.0f} – overbought, book some profit"))
    if not sell and ltp <= exit_lvl * 1.03:
        caution.append(L(f"भाव Exit पातळी ₹{exit_lvl:.2f} च्या 3% जवळ", f"Price within 3% of exit level ₹{exit_lvl:.2f}"))

    if last_close > d200:
        good.append(L("भाव 200 DMA च्या वर – मोठा ट्रेंड वर", "Above 200 DMA – long trend up"))
    if d50 > d200:
        good.append("50 DMA > 200 DMA")
    if last_close > d50:
        good.append(L("भाव 50 DMA च्या वर", "Above 50 DMA"))

    dec = SELL if sell else CAUTION if caution else HOLD
    return {"decision": dec, "label": decision_label(dec), "sell": sell, "caution": caution, "good": good,
            "exit_lvl": exit_lvl, "add_lvl": d50, "pnl": (ltp - entry) * qty, "pnl_pct": gain, "ltp": ltp,
            "rsi": r, "d50": d50, "d200": d200}
