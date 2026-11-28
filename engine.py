"""
सिग्नल इंजिन – चार्टवरील खुणा, स्कॅनरचे कॉल आणि अचूकता हिशोब हे सर्व एकाच नियमांनी.

कॉलचे नियम (फक्त पूर्ण झालेल्या कँडलवर, म्हणजे सिग्नल नंतर बदलत नाही):
  अनिवार्य 6: VWAP, EMA9/21, SuperTrend, RSI पट्टा, ADX ट्रेंड ताकद, मोठ्या टाइमफ्रेमचा ट्रेंड
  + 3 पैकी किमान 2: MACD, Volume वाढ, Nifty ची दिशा
  वेळ: 9:30 ते 2:30. Entry: पुढच्या कँडलच्या Open ला.
  Exit: Stoploss / Target (1:2) / SuperTrend उलटला / 3:15.
  खर्च: प्रत्येक ट्रेडला 0.06% (ब्रोकरेज + कर + slippage) वजा.
"""
import datetime as dt

import numpy as np
import pandas as pd

from i18n import L

IV_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15}
HTF = {"1m": "5min", "3m": "15min", "5m": "15min", "15m": "60min"}
COST = 0.0006


def htf_label(iv):
    return {"1m": L("5 मि.", "5-min"), "3m": L("15 मि.", "15-min"), "5m": L("15 मि.", "15-min"),
            "15m": L("1 तास", "1-hour")}[iv]


_PAT = {
    "Bullish Engulfing": (1, "हिरव्या कँडलने आधीची लाल कँडल पूर्ण झाकली – खरेदीदार ताकदवान झाले, भाव वर जाण्याची शक्यता.",
                          "A green candle fully covered the previous red one – buyers took control, price may rise."),
    "Bearish Engulfing": (-1, "लाल कँडलने आधीची हिरवी कँडल पूर्ण झाकली – विक्रेते ताकदवान झाले, भाव खाली जाण्याची शक्यता.",
                          "A red candle fully covered the previous green one – sellers took control, price may fall."),
    "Hammer": (1, "खाली लांब शेपटी – भाव खाली गेला पण खरेदीदारांनी परत वर आणला. घसरण थांबण्याचा संकेत.",
               "Long lower wick – price fell but buyers pushed it back up. The fall may be ending."),
    "Shooting Star": (-1, "वर लांब शेपटी – भाव वर गेला पण विक्रेत्यांनी खाली ढकलला. तेजी थकल्याचा संकेत.",
                      "Long upper wick – price rose but sellers pushed it down. The rally may be tiring."),
    "Doji": (0, "उघडण्याचा व बंदचा भाव जवळपास सारखा – खरेदीदार-विक्रेते बरोबरीत. पुढची कँडल दिशा ठरवेल.",
             "Open and close almost equal – buyers and sellers balanced. The next candle decides direction."),
}


class _Patterns(dict):
    """PATTERNS[name] -> (bias, निवडलेल्या भाषेतील अर्थ)"""

    def __getitem__(self, k):
        b, mr, en = _PAT[k]
        return b, L(mr, en)

    def items(self):
        return [(k, self[k]) for k in _PAT]

    def __iter__(self):
        return iter(_PAT)


PATTERNS = _Patterns()


# ---------------------------------------------------------------- मूलभूत
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)


def _dir_series(close: pd.Series, fast: int, slow: int) -> pd.Series:
    ef, es = close.ewm(span=fast, adjust=False).mean(), close.ewm(span=slow, adjust=False).mean()
    return pd.Series(np.where((ef > es) & (close > es), 1, np.where((ef < es) & (close < es), -1, 0)),
                     index=close.index)


def _align(base_index: pd.DatetimeIndex, base_min: int, other: pd.Series, other_len: pd.Timedelta) -> np.ndarray:
    """other (त्याच्या कँडल संपल्यावर माहीत) → base कँडल संपताना काय माहीत होते."""
    left = pd.DataFrame({"t": base_index + pd.Timedelta(minutes=base_min)})
    right = pd.DataFrame({"t": other.index + other_len, "v": other.values}).sort_values("t")
    m = pd.merge_asof(left, right, on="t", direction="backward")
    return m["v"].fillna(0).values


def indicators(df: pd.DataFrame, interval: str, nifty: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df.copy()
    day = df.index.date
    tp = (df.High + df.Low + df.Close) / 3
    vol = df.Volume.replace(0, np.nan)
    df["VWAP"] = ((tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()).ffill().fillna(df.Close)
    df["EMA9"] = df.Close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = df.Close.ewm(span=21, adjust=False).mean()
    df["RSI"] = rsi(df.Close)
    ema12, ema26 = df.Close.ewm(span=12, adjust=False).mean(), df.Close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_sig"] = df.MACD.ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df.MACD - df.MACD_sig
    prev = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - prev).abs(), (df.Low - prev).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 10, adjust=False).mean()

    # ADX – ट्रेंड किती मजबूत
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    df["PDI"] = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr14
    df["MDI"] = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr14
    dx = 100 * (df.PDI - df.MDI).abs() / (df.PDI + df.MDI).replace(0, np.nan)
    df["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)
    df["VOL20"] = df.Volume.rolling(20, min_periods=5).mean()

    # SuperTrend (10, 3)
    hl2, atr, close = ((df.High + df.Low) / 2).values, df.ATR.values, df.Close.values
    ub, lb = hl2 + 3 * atr, hl2 - 3 * atr
    fu, fl = ub.copy(), lb.copy()
    n = len(df)
    d = np.ones(n)
    stl = np.full(n, np.nan)
    for i in range(1, n):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or close[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or close[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = (-1 if close[i] < fl[i] else 1) if d[i - 1] == 1 else (1 if close[i] > fu[i] else -1)
        stl[i] = fl[i] if d[i] == 1 else fu[i]
    df["ST"], df["ST_dir"] = stl, d

    # मोठ्या टाइमफ्रेमचा ट्रेंड (फक्त पूर्ण झालेल्या मोठ्या कँडल)
    rule = HTF[interval]
    h = df.resample(rule, origin="start_day", offset="15min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    hd = _dir_series(h.Close, 9, 21)
    df["HTF"] = _align(df.index, IV_MIN[interval], hd, pd.Timedelta(rule))

    # Nifty ची दिशा
    if nifty is not None and len(nifty) > 30:
        nd = _dir_series(nifty.Close, 9, 21)
        df["NIFTY"] = _align(df.index, IV_MIN[interval], nd, pd.Timedelta(minutes=IV_MIN[interval]))
    else:
        df["NIFTY"] = 0

    # कँडल पॅटर्न
    o, hi, lo, c = df.Open, df.High, df.Low, df.Close
    body, rng = (c - o).abs(), (hi - lo)
    upper, lower = hi - np.maximum(o, c), np.minimum(o, c) - lo
    po, pc = o.shift(), c.shift()
    big = rng >= 0.7 * df.ATR
    was_down, was_up = pc < df.EMA21.shift(), pc > df.EMA21.shift()
    pat = pd.Series("", index=df.index, dtype=object)
    pat[big & (body <= 0.1 * rng)] = "Doji"
    pat[big & (lower >= 2 * body) & (upper <= body) & (body > 0.05 * rng) & was_down] = "Hammer"
    pat[big & (upper >= 2 * body) & (lower <= body) & (body > 0.05 * rng) & was_up] = "Shooting Star"
    pat[(pc < po) & (c > o) & (c >= po) & (o <= pc) & (body > (pc - po).abs()) & big] = "Bullish Engulfing"
    pat[(pc > po) & (c < o) & (c <= po) & (o >= pc) & (body > (pc - po).abs()) & big] = "Bearish Engulfing"
    df["PATTERN"] = pat
    return df


# ---------------------------------------------------------------- अटी
def conditions(df: pd.DataFrame, interval: str) -> dict:
    """side -> [(नाव, अर्थ, bool array, अनिवार्य?)]"""
    vol_ok = (df.Volume >= 1.2 * df.VOL20) & (df.Volume > 0)
    htf = htf_label(interval)
    big = L("मोठा ट्रेंड", "Higher TF")
    return {
        1: [
            ("VWAP", L("भाव VWAP च्या वर – आजचे खरेदीदार मजबूत", "Price above VWAP – buyers strong today"), df.Close > df.VWAP, True),
            ("EMA", L("EMA9 > EMA21 – छोटा ट्रेंड वर", "EMA9 > EMA21 – short trend up"), df.EMA9 > df.EMA21, True),
            ("SuperTrend", L("SuperTrend हिरवा", "SuperTrend green"), df.ST_dir > 0, True),
            ("RSI", L("RSI 50–72 – जोर आहे पण जास्त चढलेला नाही", "RSI 50–72 – momentum, not overbought"),
             (df.RSI > 50) & (df.RSI < 72), True),
            ("ADX", L("ADX ≥ 20 व +DI > −DI – ट्रेंड खरा आहे (बाजूला सरकणे नाही)", "ADX ≥ 20 and +DI > −DI – real trend, not sideways"),
             (df.ADX >= 20) & (df.PDI > df.MDI), True),
            (big, L(f"{htf} चार्टवरही ट्रेंड वर", f"{htf} chart trend also up"), df.HTF > 0, True),
            ("MACD", L("MACD हिस्टोग्राम हिरवा – जोर वाढतोय", "MACD histogram green – momentum rising"), df.MACD_hist > 0, False),
            ("Volume", L("Volume सरासरीपेक्षा 1.2 पट – लोक खरोखर खरेदी करत आहेत", "Volume 1.2× average – real buying"), vol_ok, False),
            ("Nifty", L("Nifty सुद्धा वर जात आहे", "Nifty also moving up"), df.NIFTY > 0, False),
        ],
        -1: [
            ("VWAP", L("भाव VWAP च्या खाली – आजचे विक्रेते मजबूत", "Price below VWAP – sellers strong today"), df.Close < df.VWAP, True),
            ("EMA", L("EMA9 < EMA21 – छोटा ट्रेंड खाली", "EMA9 < EMA21 – short trend down"), df.EMA9 < df.EMA21, True),
            ("SuperTrend", L("SuperTrend लाल", "SuperTrend red"), df.ST_dir < 0, True),
            ("RSI", L("RSI 28–50 – घसरणीचा जोर, पण जास्त पडलेला नाही", "RSI 28–50 – falling, not oversold"),
             (df.RSI < 50) & (df.RSI > 28), True),
            ("ADX", L("ADX ≥ 20 व −DI > +DI – घसरणीचा ट्रेंड खरा", "ADX ≥ 20 and −DI > +DI – real downtrend"),
             (df.ADX >= 20) & (df.MDI > df.PDI), True),
            (big, L(f"{htf} चार्टवरही ट्रेंड खाली", f"{htf} chart trend also down"), df.HTF < 0, True),
            ("MACD", L("MACD हिस्टोग्राम लाल – घसरणीचा जोर", "MACD histogram red – falling momentum"), df.MACD_hist < 0, False),
            ("Volume", L("Volume सरासरीपेक्षा 1.2 पट – खरी विक्री", "Volume 1.2× average – real selling"), vol_ok, False),
            ("Nifty", L("Nifty सुद्धा खाली जात आहे", "Nifty also moving down"), df.NIFTY < 0, False),
        ],
    }


def signals(df: pd.DataFrame, interval: str, now: dt.datetime) -> tuple[np.ndarray, dict, np.ndarray]:
    """प्रत्येक कँडलवर नवीन सिग्नल (+1/−1/0), अटी, आणि कँडल पूर्ण झाली का."""
    conds = conditions(df, interval)
    complete = (df.index + pd.Timedelta(minutes=IV_MIN[interval])) <= pd.Timestamp(now)
    t = df.index.time
    window = np.array([dt.time(9, 30) <= x < dt.time(14, 30) for x in t])
    sig = np.zeros(len(df), dtype=int)
    for side, cl in conds.items():
        must = np.logical_and.reduce([np.asarray(c[2]) for c in cl if c[3]])
        opt = np.sum([np.asarray(c[2]) for c in cl if not c[3]], axis=0) >= 2
        ok = must & opt & window & complete
        fresh = ok & ~np.r_[False, ok[:-1]]
        sig[fresh] = side
    return sig, conds, complete


def levels(side: int, entry: float, atr: float, st_line: float):
    if side == 1:
        sl = entry - 1.5 * atr
        if not np.isnan(st_line) and entry - 1.5 * atr < st_line < entry - 0.3 * atr:
            sl = st_line
        return sl, entry + 2 * (entry - sl)
    sl = entry + 1.5 * atr
    if not np.isnan(st_line) and entry + 0.3 * atr < st_line < entry + 1.5 * atr:
        sl = st_line
    return sl, entry - 2 * (sl - entry)


def backtest(df: pd.DataFrame, sig: np.ndarray, complete: np.ndarray) -> list:
    """याच नियमांनी ट्रेड घेतले असते तर – एका वेळी एकच ट्रेड."""
    o, h, l, c = df.Open.values, df.High.values, df.Low.values, df.Close.values
    atr, st, std = df.ATR.values, df.ST.values, df.ST_dir.values
    idx = df.index
    trades, pos = [], None
    n = len(df)
    for i in range(n):
        if pos is not None and i > pos["i"]:
            if idx[i].date() != idx[pos["i"]].date():
                trades.append({**pos, "exit": c[i - 1], "exit_t": idx[i - 1], "why": L("दिवस संपला", "Day end")})
                pos = None
            else:
                s, px, why = pos["side"], None, None
                if s == 1 and l[i] <= pos["sl"]:
                    px, why = min(pos["sl"], o[i]), "Stoploss"
                elif s == -1 and h[i] >= pos["sl"]:
                    px, why = max(pos["sl"], o[i]), "Stoploss"
                elif s == 1 and h[i] >= pos["tgt"]:
                    px, why = max(pos["tgt"], o[i]) if o[i] > pos["tgt"] else pos["tgt"], "Target"
                elif s == -1 and l[i] <= pos["tgt"]:
                    px, why = min(pos["tgt"], o[i]) if o[i] < pos["tgt"] else pos["tgt"], "Target"
                elif complete[i] and std[i] == -s:
                    px, why = c[i], L("ट्रेंड उलटला", "Trend reversed")
                elif complete[i] and idx[i].time() >= dt.time(15, 15):
                    px, why = c[i], L("3:15 बंद", "3:15 square-off")
                if px is not None:
                    trades.append({**pos, "exit": px, "exit_t": idx[i], "why": why})
                    pos = None
        if pos is None and sig[i] != 0:
            s = int(sig[i])
            if i + 1 < n and idx[i + 1].date() == idx[i].date():
                entry, ei = o[i + 1], i + 1
            else:  # पुढची कँडल अजून आली नाही – आत्ताच्या बंद भावावर प्रस्तावित
                entry, ei = c[i], i
            sl, tgt = levels(s, entry, atr[i], st[i])
            pos = {"side": s, "sig_i": i, "sig_t": idx[i], "i": ei, "t": idx[ei], "entry": entry,
                   "sl": sl, "tgt": tgt}
    if pos is not None:
        trades.append({**pos, "exit": None, "exit_t": None, "why": L("चालू", "Open")})
    for t in trades:
        if t["exit"] is None:
            t["pnl"] = t["pnl_pct"] = t["R"] = None
        else:
            gross = (t["exit"] - t["entry"]) * t["side"]
            t["pnl"] = gross - COST * t["entry"]
            t["pnl_pct"] = t["pnl"] / t["entry"] * 100
            t["R"] = t["pnl"] / abs(t["entry"] - t["sl"]) if t["entry"] != t["sl"] else 0
    return trades


def stats(trades: list) -> dict:
    done = [t for t in trades if t["pnl"] is not None]
    n = len(done)
    wins = [t for t in done if t["pnl"] > 0]
    gp = sum(t["pnl"] for t in wins)
    gl = -sum(t["pnl"] for t in done if t["pnl"] <= 0)
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    win = len(wins) / n * 100 if n else 0.0
    total_pct = sum(t["pnl_pct"] for t in done)
    if n >= 6 and win >= 50 and pf >= 1.3:
        conf = L("🟢 उच्च", "🟢 High")
    elif n >= 4 and pf >= 1.0:
        conf = L("🟡 मध्यम", "🟡 Medium")
    elif n == 0:
        conf = L("⚪ माहिती नाही", "⚪ No data")
    else:
        conf = L("🔴 कमी", "🔴 Low")
    return {"n": n, "wins": len(wins), "win": win, "pf": pf, "total_pct": total_pct,
            "avg_R": float(np.mean([t["R"] for t in done])) if n else 0.0, "conf": conf}


def analyse(sym: str, raw: pd.DataFrame, interval: str, nifty, now, news_score: float, global_score: float,
            capital: float, risk_pct: float) -> dict:
    df = indicators(raw, interval, nifty)
    sig, conds, complete = signals(df, interval, now)
    trades = backtest(df, sig, complete)
    st_ = stats(trades)

    # शेवटची पूर्ण कँडल
    ci = int(np.where(complete)[0][-1]) if complete.any() else len(df) - 1
    check = {side: [(name, meaning, bool(np.asarray(arr)[ci]), must) for name, meaning, arr, must in cl]
             for side, cl in conds.items()}
    score = {side: sum(x[2] for x in cl) for side, cl in check.items()}

    last_date = df.index[-1].date()
    active = None
    if trades and trades[-1]["exit"] is None and trades[-1]["t"].date() == last_date:
        active = trades[-1]
    warn = []
    side = active["side"] if active else 0
    if active:
        if side == 1 and news_score <= -0.4:
            warn.append(L("⚠️ शेअरच्या बातम्या नकारात्मक – हा BUY टाळलेला बरा", "⚠️ Stock news negative – better skip this BUY"))
        if side == -1 and news_score >= 0.4:
            warn.append(L("⚠️ शेअरच्या बातम्या सकारात्मक – हा SELL टाळलेला बरा", "⚠️ Stock news positive – better skip this SELL"))
        if side == 1 and global_score <= -0.8:
            warn.append(L("⚠️ जागतिक/मार्केट मूड खूप नकारात्मक", "⚠️ Global/market mood very negative"))
        if side == -1 and global_score >= 0.8:
            warn.append(L("⚠️ जागतिक/मार्केट मूड खूप सकारात्मक", "⚠️ Global/market mood very positive"))
    qty = 0
    if active and active["entry"] != active["sl"]:
        qty = int(capital * risk_pct / 100 / abs(active["entry"] - active["sl"]))

    prev_day = df[df.index.date < last_date].Close
    day_chg = (df.Close.iloc[-1] / prev_day.iloc[-1] - 1) * 100 if len(prev_day) else 0.0
    if active and not warn:
        label = "🟢 BUY" if side == 1 else "🔴 SELL"
    elif active:
        label = ("🟢 BUY" if side == 1 else "🔴 SELL") + " ⚠️"
    else:
        label = L("⏸ थांबा", "⏸ Wait")
    return {"sym": sym, "df": df, "sig": sig, "trades": trades, "stats": st_, "check": check, "score": score,
            "active": active, "side": side, "warn": warn, "qty": qty, "label": label, "day_chg": day_chg,
            "price": float(df.Close.iloc[-1]), "last_t": df.index[ci], "news": news_score}


# ---------------------------------------------------------------- live
def merge_live(df: pd.DataFrame, q: dict | None, minutes: int) -> pd.DataFrame:
    if not q or df.empty:
        return df
    t, ltp = q["time"], q["ltp"]
    if not (dt.time(9, 15) <= t.time() < dt.time(15, 30)) or t.date() < df.index[-1].date():
        return df
    b = t.replace(second=0, microsecond=0)
    b -= dt.timedelta(minutes=(b.hour * 60 + b.minute - 555) % minutes)
    df = df.copy()
    last = df.index[-1]
    if b == last:
        df.loc[last, "High"] = max(df.loc[last, "High"], ltp)
        df.loc[last, "Low"] = min(df.loc[last, "Low"], ltp)
        df.loc[last, "Close"] = ltp
    elif b > last:
        new = pd.DataFrame({"Open": [ltp], "High": [ltp], "Low": [ltp], "Close": [ltp], "Volume": [0.0]},
                           index=pd.DatetimeIndex([pd.Timestamp(b)]))
        df = pd.concat([df, new])
    return df


# ---------------------------------------------------------------- दीर्घकालीन
def long_term(sym: str, d: pd.DataFrame) -> dict:
    c = d.Close
    last = float(c.iloc[-1])
    d50, d200 = float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1])
    r = float(rsi(c).iloc[-1])
    yr = d.iloc[-250:]
    hi52 = float(yr.High.max())
    from_hi = (last / hi52 - 1) * 100
    ret6m = (last / float(c.iloc[-126]) - 1) * 100
    ret1y = (last / float(c.iloc[-250]) - 1) * 100 if len(c) >= 250 else np.nan
    score, why = 0, []
    if last > d200:
        score += 1; why.append(L("भाव 200 DMA च्या वर – मोठा ट्रेंड वर", "Price above 200 DMA – long trend up"))
    else:
        score -= 1; why.append(L("भाव 200 DMA च्या खाली – मोठा ट्रेंड खाली", "Price below 200 DMA – long trend down"))
    if d50 > d200:
        score += 1; why.append("50 DMA > 200 DMA (Golden zone)")
    else:
        score -= 1; why.append("50 DMA < 200 DMA (Death zone)")
    score += 1 if last > d50 else -1
    score += 1 if ret6m > 0 else -1
    why.append(L(f"6 महिन्यांत {ret6m:+.1f}%", f"6 months {ret6m:+.1f}%"))
    if 40 <= r <= 65:
        score += 1; why.append(L(f"RSI {r:.0f} – निरोगी", f"RSI {r:.0f} – healthy"))
    elif r > 75:
        score -= 1; why.append(L(f"RSI {r:.0f} – खूप चढलेला", f"RSI {r:.0f} – overbought"))
    else:
        why.append(f"RSI {r:.0f}")
    if from_hi > -15:
        score += 1; why.append(L(f"52 आठवड्यांच्या उच्चांकापासून फक्त {from_hi:.0f}%", f"Only {from_hi:.0f}% from 52-week high"))
    elif from_hi < -40:
        score -= 1; why.append(L(f"उच्चांकापासून {from_hi:.0f}% खाली – कमजोर", f"{from_hi:.0f}% below high – weak"))
    if score >= 4 and r < 70:
        verdict = L("🟢 घेण्यासारखा", "🟢 Good to buy") if last <= d50 * 1.08 else \
            L("🟢 चांगला, पण 50 DMA जवळ घ्या", "🟢 Good, buy near 50 DMA")
    elif score >= 4:
        verdict = L("🟡 चांगला पण आत्ता महाग – थांबा", "🟡 Good but expensive now – wait")
    elif score <= -3:
        verdict = L("🔴 टाळा / असेल तर विका", "🔴 Avoid / sell if holding")
    else:
        verdict = L("🟡 लक्ष ठेवा", "🟡 Watch")
    return {"sym": sym, "price": round(last, 2), "verdict": verdict, "score": score,
            "buy_lvl": round(d50, 2), "exit_lvl": round(d200 * 0.98, 2), "d50": d50, "d200": d200,
            "ret1y": None if np.isnan(ret1y) else round(ret1y, 1), "ret6m": round(ret6m, 1),
            "from_hi": round(from_hi, 1), "rsi": round(r, 1), "why": "; ".join(why)}
