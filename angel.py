"""
Angel One SmartAPI – live इंट्राडे डेटा.
तुमची माहिती angel_config.toml मध्ये भरा (ही फाईल कोणालाही पाठवू नका).
"""
import datetime as dt
import json
import time
import tomllib
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
HERE = Path(__file__).parent
CONFIG = HERE / "angel_config.toml"
SCRIP_FILE = HERE / "angel_scrips_nse.json"
SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
INTERVALS = {"1m": "ONE_MINUTE", "3m": "THREE_MINUTE", "5m": "FIVE_MINUTE",
             "15m": "FIFTEEN_MINUTE", "1d": "ONE_DAY"}


def _cloud_config():
    """Streamlit Cloud वर: Secrets मधील [angel] विभाग."""
    try:
        import streamlit as st
        if "angel" in st.secrets:
            return dict(st.secrets["angel"])
    except Exception:
        pass
    return None


def load_config():
    """भरलेली माहिती असेल तर dict, नाहीतर None."""
    cfg = _cloud_config()
    if cfg is None:
        if not CONFIG.exists():
            return None
        with open(CONFIG, "rb") as f:
            cfg = tomllib.load(f)
    need = ["api_key", "client_code", "pin", "totp_secret"]
    if all(str(cfg.get(k, "")).strip() and "इथे" not in str(cfg.get(k)) for k in need):
        return cfg
    return None


def nse_tokens() -> dict:
    """NSE equity symbol -> token (दिवसातून एकदा download)."""
    fresh = SCRIP_FILE.exists() and dt.date.fromtimestamp(SCRIP_FILE.stat().st_mtime) == dt.date.today()
    if not fresh:
        req = urllib.request.Request(SCRIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            allscrips = json.load(r)
        m = {s["symbol"][:-3]: s["token"] for s in allscrips
             if s.get("exch_seg") == "NSE" and s.get("symbol", "").endswith("-EQ")}
        SCRIP_FILE.write_text(json.dumps(m), encoding="utf-8")
        return m
    return json.loads(SCRIP_FILE.read_text(encoding="utf-8"))


def login(cfg):
    import pyotp
    from SmartApi import SmartConnect

    api = SmartConnect(api_key=cfg["api_key"])
    secret = str(cfg["totp_secret"]).strip()
    if secret.lower().startswith("otpauth"):  # QR मधील पूर्ण link paste केली असेल
        totp = pyotp.parse_uri(secret).now()
    else:
        totp = pyotp.TOTP(secret.replace(" ", "")).now()
    res = api.generateSession(cfg["client_code"], str(cfg["pin"]), totp)
    if not res or not res.get("status"):
        raise RuntimeError("Angel One login अयशस्वी: " + str((res or {}).get("message")))
    return api


NIFTY_TOKEN = "99926000"
HISTORY_DAYS = {"1m": 7, "3m": 20, "5m": 30, "15m": 60}  # अचूकता मोजण्यासाठी किती दिवस


def candles(api, symbol: str, token: str, interval: str, days: int = 5) -> pd.DataFrame:
    to = dt.datetime.now(IST)
    frm = to - dt.timedelta(days=days + 3) if days else to  # days=0 → फक्त आजचा दिवस
    params = {"exchange": "NSE", "symboltoken": str(token), "interval": INTERVALS[interval],
              "fromdate": frm.strftime("%Y-%m-%d 09:15"), "todate": to.strftime("%Y-%m-%d %H:%M")}
    for attempt in range(3):
        res = api.getCandleData(params)
        if res and res.get("status") and res.get("data"):
            break
        time.sleep(1.0 + attempt)  # rate-limit असेल तर थोडे थांबा
    else:
        return pd.DataFrame()
    df = pd.DataFrame(res["data"], columns=["time", "Open", "High", "Low", "Close", "Volume"])
    ts = pd.to_datetime(df.pop("time"))
    ts = ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST)
    df.index = pd.DatetimeIndex(ts)
    df.index.name = None
    return df.astype(float)


def quotes(api, symbols) -> dict:
    """Live भाव: symbol -> {ltp, open, high, low, prev_close, volume, time, 52w_high, 52w_low}."""
    tokens = nse_tokens()
    tok2sym = {tokens[s]: s for s in symbols if s in tokens}
    out = {}
    toks = list(tok2sym)
    for i in range(0, len(toks), 50):
        res = api.getMarketData("FULL", {"NSE": toks[i:i + 50]})
        for f in ((res or {}).get("data") or {}).get("fetched") or []:
            s = tok2sym.get(str(f.get("symbolToken")))
            if not s:
                continue
            try:
                t = dt.datetime.strptime(f.get("exchFeedTime", ""), "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
            except ValueError:
                t = dt.datetime.now(IST)
            out[s] = {"ltp": float(f["ltp"]), "open": float(f["open"]), "high": float(f["high"]),
                      "low": float(f["low"]), "prev_close": float(f["close"]),
                      "volume": float(f.get("tradeVolume") or 0), "time": t,
                      "52w_high": float(f.get("52WeekHigh") or 0), "52w_low": float(f.get("52WeekLow") or 0)}
    return out


def get_daily(api, symbols) -> dict:
    """दीर्घकालीन अभ्यासासाठी ~1.5 वर्षाचे दैनिक candles."""
    tokens = nse_tokens()
    out = {}
    for s in symbols:
        tok = tokens.get(s)
        if not tok:
            continue
        try:
            df = candles(api, s, tok, "1d", days=540)
        except Exception:
            df = pd.DataFrame()
        if len(df) >= 210:
            df.index = df.index.normalize()
            out[s] = df
        time.sleep(0.35)
    return out


def get_intraday(api, symbols, interval: str, days: int | None = None, min_rows: int = 30) -> tuple[dict, list]:
    """(data dict, न मिळालेली नावे). days=0 → फक्त आज. Angel ची मर्यादा ~3 request/सेकंद."""
    tokens = dict(nse_tokens(), NIFTY=NIFTY_TOKEN)
    days = HISTORY_DAYS.get(interval, 30) if days is None else days
    out, missing = {}, []
    for s in symbols:
        tok = tokens.get(s)
        if not tok:
            missing.append(s)
            continue
        try:
            df = candles(api, s, tok, interval, days)
        except Exception:
            df = pd.DataFrame()
        if len(df) >= min_rows:
            out[s] = df
        else:
            missing.append(s)
        time.sleep(0.35)
    return out, missing
