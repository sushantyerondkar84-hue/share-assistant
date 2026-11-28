"""
बातम्या: ET Markets, ET Stocks, Livemint, Business Standard, NDTV Profit + Google News.
नवीन बातमीला जास्त वजन (12 तासांत वजन निम्म्यापेक्षा कमी होते).
"""
import datetime as dt
import math
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import feedparser

IST = ZoneInfo("Asia/Kolkata")

MARKET_FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Livemint": "https://www.livemint.com/rss/markets",
    "Business Standard": "https://www.business-standard.com/rss/markets-106.rss",
    "NDTV Profit": "https://feeds.feedburner.com/ndtvprofit-latest",
}

POS = [
    "surge", "surges", "surged", "jump", "jumps", "jumped", "gain", "gains", "gained", "rally", "rallies",
    "rallied", "rise", "rises", "rose", "soar", "soars", "soared", "beat", "beats", "upgrade", "upgraded",
    "upgrades", "record high", "strong", "bags", "wins", "won", "order win", "bagged", "approval", "approves",
    "outperform", "bullish", "buy rating", "target raised", "raises target", "profit rises", "profit jumps",
    "profit up", "net profit up", "growth", "boost", "boosts", "recovers", "rebound", "rebounds", "upbeat",
    "higher", "dividend", "bonus", "buyback", "expansion", "inflows", "rate cut", "all-time high", "top gainer",
    "52-week high", "acquires", "stake buy", "partnership", "contract", "launches",
]
NEG = [
    "fall", "falls", "fell", "drop", "drops", "dropped", "plunge", "plunges", "plunged", "slump", "slumps",
    "decline", "declines", "declined", "loss", "losses", "miss", "misses", "missed", "downgrade", "downgraded",
    "weak", "weakness", "probe", "raid", "raids", "penalty", "fraud", "bearish", "crash", "crashes",
    "tumble", "tumbles", "tumbled", "sink", "sinks", "slips", "slipped", "lower", "sell rating", "target cut",
    "cuts target", "tariff", "tariffs", "war", "resigns", "resignation", "default", "outflows", "selloff",
    "sell-off", "concern", "concerns", "fears", "rate hike", "hike risks", "cuts guidance", "slowdown",
    "top loser", "52-week low", "pledge", "block deal", "stake sale", "sells stake", "drag", "drags", "shutdown",
    "lawsuit", "snaps", "lost", "loses", "profit booking", "profit-booking", "lower circuit", "erodes",
    "wipes", "wiped", "bleeds", "plummets", "slides", "slid", "retreats", "ban", "sebi order", "income tax",
]
_POS = re.compile(r"\b(" + "|".join(map(re.escape, POS)) + r")\b", re.I)
_NEG = re.compile(r"\b(" + "|".join(map(re.escape, NEG)) + r")\b", re.I)


def score(title: str) -> int:
    p, n = len(_POS.findall(title)), len(_NEG.findall(title))
    return (p > n) - (n > p)


def _parse(url: str, source: str = "", n: int = 50) -> list:
    try:
        feed = feedparser.parse(url, agent="Mozilla/5.0")
    except Exception:
        return []
    out = []
    for e in feed.entries[:n]:
        pub = e.get("published_parsed") or e.get("updated_parsed")
        if not pub:
            continue
        when = dt.datetime(*pub[:6], tzinfo=dt.timezone.utc).astimezone(IST)
        title = re.sub(r"\s+", " ", e.get("title", "")).strip()
        src = source or e.get("source", {}).get("title", "")
        out.append({"title": title, "link": e.get("link", ""), "time": when, "source": src,
                    "score": score(title)})
    return out


def _dedupe(items: list) -> list:
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["time"], reverse=True):
        key = re.sub(r"[^a-z0-9]", "", it["title"].lower())[:60]
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def market_news() -> list:
    """सर्व मार्केट बातम्या – नवीन आधी."""
    jobs = list(MARKET_FEEDS.items()) + [
        ("", "https://news.google.com/rss/search?q=" + quote_plus("Sensex Nifty when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
        ("", "https://news.google.com/rss/search?q=" + quote_plus("global markets Wall Street Asia when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = ex.map(lambda j: _parse(j[1], j[0]), jobs)
    return _dedupe([i for r in res for i in r])


def stock_news(name: str, symbol: str, market_items: list) -> list:
    """एका शेअरच्या बातम्या: Google News + मार्केट फीडमधील नावाशी जुळणाऱ्या."""
    q = f'"{name}" OR "{symbol}" share OR stock when:2d'
    g = _parse("https://news.google.com/rss/search?q=" + quote_plus(q) + "&hl=en-IN&gl=IN&ceid=IN:en", n=15)
    first = name.split()[0]
    pat = re.compile(r"\b(" + re.escape(symbol) + "|" + re.escape(name) + "|" + re.escape(first) + r")\b", re.I) \
        if len(first) > 3 else re.compile(r"\b(" + re.escape(symbol) + "|" + re.escape(name) + r")\b", re.I)
    local = [i for i in market_items if pat.search(i["title"])]
    return _dedupe(g + local)


def mood(items: list, hours: float = 48) -> float:
    """−1 ते +1. नवीन बातमीला जास्त वजन."""
    now = dt.datetime.now(IST)
    num = den = 0.0
    for i in items:
        age = (now - i["time"]).total_seconds() / 3600
        if age < 0 or age > hours:
            continue
        w = math.exp(-age / 12)
        num += w * i["score"]
        den += w
    return max(-1.0, min(1.0, num / max(den, 1.5))) if den else 0.0


def fresh(items: list, minutes: int = 60) -> list:
    now = dt.datetime.now(IST)
    return [i for i in items if 0 <= (now - i["time"]).total_seconds() <= minutes * 60]
