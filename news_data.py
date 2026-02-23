"""Scrape AI/BFSI news from RSS and Google News. Outputs CSV + SQLite."""
import csv, json, time, hashlib, sqlite3, logging
from datetime import datetime, timezone
from urllib.parse import urlparse, quote_plus
from urllib.robotparser import RobotFileParser
from googlenewsdecoder import gnewsdecoder

import requests
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

UA = "DashHireBot/0.1 (educational project; respectful crawling)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})

SCHEMA = [
    "record_id", "source", "source_type", "query", "title", "text", "url",
    "author", "published_at", "collected_at", "lang",
    "entities_json", "metadata_json", "raw_json",
]

RSS_FEEDS: list[tuple[str, str]] = []

GNEWS_QUERIES = [
    "AI in banking fintech challenges",
    "artificial intelligence BFSI risks regulation",
    "fintech AI adoption 2026",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_robots_cache: dict[str, RobotFileParser | None] = {}


def robots_ok(url: str) -> bool:
    """Check robots.txt (cached per domain)."""
    p = urlparse(url)
    origin = f"{p.scheme}://{p.netloc}"
    if origin not in _robots_cache:
        rp = RobotFileParser()
        rp.set_url(f"{origin}/robots.txt")
        try:
            rp.read()
            _robots_cache[origin] = rp
        except Exception:
            _robots_cache[origin] = None
    rp = _robots_cache[origin]
    return rp.can_fetch(UA, url) if rp else False


def fetch(url: str, retries: int = 2) -> tuple[str, str]:
    """GET with retries. Returns (html, final_url)."""
    for attempt in range(retries + 1):
        try:
            r = SESSION.get(url, timeout=20, allow_redirects=True)
            r.raise_for_status()
            return r.text, r.url
        except requests.RequestException:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise


def discover_rss(feed_url: str) -> list[dict]:
    """Parse an RSS/Atom feed. Returns [{url, title, published}, ...]."""
    items = []
    try:
        xml, _ = fetch(feed_url)
        soup = BeautifulSoup(xml, "xml")
        for el in soup.find_all("item") or soup.find_all("entry"):
            link = el.find("link")
            title = el.find("title")
            pub = el.find("pubDate") or el.find("published") or el.find("updated")
            href = ""
            if link:
                href = link.get("href") or link.get_text(strip=True)
            if href:
                items.append({
                    "url": href,
                    "title": title.get_text(strip=True) if title else "",
                    "published": pub.get_text(strip=True) if pub else "",
                })
    except Exception as e:
        log.warning("RSS failed: %s — %s", feed_url, e)
        return []
    return items


def discover_google_news(query: str) -> list[dict]:
    """Parse Google News RSS search results."""
    feed = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en&gl=US&ceid=US:en"
    items = []
    try:
        xml, _ = fetch(feed)
        soup = BeautifulSoup(xml, "xml")
        for el in soup.find_all("item"):
            link = el.find("link")
            title = el.find("title")
            pub = el.find("pubDate")
            href = link.get_text(strip=True) if link else ""
            if href:
                items.append({
                    "url": href,
                    "title": title.get_text(strip=True) if title else "",
                    "published": pub.get_text(strip=True) if pub else "",
                })
    except Exception as e:
        log.warning("Google News RSS failed for '%s': %s", query, e)
        raise e
    return items


def parse_article(html: str, url: str) -> dict:
    """Extract title, author, date, body from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)
    if not title:
        tag_title = soup.find("title")
        if tag_title:
            title = tag_title.get_text(" ", strip=True)

    author = ""
    for sel in [
        'meta[name="author"]',
        'meta[property="article:author"]',
        'a[rel="author"]',
        '[class*="author"]',
        '[class*="byline"]',
        'a[href*="/author/"]',
    ]:
        el = soup.select_one(sel)
        if el:
            author = (el.get("content") or el.get_text(" ", strip=True)).strip()
            if author:
                break

    published_at = ""
    for sel in [
        'meta[property="article:published_time"]',
        'meta[name="publish-date"]',
        'meta[name="date"]',
        "time[datetime]",
    ]:
        el = soup.select_one(sel)
        if el:
            published_at = (el.get("content") or el.get("datetime") or "").strip()
            if published_at:
                break

    text = ""
    article_el = soup.find("article")
    if article_el:
        paras = [
            p.get_text(" ", strip=True)
            for p in article_el.find_all("p")
            if p.get_text(strip=True)
        ]
        text = "\n".join(paras)

    if len(text) < 200:
        paras = [
            p.get_text(" ", strip=True)
            for p in soup.find_all("p")
            if len(p.get_text(strip=True)) > 40
        ]
        text = "\n".join(paras)

    if len(text) < 100:
        desc = soup.find("meta", property="og:description") or soup.find(
            "meta", attrs={"name": "description"}
        )
        if desc and desc.get("content"):
            text = desc["content"].strip()

    lang = ""
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        lang = html_tag["lang"]

    domain = urlparse(url).netloc.replace("www.", "")
    hid = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]

    return {
        "record_id": f"news:{hid}",
        "source": domain,
        "source_type": "news",
        "query": "",
        "title": title,
        "text": text,
        "url": url,
        "author": author,
        "published_at": published_at,
        "collected_at": now_iso(),
        "lang": lang,
        "entities_json": "[]",
        "metadata_json": json.dumps({"domain": domain}, ensure_ascii=False),
        "raw_json": "{}",
    }


def scrape_news(limit: int = 20) -> list[dict]:
    """Discover article URLs from multiple sources, fetch and parse each."""
    candidates: list[dict] = []

    for query, feed_url in RSS_FEEDS:
        for item in discover_rss(feed_url):
            item["query"] = query
            candidates.append(item)

    for query in GNEWS_QUERIES:
        for item in discover_google_news(query):
            item["query"] = query
            candidates.append(item)

    log.info("Discovered %d candidate URLs from all sources", len(candidates))

    seen: set[str] = set()
    out: list[dict] = []

    for c in candidates:
        if len(out) >= limit:
            break

        response = gnewsdecoder(c["url"])
        if response["status"] is True:
            final_url = response["decoded_url"]
        else:
            final_url = c["url"]
            log.warning("Failed to decode Google News URL: %s", c["url"])

        c["url"] = final_url
        if final_url in seen:
            continue
        seen.add(final_url)

        try:
            if not robots_ok(final_url):
                log.debug("Blocked by robots.txt: %s", final_url)
                continue

            html, _ = fetch(final_url)
            rec = parse_article(html, final_url)
            rec["query"] = c["query"]

            if not rec["title"] and c.get("title"):
                rec["title"] = c["title"]
            if not rec["published_at"] and c.get("published"):
                rec["published_at"] = c["published"]

            if rec["title"] and len(rec["text"]) >= 50:
                out.append(rec)
                log.info(
                    "[%d/%d] %s: %s", len(out), limit,
                    rec["source"], rec["title"][:80],
                )
            else:
                log.debug("Skipped (thin content): %s", final_url)

        except Exception as e:
            log.warning("Failed: %s — %s", final_url, e)

        time.sleep(1.0)

    return out


def write_csv(path: str, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in SCHEMA} for r in rows])


def write_sqlite(rows: list[dict]):
    """Write to shared SQLite DB."""
    conn = sqlite3.connect("data.db")
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS documents (
        record_id TEXT PRIMARY KEY,
        source TEXT, source_type TEXT, query TEXT, title TEXT, text TEXT,
        url TEXT, author TEXT, published_at TEXT, collected_at TEXT,
        lang TEXT, entities_json TEXT, metadata_json TEXT, raw_json TEXT
    )""")
    for row in rows:
        cur.execute(
            "INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            tuple(row.get(k, "") for k in SCHEMA),
        )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    rows = scrape_news(limit=20)
    write_csv("outputs/news_standardized.csv", rows)
    write_sqlite(rows)
    log.info("Done — saved %d articles to CSV + SQLite", len(rows))
