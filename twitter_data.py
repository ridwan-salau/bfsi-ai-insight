from Scweet import Scweet
from dotenv import load_dotenv
import os
import csv
import json
import sqlite3
from datetime import datetime, timezone

load_dotenv()

SCHEMA = [
    "record_id","source","source_type","query","title","text","url","author",
    "published_at","collected_at","lang","entities_json","metadata_json","raw_json",
]

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def parse_created_at(s: str) -> str:
    try:
        return datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y").isoformat()
    except Exception:
        return ""

def tweet_to_row(t: dict, query: str) -> dict:
    hashtags = [h.strip() for h in (t.get("hashtags") or "").split(",") if h.strip()]
    mentions = [m.strip() for m in (t.get("mentions") or "").split(",") if m.strip()]
    entities = (
        [{"type": "hashtag", "value": h} for h in hashtags]
        + [{"type": "mention", "value": m} for m in mentions]
    )
    meta = {k: t.get(k) for k in ["views","replies","retweets","likes","quotes","bookmarks","source","source_url"] if t.get(k) is not None}
    return {
        "record_id": f"twitter:{t.get('tweet_id','')}",
        "source": "twitter",
        "source_type": "social",
        "query": query,
        "title": "",
        "text": t.get("text", ""),
        "url": t.get("tweet_url", ""),
        "author": t.get("author_handle", ""),
        "published_at": parse_created_at(t.get("created_at", "")),
        "collected_at": now_iso(),
        "lang": t.get("lang", ""),
        "entities_json": json.dumps(entities, ensure_ascii=False),
        "metadata_json": json.dumps(meta, ensure_ascii=False),
        "raw_json": json.dumps(t, ensure_ascii=False, default=str),
    }

scweet = Scweet.from_sources(
    db_path="scweet_state.db",
    cookies={"auth_token": os.getenv("AUTH_TOKEN"), "ct0": os.getenv("CT0")},
)

search_queries = [
    "fintech AI challenges",
    "AI in banking and fintech",
]
combined_query = " OR ".join(search_queries)

tweets = scweet.scrape(
    since="2026-01-01",
    # until="2026-02-14",
    words=[combined_query],
    limit=100,
    resume=True,
    save_dir="outputs",
    custom_csv_name="twitter_data.csv",
)

# Scweet with resume=True only returns new tweets per run, but the CSV
# accumulates all of them. Load from the CSV so the DB has everything.
all_rows = []
seen_ids = set()
try:
    with open("outputs/twitter_data.csv", newline="", encoding="utf-8") as f:
        for t in csv.DictReader(f):
            tid = t.get("tweet_id", "")
            if not tid or tid in seen_ids:
                continue
            seen_ids.add(tid)
            all_rows.append(tweet_to_row(t, combined_query))
except FileNotFoundError:
    all_rows = [tweet_to_row(t, combined_query) for t in tweets]

with open("outputs/twitter_standardized.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=SCHEMA)
    w.writeheader()
    w.writerows(all_rows)

conn = sqlite3.connect("twitter_data.db")
cur = conn.cursor()
cur.execute("""CREATE TABLE IF NOT EXISTS documents (
    record_id TEXT PRIMARY KEY,
    source TEXT, source_type TEXT, query TEXT, title TEXT, text TEXT,
    url TEXT, author TEXT, published_at TEXT, collected_at TEXT,
    lang TEXT, entities_json TEXT, metadata_json TEXT, raw_json TEXT
)""")
for row in all_rows:
    cur.execute(
        "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        tuple(row[k] for k in SCHEMA),
    )
conn.commit()
conn.close()

print(f"Standardized {len(all_rows)} tweets")