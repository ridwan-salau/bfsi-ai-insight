"""Build a Neo4j knowledge graph from document entities extracted via spaCy NER."""
import json, re, sqlite3, logging, os
from itertools import combinations

import spacy
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "dashhire123")
DB_PATHS = ["twitter_data.db", "data.db"]

TOPIC_KEYWORDS = {
    "ai ethics", "machine learning", "deep learning", "generative ai",
    "fraud detection", "risk management", "regulatory compliance",
    "digital banking", "open banking", "blockchain", "cryptocurrency",
    "fintech", "insurtech", "regtech", "cybersecurity", "data privacy",
    "credit scoring", "algorithmic trading", "robo-advisory",
    "payment processing", "kyc", "aml", "anti-money laundering",
    "financial inclusion", "digital payments", "neobank",
    "cloud computing", "api banking", "embedded finance",
    "agentic ai", "natural language processing", "chatbot",
    "wealth management", "lending", "underwriting", "stablecoin",
    "autonomous agents", "computer vision", "customer experience",
}

HASHTAG_NORMALIZATION = {
    "ai": "ai", "artificialintelligence": "ai",
    "aiinfinance": "ai", "aiinbanking": "ai",
    "genai": "generative ai", "generativeai": "generative ai",
    "agenticai": "agentic ai", "aiagents": "agentic ai",
    "fintech": "fintech", "fintech2026": "fintech",
    "fintechnews": "fintech", "fintechbuzz": "fintech",
    "futureoffinance": "fintech",
    "defi": "defi", "web3": "web3", "web3finance": "web3",
    "blockchain": "blockchain", "crypto": "cryptocurrency",
    "bitcoin": "cryptocurrency", "stablecoins": "stablecoin",
    "cybersecurity": "cybersecurity", "compliance": "regulatory compliance",
    "dataprivacy": "data privacy", "digitalbanking": "digital banking",
    "digitaltransformation": "digital banking",
    "banking": "digital banking", "bankingtechawardsusa": "digital banking",
    "insurtech": "insurtech", "regtech": "regtech",
    "payments": "payment processing", "digitalpayments": "digital payments",
    "rwa": "rwa", "tokenisation": "rwa",
    "machinelearning": "machine learning", "ml": "machine learning",
    "nlp": "natural language processing",
    "frauddetection": "fraud detection",
    "riskmanagement": "risk management",
    "openbanking": "open banking",
    "lending": "lending", "creditscoring": "credit scoring",
    "wealthmanagement": "wealth management",
    "customerexperience": "customer experience",
    "cloudcomputing": "cloud computing",
}

ORG_BLOCKLIST = {
    "AI", "IPO", "LLM", "ML", "NLP", "API", "GPT", "TechCrunch",
    "Spotify", "YouTube", "YouTube TV", "MrBeast", "Netflix",
    "Stanford", "MIT", "Harvard", "Wired", "Reuters",
    "the Chicago Tribune", "Chicago Tribune", "Wikipedia",
    "Congress", "Senate", "Supreme Court", "White House",
    "Instagram", "TikTok", "Facebook", "Meta", "Twitter",
    "Google", "Amazon", "Apple", "Microsoft",
}

_ORG_JUNK_RE = re.compile(
    r"^(https?://|@|#|\$|[0-9.,]+$)", re.IGNORECASE
)


def load_documents() -> list[dict]:
    docs = []

    for DB_PATH in DB_PATHS:
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            for row in conn.execute("SELECT * FROM documents"):
                docs.append(dict(row))
            conn.close()
            log.info("Loaded %d documents from SQLite", len(docs))
        except Exception as e:
            log.warning("Could not read SQLite: %s", e)

    return docs


def _is_valid_org(name: str) -> bool:
    if name in ORG_BLOCKLIST:
        return False
    if _ORG_JUNK_RE.match(name):
        return False
    if len(name) < 2 or len(name) > 60:
        return False
    if name.lower() in {"the", "a", "an", "inc", "ltd", "llc", "corp"}:
        return False
    return True


def _normalise_hashtag(raw: str) -> str | None:
    tag = raw.lower().strip("#").strip()
    if not tag or len(tag) <= 1:
        return None
    if tag in HASHTAG_NORMALIZATION:
        return HASHTAG_NORMALIZATION[tag]
    for kw in TOPIC_KEYWORDS:
        if tag == kw.replace(" ", ""):
            return kw
    return None


def extract_all(nlp, docs: list[dict]) -> list[dict]:
    texts = [
        (d.get("title", "") + " " + d.get("text", ""))[:5000]
        for d in docs
    ]

    results = []
    for doc_obj, spacy_doc in zip(docs, nlp.pipe(texts, batch_size=64)):
        orgs, persons = set(), set()
        for ent in spacy_doc.ents:
            name = ent.text.strip()
            if ent.label_ == "ORG" and _is_valid_org(name):
                orgs.add(name)
            elif ent.label_ == "PERSON" and 2 <= len(name) <= 60:
                persons.add(name)

        text_lower = texts[len(results)].lower()
        topics = {kw for kw in TOPIC_KEYWORDS if kw in text_lower}

        try:
            for e in json.loads(doc_obj.get("entities_json", "[]")):
                if e.get("type") == "hashtag":
                    norm = _normalise_hashtag(e["value"])
                    if norm:
                        topics.add(norm)
        except (json.JSONDecodeError, TypeError):
            pass

        results.append({
            "doc": doc_obj,
            "orgs": orgs,
            "persons": persons,
            "topics": topics,
        })

    return results


class GraphBuilder:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def clear(self):
        with self.driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")
        log.info("Cleared existing graph")

    def create_constraints(self):
        stmts = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.record_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company)  REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person)   REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Topic)    REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Author)   REQUIRE a.name IS UNIQUE",
        ]
        with self.driver.session() as s:
            for st in stmts:
                s.run(st)
        log.info("Created uniqueness constraints")

    def ingest(self, item: dict):
        doc = item["doc"]
        rid = doc["record_id"]

        with self.driver.session() as s:
            s.run(
                """MERGE (d:Document {record_id: $rid})
                   SET d.source = $src, d.source_type = $stype,
                       d.title = $title, d.url = $url,
                       d.published_at = $pub,
                       d.text_preview = $preview""",
                rid=rid, src=doc.get("source", ""),
                stype=doc.get("source_type", ""),
                title=doc.get("title", ""), url=doc.get("url", ""),
                pub=doc.get("published_at", ""),
                preview=doc.get("text", "")[:200],
            )

            author = (doc.get("author") or "").strip()
            if author:
                s.run(
                    """MERGE (a:Author {name: $name})
                       WITH a
                       MATCH (d:Document {record_id: $rid})
                       MERGE (a)-[:AUTHORED]->(d)""",
                    name=author, rid=rid,
                )

            for org in item["orgs"]:
                s.run(
                    """MERGE (c:Company {name: $name})
                       WITH c
                       MATCH (d:Document {record_id: $rid})
                       MERGE (d)-[:MENTIONS]->(c)""",
                    name=org, rid=rid,
                )

            for person in item["persons"]:
                s.run(
                    """MERGE (p:Person {name: $name})
                       WITH p
                       MATCH (d:Document {record_id: $rid})
                       MERGE (d)-[:MENTIONS]->(p)""",
                    name=person, rid=rid,
                )

            for topic in item["topics"]:
                s.run(
                    """MERGE (t:Topic {name: $name})
                       WITH t
                       MATCH (d:Document {record_id: $rid})
                       MERGE (d)-[:DISCUSSES]->(t)""",
                    name=topic, rid=rid,
                )

            for a, b in combinations(sorted(item["orgs"]), 2):
                s.run(
                    """MERGE (a:Company {name: $a})
                       MERGE (b:Company {name: $b})
                       MERGE (a)-[:CO_MENTIONED_WITH]->(b)""",
                    a=a, b=b,
                )

    def stats(self) -> dict:
        with self.driver.session() as s:
            nodes = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            edges = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            labels = s.run(
                "MATCH (n) RETURN labels(n)[0] AS l, count(*) AS c ORDER BY c DESC"
            ).data()
        return {"nodes": nodes, "edges": edges, "by_label": labels}


def main():
    docs = load_documents()
    log.info("Total documents to process: %d", len(docs))

    log.info("Loading spaCy en_core_web_sm ...")
    nlp = spacy.load("en_core_web_sm")
    log.info("Extracting entities (with BFSI filtering) ...")
    items = extract_all(nlp, docs)

    all_orgs = set().union(*(it["orgs"] for it in items))
    all_persons = set().union(*(it["persons"] for it in items))
    all_topics = set().union(*(it["topics"] for it in items))
    log.info(
        "Unique entities — companies: %d, persons: %d, topics: %d",
        len(all_orgs), len(all_persons), len(all_topics),
    )

    log.info("Connecting to Neo4j at %s ...", NEO4J_URI)
    gb = GraphBuilder(NEO4J_URI, NEO4J_USER, NEO4J_PASS)

    try:
        gb.clear()
        gb.create_constraints()

        for i, item in enumerate(items):
            gb.ingest(item)
            if (i + 1) % 50 == 0:
                log.info("  ingested %d / %d documents", i + 1, len(items))

        s = gb.stats()
        log.info("Graph complete — %d nodes, %d edges", s["nodes"], s["edges"])
        for row in s["by_label"]:
            log.info("  %-10s %d", row["l"], row["c"])

        if s["nodes"] < 50:
            log.warning("Only %d nodes (target >= 50). Add more data.", s["nodes"])
        if s["edges"] < 100:
            log.warning("Only %d edges (target >= 100). Add more data.", s["edges"])

    finally:
        gb.close()


if __name__ == "__main__":
    main()
