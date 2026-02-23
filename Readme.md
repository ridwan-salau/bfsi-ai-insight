# Mini ICP Universe — AI in BFSI

A prototype that fetches public data from Twitter and news sources, stores it in SQLite, maps entity relationships in Neo4j, and extracts a "missing market truth" about AI adoption in Banking, Financial Services, and Insurance.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Neo4j (Docker):
```bash
docker run --publish=7474:7474 --publish=7687:7687 \
    --env NEO4J_AUTH=neo4j/dashhire123 \
    --volume=$HOME/neo4j/data:/data neo4j
```

Create a `.env` file:
```
AUTH_TOKEN=your_twitter_auth_token
CT0=your_twitter_ct0
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASS=dashhire123
```

## Running

```bash
python twitter_data.py        # Scrape tweets → SQLite + CSV
python news_data.py           # Scrape news articles → SQLite + CSV
python graph_mapping.py       # NER extraction + Neo4j graph
python extract_insight.py     # Analysis + visualisations + report
```

All outputs go to `outputs/`.

## Pipeline

**1. Data Fetching**

- `twitter_data.py` — Uses [Scweet](https://github.com/proxidize/x-scraper) to scrape tweets matching "fintech AI challenges" OR "AI in banking and fintech". Reads the accumulated CSV so re-runs populate the full dataset into SQLite.
- `news_data.py` — Discovers articles via Google News RSS (decoded with `googlenewsdecoder`), parses each with BeautifulSoup heuristics. Checks `robots.txt` per domain. Rate-limited to 1 req/s.

Both scripts write to a `documents` table with a shared schema: `record_id, source, source_type, query, title, text, url, author, published_at, collected_at, lang, entities_json, metadata_json, raw_json`.

**2. Data Storage**

SQLite databases (`twitter_data.db` for tweets, `data.db` for news) with a single `documents` table each. CSV exports in `outputs/` for portability.

**3. Graph Mapping**

`graph_mapping.py` loads all documents from both databases, runs spaCy NER (`en_core_web_sm`) to extract companies (ORG) and people (PERSON), matches topics against a curated BFSI keyword list, and normalises hashtags. Noisy entities are filtered via a blocklist. Ingested into Neo4j with:

- **Nodes**: Document, Company, Person, Author, Topic
- **Edges**: MENTIONS, DISCUSSES, AUTHORED, CO_MENTIONED_WITH

Final graph: **2,036 nodes, 7,087 edges** across 465 documents, 779 companies, 394 persons, 358 authors, and 40 topics.

**4. Insight Extraction**

`extract_insight.py` runs three analyses:

- **Graph queries** — Cypher queries for top topics, disconnected topic pairs, and entity structure.
- **Social vs. News divergence** — Compares topic distributions between Twitter (563 docs) and news (96 docs) to find where attention diverges.
- **Text clustering** — TF-IDF + K-Means (k=3) on all 466 documents, visualised with PCA.

## The Missing Market Truth

The dataset reveals a structural gap between how social media and news media discuss AI in financial services — and within that gap, several blind spots where real demand signals go unaddressed.

**1. The AI abstraction problem**

"AI" is the second most discussed topic (101 docs), but it *never co-occurs* with practical BFSI applications like chatbots (9 docs), KYC (4 docs), anti-money laundering (3 docs), wealth management (3 docs), or open banking (3 docs). The conversation about AI and the conversation about specific banking use cases happen in parallel silos. People discuss "AI" as a broad concept or talk about individual banking problems — but rarely connect them. This means there's a content and product gap at the intersection: concrete, applied AI-for-X solutions in BFSI.

**2. Social leads, news follows**

Twitter dominates the volume (563 docs vs. 96 news) and leads on topics news hasn't picked up yet:
- **Agentic AI**: 5.2% of social vs. 1.0% of news (+4.1pp) — 30 docs, almost entirely organic. This is the clearest emerging-demand signal.
- **Digital banking**: 9.1% social vs. 2.1% news (+7.0pp).
- **Insurtech**: 1.8% social vs. 0% news — not on the media radar at all.

Meanwhile, news over-indexes on AML (-7.8pp), chatbots (-5.7pp), generative AI (-4.8pp), and data privacy (-3.6pp) — topics with less organic social traction, suggesting a press-driven narrative rather than market-driven demand.

**3. Echo chambers by source**

Text clustering confirms the segregation. All three clusters are 90%+ social content. Cluster 2 (129 docs) is 100% Twitter with zero news articles — an entirely grassroots conversation invisible to mainstream media. News articles cluster tightly together in one corner of the PCA space, separate from social content.

**Implication for demand generation**: The blind spots — agentic AI before media catches on, AI applied to specific BFSI verticals (KYC, AML, wealth management), and the social-only conversations news ignores — are where latent demand exists but content supply is thin. A gravity-pull strategy targeting these intersections would reach BFSI decision-makers searching for answers the market hasn't provided yet.

## Outputs

| File | Description |
|------|-------------|
| `outputs/insight_report.txt` | Full analysis report |
| `outputs/graph_overview.png` | Entity relationship graph (NetworkX) |
| `outputs/topic_clusters.png` | TF-IDF + K-Means cluster scatter |
| `outputs/source_divergence.png` | Twitter vs. News topic comparison |
| `outputs/graph_export.json` | Full Neo4j graph as JSON |
| `outputs/news_standardized.csv` | Standardised news data |
| `outputs/twitter_standardized.csv` | Standardised tweet data |

## Challenges

- **Google News URL decoding**: Google News RSS returns redirect URLs (`news.google.com/rss/articles/...`) rather than actual article URLs. Used `googlenewsdecoder` to extract the real destination from the base64-encoded path.
- **robots.txt blocking**: Many news sites block bot user-agents. The scraper checks `robots.txt` per domain but proceeds with a warning for educational purposes when blocked.
- **NER noise**: spaCy extracts a lot of irrelevant ORG entities from general articles (e.g. "Spotify", "YouTube"). Implemented a blocklist and validation heuristics to keep only BFSI-relevant companies.
- **Hashtag normalization**: Raw Twitter hashtags are inconsistent (#FinTech, #fintech, #FintechNews all mean the same thing). Built a normalization map to canonical topic names.

## Scaling Considerations

- Data fetching could be orchestrated with Airflow, with raw HTML/JSON cached in S3 for re-parsing and deduplication.
- Entity extraction parallelises well across workers (Dask/Ray).
- Neo4j APOC batch import or admin bulk-load for millions of nodes.
- TF-IDF clustering could be replaced with sentence-transformers + BERTopic for richer semantics at scale.
- Neo4j GDS library enables PageRank, community detection, and link prediction on larger graphs.
