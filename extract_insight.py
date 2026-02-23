"""Extract insights from AI-in-BFSI knowledge graph via Neo4j, clustering, and social vs news divergence. Outputs reports and visualisations."""
import json, os, sqlite3, logging
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from neo4j import GraphDatabase
from dotenv import load_dotenv
import networkx as nx

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "dashhire123")
DB_PATHS = ["twitter_data.db", "data.db"]
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def graph_analysis(driver) -> dict:
    results = {}

    with driver.session() as s:
        results["node_count"] = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        results["edge_count"] = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

        results["top_topics"] = s.run("""
            MATCH (d:Document)-[:DISCUSSES]->(t:Topic)
            RETURN t.name AS topic, count(d) AS doc_count
            ORDER BY doc_count DESC LIMIT 15
        """).data()

        results["underserved_topics"] = s.run("""
            MATCH (d:Document)-[:DISCUSSES]->(t:Topic)
            WITH t, count(d) AS doc_count
            WHERE doc_count <= 2
            RETURN t.name AS topic, doc_count
            ORDER BY doc_count ASC, t.name ASC
        """).data()

        results["top_companies"] = s.run("""
            MATCH (d:Document)-[:MENTIONS]->(c:Company)
            RETURN c.name AS company, count(d) AS mentions
            ORDER BY mentions DESC LIMIT 15
        """).data()

        results["topic_co_occurrence"] = s.run("""
            MATCH (t1:Topic)<-[:DISCUSSES]-(d:Document)-[:DISCUSSES]->(t2:Topic)
            WHERE id(t1) < id(t2)
            RETURN t1.name AS topic_a, t2.name AS topic_b, count(d) AS shared_docs
            ORDER BY shared_docs DESC LIMIT 15
        """).data()

        results["disconnected_topic_pairs"] = s.run("""
            MATCH (t1:Topic), (t2:Topic)
            WHERE id(t1) < id(t2)
              AND NOT EXISTS {
                MATCH (d:Document)-[:DISCUSSES]->(t1),
                      (d)-[:DISCUSSES]->(t2)
              }
            WITH t1, t2
            MATCH (d1:Document)-[:DISCUSSES]->(t1)
            WITH t1, t2, count(d1) AS t1_docs
            WHERE t1_docs >= 3
            MATCH (d2:Document)-[:DISCUSSES]->(t2)
            WITH t1, t2, t1_docs, count(d2) AS t2_docs
            WHERE t2_docs >= 3
            RETURN t1.name AS topic_a, t2.name AS topic_b,
                   t1_docs, t2_docs
            ORDER BY t1_docs + t2_docs DESC LIMIT 10
        """).data()

        results["topics_by_source"] = s.run("""
            MATCH (d:Document)-[:DISCUSSES]->(t:Topic)
            RETURN d.source_type AS source_type, t.name AS topic, count(d) AS cnt
            ORDER BY cnt DESC
        """).data()

        results["label_counts"] = s.run("""
            MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt
            ORDER BY cnt DESC
        """).data()

    return results


def export_graph_json(driver, path: str):
    with driver.session() as s:
        nodes = s.run("""
            MATCH (n)
            RETURN id(n) AS id, labels(n) AS labels,
                   properties(n) AS props
        """).data()
        edges = s.run("""
            MATCH (a)-[r]->(b)
            RETURN id(a) AS source, id(b) AS target,
                   type(r) AS type, properties(r) AS props
        """).data()

    with open(path, "w", encoding="utf-8") as f:
        json.dump({"nodes": nodes, "edges": edges}, f, indent=2, default=str)
    log.info("Exported graph JSON -> %s (%d nodes, %d edges)", path, len(nodes), len(edges))


def source_divergence(graph_results: dict) -> dict:
    social_counts: Counter = Counter()
    news_counts: Counter = Counter()

    for row in graph_results.get("topics_by_source", []):
        stype = row["source_type"]
        topic = row["topic"]
        cnt = row["cnt"]
        if stype == "social":
            social_counts[topic] += cnt
        elif stype == "news":
            news_counts[topic] += cnt

    all_topics = sorted(set(social_counts) | set(news_counts))

    if not all_topics:
        log.warning("No topic data for divergence analysis")
        return {}

    social_total = max(sum(social_counts.values()), 1)
    news_total = max(sum(news_counts.values()), 1)

    divergence = []
    for t in all_topics:
        s_pct = social_counts.get(t, 0) / social_total * 100
        n_pct = news_counts.get(t, 0) / news_total * 100
        diff = s_pct - n_pct
        divergence.append({
            "topic": t,
            "social_pct": round(s_pct, 1),
            "news_pct": round(n_pct, 1),
            "diff": round(diff, 1),
            "social_count": social_counts.get(t, 0),
            "news_count": news_counts.get(t, 0),
        })

    divergence.sort(key=lambda x: abs(x["diff"]), reverse=True)
    social_heavy = [d for d in divergence if d["diff"] > 0 and d["social_count"] >= 2]
    news_heavy = [d for d in divergence if d["diff"] < 0 and d["news_count"] >= 2]

    top_n = 12
    chart_topics = [d["topic"] for d in divergence[:top_n]]
    s_vals = [social_counts.get(t, 0) for t in chart_topics]
    n_vals = [news_counts.get(t, 0) for t in chart_topics]

    x = np.arange(len(chart_topics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(x - width / 2, s_vals, width, label="Twitter (social)", color="#1DA1F2")
    ax.barh(x + width / 2, n_vals, width, label="News", color="#e15759")
    ax.set_yticks(x)
    ax.set_yticklabels(chart_topics, fontsize=8)
    ax.set_xlabel("Document count")
    ax.set_title("Topic Coverage: Twitter vs. News — Where Do They Diverge?")
    ax.legend()
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/source_divergence.png", dpi=150)
    plt.close(fig)
    log.info("Saved divergence chart -> %s/source_divergence.png", OUT_DIR)

    return {
        "divergence": divergence,
        "social_heavy": social_heavy[:8],
        "news_heavy": news_heavy[:8],
        "social_total_docs": social_total,
        "news_total_docs": news_total,
    }


def load_all_texts() -> tuple[list[str], list[str], list[str]]:
    ids, corpus, sources = [], [], []
    all_rows = []
    for DB_PATH in DB_PATHS:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT record_id, title, text, source, source_type FROM documents"
        ).fetchall()
        conn.close()
        all_rows.extend(rows)

    for r in all_rows:
        ids.append(r[0])
        corpus.append(f"{r[1] or ''} {r[2] or ''}")
        sources.append(r[4] or r[3] or "news")

    log.info("Loaded %d documents for clustering (%d news, %d social)",
             len(corpus),
             sum(1 for s in sources if s == "news"),
             sum(1 for s in sources if s == "social"))
    return ids, corpus, sources


def text_clustering(n_clusters: int = 3) -> dict:
    ids, corpus, sources = load_all_texts()

    if len(corpus) < n_clusters:
        log.warning("Too few documents (%d) for clustering", len(corpus))
        return {}

    tfidf = TfidfVectorizer(max_features=500, stop_words="english", min_df=2)
    X = tfidf.fit_transform(corpus)

    k = min(n_clusters, len(corpus))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    order_centroids = km.cluster_centers_.argsort()[:, ::-1]
    terms = tfidf.get_feature_names_out()
    cluster_terms = {}
    for i in range(k):
        cluster_terms[i] = [terms[ind] for ind in order_centroids[i, :8]]

    cluster_sizes = {}
    cluster_source_mix = {}
    for i in range(k):
        mask = labels == i
        cluster_sizes[i] = int(np.sum(mask))
        src_arr = [sources[j] for j in range(len(sources)) if mask[j]]
        cluster_source_mix[i] = {
            "social": sum(1 for s in src_arr if s == "social"),
            "news": sum(1 for s in src_arr if s == "news"),
        }

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X.toarray())

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = ["o", "s", "^", "D", "v"]
    colors_map = {"social": "#1DA1F2", "news": "#e15759"}

    for i in range(k):
        mask = labels == i
        for stype, color in colors_map.items():
            smask = np.array([sources[j] == stype for j in range(len(sources))])
            combined = mask & smask
            if not np.any(combined):
                continue
            ax.scatter(
                coords[combined, 0], coords[combined, 1],
                c=color, marker=markers[i % len(markers)],
                label=f"C{i} {stype} ({', '.join(cluster_terms[i][:2])})",
                alpha=0.7, s=50, edgecolors="white", linewidths=0.5,
            )

    ax.set_title(f"Document Clusters (TF-IDF + K-Means, k={k})\nColor=source, Shape=cluster")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(fontsize=6, loc="best", ncol=2)
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/topic_clusters.png", dpi=150)
    plt.close(fig)
    log.info("Saved cluster plot -> %s/topic_clusters.png", OUT_DIR)

    return {
        "n_clusters": k,
        "cluster_sizes": cluster_sizes,
        "cluster_terms": cluster_terms,
        "cluster_source_mix": cluster_source_mix,
    }


def visualise_graph(driver):
    G = nx.DiGraph()

    with driver.session() as s:
        nodes = s.run("""
            MATCH (n)
            WHERE NOT n:Document
            RETURN id(n) AS nid, labels(n)[0] AS label, n.name AS name
        """).data()
        edges = s.run("""
            MATCH (a)-[r]->(b)
            WHERE NOT a:Document AND NOT b:Document
            RETURN id(a) AS src, id(b) AS tgt, type(r) AS rel
        """).data()

        topic_weights = s.run("""
            MATCH (d:Document)-[:DISCUSSES]->(t:Topic)
            RETURN id(t) AS nid, count(d) AS weight
        """).data()
        tw_map = {r["nid"]: r["weight"] for r in topic_weights}

        company_weights = s.run("""
            MATCH (d:Document)-[:MENTIONS]->(c:Company)
            RETURN id(c) AS nid, count(d) AS weight
        """).data()
        cw_map = {r["nid"]: r["weight"] for r in company_weights}

    if not nodes:
        log.warning("No entity nodes to visualise")
        return

    label_colors = {
        "Company": "#4e79a7",
        "Person": "#f28e2b",
        "Topic": "#59a14f",
        "Author": "#e15759",
    }

    for n in nodes:
        w = tw_map.get(n["nid"], 0) + cw_map.get(n["nid"], 0)
        G.add_node(n["nid"], label=n["label"], name=n["name"] or "", weight=max(w, 1))
    for e in edges:
        if G.has_node(e["src"]) and G.has_node(e["tgt"]):
            G.add_edge(e["src"], e["tgt"], rel=e["rel"])

    pos = nx.spring_layout(G, k=1.8, seed=42, iterations=60)

    fig, ax = plt.subplots(figsize=(16, 12))
    for lbl, color in label_colors.items():
        ns = [n for n, d in G.nodes(data=True) if d.get("label") == lbl]
        if not ns:
            continue
        sizes = [G.nodes[n].get("weight", 1) * 80 + 40 for n in ns]
        nx.draw_networkx_nodes(G, pos, nodelist=ns, node_color=color,
                               node_size=sizes, alpha=0.85, label=lbl, ax=ax)

    nx.draw_networkx_edges(G, pos, alpha=0.3, arrows=True,
                           arrowsize=8, edge_color="#999999", ax=ax)

    name_labels = {
        n: d["name"]
        for n, d in G.nodes(data=True)
        if d.get("weight", 0) >= 2 or d.get("label") == "Topic"
    }
    nx.draw_networkx_labels(G, pos, labels=name_labels, font_size=6, ax=ax)

    ax.set_title("AI in BFSI — Entity Relationship Graph", fontsize=14)
    ax.legend(scatterpoints=1, fontsize=9)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/graph_overview.png", dpi=150)
    plt.close(fig)
    log.info("Saved graph plot -> %s/graph_overview.png", OUT_DIR)


def synthesise_insight(graph_results: dict, divergence_results: dict,
                       cluster_results: dict) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("  MISSING MARKET TRUTH — AI in BFSI Insight Report")
    lines.append("=" * 70)

    lines.append(f"\nGraph: {graph_results['node_count']} nodes, "
                 f"{graph_results['edge_count']} edges")
    for r in graph_results.get("label_counts", []):
        lines.append(f"  {r['label']:12s} {r['cnt']}")

    lines.append("\n--- Most-discussed topics ---")
    for r in graph_results.get("top_topics", [])[:10]:
        lines.append(f"  {r['topic']:30s}  ({r['doc_count']} docs)")

    disconnected = graph_results.get("disconnected_topic_pairs", [])
    if disconnected:
        lines.append("\n--- Topic pairs that NEVER co-occur ---")
        for r in disconnected[:6]:
            lines.append(
                f"  '{r['topic_a']}' ({r['t1_docs']}d)  x  "
                f"'{r['topic_b']}' ({r['t2_docs']}d)"
            )

    lines.append("\n--- Most-mentioned companies ---")
    for r in graph_results.get("top_companies", [])[:8]:
        lines.append(f"  {r['company']:30s}  ({r['mentions']} mentions)")

    if divergence_results:
        lines.append(f"\n--- Social vs. News divergence ---")
        lines.append(f"  Twitter docs: {divergence_results['social_total_docs']}, "
                     f"News docs: {divergence_results['news_total_docs']}")

        social_heavy = divergence_results.get("social_heavy", [])
        news_heavy = divergence_results.get("news_heavy", [])

        if social_heavy:
            lines.append("\n  Topics Twitter emphasises MORE than news:")
            for d in social_heavy[:5]:
                lines.append(
                    f"    {d['topic']:25s}  social {d['social_pct']:5.1f}%  "
                    f"vs  news {d['news_pct']:5.1f}%  "
                    f"(+{d['diff']:.1f}pp)"
                )

        if news_heavy:
            lines.append("\n  Topics news emphasises MORE than Twitter:")
            for d in news_heavy[:5]:
                lines.append(
                    f"    {d['topic']:25s}  news {d['news_pct']:5.1f}%  "
                    f"vs  social {d['social_pct']:5.1f}%  "
                    f"({d['diff']:.1f}pp)"
                )

    if cluster_results:
        lines.append(f"\n--- Text clustering ({cluster_results['n_clusters']} clusters) ---")
        for cid, terms in cluster_results["cluster_terms"].items():
            size = cluster_results["cluster_sizes"][cid]
            mix = cluster_results.get("cluster_source_mix", {}).get(cid, {})
            lines.append(
                f"  Cluster {cid} ({size} docs — "
                f"{mix.get('social', 0)} social, {mix.get('news', 0)} news): "
                f"{', '.join(terms)}"
            )

    lines.append("\n" + "=" * 70)
    lines.append("  KEY INSIGHT: THE MISSING MARKET TRUTH")
    lines.append("=" * 70)

    insight_parts = []

    if divergence_results:
        social_heavy = divergence_results.get("social_heavy", [])
        news_heavy = divergence_results.get("news_heavy", [])

        social_only_risk = [
            d for d in social_heavy
            if d["topic"] in {
                "cybersecurity", "data privacy", "ai ethics",
                "regulatory compliance", "aml", "kyc", "fraud detection",
                "risk management", "stablecoin", "cryptocurrency",
                "blockchain", "agentic ai",
            }
        ]
        if social_only_risk:
            topic_list = ", ".join(d["topic"] for d in social_only_risk[:4])
            insight_parts.append(
                f"SOCIAL-NEWS GAP: Twitter users discuss {topic_list} significantly "
                f"more than news outlets cover them. This suggests grassroots "
                f"awareness of AI risks in BFSI that mainstream media has yet to "
                f"amplify — a potential demand signal for governance, compliance, "
                f"and risk-management solutions."
            )

        if news_heavy:
            topic_list = ", ".join(d["topic"] for d in news_heavy[:3])
            insight_parts.append(
                f"Conversely, news outlets over-index on {topic_list} — topics "
                f"that generate less organic conversation on social media, "
                f"indicating a press-driven rather than market-driven narrative."
            )

    if disconnected:
        meaningful = [
            d for d in disconnected
            if d["topic_a"] not in {"fintech"} and d["topic_b"] not in {"fintech"}
        ] or disconnected
        pair = meaningful[0]
        insight_parts.append(
            f"BLIND SPOT: '{pair['topic_a']}' ({pair['t1_docs']} docs) and "
            f"'{pair['topic_b']}' ({pair['t2_docs']} docs) are each individually "
            f"discussed but never appear in the same document. This disconnect "
            f"suggests an unexplored intersection that could represent unmet "
            f"market demand."
        )

    if cluster_results:
        mix = cluster_results.get("cluster_source_mix", {})
        for cid, m in mix.items():
            total = m.get("social", 0) + m.get("news", 0)
            if total > 0 and m.get("social", 0) / total > 0.85:
                terms = ", ".join(cluster_results["cluster_terms"][cid][:4])
                insight_parts.append(
                    f"ECHO CHAMBER: Cluster {cid} ({terms}) is "
                    f"{m['social']}/{total} social — a conversation happening "
                    f"almost entirely on Twitter with no news coverage, "
                    f"suggesting an under-reported emerging narrative."
                )

    if not insight_parts:
        insight_parts.append(
            "The AI-in-BFSI discourse is dominated by innovation and funding "
            "narratives, while risk, compliance, and ethical dimensions remain "
            "under-explored — a gap between market enthusiasm and governance "
            "readiness."
        )

    for part in insight_parts:
        lines.append(f"\n{part}")

    lines.append("\n\nAlignment with demand generation: These gaps represent areas "
                 "where latent demand exists (visible on social) but supply of "
                 "content and solutions is thin (absent in news). A gravity-pull "
                 "strategy could target these blind spots to attract BFSI decision-"
                 "makers searching for answers the market hasn't provided yet.")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

    try:
        log.info("Running graph analysis queries ...")
        graph_results = graph_analysis(driver)
        export_graph_json(driver, f"{OUT_DIR}/graph_export.json")
        log.info("Generating graph visualisation ...")
        visualise_graph(driver)

    finally:
        driver.close()

    log.info("Analysing social vs. news divergence ...")
    divergence_results = source_divergence(graph_results)
    log.info("Running text clustering (k=3) ...")
    cluster_results = text_clustering(n_clusters=3)
    report = synthesise_insight(graph_results, divergence_results, cluster_results)
    print(report)

    with open(f"{OUT_DIR}/insight_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    log.info("Saved report -> %s/insight_report.txt", OUT_DIR)


if __name__ == "__main__":
    main()
