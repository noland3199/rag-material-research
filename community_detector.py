"""
community_detector.py — Phase 3: Community Detection & Summarization
=====================================================================

Steps
-----
1. Load the NetworkX graph produced by Phase 2.
2. Run the Leiden algorithm (via leidenalg / igraph) on the undirected
   projection of the graph for robust community detection.
3. For each community, collect all node labels + edge evidence strings.
4. Call the LLM to write a structured "Community Report" covering:
     • theme / cluster name
     • representative materials
     • shared structural / synthesis features
     • key open questions
5. Persist all reports to JSON; also write a community membership table.

Leiden vs Louvain
-----------------
Both detect communities by optimising modularity. Leiden guarantees
well-connected communities and is generally more stable — it is the
algorithm used in the Microsoft GraphRAG reference implementation.

Install:  pip install leidenalg igraph

Usage
-----
    python community_detector.py \
        --graph ./graphrag_data/knowledge_graph.gpickle \
        --provider anthropic --model claude-sonnet-4-5 \
        --output-dir ./graphrag_data
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import networkx as nx

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_client import LLMClient, LLMConfig
from graph_builder import property_values

log = logging.getLogger("graphrag.community")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


# ── Prompt templates ──────────────────────────────────────────────────────────

COMMUNITY_SYSTEM = """
You are an expert materials science researcher writing a technical review.
Analyse the cluster of materials and relationships provided and return a
structured JSON community report.

Return ONLY valid JSON (no markdown fences) with this exact structure:
{
  "community_name": "Short evocative cluster name (e.g. 'High-Tc Cuprate Superconductors')",
  "theme": "One-sentence description of what unites these materials",
  "representative_materials": ["list", "of", "up to 5", "key material names"],
  "shared_features": {
    "crystal_systems": ["list of crystal systems found"],
    "synthesis_methods": ["common synthesis approaches"],
    "property_ranges": "Brief note on property ranges (e.g. Tc 30–135 K)"
  },
  "key_findings": ["Up to 5 notable findings or trends in this cluster"],
  "open_questions": ["Up to 3 unresolved questions suggested by this cluster"],
  "importance_score": 0.0
}
importance_score is 0–1 reflecting scientific novelty and community size.
Cite paper IDs in brackets in key_findings.
""".strip()

COMMUNITY_USER = """
Community ID: {community_id}
Node count:   {node_count}
Edge count:   {edge_count}

--- MATERIALS & ENTITIES ---
{nodes_text}

--- RELATIONS & EVIDENCE ---
{edges_text}
---

Write a community report for this cluster.
"""


# ── Undirected projection ─────────────────────────────────────────────────────

def to_weighted_undirected(G: nx.MultiDiGraph) -> nx.Graph:
    """
    Collapse parallel and reverse-direction edges into one undirected edge
    per pair, whose `weight` is the number of edges collapsed. Self-loops
    are skipped.
    """
    UG = nx.Graph()
    UG.add_nodes_from(G.nodes(data=True))
    for u, v in G.edges():
        if u == v:
            continue
        if UG.has_edge(u, v):
            UG[u][v]["weight"] += 1
        else:
            UG.add_edge(u, v, weight=1)
    return UG


# ── Leiden community detection ────────────────────────────────────────────────

def run_leiden(G: nx.Graph, resolution: float = 1.0) -> dict[int, list[str]]:
    """
    Run the Leiden algorithm. Returns {community_id: [node_id, …]}.
    Falls back to Louvain (networkx-community) if leidenalg is not installed.
    """
    try:
        import igraph as ig
        import leidenalg

        # Convert NetworkX → igraph
        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        edges_ig = [(node_idx[u], node_idx[v]) for u, v in G.edges()]
        weights = [G[u][v].get("weight", 1) for u, v in G.edges()]
        ig_graph = ig.Graph(n=len(nodes), edges=edges_ig, directed=False)
        ig_graph.es["weight"] = weights

        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            weights="weight",
            seed=42,
        )

        communities: dict[int, list[str]] = {}
        for comm_id, members in enumerate(partition):
            communities[comm_id] = [nodes[i] for i in members]

        log.info(
            f"Leiden: {len(communities)} communities detected "
            f"(resolution={resolution})."
        )
        return communities

    except ImportError:
        log.warning(
            "leidenalg / igraph not installed — falling back to Louvain.\n"
            "Install with: pip install leidenalg igraph"
        )
        return _louvain_fallback(G, resolution=resolution)


def _louvain_fallback(G: nx.Graph, resolution: float = 1.0) -> dict[int, list[str]]:
    try:
        from networkx.algorithms.community import louvain_communities
        parts = louvain_communities(G, weight="weight", resolution=resolution, seed=42)
        return {i: list(c) for i, c in enumerate(parts)}
    except Exception as exc:
        log.error(f"Louvain also failed: {exc}")
        # Trivial single-community fallback
        return {0: list(G.nodes())}


# ── Community report generator ────────────────────────────────────────────────

class CommunityReporter:
    def __init__(
        self,
        llm: LLMClient,
        output_dir: Path,
        min_community_size: int = 3,
    ) -> None:
        self.llm = llm
        self.output_dir = output_dir
        self.reports_dir = output_dir / "community_reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.min_size = min_community_size

    # ── Public API ────────────────────────────────────────────────────────────

    def process(
        self,
        G: nx.MultiDiGraph,
        communities: dict[int, list[str]],
    ) -> list[dict]:
        """Generate a report for every community above min_size. Returns all reports."""
        # Work on the weighted undirected projection for neighbour lookups
        UG = to_weighted_undirected(G)
        all_reports = []
        membership: dict[str, int] = {}

        for comm_id, members in sorted(communities.items()):
            for node_id in members:
                membership[node_id] = comm_id

            if len(members) < self.min_size:
                log.info(f"  Community {comm_id}: only {len(members)} node(s) — skipping.")
                continue

            log.info(f"  Community {comm_id}: {len(members)} nodes → generating report …")
            report = self._generate_report(comm_id, members, G, UG)
            report["community_id"] = comm_id
            report["members"] = members
            all_reports.append(report)

            # Save individual report
            dest = self.reports_dir / f"community_{comm_id:04d}.json"
            dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        # Save consolidated index
        index_path = self.output_dir / "community_index.json"
        index_path.write_text(
            json.dumps(
                {
                    "total_communities": len(communities),
                    "reported_communities": len(all_reports),
                    "membership": membership,
                    "reports_summary": [
                        {
                            "community_id": r["community_id"],
                            "community_name": r.get("community_name", ""),
                            "theme": r.get("theme", ""),
                            "size": len(r.get("members", [])),
                            "importance_score": r.get("importance_score", 0.0),
                        }
                        for r in all_reports
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info(f"Community index saved to {index_path}")
        return all_reports

    # ── Report generation ─────────────────────────────────────────────────────

    def _generate_report(
        self,
        comm_id: int,
        members: list[str],
        G: nx.MultiDiGraph,
        UG: nx.Graph,
    ) -> dict:
        # Build node summary
        nodes_lines = []
        for node_id in members:
            attrs = G.nodes.get(node_id, {})
            label = attrs.get("label", node_id)
            node_type = attrs.get("node_type", "Entity")
            mat_class = attrs.get("material_class", "")
            tc_values = property_values(attrs, "electrical", "critical_temperature_K")
            line = f"- [{node_type}] {label}"
            if mat_class:
                line += f" | class: {mat_class}"
            if tc_values:
                tc_str = "; ".join(f"{v} K [{p}]" for v, p in tc_values)
                line += f" | Tc: {tc_str}"
            nodes_lines.append(line)

        # Build edge summary (only intra-community edges), capped at 200 lines
        member_set = set(members)
        edges_lines = []
        for u, v, edata in G.edges(data=True):
            if u in member_set and v in member_set:
                src_label = G.nodes.get(u, {}).get("label", u)
                tgt_label = G.nodes.get(v, {}).get("label", v)
                rel = edata.get("relation", "related_to")
                paper = edata.get("source_paper", "")
                evidence = edata.get("evidence", "")
                line = f"- {src_label} —[{rel}]→ {tgt_label}"
                if paper:
                    line += f"  [paper {paper}]"
                if evidence:
                    line += f'  ("{evidence[:120]}")'
                edges_lines.append(line)
                if len(edges_lines) >= 200:
                    break

        intra_edges = [
            (u, v) for u, v in UG.edges()
            if u in member_set and v in member_set
        ]

        user_prompt = COMMUNITY_USER.format(
            community_id=comm_id,
            node_count=len(members),
            edge_count=len(intra_edges),
            nodes_text="\n".join(nodes_lines) or "(no labelled nodes)",
            edges_text="\n".join(edges_lines) or "(no intra-community edges)",
        )

        try:
            raw = self.llm.extract_json(COMMUNITY_SYSTEM, user_prompt)
            if isinstance(raw, dict):
                return raw
            return {"raw": raw}
        except Exception as exc:
            log.error(f"  Community {comm_id} report generation failed: {exc}")
            return {
                "community_name": f"Community {comm_id}",
                "theme": "Report generation failed.",
                "error": str(exc),
            }


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Phase 3 — Community Detection & Summarization")
    p.add_argument("--graph", type=Path, required=True, help="Path to knowledge_graph.gpickle")
    p.add_argument("--output-dir", type=Path, default=Path("./graphrag_data"))
    p.add_argument("--provider", default="anthropic", choices=["openai", "anthropic", "google", "deepseek", "ollama"])
    p.add_argument("--model", default="claude-sonnet-4-5")
    p.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution parameter")
    p.add_argument("--min-size", type=int, default=3, help="Minimum community size to report")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading graph from {args.graph} …")
    with args.graph.open("rb") as f:
        G: nx.MultiDiGraph = pickle.load(f)

    UG = to_weighted_undirected(G)
    communities = run_leiden(UG, resolution=args.resolution)

    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model))
    reporter = CommunityReporter(llm=llm, output_dir=args.output_dir, min_community_size=args.min_size)
    reports = reporter.process(G, communities)

    log.info(f"Phase 3 complete. Generated {len(reports)} community report(s).")
