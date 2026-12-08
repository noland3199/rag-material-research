"""
query_engine.py — Phase 4: Querying & LLM Reasoning
=====================================================

Two complementary retrieval strategies, inspired by (but simpler than) the
Microsoft GraphRAG paper:

  LOCAL SEARCH
  ────────────
  Best for: "What is the critical temperature of YBCO and how was it synthesised?"
  Mechanism: score nodes by term overlap against label/formula/description/
             material_class → drop zero-scoring seeds → breadth-first expand
             1-hop then 2-hop neighbours (capped at max_nodes, not expanding
             through high-degree hub nodes) → format as text with paper IDs →
             a single LLM call over that context.

  GLOBAL SEARCH
  ─────────────
  Best for: "What are the common structural features of high-Tc superconductors
             discovered in the last decade?"
  Mechanism: rank community reports by normalized term overlap + 0.3 × the LLM-
             assigned importance_score → take the top-k reports → a single
             LLM call to synthesise them (no map-reduce).

Usage
-----
    python query_engine.py \
        --graph ./graphrag_data/knowledge_graph.gpickle \
        --community-index ./graphrag_data/community_index.json \
        --community-reports-dir ./graphrag_data/community_reports \
        --provider deepseek --model deepseek-reasoner \
        --mode local \
        --query "What dopants increase the critical temperature of YBCO?"
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import networkx as nx

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_client import LLMClient, LLMConfig
from graph_builder import normalise_name, property_values

log = logging.getLogger("graphrag.query")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


# ── Prompt templates ──────────────────────────────────────────────────────────

LOCAL_SYSTEM = """
You are an expert materials science research assistant with deep knowledge
of solid-state physics, crystal chemistry, and synthesis methods.

You have been provided with a subgraph of a materials knowledge graph that
is relevant to the user's question. Use ONLY the provided graph context to
answer. If the graph context is insufficient, say so explicitly.

Think step-by-step:
1. Identify which materials/entities in the context are most relevant.
2. Trace relationships that answer the question.
3. Note any numerical values (Tc, bandgap, etc.) with their units.
4. Highlight gaps or conflicting evidence if present.

Format your response as:
  **Direct Answer**: (concise answer)
  **Supporting Evidence**: (bullet points from graph)
  **Caveats**: (limitations or uncertainties)

Cite the paper ID in brackets for every fact you use.
""".strip()

LOCAL_USER = """
Question: {question}

--- RELEVANT GRAPH CONTEXT ---
{graph_context}
---
"""

GLOBAL_SYSTEM = """
You are a senior materials science researcher tasked with synthesising knowledge
from multiple thematic clusters to answer a high-level question.

You will receive summaries of several material communities (clusters of related
materials and findings). Synthesise them into a comprehensive answer.

Cite paper IDs in brackets for every claim, using the IDs shown in the reports.

Structure your response:
  **Overview**: (2-3 sentence answer)
  **Key Themes**: (bullet list of dominant structural / synthesis patterns)
  **Notable Materials**: (up to 5 standout examples with brief justification)
  **Consensus and Controversy**: (where sources agree / disagree)
  **Future Directions**: (open questions suggested by the evidence)
""".strip()

GLOBAL_USER = """
Research Question: {question}

--- COMMUNITY REPORTS (ranked by relevance) ---
{community_context}
---

Provide a comprehensive synthesis answering the research question.
"""

# ── Term-overlap scoring (no heavy dependencies) ──────────────────────────────

_STOPWORDS = {
    "what", "which", "is", "are", "the", "a", "an", "of", "in", "on", "for",
    "to", "and", "or", "how", "does", "do", "with", "by", "from", "that",
    "this", "paper",
}


def _term_overlap_score(query: str, text: str) -> float:
    """
    Lightweight relevance score using term overlap (no IDF — despite the
    historical name this isn't TF-IDF). Common English stopwords are
    dropped from the query side so they don't manufacture false matches.
    """
    import re
    q_tokens = set(re.sub(r"[^\w]", " ", query.lower()).split()) - _STOPWORDS
    t_tokens  = re.sub(r"[^\w]", " ", text.lower()).split()
    if not t_tokens or not q_tokens:
        return 0.0
    t_freq: dict[str, int] = {}
    for tok in t_tokens:
        t_freq[tok] = t_freq.get(tok, 0) + 1
    tf_sum = sum(
        (1 + math.log(t_freq[tok])) for tok in q_tokens if tok in t_freq
    )
    return tf_sum / (len(q_tokens) * (1 + math.log(len(t_tokens))))


# ── Graph context builder ─────────────────────────────────────────────────────

def build_local_context(
    G: nx.MultiDiGraph,
    query: str,
    top_k_nodes: int = 10,
    hop_depth: int = 2,
    max_nodes: int = 60,
    hub_degree: int = 40,
    max_edges: int = 150,
) -> str:
    """
    Score nodes by term overlap against label/formula/description/
    material_class (normalized), drop zero-scoring seeds, then breadth-first
    expand — seeds first, then 1-hop, then 2-hop neighbours — stopping once
    `max_nodes` is reached. A node with more than `hub_degree` connections
    is still included if reached, but is not expanded through, so hub
    entities don't pull in the whole graph. Edge lines are capped at
    `max_edges`, preferring edges that touch a seed node.

    Returns "" if no node scores above zero for this query.
    """
    norm_query = normalise_name(query)

    def _score_text(attrs: dict) -> str:
        parts = [
            attrs.get("label", "") or "",
            attrs.get("formula", "") or "",
            attrs.get("description", "") or "",
            str(attrs.get("material_class", "") or ""),
        ]
        return normalise_name(" ".join(parts))

    scored = []
    for node_id, attrs in G.nodes(data=True):
        score = _term_overlap_score(norm_query, _score_text(attrs))
        scored.append((score, node_id))

    scored.sort(reverse=True)
    seed_nodes = [nid for score, nid in scored[:top_k_nodes] if score > 0]
    if not seed_nodes:
        return ""

    # Breadth-first expansion: seeds first, then 1-hop, then 2-hop.
    degree = {n: G.in_degree(n) + G.out_degree(n) for n in G.nodes()}
    subgraph_nodes: list[str] = list(seed_nodes)
    seen: set[str] = set(seed_nodes)
    frontier = list(seed_nodes)

    for _ in range(hop_depth):
        if len(subgraph_nodes) >= max_nodes:
            break
        next_frontier: list[str] = []
        for n in frontier:
            if degree.get(n, 0) > hub_degree:
                continue  # hub node: included if reached, but not expanded through
            for nb in set(G.predecessors(n)) | set(G.successors(n)):
                if nb in seen:
                    continue
                seen.add(nb)
                subgraph_nodes.append(nb)
                next_frontier.append(nb)
                if len(subgraph_nodes) >= max_nodes:
                    break
            if len(subgraph_nodes) >= max_nodes:
                break
        frontier = next_frontier

    SG = G.subgraph(subgraph_nodes)
    seed_set = set(seed_nodes)

    lines = ["=== NODES ==="]
    for node_id, attrs in SG.nodes(data=True):
        label     = attrs.get("label", node_id)
        node_type = attrs.get("node_type", "Entity")
        mat_class = attrs.get("material_class", "")
        tc_values = property_values(attrs, "electrical", "critical_temperature_K")
        desc      = attrs.get("description", "")
        apps      = attrs.get("applications", [])

        line = f"[{node_type}] {label}"
        if mat_class:
            line += f"  | class={mat_class}"
        if tc_values:
            tc_str = "; ".join(f"{v} K [{p}]" for v, p in tc_values)
            line += f"  | Tc: {tc_str}"
        if desc:
            line += f"  | {desc}"
        if apps:
            line += f"  | applications: {', '.join(apps)}"
        lines.append(line)

    lines.append("\n=== RELATIONS ===")
    edges = list(SG.edges(data=True))
    edges.sort(key=lambda e: 0 if (e[0] in seed_set or e[1] in seed_set) else 1)
    for u, v, edata in edges[:max_edges]:
        src   = SG.nodes[u].get("label", u)
        tgt   = SG.nodes[v].get("label", v)
        rel   = edata.get("relation", "related")
        paper = edata.get("source_paper", "")
        ev    = edata.get("evidence", "")
        line = f"{src} —[{rel}]→ {tgt}"
        if paper:
            line += f"  [paper {paper}]"
        if ev:
            line += f'  ("{ev[:120]}")'
        lines.append(line)

    return "\n".join(lines)


# ── Query engine ──────────────────────────────────────────────────────────────

class GraphRAGQueryEngine:
    """
    Unified query engine supporting local (subgraph) and global (community) search.
    """

    def __init__(
        self,
        G: nx.MultiDiGraph,
        community_index: dict,
        reports_dir: Path,
        llm: LLMClient,
    ) -> None:
        self.G = G
        self.community_index = community_index
        self.reports_dir = reports_dir
        self.llm = llm
        self._report_cache: dict[int, dict] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        mode: str = "local",
        top_k: int = 5,
    ) -> dict:
        """
        Parameters
        ----------
        question : str
            Natural language research question.
        mode : "local" | "global" | "hybrid"
            Retrieval strategy.
        top_k : int
            Number of top nodes (local) or communities (global) to retrieve.

        Returns
        -------
        dict with keys: answer, mode, sources, metadata
        """
        log.info(f"Query [{mode}]: {question}")
        if mode == "local":
            return self._local_search(question, top_k=top_k)
        elif mode == "global":
            return self._global_search(question, top_k=top_k)
        elif mode == "hybrid":
            local_r  = self._local_search(question, top_k=top_k)
            global_r = self._global_search(question, top_k=top_k)
            return self._merge_results(question, local_r, global_r)
        else:
            raise ValueError(f"Unknown mode: {mode!r}. Choose local | global | hybrid.")

    # ── Local search ──────────────────────────────────────────────────────────

    def _local_search(self, question: str, top_k: int = 5) -> dict:
        context = build_local_context(self.G, question, top_k_nodes=top_k)
        if not context:
            return {
                "answer": "No nodes in the knowledge graph match this question. Try a material name or formula.",
                "mode": "local",
                "graph_context": "",
                "metadata": {"nodes_in_context": 0, "edges_in_context": 0},
            }
        answer = self.llm.complete(
            LOCAL_SYSTEM,
            LOCAL_USER.format(question=question, graph_context=context),
        )
        return {
            "answer": answer,
            "mode": "local",
            "graph_context": context,
            "metadata": {
                "nodes_in_context": context.count("[Material]") + context.count("[Entity]"),
                "edges_in_context": context.count("→"),
            },
        }

    # ── Global search ─────────────────────────────────────────────────────────

    def _global_search(self, question: str, top_k: int = 5) -> dict:
        reports_summary = self.community_index.get("reports_summary", [])
        if not reports_summary:
            return {"answer": "No community reports found.", "mode": "global", "sources": []}

        # Score each community for relevance (fast heuristic first)
        heuristics = [
            _term_overlap_score(
                question,
                f"{rs.get('community_name','')} {rs.get('theme','')} {rs.get('community_id','')}",
            )
            for rs in reports_summary
        ]
        lo, hi = min(heuristics), max(heuristics)
        spread = hi - lo

        scored = []
        for rs, heuristic in zip(reports_summary, heuristics):
            importance = float(rs.get("importance_score", 0.5))
            if spread > 0:
                # Min-max normalize before blending — the raw heuristic is a
                # small fraction, so without normalizing it's swamped by
                # importance_score even when a community is a strong match.
                combined = 0.7 * (heuristic - lo) / spread + 0.3 * importance
            else:
                combined = importance
            scored.append((combined, rs["community_id"]))

        scored.sort(reverse=True)
        top_community_ids = [cid for _, cid in scored[:top_k]]

        # Load full reports
        community_blocks = []
        for cid in top_community_ids:
            report = self._load_report(cid)
            if not report:
                continue
            block = (
                f"=== Community {cid}: {report.get('community_name','?')} ===\n"
                f"Theme: {report.get('theme','')}\n"
                f"Shared features: {json.dumps(report.get('shared_features', {}))}\n"
                f"Key findings:\n" +
                "\n".join(f"  • {f}" for f in report.get("key_findings", [])) + "\n"
                f"Open questions:\n" +
                "\n".join(f"  ? {q}" for q in report.get("open_questions", []))
            )
            community_blocks.append(block)

        community_context = "\n\n".join(community_blocks)
        answer = self.llm.complete(
            GLOBAL_SYSTEM,
            GLOBAL_USER.format(question=question, community_context=community_context),
        )
        return {
            "answer": answer,
            "mode": "global",
            "sources": [{"community_id": cid} for cid in top_community_ids],
            "metadata": {"communities_retrieved": len(top_community_ids)},
        }

    # ── Hybrid merge ──────────────────────────────────────────────────────────

    def _merge_results(self, question: str, local: dict, global_: dict) -> dict:
        merge_prompt = f"""
You are synthesising two complementary analyses of the following question:
"{question}"

LOCAL GRAPH ANALYSIS (specific materials/relations):
{local['answer']}

GLOBAL COMMUNITY ANALYSIS (cross-cluster themes):
{global_['answer']}

Provide a unified, non-redundant synthesis that integrates both perspectives.
Use the same structured format as the global analysis.
Cite paper IDs in brackets for every claim, using the IDs shown in the reports.
""".strip()

        answer = self.llm.complete(
            "You are an expert materials science research synthesiser.",
            merge_prompt,
        )
        return {
            "answer": answer,
            "mode": "hybrid",
            "local_result": local,
            "global_result": global_,
        }

    # ── Report loading ────────────────────────────────────────────────────────

    def _load_report(self, community_id: int) -> dict | None:
        if community_id in self._report_cache:
            return self._report_cache[community_id]
        report_path = self.reports_dir / f"community_{community_id:04d}.json"
        if not report_path.exists():
            log.warning(f"Report not found: {report_path}")
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self._report_cache[community_id] = report
            return report
        except Exception as exc:
            log.error(f"Could not load report {report_path}: {exc}")
            return None


# ── Interactive REPL ──────────────────────────────────────────────────────────

def interactive_repl(engine: GraphRAGQueryEngine) -> None:
    print("\n" + "=" * 60)
    print("GraphRAG Materials Science Query Engine")
    print("Commands: /local  /global  /hybrid  /quit")
    print("=" * 60 + "\n")
    mode = "local"
    while True:
        try:
            user_input = input(f"[{mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input in ("/local", "/global", "/hybrid"):
            mode = user_input[1:]
            print(f"Switched to {mode} search.")
            continue
        result = engine.query(user_input, mode=mode)
        print("\n" + result["answer"])
        if result.get("metadata"):
            print(f"\n[Metadata: {result['metadata']}]")
        print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Phase 4 — Querying & LLM Reasoning")
    p.add_argument("--graph",                type=Path, required=True)
    p.add_argument("--community-index",      type=Path, required=True)
    p.add_argument("--community-reports-dir",type=Path, required=True)
    p.add_argument("--provider",  default="deepseek", choices=["openai","anthropic","google","deepseek","ollama"])
    p.add_argument("--model",     default="deepseek-reasoner")
    p.add_argument("--mode",      default="local", choices=["local","global","hybrid"])
    p.add_argument("--query",     type=str, default=None, help="Single query (non-interactive)")
    p.add_argument("--top-k",     type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    log.info(f"Loading graph …")
    with args.graph.open("rb") as f:
        G: nx.MultiDiGraph = pickle.load(f)

    community_index = json.loads(args.community_index.read_text(encoding="utf-8"))

    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model))
    engine = GraphRAGQueryEngine(
        G=G,
        community_index=community_index,
        reports_dir=args.community_reports_dir,
        llm=llm,
    )

    if args.query:
        result = engine.query(args.query, mode=args.mode, top_k=args.top_k)
        print(result["answer"])
    else:
        interactive_repl(engine)
