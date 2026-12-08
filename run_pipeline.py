"""
run_pipeline.py — Phases 2–4 end-to-end runner
===============================================

Runs Phase 2 (graph construction), Phase 3 (community detection),
and Phase 4 (interactive query session) in a single command.

Each phase's output is cached, so you can restart from any checkpoint:

  Phase 2 output: knowledge_graph.gpickle + knowledge_graph.json
  Phase 3 output: community_index.json + community_reports/
  Phase 4:        interactive REPL or single --query

Usage
-----
    # Full pipeline
    python run_pipeline.py \
        --json-dir ./graphrag_data/json \
        --output-dir ./graphrag_data \
        --extraction-provider openai  --extraction-model gpt-4o \
        --reasoning-provider deepseek --reasoning-model deepseek-reasoner

    # Skip already-completed phases
    python run_pipeline.py ... --skip-phase2 --skip-phase3

    # Single query (no REPL)
    python run_pipeline.py ... --skip-phase2 --skip-phase3 \
        --query "What structural motifs are shared by high-Tc cuprates?" \
        --query-mode global
"""

from __future__ import annotations

import argparse
import logging
import pickle
import json
import sys
from pathlib import Path

import networkx as nx

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_client import LLMClient, LLMConfig
from graph_builder import KnowledgeGraphBuilder
from community_detector import run_leiden, CommunityReporter, to_weighted_undirected
from query_engine import GraphRAGQueryEngine, interactive_repl

log = logging.getLogger("graphrag.pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GraphRAG Materials Science — Phases 2–4 Pipeline"
    )

    # Directories
    p.add_argument("--json-dir",    type=Path, default=Path("./graphrag_data/json"),
                   help="Phase 1 JSON output directory")
    p.add_argument("--output-dir",  type=Path, default=Path("./graphrag_data"),
                   help="Root output directory (shared across phases)")

    # Phase skips
    p.add_argument("--skip-phase2", action="store_true", help="Skip graph construction (reuse existing)")
    p.add_argument("--skip-phase3", action="store_true", help="Skip community detection (reuse existing)")

    # LLM — extraction (Phase 2)
    p.add_argument("--extraction-provider", default="openai",
                   choices=["openai","anthropic","google","deepseek","ollama"])
    p.add_argument("--extraction-model", default="gpt-4o")

    # LLM — reasoning (Phase 3 + 4)
    p.add_argument("--reasoning-provider", default="deepseek",
                   choices=["openai","anthropic","google","deepseek","ollama"])
    p.add_argument("--reasoning-model", default="deepseek-reasoner",
                   help="Recommended: deepseek-reasoner (R1), claude-sonnet-4-5, or gemini-2.5-pro")

    # Neo4j (optional)
    p.add_argument("--neo4j-uri",      default=None)
    p.add_argument("--neo4j-user",     default="neo4j")
    p.add_argument("--neo4j-password", default=None)

    # Community detection
    p.add_argument("--leiden-resolution", type=float, default=1.0)
    p.add_argument("--min-community-size", type=int, default=3)

    # Query (Phase 4)
    p.add_argument("--query",      type=str, default=None, help="Single query (skips REPL)")
    p.add_argument("--query-mode", default="local", choices=["local","global","hybrid"])
    p.add_argument("--top-k",      type=int, default=5)

    return p.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    graph_path   = args.output_dir / "knowledge_graph.gpickle"
    index_path   = args.output_dir / "community_index.json"
    reports_dir  = args.output_dir / "community_reports"

    # ── Phase 2: Knowledge Graph Construction ─────────────────────────────────
    if args.skip_phase2 and graph_path.exists():
        log.info("Phase 2: skipped (loading existing graph).")
        with graph_path.open("rb") as f:
            G: nx.MultiDiGraph = pickle.load(f)
    else:
        log.info("=" * 60)
        log.info("Phase 2: Knowledge Graph Construction")
        log.info("=" * 60)
        extraction_llm = LLMClient(
            LLMConfig(provider=args.extraction_provider, model=args.extraction_model)
        )
        builder = KnowledgeGraphBuilder(
            llm=extraction_llm,
            output_dir=args.output_dir,
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_password=args.neo4j_password,
        )
        G = builder.build(json_dir=args.json_dir)
        log.info(
            f"Phase 2 complete: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges."
        )

    # ── Phase 3: Community Detection & Summarization ──────────────────────────
    if args.skip_phase3 and index_path.exists():
        log.info("Phase 3: skipped (loading existing community index).")
        community_index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        log.info("=" * 60)
        log.info("Phase 3: Community Detection & Summarization")
        log.info("=" * 60)
        UG = to_weighted_undirected(G)
        communities = run_leiden(UG, resolution=args.leiden_resolution)

        reasoning_llm = LLMClient(
            LLMConfig(provider=args.reasoning_provider, model=args.reasoning_model)
        )
        reporter = CommunityReporter(
            llm=reasoning_llm,
            output_dir=args.output_dir,
            min_community_size=args.min_community_size,
        )
        reports = reporter.process(G, communities)
        community_index = json.loads(index_path.read_text(encoding="utf-8"))
        log.info(f"Phase 3 complete: {len(reports)} community reports generated.")

    # ── Phase 4: Querying & LLM Reasoning ────────────────────────────────────
    log.info("=" * 60)
    log.info("Phase 4: Querying & LLM Reasoning")
    log.info("=" * 60)

    reasoning_llm = LLMClient(
        LLMConfig(provider=args.reasoning_provider, model=args.reasoning_model)
    )
    engine = GraphRAGQueryEngine(
        G=G,
        community_index=community_index,
        reports_dir=reports_dir,
        llm=reasoning_llm,
    )

    if args.query:
        result = engine.query(args.query, mode=args.query_mode, top_k=args.top_k)
        print("\n" + "=" * 60)
        print(f"[{args.query_mode.upper()} SEARCH RESULT]")
        print("=" * 60)
        print(result["answer"])
    else:
        interactive_repl(engine)


if __name__ == "__main__":
    main()
