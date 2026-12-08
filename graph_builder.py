"""
graph_builder.py — Phase 2: Knowledge Graph Construction
=========================================================

Steps
-----
1. Load Phase 1 JSON outputs (one per paper).
2. Chunk each document's text into ~1,500-token windows with overlap.
3. Run schema-defined LLM extraction (ExtractionResult schema) per chunk.
4. Merge entities by name-normalisation (exact match after normalization).
5. Build a NetworkX MultiDiGraph.
6. (Optional) Persist to Neo4j for visualisation and persistent storage.

Usage
-----
    python graph_builder.py \
        --json-dir ./graphrag_data/json \
        --provider openai --model gpt-4o \
        --output-dir ./graphrag_data \
        [--neo4j-uri bolt://localhost:7687 --neo4j-user neo4j --neo4j-password secret]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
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

from schemas import (
    ExtractionResult,
    Material,
    Relation,
    RelationType,
)
from llm_client import LLMClient, LLMConfig

log = logging.getLogger("graphrag.graph_builder")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# ── Prompt templates ──────────────────────────────────────────────────────────

EXTRACTION_SYSTEM = """
You are an expert materials science knowledge engineer.
Your task is to extract structured information from scientific paper excerpts.

Return ONLY valid JSON that conforms exactly to this schema:
{schema}

Rules:
- Extract ALL distinct materials mentioned (including dopants, substrates, comparators).
- For numerical values, extract the number only (no units in the value field).
- If a value is not stated, use null — do not guess.
- Use only information stated in this excerpt. Leave formula, year_discovered
  and any property null unless the excerpt states it, even if you know it
  from elsewhere.
- Relations must only use relation_type values from the schema enum.
- evidence should be a short verbatim or paraphrased quote from the text.
- Keep key_findings concise: max 5 items, plain English sentences.
- Do NOT wrap your response in markdown fences.
""".strip()

EXTRACTION_USER = """
Paper ID: {paper_id}
Source: {source}

--- TEXT EXCERPT ---
{text}
--- END EXCERPT ---

Extract all materials science entities and relations from the above text.
"""


# ── Reference stripping ───────────────────────────────────────────────────────

_REF_HEADINGS = {"references", "bibliography"}


def _strip_references_section(text: str, paper_id: str) -> str:
    """
    Cut everything from the last "References" or "Bibliography" heading
    line onward (case-insensitive, optional leading "#" markdown prefix).
    Reference lists waste extraction tokens and produce junk "materials"
    from cited paper titles. Returns `text` unchanged if no such line
    exists.
    """
    lines = text.split("\n")
    cut_at = None
    for i, line in enumerate(lines):
        normalised = line.strip().lstrip("#").strip().lower()
        if normalised in _REF_HEADINGS:
            cut_at = i  # keep the last match

    if cut_at is None:
        return text

    kept = "\n".join(lines[:cut_at])
    removed = len(text) - len(kept)
    log.info(f"  [{paper_id}] Stripped references section: removed {removed:,} characters.")
    return kept


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, max_chars: int = 6000, overlap_chars: int = 500) -> list[str]:
    """
    Split text into overlapping windows.
    ~6 000 chars ≈ 1 500 tokens — safe for most models, leaves room for JSON.
    """
    if overlap_chars >= max_chars // 2:
        raise ValueError("overlap_chars must be less than max_chars // 2")
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # Try to break at a sentence boundary
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + max_chars // 2:
                end = boundary + 1
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap_chars
    return chunks


# ── Entity normalisation ──────────────────────────────────────────────────────

_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def normalise_name(name: str) -> str:
    """
    Translate Unicode subscript digits to ASCII, lowercase, strip whitespace,
    collapse spaces. Matching is exact after normalization (no fuzzy/alias
    matching) — e.g. "YBa₂Cu₃O₇" and "YBa2Cu3O7" both normalize to the same
    key, but "YBCO" stays a distinct key since it shares no digits/spelling.
    """
    name = name.translate(_SUBSCRIPT_DIGITS)
    return " ".join(name.lower().split())


# ── Property aggregation ──────────────────────────────────────────────────────

def property_values(attrs: dict, *path: str) -> list[tuple[Any, str]]:
    """
    Collect distinct (value, paper_id) pairs for a nested field across every
    observation recorded on a node, e.g.
    property_values(attrs, "electrical", "critical_temperature_K").

    Uses `is not None` (not truthiness) so a value of 0 isn't dropped. The
    final path component also tries "Tc_K" as a fallback key, for data
    recorded under the Pydantic field's alias.
    """
    results: list[tuple[Any, str]] = []
    seen: set[tuple[Any, str]] = set()
    for obs in attrs.get("observations", []):
        node = obs
        for part in path[:-1]:
            if not isinstance(node, dict):
                node = None
                break
            node = node.get(part)
        if not isinstance(node, dict):
            continue
        last = path[-1]
        value = node.get(last)
        if value is None and last != "Tc_K":
            value = node.get("Tc_K")
        if value is None:
            continue
        paper_id = obs.get("paper_id")
        pair = (value, paper_id)
        if pair not in seen:
            seen.add(pair)
            results.append(pair)
    return results


# ── Graph builder ─────────────────────────────────────────────────────────────

class KnowledgeGraphBuilder:
    """
    Reads Phase 1 JSON files, runs LLM extraction, and builds a NetworkX graph.
    Optionally syncs to Neo4j.
    """

    def __init__(
        self,
        llm: LLMClient,
        output_dir: Path,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
    ) -> None:
        self.llm = llm
        self.output_dir = output_dir
        self.graph_path = output_dir / "knowledge_graph.gpickle"
        self.extractions_path = output_dir / "extractions.jsonl"
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.G: nx.MultiDiGraph = nx.MultiDiGraph()
        self._consecutive_failures = 0
        self.max_consecutive_failures = 3
        # name → node_id for deduplication
        self._entity_index: dict[str, str] = {}

    # ── Main entry point ──────────────────────────────────────────────────────

    def build(self, json_dir: Path) -> nx.MultiDiGraph:
        json_files = sorted(json_dir.glob("*.json"))
        log.info(f"Processing {len(json_files)} document(s) …")

        with self.extractions_path.open("w", encoding="utf-8") as ext_file:
            for jf in json_files:
                self._process_document(jf, ext_file)

        log.info(
            f"Graph built: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges."
        )
        self._save_graph()

        if self.neo4j_uri:
            self._sync_neo4j()

        return self.G

    # ── Document processing ───────────────────────────────────────────────────

    def _process_document(self, json_path: Path, ext_file) -> None:
        try:
            doc = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.error(f"Could not read {json_path.name}: {exc}")
            return

        paper_id = doc.get("metadata", {}).get("paper_id", json_path.stem)
        source   = doc.get("metadata", {}).get("source", "unknown")
        raw_text = doc.get("raw_text", "")

        # Also prepend sections text for richer coverage
        sections_text = " ".join(
            s.get("text", "") for s in doc.get("sections", [])
        )
        full_text = (raw_text or sections_text).strip()
        full_text = _strip_references_section(full_text, paper_id)

        if not full_text:
            log.warning(f"  [{paper_id}] No text content, skipping.")
            return

        log.info(f"  [{paper_id}] Extracting from {len(full_text):,} chars …")
        chunks = chunk_text(full_text)
        log.info(f"    → {len(chunks)} chunk(s)")

        for i, chunk in enumerate(chunks):
            try:
                result = self._extract_chunk(chunk, paper_id, source, chunk_idx=i)
                for mat in result.materials:
                    mat.source_paper_id = paper_id
                for rel in result.relations:
                    rel.source_paper_id = paper_id
                ext_file.write(
                    json.dumps({"paper_id": paper_id, "chunk": i, "result": result.model_dump(mode="json")})
                    + "\n"
                )
                self._ingest_extraction(result, paper_id)
                self._consecutive_failures = 0
            except Exception as exc:
                log.error(f"    Chunk {i} extraction failed: {exc}", exc_info=True)
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    raise RuntimeError(
                        f"Stopping: {self._consecutive_failures} extraction calls failed in a row. "
                        f"Last error: {exc}. Check your API key, credits and model name."
                    ) from exc

    # ── LLM extraction ────────────────────────────────────────────────────────

    def _extract_chunk(
        self, text: str, paper_id: str, source: str, chunk_idx: int
    ) -> ExtractionResult:
        schema_json = json.dumps(ExtractionResult.model_json_schema(), indent=2)
        system = EXTRACTION_SYSTEM.format(schema=schema_json)
        user = EXTRACTION_USER.format(
            paper_id=paper_id, source=source, text=text
        )
        raw = self.llm.extract_json(system, user)
        # Validate through Pydantic
        return ExtractionResult.model_validate(raw)

    # ── Graph ingestion ───────────────────────────────────────────────────────

    def _ingest_extraction(self, result: ExtractionResult, paper_id: str) -> None:
        for mat in result.materials:
            self._add_material_node(mat, paper_id)
        for rel in result.relations:
            self._add_relation_edge(rel, paper_id)

    def _add_material_node(self, mat: Material, paper_id: str) -> str:
        """Add or merge a material node. Returns the canonical node ID."""
        norm = normalise_name(mat.name)
        formula_norm = normalise_name(mat.formula) if mat.formula else None
        observation = {"paper_id": paper_id, **mat.model_dump(mode="json", exclude_none=True, exclude={"name"})}

        # Resolve by name first, then by formula — lets a material named
        # directly by its formula (or a relation targeting that formula)
        # resolve to the same node as the one it was first extracted under.
        node_id = self._entity_index.get(norm)
        if node_id is None and formula_norm:
            node_id = self._entity_index.get(formula_norm)

        if node_id is not None:
            existing = self.G.nodes[node_id]
            # Keep the first-seen value of each display field; fill in anything missing.
            for key, val in mat.model_dump(mode="json", exclude_none=True).items():
                if key not in existing or existing[key] is None:
                    existing[key] = val
            # An entity first seen in a relation starts as node_type="Entity" —
            # upgrade it once real material data merges in.
            existing["node_type"] = "Material"
            existing.setdefault("observations", []).append(observation)
            papers = existing.setdefault("papers", [])
            if paper_id not in papers:
                papers.append(paper_id)
                papers.sort()
            self._entity_index.setdefault(norm, node_id)
            if formula_norm:
                self._entity_index.setdefault(formula_norm, node_id)
            return node_id

        node_id = f"mat:{norm}"
        self._entity_index.setdefault(norm, node_id)
        if formula_norm:
            self._entity_index.setdefault(formula_norm, node_id)
        attrs = mat.model_dump(mode="json", exclude_none=True)
        attrs["node_type"] = "Material"
        attrs["label"] = mat.name
        attrs["observations"] = [observation]
        attrs["papers"] = [paper_id]
        self.G.add_node(node_id, **attrs)
        return node_id

    def _add_relation_edge(self, rel: Relation, paper_id: str) -> None:
        src_norm = normalise_name(rel.source_entity)
        tgt_norm = normalise_name(rel.target_entity)

        # Auto-create lightweight nodes for entities not yet seen as materials
        for norm, label in ((src_norm, rel.source_entity), (tgt_norm, rel.target_entity)):
            if norm not in self._entity_index:
                node_id = f"ent:{norm}"
                self._entity_index[norm] = node_id
                self.G.add_node(node_id, label=label, node_type="Entity", papers=[paper_id])
            else:
                node_id = self._entity_index[norm]
                papers = self.G.nodes[node_id].setdefault("papers", [])
                if paper_id not in papers:
                    papers.append(paper_id)
                    papers.sort()

        src_id = self._entity_index[src_norm]
        tgt_id = self._entity_index[tgt_norm]

        key = f"{rel.relation_type.value}|{rel.source_paper_id}"
        if self.G.has_edge(src_id, tgt_id, key):
            # Same relation from the same paper (e.g. overlapping chunks) — merge.
            existing = self.G[src_id][tgt_id][key]
            existing["confidence"] = max(existing["confidence"], rel.confidence)
            if not existing["evidence"] and rel.evidence:
                existing["evidence"] = rel.evidence
            return

        self.G.add_edge(
            src_id,
            tgt_id,
            key=key,
            relation=rel.relation_type.value,
            confidence=rel.confidence,
            evidence=rel.evidence or "",
            source_paper=rel.source_paper_id or "",
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_graph(self) -> None:
        with self.graph_path.open("wb") as f:
            pickle.dump(self.G, f)
        log.info(f"Graph saved to {self.graph_path}")

        # Also export as node-link JSON for downstream tools
        nl_path = self.output_dir / "knowledge_graph.json"
        nl_data = nx.node_link_data(self.G)
        nl_path.write_text(json.dumps(nl_data, indent=2, default=str), encoding="utf-8")
        log.info(f"Node-link JSON saved to {nl_path}")

    # ── Neo4j sync ────────────────────────────────────────────────────────────

    def _sync_neo4j(self) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError:
            log.error("pip install neo4j  # required for Neo4j sync")
            return

        log.info(f"Syncing graph to Neo4j at {self.neo4j_uri} …")
        driver = GraphDatabase.driver(
            self.neo4j_uri,
            auth=(self.neo4j_user, self.neo4j_password),
        )
        with driver.session() as session:
            # Nodes
            for node_id, attrs in self.G.nodes(data=True):
                node_type = attrs.get("node_type", "Entity")
                label = attrs.get("label", node_id)
                session.run(
                    f"MERGE (n:{node_type} {{id: $id}}) "
                    "SET n += $props",
                    id=node_id,
                    props={k: _neo4j_safe(v) for k, v in attrs.items()},
                )
            # Edges
            for src, tgt, attrs in self.G.edges(data=True):
                rel_type = attrs.get("relation", "RELATED_TO").upper().replace(" ", "_")
                session.run(
                    "MATCH (a {id: $src}), (b {id: $tgt}) "
                    f"MERGE (a)-[r:{rel_type} {{source_paper: $paper}}]->(b) "
                    "SET r += $props",
                    src=src,
                    tgt=tgt,
                    paper=attrs.get("source_paper", ""),
                    props={k: _neo4j_safe(v) for k, v in attrs.items()},
                )
        driver.close()
        log.info("Neo4j sync complete.")


def _neo4j_safe(val: Any) -> Any:
    """Neo4j only accepts primitive types as property values."""
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="Phase 2 — Knowledge Graph Construction")
    p.add_argument("--json-dir", type=Path, required=True, help="Phase 1 JSON output directory")
    p.add_argument("--output-dir", type=Path, default=Path("./graphrag_data"), help="Output root")
    p.add_argument("--provider", default="openai", choices=["openai", "anthropic", "google", "deepseek", "ollama"])
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--neo4j-uri",      default=None)
    p.add_argument("--neo4j-user",     default="neo4j")
    p.add_argument("--neo4j-password", default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model))
    builder = KnowledgeGraphBuilder(
        llm=llm,
        output_dir=args.output_dir,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
    )
    builder.build(json_dir=args.json_dir)
