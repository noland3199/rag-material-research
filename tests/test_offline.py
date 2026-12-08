"""
tests/test_offline.py — Offline test suite for the GraphRAG fix pass.

No network or LLM API calls: every test uses FakeLLM, a tiny test double
that records prompts and returns pre-canned JSON strings instead of calling
a real provider. Run with:

    python -m pytest -q
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

import graph_builder
from graph_builder import (
    EXTRACTION_SYSTEM,
    KnowledgeGraphBuilder,
    _strip_references_section,
    chunk_text,
    normalise_name,
    property_values,
)
from schemas import (
    ElectricalProperties,
    ExtractionResult,
    Material,
    MaterialClass,
    Relation,
    RelationType,
)
from community_detector import CommunityReporter, COMMUNITY_SYSTEM, run_leiden, to_weighted_undirected
from llm_client import LLMClient, LLMConfig, _parse_json
from query_engine import GraphRAGQueryEngine, build_local_context
from scraper import ArxivScraper, PaperRecord
from storage import OutputStore
from converter import DoclingConverter


# ── Test double ────────────────────────────────────────────────────────────────

class FakeLLM:
    """Records every prompt and returns the next canned JSON string."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self._responses:
            raise AssertionError("FakeLLM: no more canned responses")
        return self._responses.pop(0)

    def extract_json(self, system: str, user: str):
        return _parse_json(self.complete(system, user))


# ── 1. chunk_text termination + coverage ────────────────────────────────────────

def test_chunk_text_finishes_and_covers_text():
    # Digits only — no ". " substring, so sentence-boundary snapping never
    # kicks in and the stride is fully deterministic.
    text = "".join(str(i % 10) for i in range(40_000))
    max_chars, overlap = 6000, 500

    chunks = chunk_text(text, max_chars=max_chars, overlap_chars=overlap)

    assert len(chunks) > 1
    assert all(len(c) <= max_chars for c in chunks)

    start = 0
    end = 0
    for c in chunks:
        end = start + len(c)
        assert text[start:end] == c
        start = end - overlap
    assert end == len(text)


# ── 2. parallel relations between the same two entities ────────────────────────

def test_two_relations_between_same_entities_survive(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)
    rel1 = Relation(
        source_entity="YBCO", target_entity="Copper",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p1",
    )
    rel2 = Relation(
        source_entity="YBCO", target_entity="Copper",
        relation_type=RelationType.COEXISTS_WITH, source_paper_id="p1",
    )
    builder._ingest_extraction(ExtractionResult(relations=[rel1, rel2]), "p1")

    src = builder._entity_index[normalise_name("YBCO")]
    tgt = builder._entity_index[normalise_name("Copper")]
    assert builder.G.number_of_edges(src, tgt) == 2


# ── 3. cross-paper edges vs. same-paper-overlap dedup ───────────────────────────

def test_same_relation_cross_paper_vs_same_paper_dedup(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    rel_p1 = Relation(
        source_entity="YBCO", target_entity="Copper",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p1",
    )
    rel_p1_overlap = Relation(
        source_entity="YBCO", target_entity="Copper",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p1",
        evidence="seen again in the next overlapping chunk",
    )
    rel_p2 = Relation(
        source_entity="YBCO", target_entity="Copper",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p2",
    )

    builder._ingest_extraction(ExtractionResult(relations=[rel_p1]), "p1")
    builder._ingest_extraction(ExtractionResult(relations=[rel_p1_overlap]), "p1")
    builder._ingest_extraction(ExtractionResult(relations=[rel_p2]), "p2")

    src = builder._entity_index[normalise_name("YBCO")]
    tgt = builder._entity_index[normalise_name("Copper")]
    # One edge per paper — the same-paper duplicate merged, the other paper's survives.
    assert builder.G.number_of_edges(src, tgt) == 2


# ── 4. provenance forced from paper_id, not the LLM ─────────────────────────────

def test_provenance_forced_from_paper_id_despite_fake_llm(tmp_path):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    (json_dir / "paper1.json").write_text(
        json.dumps({
            "metadata": {"paper_id": "2101.01234", "source": "arxiv"},
            "raw_text": "YBCO is doped with copper.",
        }),
        encoding="utf-8",
    )

    extraction = {
        "materials": [{"name": "YBCO", "source_paper_id": None}],
        "relations": [{
            "source_entity": "YBCO",
            "target_entity": "Copper",
            "relation_type": "doped_with",
            "source_paper_id": "WRONG_ID",
        }],
        "key_findings": [],
    }
    llm = FakeLLM([json.dumps(extraction)])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    builder = KnowledgeGraphBuilder(llm=llm, output_dir=out_dir)
    builder.build(json_dir=json_dir)

    mat_id = builder._entity_index[normalise_name("YBCO")]
    assert builder.G.nodes[mat_id]["source_paper_id"] == "2101.01234"

    tgt_id = builder._entity_index[normalise_name("Copper")]
    edge_data = next(iter(builder.G.get_edge_data(mat_id, tgt_id).values()))
    assert edge_data["source_paper"] == "2101.01234"


# ── 5. conflicting Tc values across papers ──────────────────────────────────────

def test_property_values_collects_distinct_tc_across_papers(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    mat1 = Material(name="YBCO", electrical=ElectricalProperties(Tc_K=92), source_paper_id="p1")
    mat2 = Material(name="YBCO", electrical=ElectricalProperties(Tc_K=93), source_paper_id="p2")
    builder._ingest_extraction(ExtractionResult(materials=[mat1]), "p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat2]), "p2")

    node_id = builder._entity_index[normalise_name("YBCO")]
    attrs = builder.G.nodes[node_id]
    values = property_values(attrs, "electrical", "critical_temperature_K")
    assert set(values) == {(92.0, "p1"), (93.0, "p2")}


# ── 6. Entity → Material node_type upgrade ──────────────────────────────────────

def test_entity_upgrades_to_material_node_type(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    rel = Relation(
        source_entity="Copper", target_entity="YBCO",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p1",
    )
    builder._ingest_extraction(ExtractionResult(relations=[rel]), "p1")
    node_id = builder._entity_index[normalise_name("Copper")]
    assert builder.G.nodes[node_id]["node_type"] == "Entity"

    mat = Material(name="Copper", source_paper_id="p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat]), "p1")
    assert builder.G.nodes[node_id]["node_type"] == "Material"


# ── 7. Unicode-subscript name merge ─────────────────────────────────────────────

def test_unicode_subscript_name_merges_with_ascii(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    mat1 = Material(name="YBa₂Cu₃O₇", source_paper_id="p1")
    mat2 = Material(name="YBa2Cu3O7", source_paper_id="p2")
    builder._ingest_extraction(ExtractionResult(materials=[mat1]), "p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat2]), "p2")

    assert builder.G.number_of_nodes() == 1


# ── 8. local search short-circuits with zero LLM calls ──────────────────────────

def test_local_search_no_match_short_circuits_without_llm_call():
    G = nx.MultiDiGraph()
    G.add_node("mat:x", label="Unobtainium", node_type="Material")

    llm = FakeLLM([])  # any .complete() call would raise
    engine = GraphRAGQueryEngine(G=G, community_index={}, reports_dir=Path("."), llm=llm)
    result = engine.query("completely unrelated gibberish zzzqq", mode="local")

    assert result["answer"] == (
        "No nodes in the knowledge graph match this question. "
        "Try a material name or formula."
    )
    assert result["mode"] == "local"
    assert result["metadata"] == {"nodes_in_context": 0, "edges_in_context": 0}
    assert llm.calls == []


# ── 9. local search respects max_nodes on a large star graph ───────────────────

def test_local_search_respects_max_nodes_on_star_graph():
    G = nx.MultiDiGraph()
    G.add_node("mat:center", label="YBCO hub", node_type="Material", material_class="superconductor")
    for i in range(200):
        leaf = f"ent:leaf{i}"
        G.add_node(leaf, label=f"Dopant{i}", node_type="Entity")
        G.add_edge("mat:center", leaf, relation="doped_with", source_paper="p1")

    # hub_degree raised well above 200 so the cap being tested is max_nodes,
    # not the hub-skip rule.
    context = build_local_context(G, "YBCO", top_k_nodes=10, max_nodes=60, hub_degree=300)
    node_count = context.count("[Material]") + context.count("[Entity]")

    assert node_count > 1       # expansion actually happened
    assert node_count <= 60     # ...but was capped


# ── 10. _parse_json robustness ──────────────────────────────────────────────────

def test_parse_json_handles_fences_trailing_text_and_arrays():
    fenced = '```json\n{"a": 1}\n```'
    assert _parse_json(fenced) == {"a": 1}

    trailing = '{"a": 1}\n\nSome extra reasoning text after the JSON.'
    assert _parse_json(trailing) == {"a": 1}

    array = '```\n[1, 2, 3]\n```'
    assert _parse_json(array) == [1, 2, 3]


# ── 11. extract_json retries once on invalid JSON ───────────────────────────────

def test_extract_json_retries_once_on_invalid_json():
    client = LLMClient(LLMConfig(provider="openai", model="gpt-4o"))
    responses = iter(["this is not json at all", '{"ok": true}'])
    seen_users = []

    def fake_complete(system, user):
        seen_users.append(user)
        return next(responses)

    client.complete = fake_complete
    result = client.extract_json("system prompt", "user prompt")

    assert result == {"ok": True}
    assert len(seen_users) == 2
    assert "not valid JSON" in seen_users[1]


# ── 12. community detection on the weighted undirected projection ──────────────

def test_run_leiden_assigns_every_node_to_a_community():
    G = nx.MultiDiGraph()
    G.add_edge("a", "b", relation="doped_with")
    G.add_edge("b", "a", relation="coexists_with")  # reverse direction, collapses with a-b
    G.add_edge("b", "c", relation="has_property")
    G.add_edge("c", "d", relation="has_property")
    G.add_node("e")  # isolated node

    UG = to_weighted_undirected(G)
    communities = run_leiden(UG, resolution=1.0)

    assigned_nodes = {n for members in communities.values() for n in members}
    assert assigned_nodes == set(G.nodes())


# ── 13. global search min-max normalizes before blending with importance ───────

def test_global_search_normalizes_overlap_before_ranking(tmp_path):
    community_index = {
        "reports_summary": [
            {
                "community_id": 0,
                "community_name": "High-Tc Cuprate Superconductors",
                "theme": "Layered copper-oxide materials exhibiting high critical temperature superconductivity.",
                "importance_score": 0.4,
            },
            {
                "community_id": 1,
                "community_name": "Iron-based pnictides",
                "theme": "Layered iron-arsenide materials with unconventional superconductivity.",
                "importance_score": 0.9,
            },
        ]
    }
    llm = FakeLLM(["A synthesis answer."])
    engine = GraphRAGQueryEngine(
        G=nx.MultiDiGraph(), community_index=community_index, reports_dir=tmp_path, llm=llm,
    )
    result = engine.query("What is special about high-Tc cuprate superconductors?", mode="global")

    ranked_ids = [s["community_id"] for s in result["sources"]]
    # The cuprate community actually matches the question's terms, so it
    # should rank first despite its lower importance_score.
    assert ranked_ids[0] == 0


# ── 14. stopwords dropped from query tokens in term-overlap scoring ────────────

def test_term_overlap_score_drops_stopwords_from_query():
    G = nx.MultiDiGraph()
    G.add_node(
        "mat:ybco", label="Yttrium Barium Copper Oxide", node_type="Material",
        description="A cuprate superconductor discovered in 1987.",
    )
    llm = FakeLLM([])  # any .complete() call would raise
    engine = GraphRAGQueryEngine(G=G, community_index={}, reports_dir=Path("."), llm=llm)
    result = engine.query("What is the price of gold in the paper?", mode="local")

    assert result["answer"] == (
        "No nodes in the knowledge graph match this question. "
        "Try a material name or formula."
    )
    assert llm.calls == []


# ── 15. enum fields stored as plain strings ─────────────────────────────────────

def test_material_class_stored_as_plain_string(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)
    mat = Material(name="YBCO", material_class=MaterialClass.SUPERCONDUCTOR, source_paper_id="p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat]), "p1")

    node_id = builder._entity_index[normalise_name("YBCO")]
    mat_class = builder.G.nodes[node_id]["material_class"]
    assert mat_class == "superconductor"
    assert type(mat_class) is str


# ── 16. community reports cite paper IDs and cap edge lines ────────────────────

def test_generate_report_includes_paper_ids_and_caps_edges(tmp_path):
    assert "Cite paper IDs in brackets in key_findings." in COMMUNITY_SYSTEM

    llm = FakeLLM(['{"community_name": "x"}'])
    reporter = CommunityReporter(llm=llm, output_dir=tmp_path)

    G = nx.MultiDiGraph()
    members = []
    for i in range(210):
        u, v = f"mat:a{i}", f"mat:b{i}"
        G.add_node(u, label=f"A{i}", node_type="Material")
        G.add_node(v, label=f"B{i}", node_type="Material")
        G.add_edge(u, v, relation="doped_with", source_paper=f"paper{i}", evidence="ev")
        members += [u, v]

    UG = to_weighted_undirected(G)
    reporter._generate_report(0, members, G, UG)

    _, user_prompt = llm.calls[0]
    assert "[paper paper0]" in user_prompt
    assert user_prompt.count("[paper ") <= 200


# ── 17. graph_builder module docstring mentions MultiDiGraph ───────────────────

def test_graph_builder_docstring_mentions_multidigraph():
    assert "Build a NetworkX MultiDiGraph." in graph_builder.__doc__


# ── 18. Gemini model name TODOs resolved ────────────────────────────────────────

def test_gemini_model_name_resolved_everywhere():
    assert LLMConfig().PRESETS["long_ctx"] == ("google", "gemini-2.5-pro")

    project_root = Path(__file__).resolve().parent.parent
    llm_client_text = (project_root / "llm_client.py").read_text(encoding="utf-8")
    run_pipeline_text = (project_root / "run_pipeline.py").read_text(encoding="utf-8")
    readme_text = (project_root / "README.md").read_text(encoding="utf-8")

    assert "gemini-2.5-pro" in run_pipeline_text
    assert "gemini-2.5-pro" in readme_text
    assert "confirm current Gemini model name" not in llm_client_text
    assert "confirm current Gemini model name" not in run_pipeline_text
    # The unrelated Results-section TODO must survive untouched.
    assert "TODO(Nolan): corpus, graph stats" in readme_text


# ── Phase 1 fixtures ─────────────────────────────────────────────────────────

def _build_sample_docling_document():
    from docling_core.types.doc import DoclingDocument
    from docling_core.types.doc.document import TableCell, TableData
    from docling_core.types.doc.labels import DocItemLabel

    doc = DoclingDocument(name="Sample Paper")
    doc.add_title("A Sample Paper on YBCO")
    doc.add_heading("Introduction", level=1)

    list_group = doc.add_list_group()
    doc.add_list_item("Doping with copper increases the critical temperature.", parent=list_group)

    table_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table 1. Dopant properties.")
    table_data = TableData(
        num_rows=1,
        num_cols=2,
        table_cells=[
            TableCell(start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=0, end_col_offset_idx=1, text="Material", column_header=True),
            TableCell(start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=1, end_col_offset_idx=2, text="Tc (K)", column_header=True),
        ],
    )
    doc.add_table(data=table_data, caption=table_caption)

    picture_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 1. Crystal structure.")
    doc.add_picture(caption=picture_caption)

    doc.add_formula("T_c = 92\\,K")

    return doc


_SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2101.01234v1</id>
    <title>Superconductivity in a Test Cuprate</title>
    <summary>An abstract about cuprates.</summary>
    <published>2021-01-15T00:00:00Z</published>
    <author><name>Alice Example</name></author>
    <author><name>Bob Example</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/2101.01234v1" rel="related" type="application/pdf"/>
    <category term="cond-mat.supr-con"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2203.04567v2</id>
    <title>Pnictide Study</title>
    <summary>An abstract about pnictides.</summary>
    <published>2022-03-10T00:00:00Z</published>
    <author><name>Carol Example</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/2203.04567v2" rel="related" type="application/pdf"/>
    <category term="cond-mat.supr-con"/>
  </entry>
</feed>
"""


# ── 19. _parse_atom → PaperRecords with export.arxiv.org PDF URLs ──────────────

def test_parse_atom_extracts_records_with_export_arxiv_pdf_urls():
    records = ArxivScraper()._parse_atom(_SAMPLE_ATOM_XML.encode("utf-8"))

    assert len(records) == 2
    assert records[0].paper_id == "2101.01234v1"
    assert records[0].year == "2021"
    assert records[0].authors == ["Alice Example", "Bob Example"]
    assert records[0].pdf_url == "https://export.arxiv.org/pdf/2101.01234v1.pdf"

    assert records[1].paper_id == "2203.04567v2"
    assert records[1].year == "2022"
    assert records[1].authors == ["Carol Example"]
    assert records[1].pdf_url == "https://export.arxiv.org/pdf/2203.04567v2.pdf"


# ── 20. arXiv query builder: AND'd words, no double-encoding ───────────────────

def test_arxiv_query_builder_ands_words_without_double_encoding():
    from urllib.parse import urlencode

    scraper = ArxivScraper()
    search_query = scraper._build_search_query("cuprate superconductor")

    assert "all:cuprate AND all:superconductor" in search_query
    assert search_query.startswith(f"({scraper.categories})")

    encoded = urlencode(scraper._build_params("cuprate superconductor"))
    assert "%2B" not in encoded


# ── 21. _docling_doc_to_dict extracts every element type ───────────────────────

def test_docling_doc_to_dict_extracts_all_element_types(tmp_path):
    doc = _build_sample_docling_document()
    store = OutputStore(tmp_path)
    converter = DoclingConverter(output_store=store)

    result = converter._docling_doc_to_dict(doc, {"paper_id": "2101.01234", "source": "arxiv"})

    assert result["sections"], "sections should not be empty"
    assert any("Doping with copper" in s["text"] for s in result["sections"])
    assert result["tables"], "tables should not be empty"
    assert result["tables"][0]["caption"] == "Table 1. Dopant properties."
    assert result["figures"], "figures should not be empty"
    assert result["figures"][0]["caption"] == "Figure 1. Crystal structure."
    assert result["equations"], "equations should not be empty"


# ── 22. save_paper_metadata / load_existing_metadata round-trip ────────────────

def test_save_and_load_paper_metadata_round_trips(tmp_path):
    store = OutputStore(tmp_path)
    record = PaperRecord(
        paper_id="2101.01234",
        title="A Test Paper",
        authors=["Alice Example"],
        abstract="An abstract.",
        year="2021",
        source="arxiv",
        pdf_url="https://export.arxiv.org/pdf/2101.01234.pdf",
        local_pdf=str(tmp_path / "pdfs" / "arxiv_2101.01234.pdf"),
    )
    store.save_paper_metadata(record)

    loaded = store.load_existing_metadata()
    assert len(loaded) == 1
    assert loaded[0]["paper_id"] == "2101.01234"
    assert loaded[0]["local_pdf"] == record.local_pdf
    assert loaded[0]["authors"] == ["Alice Example"]


# ── 23. Docling JSON feeds into Phase 2 with the metadata.paper_id ─────────────

def test_docling_json_feeds_into_phase2_with_correct_paper_id(tmp_path):
    doc = _build_sample_docling_document()
    store = OutputStore(tmp_path / "acquire_out")
    converter = DoclingConverter(output_store=store)
    doc_dict = converter._docling_doc_to_dict(doc, {"paper_id": "2101.01234", "source": "arxiv"})

    json_dir = tmp_path / "json"
    json_dir.mkdir()
    # Filename deliberately does NOT match paper_id, to prove the ID comes
    # from metadata.paper_id and not a filename-stem fallback.
    (json_dir / "doc1.json").write_text(json.dumps(doc_dict), encoding="utf-8")

    extraction = {"materials": [], "relations": [], "key_findings": []}
    llm = FakeLLM([json.dumps(extraction)])
    out_dir = tmp_path / "graph_out"
    out_dir.mkdir()
    builder = KnowledgeGraphBuilder(llm=llm, output_dir=out_dir)
    builder.build(json_dir=json_dir)

    _, user_prompt = llm.calls[0]
    assert "Paper ID: 2101.01234" in user_prompt


# ── 24. references-section cutoff (Task 10) ─────────────────────────────────────

def test_strip_references_section_cuts_at_last_heading():
    text = (
        "Intro text about YBCO.\n"
        "## References\n"
        "[1] Old citation.\n"
        "More body text that happens to follow a stray heading.\n"
        "Bibliography\n"
        "[2] Another citation that should never be reached.\n"
    )
    result = _strip_references_section(text, paper_id="2101.01234")

    assert result == (
        "Intro text about YBCO.\n"
        "## References\n"
        "[1] Old citation.\n"
        "More body text that happens to follow a stray heading."
    )
    assert "Another citation" not in result
    assert len(text) - len(result) > 0


# ── 25. EXTRACTION_SYSTEM forbids backfilling from outside knowledge ───────────

def test_extraction_system_forbids_outside_knowledge():
    assert "Use only information stated in this excerpt." in EXTRACTION_SYSTEM
    assert "even if you know it" in EXTRACTION_SYSTEM


# ── 26. materials merge by normalized formula, not just name ───────────────────

def test_material_merges_by_formula(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    mat1 = Material(name="LCCO", formula="La2-xCexCuO4", source_paper_id="p1")
    mat2 = Material(name="La2-xCexCuO4", source_paper_id="p2")
    builder._ingest_extraction(ExtractionResult(materials=[mat1]), "p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat2]), "p2")

    assert builder.G.number_of_nodes() == 1


# ── 27. a relation naming a material by formula attaches to the same node ──────

def test_relation_targeting_formula_attaches_to_existing_material(tmp_path):
    builder = KnowledgeGraphBuilder(llm=None, output_dir=tmp_path)

    mat = Material(name="LCCO", formula="La2-xCexCuO4", source_paper_id="p1")
    builder._ingest_extraction(ExtractionResult(materials=[mat]), "p1")
    mat_node_id = builder._entity_index[normalise_name("LCCO")]

    rel = Relation(
        source_entity="Copper", target_entity="La2-xCexCuO4",
        relation_type=RelationType.DOPED_WITH, source_paper_id="p1",
    )
    builder._ingest_extraction(ExtractionResult(relations=[rel]), "p1")

    assert builder.G.number_of_nodes() == 2  # the LCCO material + Copper entity, no 3rd node
    tgt_id = builder._entity_index[normalise_name("La2-xCexCuO4")]
    assert tgt_id == mat_node_id


# ── 28. README's alias-resolution bullet describes the formula-match truth ─────

def test_readme_limitations_formula_alias_caveat():
    project_root = Path(__file__).resolve().parent.parent
    readme_text = (project_root / "README.md").read_text(encoding="utf-8")

    assert "Aliases are resolved only when the extracted formula matches" in readme_text
    assert "a wrong formula could merge two" in readme_text
