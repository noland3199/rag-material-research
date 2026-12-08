"""
Offline tests for evaluate.py — no network, no API keys. A FakeLLM stands in
for every model call.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as ev  # noqa: E402
from query_engine import GraphRAGQueryEngine  # noqa: E402


class FakeLLM:
    """Returns canned answers in order (or a default), and records every call."""

    def __init__(self, answers=None, default="**Direct Answer**: 133 K [2401.00001]"):
        self.answers = list(answers or [])
        self.default = default
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.answers.pop(0) if self.answers else self.default

    def extract_json(self, system: str, user: str):
        self.calls.append((system, user))
        raw = self.answers.pop(0) if self.answers else self.default
        return json.loads(raw) if isinstance(raw, str) else raw


# ── Scoring helpers ───────────────────────────────────────────────────────────

def test_citations_extracted_and_version_stripped():
    ans = ("Tc is 133 K [2401.00001v2]; see also [paper 2402.11111] and "
           "[cond-mat/9901001v1] and [10.1016/j.physc.2020.1353700].")
    cites = ev.extract_citations(ans)
    assert "2401.00001" in cites
    assert "2402.11111" in cites
    assert "cond-mat/9901001" in cites
    assert "10.1016/j.physc.2020.1353700" in cites


def test_numbers_ignore_citation_brackets():
    # The paper ID 2401.00133 must not be read as a number near 133.
    ans = "**Direct Answer**: about 90 K [2401.00133]"
    assert ev.numbers_match(ans, [{"value": 90, "tolerance": 2}])
    assert not ev.numbers_match(ans, [{"value": 133, "tolerance": 3}])


def test_numbers_need_every_expected_value():
    ans = "Tc rises from 80 K to 92 K under pressure."
    assert ev.numbers_match(ans, [{"value": 80, "tolerance": 1}, {"value": 92, "tolerance": 1}])
    assert not ev.numbers_match(ans, [{"value": 80, "tolerance": 1}, {"value": 120, "tolerance": 5}])


def test_terms_all_of_with_alternatives_and_subscripts():
    ans = "The compound YBa₂Cu₃O₇ is orthorhombic."
    assert ev.terms_match(ans, [["YBCO", "YBa2Cu3O7"], "orthorhombic"])
    assert not ev.terms_match(ans, [["YBCO", "YBa2Cu3O7"], "tetragonal"])


def test_abstention_only_counts_in_lead_section():
    answered = ("**Direct Answer**: Tc is 92 K [2401.00001]\n"
                "**Supporting Evidence**: - measured by resistivity\n"
                "**Caveats**: The papers do not report the oxygen content.")
    refused = ("**Direct Answer**: The provided context is insufficient to answer this.\n"
               "**Caveats**: none")
    assert not ev.abstains(answered)
    assert ev.abstains(refused)
    assert ev.abstains("No nodes in the knowledge graph match this question. Try a material name or formula.")
    assert ev.abstains("**Overview**: The community reports do not contain information on this.")


def test_score_answer_fact_unanswerable_and_unscored():
    corpus = {"2401.00001"}
    fact = {"id": "q1", "question": "Tc?", "type": "fact",
            "expected_numbers": [{"value": 133, "tolerance": 3}],
            "expected_papers": ["2401.00001v1"]}
    s = ev.score_answer(fact, "**Direct Answer**: 134 K [2401.00001] [2999.99999]", corpus)
    assert s["correct"] is True
    assert s["cites_expected"] is True
    assert s["invalid_citations"] == ["2999.99999"]

    unans = {"id": "q2", "question": "?", "type": "unanswerable"}
    assert ev.score_answer(unans, "**Direct Answer**: Insufficient context.", corpus)["correct"] is True
    assert ev.score_answer(unans, "**Direct Answer**: 50 K [2401.00001]", corpus)["correct"] is False

    loose = {"id": "q3", "question": "Why?", "type": "cross"}
    assert ev.score_answer(loose, "Because.", corpus)["correct"] is None


def test_load_questions_validates(tmp_path):
    good = tmp_path / "q.jsonl"
    good.write_text(
        '# comment line\n'
        '{"id": "a", "question": "x?"}\n'
        '\n'
        '{"id": "b", "question": "y?", "type": "unanswerable"}\n',
        encoding="utf-8",
    )
    qs = ev.load_questions(good)
    assert [q["id"] for q in qs] == ["a", "b"]

    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id": "a", "question": "x"}\n{"id": "a", "question": "y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        ev.load_questions(dup)

    badtype = tmp_path / "bad.jsonl"
    badtype.write_text('{"id": "a", "question": "x", "type": "opinion"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="type must be"):
        ev.load_questions(badtype)


# ── Baseline retrieval ────────────────────────────────────────────────────────

def _write_paper(json_dir: Path, pid: str, text: str) -> None:
    json_dir.mkdir(parents=True, exist_ok=True)
    (json_dir / f"{pid}.json").write_text(
        json.dumps({"metadata": {"paper_id": pid, "source": "arxiv"}, "raw_text": text}),
        encoding="utf-8",
    )


def test_baseline_retrieves_relevant_chunk_and_drops_references(tmp_path):
    jd = tmp_path / "json"
    _write_paper(jd, "2401.00001", "HgBa2Ca2Cu3O8 has Tc of 133 K.\nReferences\n[1] MgB2 paper.")
    _write_paper(jd, "2401.00002", "Iron pnictide LaFeAsO doped with fluorine.")
    llm = FakeLLM()
    rag = ev.BaselineRAG(jd, llm, top_k=5)

    hits = rag.retrieve("What is the Tc of HgBa2Ca2Cu3O8?")
    assert hits and hits[0][1] == "2401.00001"
    assert all("MgB2" not in text for _, _, text in hits)  # references stripped

    res = rag.query("What is the Tc of HgBa2Ca2Cu3O8?")
    assert "[paper 2401.00001]" in llm.calls[-1][1]
    assert res["metadata"]["chunks_in_context"] >= 1


def test_baseline_no_match_skips_llm(tmp_path):
    jd = tmp_path / "json"
    _write_paper(jd, "2401.00001", "HgBa2Ca2Cu3O8 has Tc of 133 K.")
    llm = FakeLLM()
    res = ev.BaselineRAG(jd, llm).query("What is the price of gold?")
    assert llm.calls == []
    assert ev.abstains(res["answer"])


# ── End to end ────────────────────────────────────────────────────────────────

def _tiny_setup(tmp_path):
    jd = tmp_path / "json"
    _write_paper(jd, "2401.00001", "HgBa2Ca2Cu3O8 has Tc of 133 K at ambient pressure.")
    G = nx.MultiDiGraph()
    G.add_node("mat:hgba2ca2cu3o8", label="HgBa2Ca2Cu3O8", node_type="Material",
               material_class="superconductor", papers=["2401.00001"],
               observations=[{"paper_id": "2401.00001",
                              "electrical": {"critical_temperature_K": 133.0}}])
    G.add_node("ent:pressure", label="pressure", node_type="Entity", papers=["2401.00001"])
    G.add_edge("mat:hgba2ca2cu3o8", "ent:pressure", key="exhibits|2401.00001",
               relation="exhibits", confidence=1.0, evidence="", source_paper="2401.00001")
    reports = tmp_path / "community_reports"
    reports.mkdir()
    (reports / "community_0000.json").write_text(json.dumps({
        "community_name": "Mercury cuprates", "theme": "Hg-based cuprate superconductors",
        "key_findings": ["Tc 133 K [2401.00001]"], "open_questions": []}), encoding="utf-8")
    index = {"reports_summary": [{"community_id": 0, "community_name": "Mercury cuprates",
                                  "theme": "Hg-based cuprate superconductors",
                                  "importance_score": 0.5}]}
    return jd, G, index, reports


def test_run_eval_end_to_end_and_resume(tmp_path):
    jd, G, index, reports = _tiny_setup(tmp_path)
    llm = FakeLLM(default="**Direct Answer**: 133 K [2401.00001]\n**Caveats**: none")
    engine = GraphRAGQueryEngine(G=G, community_index=index, reports_dir=reports, llm=llm)
    baseline = ev.BaselineRAG(jd, llm)
    questions = [
        {"id": "q1", "question": "What is the Tc of HgBa2Ca2Cu3O8?", "type": "fact",
         "expected_numbers": [{"value": 133, "tolerance": 3}], "expected_papers": ["2401.00001"]},
        {"id": "q2", "question": "What is the price of gold?", "type": "unanswerable"},
    ]
    modes = ["local", "global", "hybrid", "baseline"]
    out = tmp_path / "results"

    results = ev.run_eval(questions, modes, engine, baseline, {"2401.00001"}, out)
    assert len(results) == 8
    q1_local = next(r for r in results if r["id"] == "q1" and r["mode"] == "local")
    assert q1_local["scores"]["correct"] is True
    q2_local = next(r for r in results if r["id"] == "q2" and r["mode"] == "local")
    assert q2_local["scores"]["correct"] is True        # no matching nodes -> abstains
    table = (out / "results_table.md").read_text(encoding="utf-8")
    assert "| Metric | local | global | hybrid | baseline |" in table

    # Resume: a second run makes no new LLM calls.
    calls_before = len(llm.calls)
    ev.run_eval(questions, modes, engine, baseline, {"2401.00001"}, out)
    assert len(llm.calls) == calls_before


def test_errors_are_recorded_and_retried(tmp_path):
    jd, G, index, reports = _tiny_setup(tmp_path)

    class Boom(FakeLLM):
        def complete(self, system, user):
            raise RuntimeError("rate limited")

    q = [{"id": "q1", "question": "What is the Tc of HgBa2Ca2Cu3O8?", "type": "fact"}]
    out = tmp_path / "results"
    ev.run_eval(q, ["baseline"], None, ev.BaselineRAG(jd, Boom()), set(), out)
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["error"] == "rate limited"

    # A failed answer isn't treated as done, so the next run retries it.
    ok = FakeLLM()
    ev.run_eval(q, ["baseline"], None, ev.BaselineRAG(jd, ok), set(), out)
    assert len(ok.calls) == 1


def test_judge_verdicts(tmp_path):
    q = {"id": "q1", "question": "Tc?", "reference": "133 K"}
    good = ev.judge_answer(FakeLLM(['{"verdict": "correct", "reason": "matches"}']), q, "133 K")
    assert good["verdict"] == "correct"
    garbage = ev.judge_answer(FakeLLM(['{"verdict": "maybe"}']), q, "133 K")
    assert garbage["verdict"] is None
    no_ref = ev.judge_answer(FakeLLM(), {"id": "q2", "question": "?"}, "x")
    assert no_ref["verdict"] is None
