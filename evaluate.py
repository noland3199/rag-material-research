"""
evaluate.py — Score the GraphRAG search modes against a hand-written question set.
==================================================================================

Modes compared
--------------
  local     GraphRAG local search (subgraph around matching nodes)
  global    GraphRAG global search (ranked community reports)
  hybrid    local + global, merged by a third LLM call
  baseline  plain RAG with NO graph: the same term-overlap scorer ranks raw
            text chunks from the Phase 1 JSON, and the top-k chunks go to one
            LLM call. Because retrieval scoring is identical, the comparison
            isolates what the graph adds.

Question file (JSONL, one object per line)
------------------------------------------
    {"id": "q01",
     "question": "What is the Tc of HgBa2Ca2Cu3O8 at ambient pressure?",
     "type": "fact",                       # fact | cross | unanswerable
     "expected_numbers": [{"value": 133, "tolerance": 3}],   # optional
     "expected_terms": ["Hg", ["1223", "HgBa2Ca2Cu3O8"]],   # optional
     "expected_papers": ["2401.12345"],    # optional, arXiv IDs (version ignored)
     "reference": "133-135 K at ambient pressure"}           # optional, for --judge

  expected_terms: every item must appear in the answer (case-insensitive).
  An item that is a list matches if ANY of its alternatives appears.

Automatic scoring
-----------------
  fact / cross   correct = all expected_numbers matched (within tolerance)
                           AND all expected_terms matched.
                 Questions with neither field are left unscored (None) unless
                 --judge is used.
  unanswerable   correct = the answer abstains ("insufficient", "not mentioned", …)

  Citations: every bracketed arXiv ID / DOI in the answer is checked against
  the corpus in --json-dir. "invalid" = cited an ID that isn't in the corpus.
  "cites_expected" = cited at least one of expected_papers.

Results are appended to <out-dir>/results.jsonl as each answer comes back, so
an interrupted run resumes where it left off without paying for answers twice
(use --fresh to start over). A Markdown summary table is written to
<out-dir>/results_table.md.

Usage
-----
    python evaluate.py --questions eval/questions.jsonl

    python evaluate.py --questions eval/questions.jsonl \
        --modes local,global,hybrid,baseline \
        --provider deepseek --model deepseek-reasoner \
        --judge-provider openai --judge-model gpt-4o
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_client import LLMClient, LLMConfig
from graph_builder import chunk_text, normalise_name, _strip_references_section
from query_engine import GraphRAGQueryEngine, _term_overlap_score

log = logging.getLogger("graphrag.evaluate")

ALL_MODES = ("local", "global", "hybrid", "baseline")
GRAPH_MODES = ("local", "global", "hybrid")


# ── Prompts ───────────────────────────────────────────────────────────────────

BASELINE_SYSTEM = """
You are an expert materials science research assistant.

You have been given excerpts from scientific papers that may be relevant to
the user's question. Use ONLY these excerpts to answer. If they are
insufficient, say so explicitly.

Format your response as:
  **Direct Answer**: (concise answer)
  **Supporting Evidence**: (bullet points from the excerpts)
  **Caveats**: (limitations or uncertainties)

Cite the paper ID in brackets for every fact you use.
""".strip()

BASELINE_USER = """
Question: {question}

--- PAPER EXCERPTS ---
{context}
---
"""

JUDGE_SYSTEM = """
You grade answers to materials science questions against a reference answer.
Judge only factual agreement with the reference, not style or length.

Return ONLY a JSON object:
{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}

- correct:   the answer states the reference's key facts/values with no contradiction
- partial:   some key facts right, others missing or slightly off
- incorrect: wrong, contradicts the reference, or abstains when the reference has an answer
For a question whose reference says it is not answerable from the corpus,
"correct" means the answer clearly abstains.
""".strip()

JUDGE_USER = """
Question: {question}
Reference answer: {reference}

Answer to grade:
{answer}
"""


# ── Scoring helpers ───────────────────────────────────────────────────────────

_CITATION_BRACKETS = re.compile(r"\[([^\[\]]+)\]")
_ARXIV_NEW = re.compile(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b")
_ARXIV_OLD = re.compile(r"\b[a-z\-]+(?:\.[A-Za-z\-]+)?/\d{7}(?:v\d+)?\b")
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\],;]+")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")

ABSTAIN_PATTERNS = [
    r"insufficient",
    r"not (?:enough|sufficient) (?:information|context|evidence)",
    r"does not (?:contain|mention|include|provide|specify)",
    r"do not (?:contain|mention|include|provide|specify)",
    r"no (?:information|data|mention|evidence)",
    r"not (?:mentioned|stated|reported|provided|specified|available)",
    r"cannot (?:be )?(?:determine|answer)",
    r"unable to (?:determine|answer)",
    r"no nodes in the knowledge graph match",
    r"no relevant (?:excerpts|context|passages)",
]
_ABSTAIN = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)


def strip_version(paper_id: str) -> str:
    """'2401.12345v2' -> '2401.12345' so citations match regardless of version."""
    return re.sub(r"v\d+$", "", paper_id.strip())


def extract_citations(answer: str) -> list[str]:
    """Paper IDs (arXiv new/old style, DOIs) cited inside [brackets], version-stripped."""
    found: list[str] = []
    for inner in _CITATION_BRACKETS.findall(answer):
        for pat in (_ARXIV_NEW, _ARXIV_OLD, _DOI):
            for m in pat.findall(inner):
                pid = strip_version(m)
                if pid not in found:
                    found.append(pid)
    return found


def extract_numbers(answer: str) -> list[float]:
    """Numbers in the answer, ignoring anything inside [citation brackets]."""
    text = _CITATION_BRACKETS.sub(" ", answer)
    return [float(n) for n in _NUMBER.findall(text)]


def numbers_match(answer: str, expected: list[dict]) -> bool:
    """Every expected {"value", "tolerance"} has some number in the answer within tolerance."""
    nums = extract_numbers(answer)
    for exp in expected:
        value = float(exp["value"])
        tol = float(exp.get("tolerance", 0))
        if not any(abs(n - value) <= tol for n in nums):
            return False
    return True


def _norm(text: str) -> str:
    return normalise_name(text)


def terms_match(answer: str, expected: list) -> bool:
    """Every item must appear; a list item matches if any alternative appears."""
    hay = _norm(answer)
    for item in expected:
        alternatives = item if isinstance(item, list) else [item]
        if not any(_norm(alt) in hay for alt in alternatives):
            return False
    return True


_LEAD_SECTION = re.compile(
    r"\*\*\s*(?:Direct Answer|Overview)\s*\*\*\s*:?\s*(.*?)(?=\n\s*\*\*[^*\n]+\*\*|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def lead_section(answer: str) -> str:
    """
    The **Direct Answer** (local/baseline) or **Overview** (global/hybrid)
    section, or the first 400 characters if neither heading is present.
    Abstention is judged here only: a "Caveats" line such as "the papers do
    not report the synthesis pressure" shouldn't count as refusing to answer.
    """
    m = _LEAD_SECTION.search(answer or "")
    return m.group(1).strip() if m else (answer or "")[:400]


def abstains(answer: str) -> bool:
    return bool(_ABSTAIN.search(lead_section(answer)))


def score_answer(q: dict, answer: str, corpus_ids: set[str]) -> dict:
    """Automatic scores for one answer. `correct` is None when nothing is checkable."""
    qtype = q.get("type", "fact")
    citations = extract_citations(answer)
    invalid = [c for c in citations if c not in corpus_ids]
    expected_papers = {strip_version(p) for p in q.get("expected_papers", [])}

    if qtype == "unanswerable":
        correct: bool | None = abstains(answer)
    else:
        checks = []
        if q.get("expected_numbers"):
            checks.append(numbers_match(answer, q["expected_numbers"]))
        if q.get("expected_terms"):
            checks.append(terms_match(answer, q["expected_terms"]))
        correct = all(checks) if checks else None

    return {
        "correct": correct,
        "abstained": abstains(answer),
        "citations": citations,
        "has_citation": bool(citations),
        "invalid_citations": invalid,
        "cites_expected": (
            bool(expected_papers & set(citations)) if expected_papers else None
        ),
    }


# ── Baseline: plain chunk retrieval, no graph ─────────────────────────────────

class BaselineRAG:
    """Term-overlap retrieval over raw text chunks — the no-graph comparison."""

    def __init__(self, json_dir: Path, llm: LLMClient, top_k: int = 5) -> None:
        self.llm = llm
        self.top_k = top_k
        self.chunks: list[tuple[str, str]] = []   # (paper_id, text)
        for jf in sorted(Path(json_dir).glob("*.json")):
            try:
                doc = json.loads(jf.read_text(encoding="utf-8"))
            except Exception as exc:
                log.warning(f"Baseline: could not read {jf.name}: {exc}")
                continue
            paper_id = doc.get("metadata", {}).get("paper_id", jf.stem)
            text = (doc.get("raw_text") or " ".join(
                s.get("text", "") for s in doc.get("sections", [])
            )).strip()
            if not text:
                continue
            text = _strip_references_section(text, paper_id)
            for chunk in chunk_text(text):
                self.chunks.append((paper_id, chunk))
        log.info(f"Baseline: indexed {len(self.chunks)} chunks.")

    def retrieve(self, question: str) -> list[tuple[float, str, str]]:
        q = _norm(question)
        scored = [
            (_term_overlap_score(q, _norm(text)), pid, text)
            for pid, text in self.chunks
        ]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: s[0], reverse=True)
        return scored[: self.top_k]

    def query(self, question: str) -> dict:
        hits = self.retrieve(question)
        if not hits:
            return {
                "answer": "No relevant excerpts found for this question.",
                "mode": "baseline",
                "metadata": {"chunks_in_context": 0, "context_chars": 0},
            }
        context = "\n\n".join(f"[paper {pid}]\n{text}" for _, pid, text in hits)
        answer = self.llm.complete(
            BASELINE_SYSTEM, BASELINE_USER.format(question=question, context=context)
        )
        return {
            "answer": answer,
            "mode": "baseline",
            "metadata": {"chunks_in_context": len(hits), "context_chars": len(context)},
        }


# ── Judge (optional) ──────────────────────────────────────────────────────────

def judge_answer(judge: LLMClient, q: dict, answer: str) -> dict:
    reference = q.get("reference")
    if not reference:
        if q.get("type") == "unanswerable":
            reference = "Not answerable from the corpus; the answer should abstain."
        else:
            return {"verdict": None, "reason": "no reference answer"}
    try:
        raw = judge.extract_json(
            JUDGE_SYSTEM,
            JUDGE_USER.format(question=q["question"], reference=reference, answer=answer),
        )
        verdict = raw.get("verdict") if isinstance(raw, dict) else None
        if verdict not in ("correct", "partial", "incorrect"):
            return {"verdict": None, "reason": f"unparseable judge output: {raw!r}"[:200]}
        return {"verdict": verdict, "reason": raw.get("reason", "")}
    except Exception as exc:
        return {"verdict": None, "reason": f"judge error: {exc}"}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_questions(path: Path) -> list[dict]:
    questions = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{i}: invalid JSON — {exc}") from exc
        for field in ("id", "question"):
            if field not in q:
                raise ValueError(f"{path}:{i}: missing required field '{field}'")
        if q.get("type", "fact") not in ("fact", "cross", "unanswerable"):
            raise ValueError(f"{path}:{i}: type must be fact, cross or unanswerable")
        questions.append(q)
    ids = [q["id"] for q in questions]
    dupes = {x for x in ids if ids.count(x) > 1}
    if dupes:
        raise ValueError(f"Duplicate question ids: {sorted(dupes)}")
    return questions


def load_corpus_ids(json_dir: Path) -> set[str]:
    ids = set()
    for jf in Path(json_dir).glob("*.json"):
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
            ids.add(strip_version(doc.get("metadata", {}).get("paper_id", jf.stem)))
        except Exception:
            continue
    return ids


def load_done(results_path: Path) -> set[tuple[str, str]]:
    done = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if not r.get("error"):
                    done.add((r["id"], r["mode"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def load_results(results_path: Path) -> list[dict]:
    """Latest non-error record per (id, mode)."""
    latest: dict[tuple[str, str], dict] = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error"):
                continue
            latest[(r["id"], r["mode"])] = r
    return list(latest.values())


# ── Summary ───────────────────────────────────────────────────────────────────

def _pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "—"


def summarize(results: list[dict], modes: list[str]) -> str:
    """Markdown table: one column per mode."""
    rows: list[tuple[str, list[str]]] = []

    def per_mode(fn):
        return [fn([r for r in results if r["mode"] == m]) for m in modes]

    def acc(rs, qtype=None):
        scored = [r for r in rs if r["scores"]["correct"] is not None
                  and (qtype is None or r["type"] == qtype)]
        return _pct(sum(r["scores"]["correct"] for r in scored), len(scored))

    rows.append(("Answered", per_mode(lambda rs: str(len(rs)))))
    rows.append(("Auto-scored accuracy (all)", per_mode(acc)))
    rows.append(("  single-paper facts", per_mode(lambda rs: acc(rs, "fact"))))
    rows.append(("  cross-paper", per_mode(lambda rs: acc(rs, "cross"))))
    rows.append(("  unanswerable (correctly abstained)", per_mode(lambda rs: acc(rs, "unanswerable"))))

    def wrong_abstain(rs):
        ans = [r for r in rs if r["type"] != "unanswerable"]
        return _pct(sum(r["scores"]["abstained"] for r in ans), len(ans))
    rows.append(("Abstained on answerable questions", per_mode(wrong_abstain)))

    def cited(rs):
        ans = [r for r in rs if r["type"] != "unanswerable"]
        return _pct(sum(r["scores"]["has_citation"] for r in ans), len(ans))
    rows.append(("Answers with ≥1 citation", per_mode(cited)))

    def cites_exp(rs):
        rel = [r for r in rs if r["scores"]["cites_expected"] is not None]
        return _pct(sum(r["scores"]["cites_expected"] for r in rel), len(rel))
    rows.append(("Cited the expected paper", per_mode(cites_exp)))

    def invalid(rs):
        return str(sum(len(r["scores"]["invalid_citations"]) for r in rs))
    rows.append(("Citations not in corpus (count)", per_mode(invalid)))

    if any(r.get("judge", {}).get("verdict") for r in results):
        def judged(rs):
            v = [r["judge"]["verdict"] for r in rs if r.get("judge", {}).get("verdict")]
            return (f"{v.count('correct')} / {v.count('partial')} / {v.count('incorrect')}"
                    if v else "—")
        rows.append(("Judge: correct / partial / incorrect", per_mode(judged)))

    def latency(rs):
        return f"{sum(r['latency_s'] for r in rs) / len(rs):.1f}" if rs else "—"
    rows.append(("Mean latency (s)", per_mode(latency)))

    header = "| Metric | " + " | ".join(modes) + " |"
    sep = "|---|" + "---|" * len(modes)
    body = "\n".join(f"| {name} | " + " | ".join(vals) + " |" for name, vals in rows)
    return f"{header}\n{sep}\n{body}\n"


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_eval(
    questions: list[dict],
    modes: list[str],
    engine: GraphRAGQueryEngine | None,
    baseline: BaselineRAG | None,
    corpus_ids: set[str],
    out_dir: Path,
    top_k: int = 5,
    judge: LLMClient | None = None,
    fresh: bool = False,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    if fresh and results_path.exists():
        results_path.unlink()
    done = load_done(results_path)

    total = len(questions) * len(modes)
    n = 0
    with results_path.open("a", encoding="utf-8") as out:
        for q in questions:
            for mode in modes:
                n += 1
                if (q["id"], mode) in done:
                    log.info(f"[{n}/{total}] {q['id']} {mode}: already done, skipping")
                    continue
                log.info(f"[{n}/{total}] {q['id']} {mode}: {q['question'][:70]}")
                record: dict[str, Any] = {
                    "id": q["id"], "mode": mode, "type": q.get("type", "fact"),
                    "question": q["question"],
                }
                t0 = time.perf_counter()
                try:
                    if mode == "baseline":
                        res = baseline.query(q["question"])
                    else:
                        res = engine.query(q["question"], mode=mode, top_k=top_k)
                    answer = res.get("answer", "")
                    record.update({
                        "answer": answer,
                        "latency_s": round(time.perf_counter() - t0, 2),
                        "metadata": res.get("metadata", {}),
                        "scores": score_answer(q, answer, corpus_ids),
                    })
                    if judge is not None:
                        record["judge"] = judge_answer(judge, q, answer)
                except Exception as exc:
                    log.error(f"  {q['id']} {mode} failed: {exc}")
                    record.update({"error": str(exc),
                                   "latency_s": round(time.perf_counter() - t0, 2)})
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()

    results = [r for r in load_results(results_path) if r["mode"] in modes]
    table = summarize(results, modes)
    (out_dir / "results_table.md").write_text(table, encoding="utf-8")
    return results


def _parse_args():
    p = argparse.ArgumentParser(description="Evaluate GraphRAG search modes against a question set")
    p.add_argument("--questions", type=Path, required=True, help="JSONL question file")
    p.add_argument("--data-dir", type=Path, default=Path("./graphrag_data"),
                   help="Pipeline output root (graph, community index, reports, json/)")
    p.add_argument("--json-dir", type=Path, default=None,
                   help="Phase 1 JSON directory (default: <data-dir>/json)")
    p.add_argument("--modes", default="local,global,hybrid,baseline",
                   help=f"Comma-separated subset of {','.join(ALL_MODES)}")
    p.add_argument("--provider", default="deepseek",
                   choices=["openai", "anthropic", "google", "deepseek", "ollama"])
    p.add_argument("--model", default="deepseek-reasoner")
    p.add_argument("--judge-provider", default=None,
                   choices=["openai", "anthropic", "google", "deepseek", "ollama"],
                   help="Optional LLM judge for questions with a 'reference' answer")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out-dir", type=Path, default=Path("./eval/results"))
    p.add_argument("--limit", type=int, default=None, help="Only the first N questions")
    p.add_argument("--fresh", action="store_true", help="Discard previous results and start over")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    args = _parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in ALL_MODES]
    if bad:
        sys.exit(f"Unknown mode(s): {bad}. Choose from {ALL_MODES}.")

    json_dir = args.json_dir or args.data_dir / "json"
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    corpus_ids = load_corpus_ids(json_dir)
    log.info(f"{len(questions)} questions, {len(corpus_ids)} papers in corpus, modes: {modes}")

    llm = LLMClient(LLMConfig(provider=args.provider, model=args.model))

    engine = None
    if any(m in GRAPH_MODES for m in modes):
        graph_path = args.data_dir / "knowledge_graph.gpickle"
        index_path = args.data_dir / "community_index.json"
        if not graph_path.exists():
            sys.exit(f"Graph not found at {graph_path}. Run run_pipeline.py first.")
        with graph_path.open("rb") as f:
            G = pickle.load(f)
        community_index = (json.loads(index_path.read_text(encoding="utf-8"))
                           if index_path.exists() else {})
        if not community_index and any(m in ("global", "hybrid") for m in modes):
            log.warning("No community_index.json — global/hybrid answers will be empty.")
        engine = GraphRAGQueryEngine(
            G=G, community_index=community_index,
            reports_dir=args.data_dir / "community_reports", llm=llm,
        )

    baseline = BaselineRAG(json_dir, llm, top_k=args.top_k) if "baseline" in modes else None

    judge = None
    if args.judge_provider:
        if not args.judge_model:
            sys.exit("--judge-model is required with --judge-provider.")
        judge = LLMClient(LLMConfig(provider=args.judge_provider, model=args.judge_model))

    run_eval(questions, modes, engine, baseline, corpus_ids, args.out_dir,
             top_k=args.top_k, judge=judge, fresh=args.fresh)

    print("\n" + (args.out_dir / "results_table.md").read_text(encoding="utf-8"))
    print(f"Per-answer details: {args.out_dir / 'results.jsonl'}")


if __name__ == "__main__":
    main()
