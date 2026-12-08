# GraphRAG Materials Science — Phases 1–4

A GraphRAG pipeline for high-temperature superconductor papers. Phase 1
scrapes and converts papers (arXiv, optionally ScienceDirect) into
structured JSON with IBM Docling. Phases 2–4 build a knowledge graph from
that JSON, detect thematic communities, and answer questions about
specific materials and cross-paper themes, with every fact traced back to
the paper it came from. An evaluation script compares the three graph
search modes against a plain-RAG baseline with no graph.

\---

## Architecture Overview

```
arXiv (+ optional ScienceDirect)
    │
    ▼
┌─────────────────────────────────────┐
│  Phase 1: acquire.py                │
│  • Scrape + download PDFs           │
│  • IBM Docling → Markdown/JSON      │
└────────────────┬────────────────────┘
                 │  json/
                 ▼
┌─────────────────────────────────────┐
│  Phase 2: graph\\\_builder.py          │
│  • Schema-defined LLM extraction    │
│    (ExtractionResult Pydantic schema)│
│  • NetworkX MultiDiGraph (keeps     │
│    parallel relations between the   │
│    same two entities)               │
│  • Optional Neo4j persistence       │
└────────────────┬────────────────────┘
                 │  knowledge\\\_graph.gpickle
                 ▼
┌─────────────────────────────────────┐
│  Phase 3: community\\\_detector.py     │
│  • Leiden algorithm clustering      │
│    (weighted undirected projection) │
│  • LLM community report generation  │
│  • community\\\_index.json             │
└────────────────┬────────────────────┘
                 │  community\\\_reports/
                 ▼
┌─────────────────────────────────────┐
│  Phase 4: query\\\_engine.py           │
│  • LOCAL search  (subgraph + LLM)   │
│  • GLOBAL search (community reports)│
│  • HYBRID        (both merged)      │
│  • Interactive REPL                 │
└─────────────────────────────────────┘
```

\---

## Quick Start

```bash
pip install -r requirements.txt

# Phase 1 — scrape arXiv for superconductor papers and convert them
python acquire.py --query "cuprate superconductor critical temperature" --max 10

# Phases 2-4 — build the graph, detect communities, and query it
python run\\\_pipeline.py \\\\
  --extraction-provider anthropic --extraction-model claude-sonnet-5-5 \\\\
  --reasoning-provider anthropic --reasoning-model claude-sonnet-5-5 \\\\
  --query "What dopants raise the Tc of cuprate superconductors?" --query-mode hybrid

# Query an existing graph without re-extracting (re-running Phase 2 re-pays for extraction)
python run\\\_pipeline.py --skip-phase2 --skip-phase3 \\\\
  --reasoning-provider anthropic --reasoning-model claude-sonnet-5-5
```

The phases can also be run individually with `graph\\\_builder.py`,
`community\\\_detector.py`, and `query\\\_engine.py` (see each file's docstring).

\---

## Setup

1. Copy `.env.example` to `.env` and fill in the API key(s) for whichever
provider(s) you use — `OPENAI\\\_API\\\_KEY`, `ANTHROPIC\\\_API\\\_KEY`,
`GOOGLE\\\_API\\\_KEY`, `DEEPSEEK\\\_API\\\_KEY`, and (only for the optional
ScienceDirect scraper) `ELSEVIER\\\_API\\\_KEY`. `.env` is loaded
automatically (via `python-dotenv`) if present; Ollama needs no key.
2. On Windows, set `PYTHONUTF8=1` so log output and answers containing
symbols such as `→` or `Å` don't fail to print when redirected to a file.

## Phase 1: Acquisition

Converts scientific PDFs from arXiv / ScienceDirect into the structured
JSON that Phase 2 ingests, using **IBM Docling**.

### Output Layout

```
graphrag\\\_data/
├── pdfs/               # Raw PDF downloads (not committed)
├── markdown/           # Docling Markdown (one file per paper)
├── json/               # Structured JSON (sections, tables, figures, equations)
├── metadata/           # Per-paper metadata sidecars
└── run\\\_summary.json    # Stats for the last acquisition run
```

### CLI Reference

|Flag|Default|Description|
|-|-|-|
|`--source`|`arxiv`|`arxiv`, `sciencedirect`, or `both`|
|`--query`|`cuprate superconductor critical temperature`|Search string|
|`--max`|`10`|Max papers per source|
|`--categories`|`cat:cond-mat.supr-con`|arXiv category filter|
|`--sort`|`relevance`|arXiv result order: `relevance` or `submitted`|
|`--output-dir`|`./graphrag\\\_data`|Root output path|
|`--format`|`both`|`markdown`, `json`, or `both`|
|`--sd-api-key`|—|Elsevier API key (ScienceDirect only); falls back to the `ELSEVIER\\\_API\\\_KEY` env var|
|`--skip-download`|`False`|Reuse existing PDFs + metadata|
|`--force`|`False`|Reconvert a paper even if its `json/<id>.json` already exists|
|`--ocr`|`False`|Enable OCR (off by default — arXiv PDFs are born-digital)|

### JSON Schema

Each paper's `.json` file follows this schema:

```json
{
  "metadata": { "paper\\\_id": "...", "title": "...", "authors": \\\[], "year": "...", ... },
  "sections": \\\[ { "type": "TextItem", "text": "...", "level": null, "page": 1 } ],
  "tables":   \\\[ { "caption": "Table 1. ...", "data": \\\[\\\["col1", "col2"], ...], "page": 3 } ],
  "figures":  \\\[ { "caption": "Figure 1. ...", "page": 4 } ],
  "equations":\\\[ { "latex": "E = mc^2", "page": 2 } ],
  "raw\\\_text": "Full plain text of the document..."
}
```

`sections\\\[].type` is the docling-core class name (`SectionHeaderItem`,
`ListItem`, `TitleItem`, `CodeItem`, or plain `TextItem`). Phase 2 needs
`metadata.paper\\\_id`, `metadata.source`, and `raw\\\_text` and/or
`sections\\\[].text`.

### Notes

* **arXiv**: no API key needed. Requests are spaced 3 seconds apart, matching
arXiv's requested politeness delay. PDFs are downloaded from
`export.arxiv.org`.
* **ScienceDirect is optional and untested.** It requires an Elsevier API
key and compliance with Elsevier's text-and-data-mining terms. Only Open
Access articles can be downloaded as PDFs without institutional access.
* Docling runs CPU inference by default; OCR is off by default.
* Re-running is safe: a paper is skipped once its `json/<id>.json` exists,
unless `--force` is passed.

\---

## Models

**Tested configuration:** Anthropic `claude-sonnet-5-5` for extraction,
community reports, and answers; `claude-haiku-5-5` as the evaluation judge
(a different model from the one being graded).

The client (`llm\\\_client.py`) also supports OpenAI, Google Gemini, DeepSeek,
and local Ollama models via `--extraction-provider` / `--reasoning-provider`.
Those providers are implemented but were not used for the results below.

\---

## Search Modes

|Mode|Best For|Mechanism|
|-|-|-|
|`local`|Specific material properties|Term-overlap scoring of nodes → breadth-first neighborhood expansion (capped, hub-aware) → one LLM call|
|`global`|Cross-cutting themes \& trends|Community reports ranked by normalized term overlap + importance\_score → top-k → one LLM call|
|`hybrid`|Complex research questions|Local + Global → synthesis LLM call|
|`baseline` (evaluation only)|Comparison|Same term-overlap scorer over raw text chunks, no graph → one LLM call|

Every mode is instructed to cite the arXiv ID of each paper it uses.

\---

## Results

### Corpus and graph

* **Corpus:** 26 arXiv papers from four queries covering cuprates, iron
pnictides, nickelates, and hydrides (the last two sorted by submission
date to include recent work). Paper IDs and titles are in
[`eval/corpus.txt`](eval/corpus.txt). The papers themselves are not
redistributed.
* **Graph:** 638 nodes and 647 edges, with zero failed extraction calls.
* **Communities:** Leiden found 223 communities. The 21 with three or more
nodes received LLM reports and cover 430 nodes (67% of the graph). They
map cleanly onto the material families (for example, "Pressure- and
Strain-Induced Nickelate Superconductors (La3Ni2O7 Family)", "LaH10
Superhydrides", "Doped Iron-Pnictide Superconductors"), and several bridge
families, such as iron pnictides compared with cuprates.

### Example: one question, three modes

*"How do the pressures needed for superconductivity compare between
nickelates and hydrides?"*

* **Local** gave the most precise single-material facts, for example
La3Ni2O7 at about 80 K above about 14 GPa and H3S at 203 K at 155 GPa,
citing eight papers. It separated pressure-induced nickelates from
reduced square-planar nickelates that superconduct at ambient pressure.
* **Global** pulled in papers local search missed (LaBeH8 at 80–100 GPa,
ambient-pressure Pd-H) and flagged disagreements between papers, such as
two different Tc values reported for CaH6.
* **Hybrid** merged both into the most complete answer, including a
comparison table, at roughly five times local search's latency.

### Evaluation

> \\\*\\\*Preliminary.\\\*\\\* The reference answers were drawn from the pipeline's own
> output and have not yet been verified against the source papers, and
> three questions (f05, c02, c04) still have placeholder reference answers,
> so their judge scores are not meaningful. These numbers will be replaced
> once the references are checked.

`evaluate.py` runs 15 questions ([`eval/questions.jsonl`](eval/questions.jsonl):
8 single-paper facts, 4 cross-paper, 3 unanswerable from the corpus)
through all four modes. Answers are scored automatically (expected numbers
within a tolerance, expected terms, correct abstention on unanswerable
questions, and whether citations point to real corpus papers) and by an LLM
judge. Per-answer details are in
[`eval/results/results.jsonl`](eval/results/results.jsonl).

<!-- Paste eval/results/results\\\_table.md below this line -->

|Metric|local|global|hybrid|baseline|
|-|-|-|-|-|
|Answered|15|15|15|15|
|Auto-scored accuracy (all)|79% (11/14)|71% (10/14)|71% (10/14)|79% (11/14)|
|single-paper facts|75% (6/8)|75% (6/8)|88% (7/8)|75% (6/8)|
|cross-paper|67% (2/3)|67% (2/3)|67% (2/3)|67% (2/3)|
|unanswerable (correctly abstained)|100% (3/3)|67% (2/3)|33% (1/3)|100% (3/3)|
|Abstained on answerable questions|25% (3/12)|8% (1/12)|8% (1/12)|8% (1/12)|
|Answers with ≥1 citation|100% (12/12)|100% (12/12)|100% (12/12)|100% (12/12)|
|Cited the expected paper|100% (9/9)|100% (9/9)|100% (9/9)|89% (8/9)|
|Citations not in corpus (count)|0|0|0|0|
|Judge: correct / partial / incorrect|9 / 1 / 5|6 / 7 / 2|6 / 6 / 3|9 / 3 / 3|
|Mean latency (s)|7.6|13.2|35.1|6.3|





\*\*Findings (preliminary, n = 15).\*\* On this small set, the graph modes did not

outperform the plain-RAG baseline overall: baseline matched local search on

automatic accuracy (79%) and scored slightly better with the judge. Hybrid

search was the most accurate on single-paper facts (7/8) but answered 2 of 3

out-of-corpus questions instead of abstaining, as did global search on 1 of 3;

local search and the baseline abstained correctly on all three. The likely

cause is that the global and hybrid synthesis prompts, unlike the local and

baseline prompts, do not restrict the model to the retrieved context. Local

search also abstained on 3 of 12 answerable questions, pointing to retrieval

misses from keyword-only node matching. All citations in every mode referred

to real papers in the corpus. With 15 questions, a single answer moves a

score by about 7 percentage points, so these differences are indicative, not

significant.

\---

## Tests

```bash
python -m pytest -q
```

All tests run offline with a fake LLM — no API keys or network needed.

\---

## Neo4j Integration

Start Neo4j (Docker):

```bash
docker run -p 7474:7474 -p 7687:7687 \\\\
  -e NEO4J\\\_AUTH=neo4j/yourpassword \\\\
  neo4j:5
```

Then add to your pipeline command:

```bash
--neo4j-uri bolt://localhost:7687 \\\\
--neo4j-user neo4j \\\\
--neo4j-password yourpassword
```

Open http://localhost:7474 to visualise the graph.

\---

## Output Files

```
graphrag\\\_data/
├── knowledge\\\_graph.gpickle    # NetworkX MultiDiGraph (Phase 2)
├── knowledge\\\_graph.json       # Node-link JSON export
├── extractions.jsonl          # Raw per-chunk LLM extraction audit log
├── community\\\_index.json       # Community membership + summaries (Phase 3)
└── community\\\_reports/
    ├── community\\\_0000.json
    └── …
```

\---

## Limitations

* Retrieval is keyword/term overlap, not embeddings — there's no semantic
similarity search.
* Aliases are resolved only when the extracted formula matches;
abbreviations without a formula (e.g. "YBCO" alone) stay separate.
Because formulas come from the LLM, a wrong formula could merge two
different materials.
* Extraction quality depends on the LLM; the Pydantic schema enforces
structure, not factual correctness.
* The graph is sparse (647 edges for 638 nodes). The 33% of nodes outside
the 21 reported communities are reachable only through local search.
* Local search caps its context at 60 nodes, so broad questions may lose
relevant nodes.
* When papers disagree on a value (for example, a Tc), the graph keeps
every value with its source and the answer reports them all rather than
choosing one.
* `importance\\\_score` on community reports is the LLM's own self-rating.
* Global search is a single LLM call over ranked community reports, not a
true map-reduce summarisation.
* The automatic evaluation scorer matches substrings and numbers, so it can
miss correct answers phrased differently; the LLM judge partly covers this.
* The ScienceDirect scraper is untested.

