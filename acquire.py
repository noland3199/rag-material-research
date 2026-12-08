"""
GraphRAG Phase 1: Knowledge Acquisition & Preprocessing
========================================================
Scrapes materials science papers from arXiv / ScienceDirect,
converts PDFs with IBM Docling, and emits structured Markdown + JSON.

Usage
-----
    python acquire.py --source arxiv --query "cuprate superconductor critical temperature" --max 10
    python acquire.py --source arxiv --query "iron-based pnictide superconductor" --max 5 --output-dir ./data
"""

import argparse
import logging
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from scraper import ArxivScraper, ScienceDirectScraper
from converter import DoclingConverter
from storage import OutputStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("graphrag.acquire")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GraphRAG Phase 1 — Materials Science Knowledge Acquisition"
    )
    p.add_argument(
        "--source",
        choices=["arxiv", "sciencedirect", "both"],
        default="arxiv",
        help="Repository to scrape (default: arxiv)",
    )
    p.add_argument(
        "--query",
        type=str,
        default="cuprate superconductor critical temperature",
        help="Search query string",
    )
    p.add_argument(
        "--max",
        type=int,
        default=10,
        help="Maximum number of papers to fetch per source",
    )
    p.add_argument(
        "--categories",
        type=str,
        default="cat:cond-mat.supr-con",
        help="arXiv category filter (default: cat:cond-mat.supr-con)",
    )
    p.add_argument(
        "--sort",
        choices=["relevance", "submitted"],
        default="relevance",
        help="arXiv result ordering (default: relevance)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./graphrag_data"),
        help="Root directory for all outputs",
    )
    p.add_argument(
        "--format",
        choices=["markdown", "json", "both"],
        default="both",
        help="Output format for converted documents",
    )
    p.add_argument(
        "--sd-api-key",
        type=str,
        default=None,
        help="ScienceDirect API key (required when --source includes sciencedirect); "
             "falls back to the ELSEVIER_API_KEY environment variable",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading PDFs (use existing files in output-dir/pdfs/)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Reconvert papers even if json/<id>.json already exists",
    )
    p.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR (off by default — arXiv PDFs are born-digital)",
    )
    return p


def run(args: argparse.Namespace) -> None:
    store = OutputStore(args.output_dir)
    converter = DoclingConverter(
        output_store=store,
        output_format=args.format,
        do_ocr=args.ocr,
        force=args.force,
    )

    scrapers = []
    if args.source in ("arxiv", "both"):
        scrapers.append(
            ArxivScraper(max_results=args.max, categories=args.categories, sort=args.sort)
        )
    if args.source in ("sciencedirect", "both"):
        sd_api_key = args.sd_api_key or os.environ.get("ELSEVIER_API_KEY")
        if not sd_api_key:
            log.error("--sd-api-key (or the ELSEVIER_API_KEY env var) is required for ScienceDirect scraping.")
            sys.exit(1)
        scrapers.append(ScienceDirectScraper(api_key=sd_api_key, max_results=args.max))

    all_papers = []
    if not args.skip_download:
        for scraper in scrapers:
            log.info(f"Scraping {scraper.source_name} for: '{args.query}'")
            papers = scraper.search_and_download(
                query=args.query,
                pdf_dir=store.pdf_dir,
            )
            for rec in papers:
                store.save_paper_metadata(rec)
            all_papers.extend(papers)
            log.info(f"  → {len(papers)} papers acquired from {scraper.source_name}")
    else:
        log.info("Skipping download — using existing PDFs.")
        all_papers = store.load_existing_metadata()

    log.info(f"Total papers to convert: {len(all_papers)}")
    results = converter.convert_all(all_papers)

    summary = {
        "total_papers": len(all_papers),
        "converted": len([r for r in results if r["status"] == "ok"]),
        "cached": len([r for r in results if r["status"] == "cached"]),
        "failed": len([r for r in results if r["status"] == "error"]),
        "output_dir": str(args.output_dir),
    }
    store.save_run_summary(summary)

    log.info("=" * 60)
    log.info("Phase 1 complete.")
    log.info(f"  Converted : {summary['converted']}")
    log.info(f"  Cached    : {summary['cached']}")
    log.info(f"  Failed    : {summary['failed']}")
    log.info(f"  Output dir: {summary['output_dir']}")


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()
    run(args)
