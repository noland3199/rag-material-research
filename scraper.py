"""
scraper.py — Source-specific scrapers for materials science papers.

Supports:
  • ArxivScraper      — free, no API key needed
  • ScienceDirectScraper — requires Elsevier API key

Each scraper downloads PDFs to a local directory and returns a list of
PaperRecord dicts consumed by DoclingConverter.
"""

from __future__ import annotations

import logging
import time
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
import json
import re
import xml.etree.ElementTree as ET

log = logging.getLogger("graphrag.scraper")

# ---------------------------------------------------------------------------
# Shared data model
# ---------------------------------------------------------------------------

@dataclass
class PaperRecord:
    paper_id: str           # unique identifier (arxiv id, DOI, etc.)
    title: str
    authors: list[str]
    abstract: str
    year: str
    source: str             # "arxiv" | "sciencedirect"
    pdf_url: str
    local_pdf: str = ""     # populated after download
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# arXiv scraper
# ---------------------------------------------------------------------------

ARXIV_API = "https://export.arxiv.org/api/query"
# Corpus is superconductors by default; override with --categories.
ARXIV_CATEGORIES = "cat:cond-mat.supr-con"
ARXIV_SORT_MAP = {"relevance": "relevance", "submitted": "submittedDate"}


class ArxivScraper:
    source_name = "arxiv"

    def __init__(
        self,
        max_results: int = 10,
        delay: float = 3.0,
        categories: str = ARXIV_CATEGORIES,
        sort: str = "relevance",
    ) -> None:
        self.max_results = max_results
        self.delay = delay  # be polite to the API — arXiv asks for ~3s between requests
        self.categories = categories
        self.sort = sort

    def search_and_download(self, query: str, pdf_dir: Path) -> list[PaperRecord]:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        records = self._search(query)
        for rec in records:
            self._download_pdf(rec, pdf_dir)
            time.sleep(self.delay)
        return records

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_search_query(self, query: str) -> str:
        """
        Build the arXiv `search_query` clause without pre-encoding it —
        `urlencode` (called once, in `_build_params`) handles that. ANDs
        each query word together instead of leaving the phrase intact, so
        e.g. "cuprate superconductor" becomes
        "all:cuprate AND all:superconductor".
        """
        words = query.split()
        word_clause = " AND ".join(f"all:{w}" for w in words)
        return f"({self.categories}) AND ({word_clause})"

    def _build_params(self, query: str) -> dict:
        return {
            "search_query": self._build_search_query(query),
            "start": 0,
            "max_results": self.max_results,
            "sortBy": ARXIV_SORT_MAP.get(self.sort, "relevance"),
            "sortOrder": "descending",
        }

    def _search(self, query: str) -> list[PaperRecord]:
        params = urlencode(self._build_params(query))
        url = f"{ARXIV_API}?{params}"
        log.debug(f"arXiv query URL: {url}")

        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                xml_data = resp.read()
        except Exception as exc:
            log.error(f"arXiv API request failed: {exc}")
            return []

        return self._parse_atom(xml_data)

    def _parse_atom(self, xml_data: bytes) -> list[PaperRecord]:
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        root = ET.fromstring(xml_data)
        records = []

        for entry in root.findall("atom:entry", ns):
            try:
                arxiv_id_raw = entry.find("atom:id", ns).text.strip()
                arxiv_id = arxiv_id_raw.split("/abs/")[-1]

                title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
                abstract = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
                published = entry.find("atom:published", ns).text[:4]  # year only

                authors = [
                    a.find("atom:name", ns).text.strip()
                    for a in entry.findall("atom:author", ns)
                ]

                # Prefer the PDF link
                pdf_url = ""
                for link in entry.findall("atom:link", ns):
                    if link.attrib.get("title") == "pdf":
                        pdf_url = link.attrib.get("href", "")
                        # Download from export.arxiv.org, not arxiv.org
                        pdf_url = pdf_url.replace("://arxiv.org", "://export.arxiv.org")
                        pdf_url = pdf_url.replace("http://", "https://")
                        if not pdf_url.endswith(".pdf"):
                            pdf_url += ".pdf"
                        break

                if not pdf_url:
                    log.warning(f"No PDF link found for {arxiv_id}, skipping.")
                    continue

                records.append(
                    PaperRecord(
                        paper_id=arxiv_id,
                        title=title,
                        authors=authors,
                        abstract=abstract,
                        year=published,
                        source="arxiv",
                        pdf_url=pdf_url,
                        metadata={"categories": [
                            c.attrib.get("term", "")
                            for c in entry.findall("atom:category", ns)
                        ]},
                    )
                )
            except Exception as exc:
                log.warning(f"Failed to parse arXiv entry: {exc}")

        log.info(f"arXiv: parsed {len(records)} entries.")
        return records

    def _download_pdf(self, rec: PaperRecord, pdf_dir: Path) -> None:
        safe_id = re.sub(r"[^\w\-.]", "_", rec.paper_id)
        dest = pdf_dir / f"arxiv_{safe_id}.pdf"
        if dest.exists():
            log.info(f"  [cache] {dest.name}")
            rec.local_pdf = str(dest)
            return
        try:
            log.info(f"  Downloading: {rec.title[:60]}…")
            req = urllib.request.Request(
                rec.pdf_url,
                headers={"User-Agent": "GraphRAG-Materials-Bot/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
            rec.local_pdf = str(dest)
            log.info(f"  → Saved: {dest.name}")
        except Exception as exc:
            log.error(f"  Download failed for {rec.paper_id}: {exc}")


# ---------------------------------------------------------------------------
# ScienceDirect / Elsevier scraper
# ---------------------------------------------------------------------------

SD_SEARCH_API = "https://api.elsevier.com/content/search/sciencedirect"
SD_ARTICLE_API = "https://api.elsevier.com/content/article/doi"


class ScienceDirectScraper:
    """
    Requires a valid Elsevier API key.
    Register at: https://dev.elsevier.com/

    Note: Full-text PDF download requires institutional access or
    an Open Access agreement. This scraper fetches OA articles only.
    """

    source_name = "sciencedirect"

    def __init__(self, api_key: str, max_results: int = 10, delay: float = 2.0) -> None:
        self.api_key = api_key
        self.max_results = max_results
        self.delay = delay

    def search_and_download(self, query: str, pdf_dir: Path) -> list[PaperRecord]:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        records = self._search(query)
        for rec in records:
            self._download_pdf(rec, pdf_dir)
            time.sleep(self.delay)
        return records

    def _search(self, query: str) -> list[PaperRecord]:
        params = urlencode(
            {
                "query": query,
                "count": self.max_results,
                "field": "doi,title,authors,coverDate,openaccess,description",
                "subj": "MATE",  # Materials Science subject area
            }
        )
        url = f"{SD_SEARCH_API}?{params}"
        headers = {
            "X-ELS-APIKey": self.api_key,
            "Accept": "application/json",
        }

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            log.error(f"ScienceDirect search failed: {exc}")
            return []

        entries = (
            data.get("search-results", {}).get("entry", [])
        )
        records = []
        for e in entries:
            try:
                doi = e.get("prism:doi", "")
                if not doi:
                    continue
                is_oa = e.get("openaccess", "0") == "1"
                records.append(
                    PaperRecord(
                        paper_id=doi,
                        title=e.get("dc:title", "Untitled"),
                        authors=self._parse_authors(e),
                        abstract=e.get("dc:description", ""),
                        year=e.get("prism:coverDate", "")[:4],
                        source="sciencedirect",
                        pdf_url=f"{SD_ARTICLE_API}/{doi}" if is_oa else "",
                        metadata={"open_access": is_oa, "doi": doi},
                    )
                )
            except Exception as exc:
                log.warning(f"Failed to parse SD entry: {exc}")

        log.info(f"ScienceDirect: parsed {len(records)} entries.")
        return records

    def _parse_authors(self, entry: dict) -> list[str]:
        authors_raw = entry.get("authors", {})
        if isinstance(authors_raw, dict):
            author_list = authors_raw.get("author", [])
            if isinstance(author_list, dict):
                author_list = [author_list]
            return [a.get("$", "") for a in author_list if a.get("$")]
        return []

    def _download_pdf(self, rec: PaperRecord, pdf_dir: Path) -> None:
        if not rec.pdf_url:
            log.warning(f"  No OA PDF for DOI {rec.paper_id}, skipping download.")
            return

        safe_id = re.sub(r"[^\w\-.]", "_", rec.paper_id)
        dest = pdf_dir / f"sd_{safe_id}.pdf"
        if dest.exists():
            log.info(f"  [cache] {dest.name}")
            rec.local_pdf = str(dest)
            return

        try:
            log.info(f"  Downloading OA PDF: {rec.title[:60]}…")
            headers = {
                "X-ELS-APIKey": self.api_key,
                "Accept": "application/pdf",
            }
            req = urllib.request.Request(rec.pdf_url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
            rec.local_pdf = str(dest)
            log.info(f"  → Saved: {dest.name}")
        except Exception as exc:
            log.error(f"  Download failed for {rec.paper_id}: {exc}")
