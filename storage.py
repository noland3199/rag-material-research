"""
storage.py — Directory layout and metadata management for Phase 1 outputs.

Output structure
----------------
graphrag_data/
├── pdfs/               raw downloaded PDFs
├── markdown/           Docling-converted Markdown files
├── json/               Docling-converted JSON files
├── metadata/           per-paper metadata JSON sidecars
└── run_summary.json    latest pipeline run summary
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("graphrag.storage")


class OutputStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.pdf_dir = self.root / "pdfs"
        self.md_dir = self.root / "markdown"
        self.json_dir = self.root / "json"
        self.meta_dir = self.root / "metadata"

        for d in (self.pdf_dir, self.md_dir, self.json_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)

        log.info(f"Output store ready at: {self.root}")

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def save_paper_metadata(self, paper) -> None:
        """Write per-paper metadata JSON sidecar."""
        if hasattr(paper, "to_dict"):
            data = paper.to_dict()
            paper_id = paper.paper_id
        else:
            data = paper
            paper_id = paper.get("paper_id", "unknown")

        import re
        safe_id = re.sub(r"[^\w\-.]", "_", paper_id)
        dest = self.meta_dir / f"{safe_id}.json"
        dest.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_existing_metadata(self) -> list[dict]:
        """Load all previously saved paper metadata dicts (for --skip-download)."""
        records = []
        for f in sorted(self.meta_dir.glob("*.json")):
            try:
                records.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception as exc:
                log.warning(f"Could not load metadata from {f.name}: {exc}")
        log.info(f"Loaded {len(records)} existing paper records from metadata store.")
        return records

    # ------------------------------------------------------------------
    # Run summary
    # ------------------------------------------------------------------

    def save_run_summary(self, summary: dict) -> None:
        summary["timestamp"] = datetime.now(timezone.utc).isoformat()
        dest = self.root / "run_summary.json"
        dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info(f"Run summary written to {dest}")
