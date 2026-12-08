"""
converter.py — IBM Docling PDF → Markdown / JSON converter for scientific papers.

Key capabilities leveraged:
  • Multi-column layout detection
  • Table structure recovery
  • Figure / equation extraction
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("graphrag.converter")

# ---------------------------------------------------------------------------
# Lazy imports so the module loads even if docling isn't installed yet,
# giving a clear error message rather than an ImportError at module load.
# ---------------------------------------------------------------------------

def _import_docling():
    try:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableFormerMode,
        )
        from docling.document_converter import PdfFormatOption
        return DocumentConverter, InputFormat, PdfPipelineOptions, TableFormerMode, PdfFormatOption
    except ImportError as exc:
        raise ImportError(
            "IBM Docling is not installed. Run:\n"
            "  pip install docling"
        ) from exc


def _import_docling_core():
    try:
        from docling_core.types.doc import TableItem, PictureItem, FormulaItem, TextItem
        return TableItem, PictureItem, FormulaItem, TextItem
    except ImportError as exc:
        raise ImportError(
            "docling-core is not installed. Run:\n"
            "  pip install docling-core"
        ) from exc


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

class DoclingConverter:
    """
    Converts a list of PaperRecord dicts (with local_pdf paths) into
    structured Markdown and/or JSON using IBM Docling.

    Parameters
    ----------
    output_store : OutputStore
        Manages directory layout.
    output_format : str
        "markdown" | "json" | "both"
    do_ocr : bool
        Off by default — arXiv PDFs are born-digital. Pass True for scanned
        pages that need OCR.
    force : bool
        Reconvert a paper even if its json/<id>.json already exists.
    """

    def __init__(
        self,
        output_store,
        output_format: str = "both",
        do_ocr: bool = False,
        force: bool = False,
    ) -> None:
        self.store = output_store
        self.output_format = output_format
        self.do_ocr = do_ocr
        self.force = force
        self._converter = None       # lazily initialised

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def convert_all(self, papers: list) -> list[dict]:
        """Convert all papers, returning a list of result dicts."""
        results = []
        for paper in papers:
            result = self._convert_one(paper)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_converter(self):
        if self._converter is not None:
            return self._converter

        (
            DocumentConverter,
            InputFormat,
            PdfPipelineOptions,
            TableFormerMode,
            PdfFormatOption,
        ) = _import_docling()

        # Pipeline options tuned for scientific papers
        pipeline_opts = PdfPipelineOptions(
            do_ocr=self.do_ocr,             # arXiv PDFs are born-digital; OCR off by default
            do_table_structure=True,        # recover table structure
            generate_picture_images=False,  # never saved downstream
        )
        # Set the table mode on Docling's own default options object. Passing a
        # dict makes newer Docling versions build a generic base-class object
        # that the table-model loader can't match to an engine.
        table_opts = pipeline_opts.table_structure_options
        if hasattr(table_opts, "mode"):
            table_opts.mode = TableFormerMode.ACCURATE

        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
            }
        )
        log.info("Docling DocumentConverter initialised.")
        return self._converter

    def _convert_one(self, paper) -> dict:
        """Convert a single paper. Returns a status dict."""
        # Support both PaperRecord dataclass and plain dict
        if hasattr(paper, "to_dict"):
            meta = paper.to_dict()
            local_pdf = paper.local_pdf
            paper_id = paper.paper_id
        else:
            meta = paper
            local_pdf = paper.get("local_pdf", "")
            paper_id = paper.get("paper_id", "unknown")

        json_path = self.store.json_dir / f"{self._safe(paper_id)}.json"
        if not self.force and json_path.exists():
            log.info(f"  [cache] {paper_id} — {json_path.name} already exists, skipping conversion.")
            return {"paper_id": paper_id, "status": "cached", "outputs": [str(json_path)]}

        if not local_pdf or not Path(local_pdf).exists():
            log.warning(f"  [{paper_id}] No local PDF found — skipping conversion.")
            return {"paper_id": paper_id, "status": "skipped", "reason": "no_pdf"}

        log.info(f"  Converting: {paper_id}")
        try:
            converter = self._get_converter()
            result = converter.convert(local_pdf)
            doc = result.document

            outputs_written = []

            # ---- Markdown ------------------------------------------------
            if self.output_format in ("markdown", "both"):
                md_text = doc.export_to_markdown()
                md_path = self.store.md_dir / f"{self._safe(paper_id)}.md"
                md_path.write_text(md_text, encoding="utf-8")
                outputs_written.append(str(md_path))
                log.info(f"    → Markdown: {md_path.name}")

            # ---- JSON (structured DoclingDocument) ------------------------
            if self.output_format in ("json", "both"):
                doc_dict = self._docling_doc_to_dict(doc, meta)
                json_path.write_text(
                    json.dumps(doc_dict, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                outputs_written.append(str(json_path))
                log.info(f"    → JSON: {json_path.name}")

            return {"paper_id": paper_id, "status": "ok", "outputs": outputs_written}

        except Exception as exc:
            log.error(f"  [{paper_id}] Conversion error: {exc}", exc_info=True)
            return {"paper_id": paper_id, "status": "error", "reason": str(exc)}

    def _docling_doc_to_dict(self, doc, meta: dict) -> dict:
        """
        Serialise a Docling DoclingDocument to a JSON-friendly dict.

        The JSON schema is:
        {
          "metadata": { ...paper_record fields... },
          "sections": [ {"type": ..., "text": ..., "level": ..., "page": ...} ],
          "tables":   [ {"caption": ..., "data": [[...]], "page": ...} ],
          "figures":  [ {"caption": ..., "page": ...} ],
          "equations": [ {"latex": ..., "page": ...} ],
          "raw_text": "full plain text of the document"
        }
        """
        TableItem, PictureItem, FormulaItem, TextItem = _import_docling_core()

        sections = []
        tables = []
        figures = []
        equations = []

        # Iterate over all document elements. ListItem, TitleItem, FormulaItem
        # and CodeItem are all TextItem subclasses in docling-core, so the
        # final `isinstance(element, TextItem)` branch also covers those —
        # order matters: check the more specific types first.
        for element, _level in doc.iterate_items():
            if isinstance(element, TableItem):
                try:
                    table_data = element.export_to_dataframe(doc).values.tolist()
                except Exception:
                    table_data = []
                tables.append(
                    {
                        "caption": _caption(element, doc),
                        "data": table_data,
                        "page": _page(element),
                    }
                )
            elif isinstance(element, PictureItem):
                figures.append(
                    {
                        "caption": _caption(element, doc),
                        "page": _page(element),
                    }
                )
            elif isinstance(element, FormulaItem):
                equations.append(
                    {
                        "latex": getattr(element, "text", ""),
                        "page": _page(element),
                    }
                )
            elif isinstance(element, TextItem):
                sections.append(
                    {
                        "type": type(element).__name__,
                        "text": getattr(element, "text", ""),
                        "level": getattr(element, "level", None),
                        "page": _page(element),
                    }
                )

        return {
            "metadata": meta,
            "sections": sections,
            "tables": tables,
            "figures": figures,
            "equations": equations,
            "raw_text": doc.export_to_text(),
        }

    @staticmethod
    def _safe(paper_id: str) -> str:
        import re
        return re.sub(r"[^\w\-.]", "_", paper_id)


# ---------------------------------------------------------------------------
# Element helper functions
# ---------------------------------------------------------------------------

def _page(element) -> int | None:
    try:
        return element.prov[0].page_no
    except (AttributeError, IndexError, TypeError):
        return None


def _caption(element, doc) -> str:
    try:
        cap = element.caption_text(doc)
        return cap if isinstance(cap, str) else ""
    except Exception:
        return ""
