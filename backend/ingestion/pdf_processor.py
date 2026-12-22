"""PDF text and table extraction with PyMuPDF (fitz) and page provenance."""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.request
from pathlib import Path

from backend.schemas import DocumentChunk, Paper
from config import settings

logger = logging.getLogger(__name__)

_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s+)?(abstract|introduction|background|related work|methods?|methodology|materials and methods|experiments?|results?|discussion|limitations?|conclusion|references)\s*$",
    re.IGNORECASE,
)


def chunk_text(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping character chunks without breaking mid-word when possible."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - chunk_overlap, 1)
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + chunk_size // 2, end)
            if space_idx > start:
                end = space_idx
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)
        if start >= len(cleaned):
            break
    return chunks


class PDFProcessor:
    """Extracts text/table DocumentChunk records with page and section provenance."""

    def __init__(
        self,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        storage_dir: Path | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.storage_dir = Path(storage_dir) if storage_dir else settings.pdf_storage_dir

    def download_pdf(self, pdf_url: str, paper_id: str, timeout: float = 25.0) -> Path | None:
        """Download a permitted PDF to local storage; return None on failure."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", paper_id) + ".pdf"
        dest = self.storage_dir / safe_name
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        try:
            req = urllib.request.Request(
                pdf_url,
                headers={"User-Agent": "AutonomousScientificDiscoveryAgent/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                logger.warning("Downloaded content for %s is not a valid PDF.", paper_id)
                return None
            dest.write_bytes(data)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Failed to download PDF for %s from %s: %s", paper_id, pdf_url, exc)
            return None

    def extract_from_pdf(self, pdf_path: str | Path, paper_id: str) -> list[DocumentChunk]:
        """Extract text chunks and basic tables using PyMuPDF (fitz)."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF (pymupdf) is required for PDF extraction. Install with `pip install pymupdf`."
            ) from exc

        chunks: list[DocumentChunk] = []
        current_section = "unknown"
        chunk_idx = 0

        doc = fitz.open(str(path))
        try:
            for page_idx, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                for line in raw_text.splitlines():
                    match = _SECTION_HEADING_RE.match(line)
                    if match:
                        current_section = match.group(1).strip().lower()
                        break

                for piece in chunk_text(raw_text, self.chunk_size, self.chunk_overlap):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{paper_id}:p{page_idx}:c{chunk_idx}",
                            paper_id=paper_id,
                            chunk_index=chunk_idx,
                            element_type="text",
                            content=piece,
                            page_number=page_idx,
                            section=current_section,
                            metadata={"source_pdf": path.name},
                        )
                    )
                    chunk_idx += 1

                # Best-effort table extraction (supported in PyMuPDF >= 1.23)
                if hasattr(page, "find_tables"):
                    try:
                        tables = page.find_tables()
                        for t_idx, table in enumerate(getattr(tables, "tables", []), start=1):
                            rows = table.extract()
                            if not rows:
                                continue
                            md_lines = [
                                " | ".join(str(cell or "").strip() for cell in row)
                                for row in rows
                            ]
                            table_text = "\n".join(md_lines).strip()
                            if table_text:
                                fig_tab_id = f"page{page_idx}_table{t_idx}"
                                chunks.append(
                                    DocumentChunk(
                                        chunk_id=f"{paper_id}:t{page_idx}_{t_idx}:c{chunk_idx}",
                                        paper_id=paper_id,
                                        chunk_index=chunk_idx,
                                        element_type="table",
                                        content=table_text,
                                        page_number=page_idx,
                                        section=current_section,
                                        figure_table_id=fig_tab_id,
                                        metadata={"source_pdf": path.name, "row_count": len(rows)},
                                    )
                                )
                                chunk_idx += 1
                    except Exception as exc:
                        logger.warning("Table extraction skipped on page %d of %s: %s", page_idx, path.name, exc)
        finally:
            doc.close()

        return chunks

    def chunks_from_paper_abstract(self, paper: Paper) -> list[DocumentChunk]:
        """Fallback chunk builder using the normalized Paper title + abstract."""
        combined = f"{paper.title}\n\n{paper.abstract}".strip()
        pieces = chunk_text(combined, self.chunk_size, self.chunk_overlap)
        return [
            DocumentChunk(
                chunk_id=f"{paper.paper_id}:abs:c{idx}",
                paper_id=paper.paper_id,
                chunk_index=idx,
                element_type="abstract",
                content=piece,
                page_number=1,
                section="abstract",
                metadata={"fallback": "abstract_only"},
            )
            for idx, piece in enumerate(pieces)
        ]
