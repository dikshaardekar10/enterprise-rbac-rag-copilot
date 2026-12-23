"""PDF ingestion and chunking utilities for the Enterprise Knowledge & Policy Copilot."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80


def _validate_pdf_path(file_path: str) -> Path:
    """Validate that a given path points to an existing PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got '{path.suffix}': {path.name}")
    return path


def _normalize_metadata(document: Document, source_file: str) -> Document:
    """Replace raw loader metadata with clean filename and 1-indexed page number.

    PyMuPDFLoader attaches full filesystem paths (`source`, `file_path`) and a
    0-indexed `page` number. Keeping only sanitized keys prevents temp paths
    from leaking into vector store records or user-facing citations.
    """
    raw_page = document.metadata.get("page", 0)
    try:
        page_number = int(raw_page) + 1
    except (TypeError, ValueError):
        logger.warning(
            "Invalid page metadata %r for '%s'; defaulting to page 1.",
            raw_page,
            source_file,
        )
        page_number = 1

    # Guard against negative page indices producing 0 or negative page numbers.
    if page_number < 1:
        page_number = 1

    document.metadata = {
        "source_file": source_file,
        "page_number": page_number,
    }
    return document


def _load_pdf(file_path: str) -> list[Document]:
    """Load a single PDF into page-level LangChain Documents with clean metadata."""
    path = _validate_pdf_path(file_path)
    source_file = path.name

    loader = PyMuPDFLoader(str(path))
    pages = loader.load()

    cleaned_pages: list[Document] = []
    for page in pages:
        if not page.page_content or not page.page_content.strip():
            continue
        cleaned_pages.append(_normalize_metadata(page, source_file))

    logger.info("Loaded %d non-empty page(s) from '%s'.", len(cleaned_pages), source_file)
    return cleaned_pages


def _create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Construct the configured recursive character text splitter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def process_pdfs(
    file_paths: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Load multiple PDF files, sanitize metadata, and split them into text chunks.

    Args:
        file_paths: List of filesystem paths to PDF documents.
        chunk_size: Maximum character length per chunk. Defaults to 500.
        chunk_overlap: Overlapping characters between adjacent chunks. Defaults to 80.

    Returns:
        List of chunked LangChain ``Document`` objects. Each chunk's ``metadata``
        contains:
        - ``source_file`` (str): Base filename only (e.g., ``"hr_policy.pdf"``).
        - ``page_number`` (int): 1-indexed source page number.
    """
    if not file_paths:
        logger.warning("No PDF file paths provided to process_pdfs; returning empty list.")
        return []

    splitter = _create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_pages: list[Document] = []
    for file_path in file_paths:
        all_pages.extend(_load_pdf(file_path))

    if not all_pages:
        logger.warning("No extractable text found across %d PDF file(s).", len(file_paths))
        return []

    chunks = splitter.split_documents(all_pages)

    # Ensure every emitted chunk carries clean, normalized metadata copies.
    for chunk in chunks:
        chunk.metadata = {
            "source_file": str(chunk.metadata["source_file"]),
            "page_number": int(chunk.metadata["page_number"]),
        }

    logger.info(
        "Split %d page(s) from %d PDF file(s) into %d chunk(s).",
        len(all_pages),
        len(file_paths),
        len(chunks),
    )
    return chunks
