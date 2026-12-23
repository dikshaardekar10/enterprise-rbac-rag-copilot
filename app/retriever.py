"""Hybrid search (dense Qdrant + sparse BM25) and FlashRank cross-encoder re-ranking."""

from __future__ import annotations

import logging
import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any

from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Storage and model configuration constants.
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "enterprise_docs"
BM25_INDEX_PATH = Path(QDRANT_PATH) / "bm25_index.pkl"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "ms-marco-MiniLM-L-12-v2"
DEFAULT_TOP_K = 10
FINAL_TOP_N = 3

# Lazy process-level singletons to avoid redundant model loads and Qdrant file locks.
_embeddings: HuggingFaceEmbeddings | None = None
_qdrant_client: QdrantClient | None = None
_vector_store: QdrantVectorStore | None = None
_reranker: Ranker | None = None
_bm25_cache: dict[str, Any] | None = None
_bm25_cache_mtime: float | None = None


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for both BM25 indexing and querying."""
    return re.findall(r"\b\w+\b", text.lower())


def _normalize_chunk_record(doc: Document) -> dict[str, Any]:
    """Convert a LangChain Document into a lightweight, serializable chunk dict."""
    metadata = doc.metadata or {}
    source_file = str(metadata.get("source_file", "unknown"))

    raw_page = metadata.get("page_number", 1)
    try:
        page_number = max(1, int(raw_page))
    except (TypeError, ValueError):
        page_number = 1

    return {
        "text": doc.page_content.strip(),
        "source_file": source_file,
        "page_number": page_number,
    }


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return the cached HuggingFace embedding model instance."""
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model '%s'.", EMBEDDING_MODEL_NAME)
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings


def _get_qdrant_client() -> QdrantClient:
    """Return the cached local persistent Qdrant client."""
    global _qdrant_client
    if _qdrant_client is None:
        Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
        logger.info("Opening persistent Qdrant database at '%s'.", QDRANT_PATH)
        _qdrant_client = QdrantClient(path=QDRANT_PATH)
    return _qdrant_client


def _ensure_collection(client: QdrantClient, embeddings: HuggingFaceEmbeddings) -> None:
    """Create the Qdrant collection if it does not already exist."""
    if client.collection_exists(COLLECTION_NAME):
        return

    vector_size = len(embeddings.embed_query("dimension probe"))
    logger.info(
        "Creating Qdrant collection '%s' (size=%d, distance=COSINE).",
        COLLECTION_NAME,
        vector_size,
    )
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def _get_vector_store() -> QdrantVectorStore:
    """Return the cached QdrantVectorStore backed by the persistent local client."""
    global _vector_store
    if _vector_store is None:
        embeddings = _get_embeddings()
        client = _get_qdrant_client()
        _ensure_collection(client, embeddings)
        _vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )
    return _vector_store


def _get_reranker() -> Ranker:
    """Return the cached FlashRank cross-encoder re-ranker."""
    global _reranker
    if _reranker is None:
        logger.info("Loading FlashRank re-ranker '%s'.", RERANKER_MODEL_NAME)
        _reranker = Ranker(model_name=RERANKER_MODEL_NAME)
    return _reranker


def _load_bm25_payload() -> dict[str, Any] | None:
    """Load the persisted BM25 index from disk, refreshing if the file changed."""
    global _bm25_cache, _bm25_cache_mtime

    if not BM25_INDEX_PATH.exists():
        _bm25_cache = None
        _bm25_cache_mtime = None
        return None

    try:
        current_mtime = BM25_INDEX_PATH.stat().st_mtime
        if _bm25_cache is not None and _bm25_cache_mtime == current_mtime:
            return _bm25_cache

        with BM25_INDEX_PATH.open("rb") as fh:
            payload = pickle.load(fh)

        if not isinstance(payload, dict) or "bm25" not in payload or "documents" not in payload:
            logger.warning("BM25 index at '%s' has unexpected format; ignoring.", BM25_INDEX_PATH)
            return None

        _bm25_cache = payload
        _bm25_cache_mtime = current_mtime
        return payload
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError) as exc:
        logger.warning("Failed to load BM25 index from '%s': %s", BM25_INDEX_PATH, exc)
        return None


def _save_bm25_payload(records: list[dict[str, Any]]) -> None:
    """Build and atomically persist a BM25Okapi index and its backing chunk records."""
    global _bm25_cache, _bm25_cache_mtime

    tokenized_corpus = [_tokenize(record["text"]) for record in records]
    if not any(tokenized_corpus):
        logger.warning("BM25 corpus has no indexable tokens; skipping index save.")
        return

    bm25 = BM25Okapi(tokenized_corpus)
    payload: dict[str, Any] = {
        "bm25": bm25,
        "documents": records,
    }

    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=BM25_INDEX_PATH.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(payload, fh)
        Path(tmp_path).replace(BM25_INDEX_PATH)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise

    _bm25_cache = payload
    _bm25_cache_mtime = BM25_INDEX_PATH.stat().st_mtime
    logger.info("Saved BM25 index with %d chunk(s) to '%s'.", len(records), BM25_INDEX_PATH)


def index_documents(docs: list[Document]) -> int:
    """Index document chunks in both Qdrant and the persistent BM25 keyword index.

    Appends new chunks to the existing Qdrant collection and updates the pickled
    BM25 index so both dense and sparse search remain synchronized across restarts.

    Args:
        docs: List of chunked LangChain ``Document`` objects from ingestion.

    Returns:
        Number of non-empty chunks indexed.
    """
    if not docs:
        logger.warning("No documents provided to index_documents; nothing indexed.")
        return 0

    valid_docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
    if not valid_docs:
        logger.warning("All provided documents were empty; nothing indexed.")
        return 0

    # 1. Persist dense embeddings in Qdrant.
    vector_store = _get_vector_store()
    vector_store.add_documents(valid_docs)

    # 2. Rebuild and persist the BM25 index combining existing and new chunks.
    existing_payload = _load_bm25_payload()
    existing_records: list[dict[str, Any]] = (
        list(existing_payload["documents"]) if existing_payload else []
    )
    new_records = [_normalize_chunk_record(doc) for doc in valid_docs]
    _save_bm25_payload(existing_records + new_records)

    logger.info("Indexed %d chunk(s) into Qdrant and BM25.", len(valid_docs))
    return len(valid_docs)


def _search_qdrant(query: str, top_k: int) -> list[dict[str, Any]]:
    """Run dense semantic similarity search against Qdrant."""
    try:
        client = _get_qdrant_client()
        if not client.collection_exists(COLLECTION_NAME):
            return []

        count_result = client.count(collection_name=COLLECTION_NAME, exact=False)
        if count_result.count == 0:
            return []

        vector_store = _get_vector_store()
        matches = vector_store.similarity_search(query, k=top_k)
        return [_normalize_chunk_record(doc) for doc in matches if doc.page_content.strip()]
    except Exception as exc:
        logger.warning("Qdrant search failed: %s", exc)
        return []


def _search_bm25(query: str, top_k: int) -> list[dict[str, Any]]:
    """Run sparse BM25 keyword search against the persisted index."""
    payload = _load_bm25_payload()
    if payload is None:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    bm25: BM25Okapi = payload["bm25"]
    records: list[dict[str, Any]] = payload["documents"]
    if not records:
        return []

    scores = bm25.get_scores(query_tokens)
    # Keep only positive-scoring keyword matches, ordered highest score first.
    ranked_indices = sorted(
        (idx for idx, score in enumerate(scores) if score > 0),
        key=lambda idx: scores[idx],
        reverse=True,
    )[:top_k]

    return [records[idx] for idx in ranked_indices]


def _deduplicate_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate candidates by normalized chunk text while preserving order."""
    seen_texts: set[str] = set()
    unique: list[dict[str, Any]] = []

    for candidate in candidates:
        text = candidate.get("text", "").strip()
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        unique.append(
            {
                "text": text,
                "source_file": candidate.get("source_file", "unknown"),
                "page_number": candidate.get("page_number", 1),
            }
        )

    return unique


def _rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int = FINAL_TOP_N,
) -> list[dict[str, Any]]:
    """Re-rank unique candidates with FlashRank and return the top N results."""
    passages = [
        {
            "id": idx,
            "text": candidate["text"],
            "meta": {
                "source_file": candidate["source_file"],
                "page_number": candidate["page_number"],
            },
        }
        for idx, candidate in enumerate(candidates)
    ]

    reranker = _get_reranker()
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked = reranker.rerank(rerank_request)

    return [
        {
            "text": item["text"],
            "source_file": item["meta"]["source_file"],
            "page_number": item["meta"]["page_number"],
        }
        for item in reranked[:top_n]
    ]


def hybrid_retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    """Retrieve the top 3 most relevant chunks using hybrid search and re-ranking.

    Fetches up to ``top_k`` dense matches from Qdrant and ``top_k`` sparse matches
    from BM25, deduplicates them by chunk text, re-ranks all unique candidates
    with FlashRank (``ms-marco-MiniLM-L-12-v2``), and returns only the top 3.

    Args:
        query: Natural-language user query.
        top_k: Maximum candidates to fetch from each retriever. Defaults to 10.

    Returns:
        Up to 3 dicts, each containing ``text``, ``source_file``, and
        ``page_number``. Returns an empty list if no documents are indexed or
        no relevant candidates are found.
    """
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    dense_results = _search_qdrant(cleaned_query, top_k=top_k)
    sparse_results = _search_bm25(cleaned_query, top_k=top_k)

    unique_candidates = _deduplicate_candidates(dense_results + sparse_results)
    if not unique_candidates:
        logger.info("No indexed candidates found for query.")
        return []

    return _rerank_candidates(cleaned_query, unique_candidates, top_n=FINAL_TOP_N)
