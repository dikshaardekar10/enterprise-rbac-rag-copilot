"""FastAPI backend for the Role-Based Enterprise Knowledge & Policy Copilot."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import logging
import shutil
import traceback
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.generator import CopilotResponse, generate_answer
from app.guardrails import is_prompt_injection, redact_pii
from app.ingestion import process_pdfs
from app.retriever import hybrid_retrieve, index_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TEMP_UPLOAD_DIR = Path("./temp_uploads")

app = FastAPI(
    title="Enterprise Knowledge & Policy Copilot API",
    description="Role-based hybrid RAG assistant with guardrails, re-ranking, and citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UploadResponse(BaseModel):
    """Response payload returned after successful PDF ingestion and indexing."""

    status: str
    files_processed: int
    chunks_indexed: int


class ChatRequest(BaseModel):
    """Request payload for the role-aware policy Q&A endpoint."""

    query: str = Field(..., min_length=1, description="User question.")
    user_role: Literal["Intern", "Manager"] = Field(
        default="Intern",
        description="Caller role governing RBAC enforcement.",
    )

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace.")
        return cleaned

    @field_validator("user_role", mode="before")
    @classmethod
    def _normalize_role(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().title()
        return value


def _sanitize_upload_filename(filename: str | None) -> str:
    """Extract a safe PDF base filename, rejecting directory traversal and non-PDFs."""
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")

    safe_name = Path(filename).name.strip()
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Only PDF files are supported. Invalid file: '{safe_name or filename}'.",
        )
    return safe_name


def _ingest_and_index(file_paths: list[str]) -> int:
    """Synchronously parse, chunk, and index uploaded PDFs."""
    chunks = process_pdfs(file_paths)
    return index_documents(chunks)


def _run_chat_pipeline(query: str, user_role: str) -> CopilotResponse:
    """Run guardrails, hybrid retrieval, and structured generation for a chat query."""
    # Redact sensitive PII before sending text to external LLMs or retrieval stores.
    cleaned_query, pii_detected = redact_pii(query)

    if is_prompt_injection(cleaned_query):
        raise HTTPException(
            status_code=400,
            detail="Blocked by AI Guardrails: Prompt Injection Attempt Detected",
        )

    retrieved_chunks = hybrid_retrieve(cleaned_query)
    return generate_answer(
        query=cleaned_query,
        user_role=user_role,
        retrieved_chunks=retrieved_chunks,
        pii_detected=pii_detected,
    )


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Lightweight liveness probe."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse, tags=["Ingestion"])
async def upload_documents(files: list[UploadFile] = File(...)) -> UploadResponse:
    """Upload PDF documents, extract and chunk text, and index into Qdrant and BM25."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF file must be uploaded.")

    # Isolate each upload batch in a unique subfolder to avoid filename collisions
    # while keeping each file's exact base filename intact for `source_file` citations.
    batch_dir = TEMP_UPLOAD_DIR / uuid.uuid4().hex
    batch_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    try:
        for upload in files:
            safe_name = _sanitize_upload_filename(upload.filename)
            content = await upload.read()
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Uploaded file '{safe_name}' is empty.",
                )

            destination = batch_dir / safe_name
            destination.write_bytes(content)
            saved_paths.append(str(destination))

        chunks_indexed = await run_in_threadpool(_ingest_and_index, saved_paths)
        return UploadResponse(
            status="success",
            files_processed=len(files),
            chunks_indexed=chunks_indexed,
        )
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as exc:
        logger.warning("Upload validation/ingestion error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        logger.exception("Failed to process and index uploaded PDFs.")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc
    finally:
        for upload in files:
            await upload.close()
        shutil.rmtree(batch_dir, ignore_errors=True)


@app.post("/chat", response_model=CopilotResponse, tags=["Chat"])
async def chat(request: ChatRequest) -> CopilotResponse:
    """Run guardrails, hybrid retrieval, and RBAC-enforced generation on a user query."""
    try:
        return await run_in_threadpool(
            _run_chat_pipeline,
            request.query,
            request.user_role,
        )
    except HTTPException:
        raise
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        logger.exception("Failed to process chat request.")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc
