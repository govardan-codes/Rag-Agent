"""
FastAPI service for the AI Document Intelligence & RAG Agent.

Endpoints:
    POST /upload   - ingest a document (PDF or .txt) into the FAISS index
    POST /ask      - ask a grounded question, answered via the LangGraph agent
    POST /admin/clear-index  - sensitive action, requires human approval
    GET  /health   - liveness check
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.agent import ask_agent
from app.config import FAISS_INDEX_DIR, MAX_UPLOAD_SIZE_MB, UPLOAD_DIR
from app.governance import (
    ValidationError,
    audit_log,
    require_api_key,
    require_human_approval,
    screen_for_prompt_injection,
    validate_question,
)
from app.rag_pipeline import ingest_document

app = FastAPI(
    title="AI Document Intelligence & RAG Agent",
    description=(
        "RAG + agentic document Q&A service built with LangChain, "
        "LangGraph, FAISS, and FastAPI."
    ),
    version="1.0.0",
)

Path(UPLOAD_DIR).mkdir(exist_ok=True)


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    latency_ms: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", dependencies=[Depends(require_api_key)])
async def upload_document(file: UploadFile = File(...)):
    if file.size and file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.")

    dest_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        chunk_count = ingest_document(dest_path)
    except Exception as exc:
        audit_log("ingest_failed", file=file.filename, error=str(exc))
        raise HTTPException(500, f"Failed to ingest document: {exc}")

    audit_log("document_ingested", file=file.filename, chunks=chunk_count)
    return {"filename": file.filename, "chunks_indexed": chunk_count}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
async def ask(payload: AskRequest):
    try:
        question = validate_question(payload.question)
    except ValidationError as exc:
        audit_log("input_rejected", reason=str(exc))
        raise HTTPException(400, str(exc))

    suspicious, pattern = screen_for_prompt_injection(question)
    if suspicious:
        audit_log("prompt_injection_flagged", pattern=pattern, question=question)
        raise HTTPException(
            400,
            "This question was flagged by the prompt-injection screen and "
            "was not sent to the model.",
        )

    start = time.perf_counter()
    result = ask_agent(question)
    latency_ms = int((time.perf_counter() - start) * 1000)

    audit_log(
        "question_answered",
        question=question,
        latency_ms=latency_ms,
        message_count=result["message_count"],
    )
    return AskResponse(answer=result["answer"], latency_ms=latency_ms)


@app.post("/admin/clear-index", dependencies=[Depends(require_api_key)])
async def clear_index(approved: bool = Form(False)):
    """Sensitive action -- deletes the FAISS index. Requires an explicit
    human-approval flag; the agent itself can never call this."""
    try:
        require_human_approval("clear_index", approved)
    except PermissionError as exc:
        raise HTTPException(403, str(exc))

    if os.path.exists(FAISS_INDEX_DIR):
        shutil.rmtree(FAISS_INDEX_DIR)
    audit_log("index_cleared", approved=approved)
    return {"status": "index cleared"}
