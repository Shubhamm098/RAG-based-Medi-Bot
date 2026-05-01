"""
FastAPI application — serves the RAG pipeline over HTTP.

Endpoints
─────────
GET  /              → serves static/index.html
POST /ask           → returns full JSON answer
GET  /stream?q=...  → Server-Sent Events streaming answer
GET  /health        → liveness check
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_pipeline import answer, answer_stream, preload

log = logging.getLogger(__name__)

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the pipeline in a background thread so the event loop isn't blocked."""
    log.info("Warming up RAG pipeline…")
    await asyncio.to_thread(preload)
    log.info("Server ready ✓")
    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Medical Encyclopedia RAG",
    description="Ask questions answered from the Gale Encyclopedia of Medicine.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Schema ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, example="What are the symptoms of diabetes?")

class AskResponse(BaseModel):
    query:  str
    answer: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Medical Encyclopedia RAG API — see /docs"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    """Return a complete answer (non-streaming)."""
    try:
        result = await answer(body.query)
        return AskResponse(query=body.query, answer=result)
    except Exception as exc:
        log.exception("Error during /ask")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/stream")
async def stream_answer(q: str = Query(..., min_length=3, max_length=500)):
    """Stream the answer token-by-token as Server-Sent Events."""

    async def event_generator():
        try:
            async for token in answer_stream(q):
                # SSE format: each chunk is "data: <payload>\n\n"
                yield f"data: {token}\n\n"
        except Exception as exc:
            log.exception("Streaming error")
            yield f"data: [ERROR] {exc}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disables nginx buffering
        },
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,          # remove in production
        log_level="info",
    )
