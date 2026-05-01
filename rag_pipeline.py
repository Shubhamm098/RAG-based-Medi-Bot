"""
Optimized RAG Pipeline — singleton-style, lazy-loaded, async-ready.
Heavy objects (embeddings, vector store, LLM) are created once on first use.
"""

from __future__ import annotations

import os
import logging
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFaceEndpoint,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from operator import itemgetter

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
DATA_PATH       = Path(os.getenv("PDF_PATH", "data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf"))
FAISS_INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", "faiss_index"))
EMBED_MODEL     = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_REPO_ID     = os.getenv("LLM_REPO_ID", "meta-llama/Llama-3.2-1B-Instruct")
TOP_K           = int(os.getenv("RETRIEVER_TOP_K", "4"))

PROMPT_TEMPLATE = """\
You are a concise medical assistant backed by the Gale Encyclopedia of Medicine.
Use ONLY the provided context to answer in exactly three sentences.

Context:
{context}

Question: {query}

Rules:
1. Respond in exactly 3 sentences — no more, no less.
2. Never begin with phrases like "Based on the context…".
3. If the answer is absent from the context respond with:
   "Information not found in the encyclopedia. \
Please consult a qualified medical professional. \
No further data is available."
"""

# ── Lazy singletons ───────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    log.info("Loading embedding model: %s", EMBED_MODEL)
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def get_vector_store() -> FAISS:
    """Load from disk if available, otherwise build and persist."""
    embeddings = get_embeddings()

    if FAISS_INDEX_DIR.exists():
        log.info("Loading FAISS index from %s", FAISS_INDEX_DIR)
        return FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    log.info("Building FAISS index from %s", DATA_PATH)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {DATA_PATH}")

    loader   = PyPDFLoader(str(DATA_PATH))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts    = splitter.split_documents(loader.load())

    store = FAISS.from_documents(texts, embeddings)
    store.save_local(str(FAISS_INDEX_DIR))
    log.info("FAISS index saved to %s", FAISS_INDEX_DIR)
    return store


@lru_cache(maxsize=1)
def get_llm() -> ChatHuggingFace:
    log.info("Loading LLM: %s", LLM_REPO_ID)
    endpoint = HuggingFaceEndpoint(
        repo_id=LLM_REPO_ID,
        task="text-generation",
        temperature=0.3,          # lower = more factual
        max_new_tokens=256,
    )
    return ChatHuggingFace(llm=endpoint)


@lru_cache(maxsize=1)
def get_chain():
    """Build and cache the full LCEL chain."""
    retriever = get_vector_store().as_retriever(search_kwargs={"k": TOP_K})
    prompt    = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "query"])
    model     = get_llm()

    return (
        {"context": itemgetter("query") | retriever, "query": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )


# ── Public API ────────────────────────────────────────────────────────────────

async def answer(query: str) -> str:
    """Return a full answer string (awaitable)."""
    chain = get_chain()
    return await chain.ainvoke({"query": query})


async def answer_stream(query: str) -> AsyncIterator[str]:
    """Yield answer tokens one by one (for SSE / streaming responses)."""
    chain = get_chain()
    async for chunk in chain.astream({"query": query}):
        yield chunk


def preload() -> None:
    """Call at startup to warm up all expensive singletons eagerly."""
    get_vector_store()
    get_llm()
    get_chain()
    log.info("RAG pipeline pre-loaded ✓")
