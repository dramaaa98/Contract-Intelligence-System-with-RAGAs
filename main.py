"""
Entry point.

Run locally:
    python main.py

Or with uvicorn directly:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Environment variables (see .env.example):
    MISTRAL_API_KEY=...
    SUPABASE_URL=...          (optional – falls back to in-process memory)
    SUPABASE_SERVICE_KEY=...  (optional)
    MAX_CONTRACTS=50          (optional – limit contracts for fast dev startup)
"""

from __future__ import annotations

import logging
import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router
from app.startup import build_app_state, get_app_state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LangChain Business RAG — CUAD Edition",
    description=(
        "Retrieval-Augmented Generation over 510 commercial contracts from "
        "the Contract Understanding Atticus Dataset (CUAD), "
        "powered by Mistral and evaluated with RAGAS."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.on_event("startup")
async def startup_event() -> None:
    max_contracts_env = os.getenv("MAX_CONTRACTS")
    max_contracts = int(max_contracts_env) if max_contracts_env else None
    cuad_split = os.getenv("CUAD_SPLIT", "train")
    cuad_source = os.getenv("CUAD_SOURCE", "zenodo")
    build_app_state(
        max_contracts=max_contracts, cuad_split=cuad_split, cuad_source=cuad_source
    )
    logger.info("Application startup complete.")


# Override FastAPI's default DI for AppState
from fastapi import Request

@app.middleware("http")
async def inject_state(request: Request, call_next):
    return await call_next(request)


# Make get_app_state available to the DI system
app.dependency_overrides = {}


if __name__ == "__main__":
    from app.config import get_settings
    s = get_settings()
    uvicorn.run("main:app", host=s.host, port=s.port, reload=False)
