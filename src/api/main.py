"""
FastAPI application entry point for SentimentAPI.

Startup lifecycle:
  1. Model is loaded (fine-tuned if available, otherwise nlptown shortcut)
  2. Routes are registered
  3. Swagger UI available at /docs
  4. ReDoc available at /redoc
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.model_loader import get_model
from src.api.router import router

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ─── App Lifespan ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup; clean up at shutdown."""
    logger.info("=== SentimentAPI starting up ===")
    start = time.perf_counter()
    model = get_model()  # triggers model download/load
    elapsed = time.perf_counter() - start
    logger.info(
        "Model ready in %.2fs → %s on %s (fine-tuned=%s)",
        elapsed,
        model.model_name,
        model.device,
        model.is_fine_tuned,
    )
    yield
    logger.info("=== SentimentAPI shutting down ===")


# ─── App Factory ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="SentimentAPI",
    description=(
        "## Fine-tuned BERT Sentiment Classifier\n\n"
        "Classify text as **POSITIVE**, **NEUTRAL**, or **NEGATIVE** using a "
        "BERT model fine-tuned on the `tweet_eval` sentiment dataset.\n\n"
        "### Quick Start\n"
        "```bash\n"
        'curl -X POST "http://localhost:8000/predict" \\\n'
        '     -H "Content-Type: application/json" \\\n'
        '     -d \'{"text": "I absolutely loved this product!"}\'\n'
        "```\n\n"
        "### Model Info\n"
        "- **Pre-trained shortcut**: `nlptown/bert-base-multilingual-uncased-sentiment` "
        "(5-star → 3-class mapping)\n"
        "- **Fine-tuned model**: `bert-base-uncased` on `tweet_eval/sentiment` "
        "(GPU, fp16, 5 epochs)\n"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request Timing Middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    process_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{process_ms:.2f}"
    return response


# ─── Exception Handler ─────────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error_type": type(exc).__name__},
    )


# ─── Root Endpoint ─────────────────────────────────────────────────────────────
@app.get("/", tags=["System"], summary="Root")
async def root():
    """Welcome message and links to API docs."""
    return {
        "message": "Welcome to SentimentAPI 🎯",
        "docs": "/docs",
        "health": "/health",
        "version": "1.0.0",
    }


# ─── Include Routers ──────────────────────────────────────────────────────────
app.include_router(router)


# ─── Dev Server Entry Point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
