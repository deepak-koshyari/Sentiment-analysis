"""
Integration tests for the SentimentAPI endpoints.
Uses httpx.AsyncClient with FastAPI's ASGI transport (no live server needed).

Run:
    pytest tests/test_api.py -v
"""
from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from src.api.main import app


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="session")
async def client():
    """Shared async HTTP client for the test session."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


# ─── Health Endpoint ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_returns_ok(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_name" in data
    assert "device" in data
    assert isinstance(data["is_fine_tuned"], bool)


# ─── Root Endpoint ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_root_endpoint(client: AsyncClient):
    response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "SentimentAPI" in data["message"]


# ─── Single Prediction ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("text,expected_label", [
    ("I absolutely love this! It is the best thing ever.", "POSITIVE"),
    ("This is terrible. I hate it. Worst experience ever.", "NEGATIVE"),
])
async def test_predict_obvious_sentiment(client: AsyncClient, text: str, expected_label: str):
    response = await client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == expected_label
    assert 0.0 <= data["score"] <= 1.0
    assert "all_scores" in data
    assert set(data["all_scores"].keys()) == {"NEGATIVE", "NEUTRAL", "POSITIVE"}


@pytest.mark.asyncio
async def test_predict_response_structure(client: AsyncClient):
    response = await client.post("/predict", json={"text": "This is a test sentence."})
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "score" in data
    assert "all_scores" in data
    assert data["label"] in {"POSITIVE", "NEUTRAL", "NEGATIVE"}
    # Scores should sum to approximately 1.0
    total = sum(data["all_scores"].values())
    assert abs(total - 1.0) < 0.01


@pytest.mark.asyncio
async def test_predict_empty_text_fails(client: AsyncClient):
    response = await client.post("/predict", json={"text": ""})
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_predict_text_preview(client: AsyncClient):
    long_text = "A" * 200
    response = await client.post("/predict", json={"text": long_text})
    assert response.status_code == 200
    data = response.json()
    assert len(data["text_preview"]) <= 83  # 80 chars + "..."


# ─── Batch Prediction ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_batch_predict_multiple_texts(client: AsyncClient):
    texts = [
        "I love this product!",
        "This is okay, nothing special.",
        "Absolutely terrible experience.",
    ]
    response = await client.post("/predict/batch", json={"texts": texts})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    assert len(data["results"]) == 3
    for result in data["results"]:
        assert result["label"] in {"POSITIVE", "NEUTRAL", "NEGATIVE"}


@pytest.mark.asyncio
async def test_batch_predict_empty_list_fails(client: AsyncClient):
    response = await client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_batch_predict_single_item(client: AsyncClient):
    response = await client.post("/predict/batch", json={"texts": ["Great!"]})
    assert response.status_code == 200
    assert response.json()["total"] == 1


# ─── Response Time ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_predict_has_timing_header(client: AsyncClient):
    response = await client.post("/predict", json={"text": "Fast inference test."})
    assert "X-Process-Time-Ms" in response.headers
