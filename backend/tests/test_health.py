"""
SignBridge AI — Backend Tests: Health & Model API
"""

import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app


@pytest.fixture
def client():
    """Create test client."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_root(client):
    """Test root endpoint returns app info."""
    async with client as ac:
        response = await ac.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "SignBridge AI"
    assert "version" in data


@pytest.mark.asyncio
async def test_health(client):
    """Test health endpoint."""
    async with client as ac:
        response = await ac.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "demo_mode" in data
    assert "device" in data


@pytest.mark.asyncio
async def test_model_info(client):
    """Test model info endpoint."""
    async with client as ac:
        response = await ac.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "labels" in data
    assert "num_classes" in data
    assert "sequence_length" in data
    assert data["num_classes"] > 0


@pytest.mark.asyncio
async def test_predict_empty_sequence(client):
    """Test prediction with empty sequence returns error."""
    async with client as ac:
        response = await ac.post("/predict", json={"sequence": []})
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_predict_valid_sequence(client):
    """Test prediction with valid feature sequence."""
    # Create a mock sequence (30 frames × 258 features)
    import numpy as np
    seq = np.random.randn(30, 258).tolist()

    async with client as ac:
        response = await ac.post("/predict", json={"sequence": seq})
    assert response.status_code == 200
    data = response.json()
    assert "sign" in data
    assert "confidence" in data
    assert 0 <= data["confidence"] <= 1
