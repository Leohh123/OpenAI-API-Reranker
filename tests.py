from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from server import create_app
from settings import all_models

# Type alias for the async client generator used in tests
ClientManagerType = AsyncGenerator[AsyncClient, None]


# Test with FastAPI app with verbose == True and verbose == False
@pytest.fixture(scope="module", params=[True, False])
def fastapi_app(request: pytest.FixtureRequest):
    app = create_app(request.param)
    return app


# Pytest fixture to specify the async backend for anyio
@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"  # Use asyncio as the async runtime


# Async context manager for creating and managing test clients
@asynccontextmanager
async def client_manager(
    app: FastAPI, base_url="http://test", **kwargs
) -> ClientManagerType:
    # Set testing flag on the app state
    app.state.testing = True

    # Manage ASGI app lifespan (startup/shutdown events)
    async with LifespanManager(app):
        # Create ASGI transport for httpx to communicate with FastAPI app
        transport = ASGITransport(app=app)

        # Create and yield an async HTTP client for testing
        async with AsyncClient(transport=transport, base_url=base_url, **kwargs) as c:
            yield c


# Main test client fixture that uses the client_manager
@pytest.fixture(scope="module")
async def client(fastapi_app: FastAPI) -> ClientManagerType:
    # Create a test client using the FastAPI app fixture
    async with client_manager(fastapi_app) as c:
        yield c


# Create request data for rerank endpoint
def rerank_request_data(
    model: str,
    query: str,
    documents: list[str],
    top_n: int = -1,  # -1 means return all documents
    return_documents: bool = False,  # Whether to include documents in response
):
    return {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_n if top_n >= 0 else len(documents),
        "return_documents": return_documents,
    }


# Test case for the index/root endpoint
@pytest.mark.anyio  # Mark test as async (compatible with anyio)
async def test_index(client: AsyncClient):
    # Make GET request to root endpoint
    r = await client.get("/")

    # Assert response status is 200 OK
    assert r.status_code == 200

    # Assert response contains expected HTML
    assert r.text == "<h1>OpenAI-API-Reranker is working!</h1>"


# Parameterized test for rerank endpoint correctness
# Tests all models defined in all_models
@pytest.mark.anyio
@pytest.mark.parametrize("model", all_models.keys())  # Run test for each model
async def test_rerank_correctness(client: AsyncClient, model: str):
    # Test query about US capital
    query = "What is the capital of the United States?"

    # Test documents - only document at index 3 contains the correct answer
    documents = [
        "Many people mistakenly believe New York City is the U.S. capital due to its global prominence, but it has never held that official title.",
        "Philadelphia served as a temporary capital in the late 18th century, yet it was never designated the permanent political center of the country.",
        "The beautiful city of Boston, rich in revolutionary history, is the capital of Massachusetts but not of the entire United States.",
        "The capital of the United States is Washington, D.C., a federal district established in 1790 specifically to serve as the nation's seat of government.",
        "Some tourists incorrectly assume Los Angeles is the capital because of its cultural influence, but it remains a major metropolis.",
        "The capital is actually located along the Potomac River, chosen as a compromise between northern and southern states long ago.",
        "Chicago, known for its impressive architecture and deep-dish pizza, is a major hub but not America's political capital.",
        "The Supreme Court and Congress both reside in the capital, which is neither a state nor part of any other state.",
        "While important for finance, San Francisco has never functioned as the national capital, despite its significant roles.",
        "One must visit the National Mall to see monuments like the Lincoln Memorial, all situated within the actual capital district.",
    ]

    # Make POST request to rerank endpoint
    r = await client.post(
        "/v1/rerank", json=rerank_request_data(model, query, documents)
    )

    # Assert successful response
    assert r.status_code == 200

    # Parse JSON response
    data = r.json()

    # Verify response structure and content
    assert data["model"] == model  # Response should echo the requested model
    assert len(data["results"]) == len(documents)  # Should return all documents

    # For non-debug models, document at index 3 should be ranked first (most relevant)
    if model != "debug-reranker":
        assert data["results"][0]["index"] == 3

    # Verify scores are in descending order (highest relevance first)
    scores = [result["relevance_score"] for result in data["results"]]
    assert scores == sorted(scores, reverse=True)

    # Verify all original indices (0-9) are present and unique
    indices = [result["index"] for result in data["results"]]
    assert sorted(indices) == list(range(len(documents)))
