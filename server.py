import gc
import json
import logging
import sys
from typing import Awaitable, Callable

import torch
import typer
import uvicorn
from colorama import Back, Fore, Style
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from starlette.middleware.base import BaseHTTPMiddleware

from schemas import RerankRequest, RerankResponse
from settings import all_models


class _ColorFormatter(logging.Formatter):
    LEVEL_COLORS = {
        logging.DEBUG: Back.BLUE + Fore.WHITE,
        logging.INFO: Back.GREEN + Fore.WHITE,
        logging.WARNING: Back.YELLOW + Fore.WHITE,
        logging.ERROR: Back.RED + Fore.WHITE,
        logging.CRITICAL: Back.MAGENTA + Fore.WHITE,
    }

    LEVEL_NAMES = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        logging.WARNING: "WARN",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }

    def format(self, record):
        level_color = self.LEVEL_COLORS.get(record.levelno, "")

        level_name = self.LEVEL_NAMES.get(record.levelno, "INFO")
        colored_level = (
            f"{level_color} [{level_name} - %(name)s] "
            f"{Back.WHITE + Fore.BLACK} %(asctime)s {Style.RESET_ALL}"
        )

        formatter = logging.Formatter(
            f"{colored_level} %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        return formatter.format(record)


def setup_logger(name="openai-api-reranker", level=logging.DEBUG):
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(_ColorFormatter())

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger


logger = setup_logger()


async def log_request_and_response(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """
    Middleware: Print the raw request content and JSON response content to the console
    """
    # Read and record raw request data
    raw_body = await request.body()
    raw_body_str = raw_body.decode("utf-8") if raw_body else ""

    logger.debug(
        "\n========== New Request Received ==========\n"
        f"Request Method: {request.method}\n"
        f"Request Path: {request.url.path}\n"
        f"Query Parameters: {dict(request.query_params)}\n"
        f"Request Headers: {dict(request.headers)}\n"
        f"Raw Request Body: {raw_body_str}\n"
        "==========================================\n"
    )

    # Must reconstruct the request body, otherwise it cannot be read later
    async def receive():
        return {"type": "http.request", "body": raw_body}

    request._receive = receive

    # Continue processing the request and get the response
    response = await call_next(request)

    # Read and record the response content
    response_body = b""
    if hasattr(response, "body_iterator"):
        async for chunk in response.body_iterator:  # type: ignore
            response_body += chunk
    else:
        return response

    # Parse the response body as JSON (if possible)
    try:
        response_json = response_body.decode("utf-8")
        if response_json:
            # Attempt to format JSON
            try:
                parsed_json = json.loads(response_json)
                formatted_json = json.dumps(parsed_json, indent=2, ensure_ascii=False)
                response_content = formatted_json
            except json.JSONDecodeError:
                response_content = response_json
        else:
            response_content = "[Empty Response Body]"
    except Exception as e:
        response_content = f"[Failed to decode response body: {str(e)}]"

    logger.debug(
        "\n========== Response Returned ==========\n"
        f"Status Code: {response.status_code}\n"
        f"Response Headers: {dict(response.headers)}\n"
        f"Response Content: {response_content}\n"
        "=======================================\n"
    )

    # Rebuild the response (because body_iterator has been consumed)
    return Response(
        content=response_body,
        status_code=response.status_code,
        headers=dict(response.headers),
        media_type=response.media_type,
    )


router = APIRouter()

# One model at a time
loaded_model_name = None
loaded_model = None


@router.post("/v1/rerank", response_model=RerankResponse)
async def rerank_endpoint(request: RerankRequest):
    global loaded_model_name, loaded_model
    try:
        # Load model
        if loaded_model_name != request.model:

            if request.model not in all_models:
                raise ValueError(f"Invalid model name: {request.model}")

            logger.info(f"Loading model: {request.model}")
            loaded_model_name = request.model
            loaded_model = None  # Free GPU memory first
            gc.collect()
            torch.cuda.empty_cache()
            loaded_model = all_models[request.model]()

        assert loaded_model is not None
        indexed_scores = loaded_model.get_sorted_indexed_scores(
            request.query, request.documents
        )

        # Determine the number of documents to return
        top_n = request.top_n if request.top_n is not None else len(request.documents)
        top_n = min(top_n, len(request.documents))

        # Prepare results
        results = []
        for original_index, score in indexed_scores[:top_n]:
            result_item = {
                "index": original_index,
                "relevance_score": round(float(score), 8),
            }

            if request.return_documents:
                result_item["document"] = {"text": request.documents[original_index]}

            results.append(result_item)

        # Calculate total tokens (simulated)
        total_tokens = sum(len(doc.split()) for doc in request.documents) + len(
            request.query.split()
        )

        response = {
            "model": request.model,
            "object": "list",
            "usage": {"total_tokens": total_tokens},
            "results": results,
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranking error: {str(e)}")


@router.get("/")
async def index_endpoint(request: Request):
    return HTMLResponse("<h1>OpenAI-API-Reranker is working!</h1>")


def create_app(verbose: bool) -> FastAPI:
    app = FastAPI(title="OpenAI-API-Reranker Server")
    app.include_router(router)

    # Enable verbose mode
    if verbose:
        app.add_middleware(BaseHTTPMiddleware, dispatch=log_request_and_response)

    return app


typer_app = typer.Typer()


@typer_app.command()
def main(
    port: int = typer.Option(
        8914,
        "-p",
        "--port",
        help="Port number for the reranker server to listen on",
        show_default=True,
    ),
    verbose: bool = typer.Option(
        False,
        "-v",
        "--verbose",
        help="Enable verbose mode to display detailed request/response content",
        show_default=True,
    ),
):
    # Create FastAPI Application
    app = create_app(verbose)

    # Start the server, listening on 0.0.0.0:port
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    typer_app()
