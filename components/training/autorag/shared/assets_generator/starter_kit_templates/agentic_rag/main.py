import asyncio
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from os import getenv
from typing import Any, Literal

import openai
from agentic_rag.agent import create_rag
from agentic_rag.config import AgentConfig
from agentic_rag.tools import CollectionDimensionError, CollectionNotFoundError, validate_collection_override
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
RAG = None
CONFIG: AgentConfig | None = None
DEFAULT_APP_PORT = 8000

# Bounded LRU of per-collection RAG instances; the vector-store client is opened
# eagerly, so each request-selected collection gets at most one live instance.
_POOL_LIMIT = 8
_COLLECTION_POOL: OrderedDict[str, Any] = OrderedDict()
_POOL_LOCK = threading.Lock()

_MAX_INVOKE_ATTEMPTS = 3
_GRACEFUL_ERROR_MESSAGE = "I was unable to process this request due to repeated internal errors."
_RETRYABLE_EXCEPTIONS = (
    openai.InternalServerError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
)


class ResponseInputMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = Field(..., examples=["user", "assistant", "system"])
    content: str


class ResponseTool(BaseModel):
    type: str = Field(..., examples=["file_search"])
    vector_store_ids: list[str] | None = None


class ResponsesRequest(BaseModel):
    input: str | list[ResponseInputMessage]
    model: str | None = None
    instructions: str | None = None
    stream: bool = False
    tools: list[ResponseTool] | None = None
    tool_choice: str | dict[str, str] | None = None


class ResponseOutputText(BaseModel):
    type: str = "output_text"
    text: str
    annotations: list[dict[str, str]] = Field(default_factory=list)


class ResponseMessage(BaseModel):
    id: str
    type: str = "message"
    status: str = "completed"
    role: str = "assistant"
    content: list[ResponseOutputText]


class ResponsesResponse(BaseModel):
    id: str
    object: Literal["response"] = "response"
    created_at: int
    model: str
    status: str = "completed"
    output: list[ResponseMessage]
    output_text: str
    usage: dict | None = None


class HealthResponse(BaseModel):
    status: str
    agent_initialized: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global RAG, CONFIG
    config = AgentConfig.from_env()
    RAG = create_rag(config=config)
    CONFIG = config
    app.state.rag = RAG
    app.state.model_mode = config.model_mode
    yield
    for pooled_rag in _COLLECTION_POOL.values():
        _close_rag(pooled_rag)
    _COLLECTION_POOL.clear()
    RAG = None
    CONFIG = None
    app.state.rag = None


app = FastAPI(
    title="Agentic RAG API",
    description=("FastAPI service for Agentic RAG Agent with OpenAI-compatible Responses API."),
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Health", "description": "Service health monitoring"},
        {"name": "Responses", "description": "Responses API operations"},
    ],
)


def _make_response_id() -> str:
    return f"resp-{uuid.uuid4().hex[:12]}"


def _select_collection(request: ResponsesRequest) -> str | None:
    """Resolve the per-request collection from Responses API ``tools`` (file_search).

    Returns ``None`` for the configured default collection.
    """
    vector_store_ids: list[str] = []
    if request.tools is not None:
        for tool in request.tools:
            if tool.type != "file_search":
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported tool type '{tool.type}'. Only 'file_search' is supported.",
                )
        vector_store_ids = [name.strip() for tool in request.tools for name in (tool.vector_store_ids or [])]
        if any(not name for name in vector_store_ids):
            raise HTTPException(status_code=400, detail="vector_store_ids entries must be non-empty collection names.")
        if len(set(vector_store_ids)) > 1:
            raise HTTPException(
                status_code=400,
                detail="Multiple vector_store_ids are not supported; provide exactly one collection.",
            )
    if request.tool_choice is not None and request.tool_choice not in ("auto", {"type": "file_search"}):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported tool_choice '{request.tool_choice}'. Only 'auto' and the file_search tool are supported.",
        )
    if vector_store_ids:
        return vector_store_ids[0]
    return None


def _close_rag(rag: Any) -> None:
    """Best-effort release of a pooled RAG instance's vector store client."""
    store = getattr(getattr(rag, "retriever", None), "_vector_store", None)
    close = getattr(store, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pylint: disable=broad-except
            logger.warning("Failed to close a pooled vector store client.", exc_info=True)


def _rag_for(collection: str | None) -> Any:
    """Return the RAG instance serving ``collection``, building and caching per-collection overrides.

    Evicted instances are closed; a request that still holds one may fail and retry —
    acceptable given the pool limit and short request lifetimes.
    """
    if collection is None or collection == CONFIG.collection_name:
        return RAG
    with _POOL_LOCK:
        rag = _COLLECTION_POOL.get(collection)
        if rag is None:
            validate_collection_override(CONFIG, collection)
            rag = create_rag(config=replace(CONFIG, collection_name=collection))
            _COLLECTION_POOL[collection] = rag
            logger.info("Created retriever for collection '%s'.", collection)
        else:
            _COLLECTION_POOL.move_to_end(collection)
        while len(_COLLECTION_POOL) > _POOL_LIMIT:
            _name, evicted = _COLLECTION_POOL.popitem(last=False)
            _close_rag(evicted)
    return rag


async def _invoke_with_retry(messages: list[dict[str, str]], rag: Any | None = None) -> dict[str, Any]:
    if RAG is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    rag = rag or RAG

    last_exception: Exception = RuntimeError("no invocation attempts were made")
    for attempt in range(1, _MAX_INVOKE_ATTEMPTS + 1):
        try:
            choices = await asyncio.to_thread(rag.chat, messages)
            return {"content": choices[0].message.content or "", "context": []}
        except _RETRYABLE_EXCEPTIONS as exc:
            last_exception = exc
            if attempt < _MAX_INVOKE_ATTEMPTS:
                logger.warning(
                    "RAG invocation failed (attempt %d/%d): %s",
                    attempt,
                    _MAX_INVOKE_ATTEMPTS,
                    type(exc).__name__,
                )
                await asyncio.sleep(0.5 * attempt)

    raise last_exception


@app.post(
    "/v1/responses",
    response_model=ResponsesResponse,
    summary="Create a model response",
    tags=["Responses"],
)
async def responses(request: ResponsesRequest):
    if RAG is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    if app.state.model_mode == "direct" and request.model is not None and request.model != RAG.foundation_model.model_id:
        raise HTTPException(status_code=400, detail="The requested model does not match the configured direct model.")
    if isinstance(request.input, str):
        messages = [{"role": "user", "content": request.input}]
    else:
        messages = [message.model_dump() for message in request.input]
    if request.instructions:
        messages.insert(0, {"role": "system", "content": request.instructions})
    model_id = request.model or RAG.foundation_model.model_id

    collection = _select_collection(request)
    try:
        rag = await asyncio.to_thread(_rag_for, collection)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CollectionDimensionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = await _invoke_with_retry(messages, rag)
    except _RETRYABLE_EXCEPTIONS as exc:
        logger.error("RAG invocation failed: %s", type(exc).__name__)
        result = {"content": _GRACEFUL_ERROR_MESSAGE, "context": []}
    except Exception as exc:
        if app.state.model_mode == "direct":
            logger.error("Direct RAG invocation failed: %s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Direct RAG inference failed.") from None
        raise HTTPException(status_code=500, detail=f"Error processing request: {exc}") from exc

    response_id = _make_response_id()
    if request.stream:
        return _stream_response(response_id, model_id, result["content"])

    annotations = [
        {
            "type": "file_citation",
            "file_id": str(item.get("document_key", "")),
            "quote": str(item.get("text", "")),
        }
        for item in result["context"]
        if isinstance(item, dict)
    ]
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "model": model_id,
        "status": "completed",
        "output": [
            {
                "id": f"msg-{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": result["content"], "annotations": annotations}],
            }
        ],
        "output_text": result["content"],
        "context": result["context"],
        "usage": None,
    }


def _stream_response(response_id: str, model_id: str, content: str) -> StreamingResponse:

    async def event_generator() -> AsyncIterator[str]:
        data = {
            "type": "response.output_text.delta",
            "response_id": response_id,
            "delta": content,
        }
        yield f"data: {json.dumps(data)}\n\n"
        yield f"data: {json.dumps({'type': 'response.completed', 'response': {'id': response_id, 'object': 'response', 'model': model_id, 'status': 'completed'}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health", response_model=HealthResponse, summary="Health check", tags=["Health"])
async def health():
    initialized = RAG is not None
    body = {
        "status": "healthy" if initialized else "not_ready",
        "agent_initialized": initialized,
    }
    if not initialized:
        return JSONResponse(status_code=503, content=body)
    return body


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(getenv("PORT", str(DEFAULT_APP_PORT))))
