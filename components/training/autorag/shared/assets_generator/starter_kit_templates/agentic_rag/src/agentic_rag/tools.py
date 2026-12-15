from openai import OpenAI

from ai4rag.rag.embedding.openai_model import (
    OpenAIEmbeddingModel,
    OpenAIEmbeddingParams,
)
from ai4rag.rag.retrieval.retriever import Retriever
from ai4rag.rag.vector_store import (
    get_vector_store,
    get_vector_store_config,
)

from .config import AgentConfig


class CollectionNotFoundError(ValueError):
    """The request-selected vector collection does not exist."""


class CollectionDimensionError(ValueError):
    """The request-selected collection was indexed with a different embedding dimension."""


def _collection_dimension(client, collection_name: str) -> int | None:
    """Return the dense-vector dimension of a Milvus collection, if discoverable."""
    description = client.describe_collection(collection_name)
    for field in description.get("fields", []):
        dimension = (field.get("params") or {}).get("dim")
        if isinstance(dimension, int):
            return dimension
    return None


def validate_collection_override(config: AgentConfig, collection_name: str) -> None:
    """Pre-check a request-selected collection before building a retriever for it.

    ``MilvusVectorStore`` creates missing collections on connect, so existence
    and the dense-vector dimension are verified up-front; other providers build
    directly and surface their own provider errors.

    Raises
    ------
    CollectionNotFoundError
        If the collection does not exist.
    CollectionDimensionError
        If the collection dimension does not match the configured embedding model.
    """
    if config.provider_type != "milvus":
        return
    from pymilvus import MilvusClient, MilvusException

    from ai4rag.rag.vector_store.milvus import MilvusVectorStore

    # Reuse the store's connect kwargs so the pre-check honors the same TLS/auth env.
    client = MilvusClient(**MilvusVectorStore._build_connect_kwargs(get_vector_store_config("milvus")))
    try:
        try:
            if not client.has_collection(collection_name):
                raise CollectionNotFoundError(f"Vector collection '{collection_name}' does not exist.")
            dimension = _collection_dimension(client, collection_name)
        except MilvusException as exc:
            # e.g. names the provider rejects outright — no such collection can exist.
            raise CollectionNotFoundError(f"Vector collection '{collection_name}' is not usable: {exc}") from exc
        if dimension is not None and dimension != config.embedding_dimension:
            raise CollectionDimensionError(
                f"Collection '{collection_name}' was indexed with dimension {dimension}; "
                f"the configured embedding model produces {config.embedding_dimension} dimensions."
            )
    finally:
        client.close()


def initialize_retriever(
    client: OpenAI,
    config: AgentConfig,
) -> Retriever:
    """Initialize the ai4rag retriever with the configured embedding model and vector store."""
    if not config.collection_name:
        raise ValueError("Collection name is required in the agent configuration.")
    if not config.embedding_model_id:
        raise ValueError("Embedding model ID is required in the agent configuration.")
    if config.embedding_dimension < 1:
        raise ValueError("Embedding dimension must be positive.")

    embedding_model = OpenAIEmbeddingModel(
        client=client,
        model_id=config.embedding_model_id,
        params=OpenAIEmbeddingParams(
            embedding_dimension=config.embedding_dimension,
            context_length=config.embedding_context_length,
        ),
    )

    vector_store = get_vector_store(
        embedding_model=embedding_model,
        config=get_vector_store_config(config.provider_type),
        collection_name=config.collection_name,
    )

    return Retriever(
        vector_store=vector_store,
        method=config.retrieval_method,
        number_of_chunks=config.number_of_chunks,
        search_mode=config.search_mode,
        ranker_strategy=config.ranker_strategy or None,
        ranker_k=config.ranker_k,
        ranker_alpha=config.ranker_alpha,
        search_kwargs=config.graph_retrieval if config.search_mode == "graph" else None,
    )
