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

    Every supported store creates a missing collection on first use (Milvus
    collection, pgvector table, Neo4j vector index), so existence and the
    dense-vector dimension are verified up-front instead.

    Raises
    ------
    CollectionNotFoundError
        If the collection does not exist or its name is invalid.
    CollectionDimensionError
        If the collection dimension does not match the configured embedding model.
    """
    if config.provider_type == "milvus":
        from pymilvus import MilvusClient, MilvusException

        from ai4rag.rag.vector_store.milvus import MilvusVectorStore

        # Reuse the store's connect kwargs so the pre-check honors the same TLS/auth env.
        client = MilvusClient(**MilvusVectorStore._build_connect_kwargs(get_vector_store_config("milvus")))
        try:
            try:
                exists = client.has_collection(collection_name)
                dimension = _collection_dimension(client, collection_name) if exists else None
            except MilvusException as exc:
                if exc.code == 1100:
                    raise CollectionNotFoundError(f"Vector collection '{collection_name}' is not usable: {exc}") from exc
                raise
        finally:
            client.close()
    elif config.provider_type == "pgvector":
        import asyncio
        import ssl

        import asyncpg

        from ai4rag.utils.network import is_local_or_cluster_host

        pg_config = get_vector_store_config("pgvector")
        ssl_context = (
            ssl.create_default_context(cadata=pg_config.ca_cert)
            if pg_config.ca_cert
            else None
            if is_local_or_cluster_host(pg_config.host)
            else ssl.create_default_context()
        )

        async def _probe() -> tuple[bool, int | None]:
            conn = await asyncpg.connect(
                host=pg_config.host,
                port=pg_config.port,
                user=pg_config.user,
                password=pg_config.password,
                database=pg_config.dbname,
                ssl=ssl_context,
            )
            try:
                row = await conn.fetchrow(
                    "SELECT a.atttypmod AS dim FROM pg_attribute a"
                    " JOIN pg_class c ON a.attrelid = c.oid"
                    " WHERE c.relname = $1 AND a.attname = 'embedding'",
                    collection_name,
                    timeout=5,
                )
                return row is not None, row["dim"] if row and row["dim"] > 0 else None
            finally:
                await conn.close()

        exists, dimension = asyncio.run(_probe())
    elif config.provider_type == "neo4j":
        import neo4j as _neo4j

        from ai4rag.rag.vector_store.neo4j import _normalize_custom_ca_uri
        from ai4rag.rag.vector_store.neo4j_utils import _collection_vector_index_name
        from ai4rag.rag.vector_store.utils import materialize_ca_cert

        neo4j_config = get_vector_store_config("neo4j")
        driver_kwargs: dict = {"auth": (neo4j_config.username, neo4j_config.password)}
        if neo4j_config.ca_cert:
            driver_kwargs["encrypted"] = True
            driver_kwargs["trusted_certificates"] = _neo4j.TrustCustomCAs(
                materialize_ca_cert(neo4j_config.ca_cert, prefix="ai4rag-neo4j-cert-")
            )
        driver = _neo4j.GraphDatabase.driver(
            _normalize_custom_ca_uri(neo4j_config.uri) if neo4j_config.ca_cert else neo4j_config.uri,
            **driver_kwargs,
        )
        try:
            with driver.session(database=neo4j_config.database) as session:
                # SHOW VECTOR INDEXES does not expose the index config in current
                # Neo4j releases, so only existence is verified here.
                exists = any(
                    record["name"] == _collection_vector_index_name(collection_name)
                    for record in session.run("SHOW VECTOR INDEXES")
                )
                dimension = None
        finally:
            driver.close()
    else:
        return
    if not exists:
        raise CollectionNotFoundError(f"Vector collection '{collection_name}' does not exist.")
    if dimension is not None and dimension != config.embedding_dimension:
        raise CollectionDimensionError(
            f"Collection '{collection_name}' was indexed with dimension {dimension}; "
            f"the configured embedding model produces {config.embedding_dimension} dimensions."
        )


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
