from typing import NamedTuple, Optional

from kfp import dsl, kubernetes
from kfp.kubernetes import use_secret_as_env
from kfp_components.components.data_processing.autorag.documents_discovery.component import documents_discovery
from kfp_components.components.data_processing.autorag.documents_indexing.component import documents_indexing
from kfp_components.components.data_processing.autorag.text_extraction.component import (
    EXTRACTION_THREAD_LIMITS,
    text_extraction,
)
from kfp_components.components.training.autorag.shared.database_connection import SECRET_KEY_TO_ENV
from kfp_components.components.training.autorag.shared.model_tasks import (
    MAAS_SECRET_KEYS,
    mount_direct_model,
)
from kfp_components.utils.consts import AUTORAG_CUDA_IMAGE, AUTORAG_IMAGE

MAX_CPUS = "32"
MAX_MEMORY = "64Gi"
GPU_RESOURCE = "nvidia.com/gpu"
CUDA_ARCH_AFFINITY = [
    {
        "key": "kubernetes.io/arch",
        "operator": "In",
        "values": ["amd64", "arm64"],
    }
]

S3_SECRET_ENV_KEYS = {
    "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
    "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
    "AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION",
}


@dsl.component(base_image=AUTORAG_IMAGE, install_kfp_package=False)
def validate_indexing_models(
    maas_secret_name: str,
    embedding_model_secret_name: str,
    generation_model_secret_name: str,
    embedding_model_id: str,
    db_provider: str,
    foundation_model_id: Optional[str] = None,
    embedding_params: Optional[dict] = None,
    foundation_model_params: Optional[dict] = None,
    graph_extraction_config: Optional[dict] = None,
    input_data_keys: Optional[list[str]] = None,
    collection_name: Optional[str] = None,
) -> NamedTuple(
    "IndexingInputs",
    [
        ("mode", str),
        ("input_data_keys", list[str]),
        ("embedding_params", dict),
        ("foundation_model_params", dict),
        ("graph_extraction_config", dict),
        ("collection_name", str),
        ("foundation_model_id", str),
    ],
):
    """Validate model selection and resolve concrete inputs for the indexing branches.

    Args:
        maas_secret_name: MaaS Secret name for MaaS indexing.
        embedding_model_secret_name: Secret name for the direct embedding model.
        generation_model_secret_name: Secret name for the direct generation model in Neo4j indexing.
        embedding_model_id: Embedding model ID from the indexing blueprint.
        db_provider: Database provider to resolve using the mounted database Secret.
        foundation_model_id: Generation model ID required for direct Neo4j indexing.
        embedding_params: Embedding model settings from the indexing blueprint.
        foundation_model_params: Generation model settings for Neo4j entity extraction.
        graph_extraction_config: Graph extraction settings for Neo4j indexing.
        input_data_keys: Object key prefixes for documents in the input bucket.
        collection_name: Existing vector store collection to reuse.

    Returns:
        Named tuple with the indexing ``mode`` (``maas``, ``direct``, or ``direct-graph``),
        document prefixes in ``input_data_keys``, model settings in ``embedding_params``
        and ``foundation_model_params``, Neo4j settings in ``graph_extraction_config``,
        the target ``collection_name``, and the ``foundation_model_id`` for graph extraction.
        Omitted inputs are returned as empty lists, dictionaries, or strings of the corresponding type.
    """
    from kfp_components.components.training.autorag.shared.database_connection import normalize_connection
    from kfp_components.components.training.autorag.shared.model_selection import require_text, validate_model_selection

    graph = normalize_connection(db_provider) == "neo4j"
    mode = validate_model_selection(
        maas_secret_name, embedding_model_secret_name, generation_model_secret_name, graph=graph
    )
    require_text("embedding_model_id", embedding_model_id)
    if mode == "direct-graph":
        require_text("foundation_model_id", foundation_model_id)

    return (
        mode,
        input_data_keys or [],
        embedding_params or {},
        foundation_model_params or {},
        graph_extraction_config or {},
        collection_name or "",
        foundation_model_id or "",
    )


@dsl.pipeline(
    name="documents-indexing-pipeline",
    description=(
        "AutoRAG pipeline for building a production vector index from your documents. Powered by ai4rag, "
        "it discovers documents, extracts text, and indexes chunks into a vector database using settings from "
        "an optimized RAG pattern. Delivers a named collection, indexing artifacts, and component status for "
        "Dashboard deploy."
    ),
)
def documents_indexing_pipeline(
    db_secret_name: str,
    embedding_model_id: str,
    input_data_secret_name: str,
    input_data_bucket_name: str,
    input_data_keys: Optional[list[str]] = None,
    collection_name: Optional[str] = None,
    embedding_params: Optional[dict] = None,
    foundation_model_id: Optional[str] = None,
    foundation_model_params: Optional[dict] = None,
    chunking_method: str = "recursive",
    chunk_size: int = 1024,
    chunk_overlap: int = 0,
    batch_size: int = 20,
    ocr_lang: Optional[str] = None,
    graph_extraction_config: Optional[dict] = None,
    preset: str = "speed",
    db_provider: str = "",
    maas_secret_name: str = "",
    embedding_model_secret_name: str = "",
    generation_model_secret_name: str = "",
    gpu_acceleration: bool = False,
):
    """Build a production vector index from documents for AutoRAG.

    Discovers documents from object storage, extracts text, and indexes chunks into a
    vector database. Intended for post-optimization deploy when applying an optimized RAG
    pattern's indexing settings to a production corpus.

    Args:
        maas_secret_name: MaaS Secret with MAAS_BASE_URL and MAAS_API_KEY. Required for MaaS indexing.
            Omit for direct indexing.
        embedding_model_secret_name: Direct embedding Secret with OPENAI_BASE_URL, OPENAI_MODEL,
            and optional OPENAI_API_KEY.
        generation_model_secret_name: Direct generation Secret for Neo4j graph extraction with
            OPENAI_BASE_URL, OPENAI_MODEL, and optional OPENAI_API_KEY.
        db_secret_name: Name of the database configuration secret. Set ``db_provider``
            for DCH or shared PostgreSQL keys. Existing ``MILVUS_*``,
            ``PGVECTOR_*``, and ``NEO4J_*`` secrets remain supported.
        embedding_model_id: Embedding model ID from the blueprint.
        input_data_secret_name: Name of the secret with S3 credentials for input data
            ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT", "AWS_DEFAULT_REGION").
        input_data_bucket_name: Name of the S3 bucket containing input data.
        input_data_keys: Paths to folders with input documents within bucket, 1-10 of them.
            Every one is discovered and merged into a single corpus deduplicated by object key;
            leave empty to use the whole bucket. More than 10 fails the run.
        collection_name: Vector store collection to reuse (aligned with
            ``pattern.json`` ``settings.store_binding.collection_name``).
            Omit or pass an empty string to create a new collection.
        embedding_params: Dict passed to OpenAIEmbeddingParams (default: {}).
        foundation_model_id: Generation model used to rebuild Neo4j graph entities.
            Required for direct Neo4j indexing. An optimized graph-mode pattern supplies it.
            Omit or pass an empty string for vector indexing.
        foundation_model_params: Generation parameters (for example, ``temperature``
            and ``max_completion_tokens``) for Neo4j graph extraction. Supplied by an
            optimized graph-mode pattern; ignored by non-Neo4j stores.
        chunking_method: Chunking method (e.g. "recursive").
        chunk_size: Maximum chunk size in tokens (128--1024).
        chunk_overlap: Token overlap between consecutive chunks (recursive method only).
        batch_size: Number of documents per batch. Defaults to ``20``; ``0`` processes all
            documents in a single batch.
        ocr_lang: Language used to pick the RapidOCR model bundle. Pass ``pattern.json``
            ``settings.generation.language.code`` from the optimization run so indexing
            OCRs the corpus the same way the experiment did. Note that AutoRAG derives
            that code from the benchmark questions, not from the documents themselves,
            so override it when the corpus is in a different language. Chinese selects
            the Chinese bundle; omitting it selects the English bundle, which covers all
            Latin-script languages.
        graph_extraction_config: Neo4j graph-extraction settings from an optimized
            pattern. Ignored by other vector stores.
        preset: Text extraction quality tier from the optimization run. "speed"
            (default) disables table structure parsing; "balanced" enables
            TableFormer table reconstruction. Independent of ``gpu_acceleration``.
        db_provider: DCH provider: postgres (PGVector), milvus, or neo4j. Required
            for DCH and shared PostgreSQL secrets. Omit for legacy prefixed secrets.
        gpu_acceleration: When True, run Docling text extraction on one NVIDIA GPU.
            Defaults to False (CPU extraction).
    """
    validated_inputs = validate_indexing_models(
        maas_secret_name=maas_secret_name,
        embedding_model_secret_name=embedding_model_secret_name,
        generation_model_secret_name=generation_model_secret_name,
        embedding_model_id=embedding_model_id,
        foundation_model_id=foundation_model_id,
        collection_name=collection_name,
        db_provider=db_provider,
        embedding_params=embedding_params,
        foundation_model_params=foundation_model_params,
        graph_extraction_config=graph_extraction_config,
        input_data_keys=input_data_keys,
    )
    validated_inputs.set_caching_options(False)
    validated_inputs.set_cpu_request("0.5").set_memory_request("512Mi").set_cpu_limit("1").set_memory_limit("1Gi")
    use_secret_as_env(validated_inputs, db_secret_name, SECRET_KEY_TO_ENV, optional=True)
    model_mode = validated_inputs.outputs["mode"]

    documents_discovery_task = documents_discovery(
        input_data_bucket_name=input_data_bucket_name,
        input_data_keys=validated_inputs.outputs["input_data_keys"],
        sampling_enabled=False,
    )
    documents_discovery_task.set_caching_options(False)
    documents_discovery_task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
        MAX_MEMORY
    )

    use_secret_as_env(documents_discovery_task, input_data_secret_name, S3_SECRET_ENV_KEYS)

    with dsl.If(gpu_acceleration == False, name="cpu-extraction"):  # noqa: E712
        cpu_extraction_task = text_extraction(
            documents_descriptor=documents_discovery_task.outputs["discovered_documents"],
            preset=preset,
            gpu_acceleration=False,
            ocr_lang=ocr_lang,
        )
        cpu_extraction_task.set_caching_options(False)
        cpu_extraction_task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
            MAX_MEMORY
        )
        use_secret_as_env(cpu_extraction_task, input_data_secret_name, S3_SECRET_ENV_KEYS)

    with dsl.Else(name="gpu-extraction"):
        gpu_extraction_task = text_extraction(
            documents_descriptor=documents_discovery_task.outputs["discovered_documents"],
            preset=preset,
            gpu_acceleration=True,
            ocr_lang=ocr_lang,
        )
        gpu_extraction_task.set_caching_options(False)
        gpu_extraction_task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
            MAX_MEMORY
        )
        use_secret_as_env(gpu_extraction_task, input_data_secret_name, S3_SECRET_ENV_KEYS)
        gpu_extraction_task.set_accelerator_type(GPU_RESOURCE).set_accelerator_limit(1)
        gpu_extraction_task.set_container_image(AUTORAG_CUDA_IMAGE)
        kubernetes.add_node_affinity(gpu_extraction_task, match_expressions=CUDA_ARCH_AFFINITY)

    for task in (gpu_extraction_task, cpu_extraction_task):
        for name, value in EXTRACTION_THREAD_LIMITS.items():
            task.set_env_variable(name, value)

    extracted_text = dsl.OneOf(
        cpu_extraction_task.outputs["extracted_text"], gpu_extraction_task.outputs["extracted_text"]
    )

    def index_documents(**model_inputs):
        task = documents_indexing(
            db_provider=db_provider,
            embedding_params=validated_inputs.outputs["embedding_params"],
            embedding_model_id=embedding_model_id,
            foundation_model_id=validated_inputs.outputs["foundation_model_id"],
            foundation_model_params=validated_inputs.outputs["foundation_model_params"],
            extracted_text=extracted_text,
            chunking_method=chunking_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            collection_name=validated_inputs.outputs["collection_name"],
            graph_extraction_config=validated_inputs.outputs["graph_extraction_config"],
            **model_inputs,
        )
        task.set_caching_options(False)
        task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(MAX_MEMORY)
        use_secret_as_env(task, db_secret_name, SECRET_KEY_TO_ENV, optional=True)
        return task

    with dsl.If(model_mode == "maas", name="indexing-with-maas-model"):
        task = index_documents(maas_secret_name=maas_secret_name)
        use_secret_as_env(task, maas_secret_name, MAAS_SECRET_KEYS)
    with dsl.Elif(model_mode == "direct-graph", name="indexing-graph-with-direct-model"):
        task = index_documents(
            embedding_model_secret_name=embedding_model_secret_name,
            generation_model_secret_name=generation_model_secret_name,
        )
        mount_direct_model(task, "embedding", embedding_model_secret_name)
        mount_direct_model(task, "generation", generation_model_secret_name)
    with dsl.Else(name="indexing-with-direct-model"):
        task = index_documents(embedding_model_secret_name=embedding_model_secret_name)
        mount_direct_model(task, "embedding", embedding_model_secret_name)


if __name__ == "__main__":
    import pathlib

    from kfp.compiler import Compiler

    output_path = pathlib.Path(__file__).with_name("documents_indexing_pipeline.yaml")
    Compiler().compile(pipeline_func=documents_indexing_pipeline, package_path=str(output_path))
    print(f"Pipeline compiled to {output_path}")
