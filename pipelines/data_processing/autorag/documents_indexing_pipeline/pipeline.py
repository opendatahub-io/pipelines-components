from typing import Optional

from kfp import dsl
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
    validate_indexing_models,
)

MAX_CPUS = "32"
MAX_MEMORY = "64Gi"
GPU_RESOURCE = "nvidia.com/gpu"

S3_SECRET_ENV_KEYS = {
    "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
    "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
    "AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION",
}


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
    collection_name: str = "",
    embedding_params: Optional[dict] = None,
    foundation_model_id: str = "",
    foundation_model_params: Optional[dict] = None,
    chunking_method: str = "recursive",
    chunk_size: int = 1024,
    chunk_overlap: int = 0,
    batch_size: int = 20,
    ocr_lang: str = "",
    graph_extraction_config: Optional[dict] = None,
    preset: str = "speed",
    db_provider: str = "",
    maas_secret_name: str = "",
    embedding_model_secret_name: str = "",
    generation_model_secret_name: str = "",
    embedding_model_base_url: str = "",
    generation_model_base_url: str = "",
    gpu_acceleration: bool = False,
):
    """Build a production vector index from documents for AutoRAG.

    Discovers documents from object storage, extracts text, and indexes chunks into a
    vector database. Intended for post-optimization deploy when applying an optimized RAG
    pattern's indexing settings to a production corpus.

    Args:
        maas_secret_name: MaaS Secret with MAAS_BASE_URL and MAAS_API_KEY. Leave empty in direct mode.
        embedding_model_secret_name: Direct embedding Secret named by the indexing blueprint.
        generation_model_secret_name: Direct generation Secret named by a Neo4j indexing blueprint.
        embedding_model_base_url: Expected direct embedding endpoint from the blueprint.
        generation_model_base_url: Expected direct generation endpoint for Neo4j graph extraction.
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
            Omit to create a new collection.
        embedding_params: Dict passed to OpenAIEmbeddingParams (default: {}).
        foundation_model_id: Generation model used to rebuild Neo4j graph entities.
            It is supplied by an optimized graph-mode pattern; ignored by non-Neo4j stores.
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
        gpu_acceleration: When True, run Docling text extraction on one NVIDIA GPU
            (the extraction task requests ``nvidia.com/gpu``). Defaults to False.
    """
    validated_inputs = validate_indexing_models(
        maas_secret_name=maas_secret_name,
        embedding_model_secret_name=embedding_model_secret_name,
        generation_model_secret_name=generation_model_secret_name,
        embedding_model_id=embedding_model_id,
        foundation_model_id=foundation_model_id,
        embedding_model_base_url=embedding_model_base_url,
        generation_model_base_url=generation_model_base_url,
        db_provider=db_provider,
        embedding_params=embedding_params,
        foundation_model_params=foundation_model_params,
        graph_extraction_config=graph_extraction_config,
        input_data_keys=input_data_keys,
        input_data_bucket_name=input_data_bucket_name,
        input_data_secret_name=input_data_secret_name,
        preset=preset,
        ocr_lang=ocr_lang,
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

    with dsl.If(gpu_acceleration == True, name="gpu-extraction"):  # noqa: E712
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

    with dsl.Else(name="cpu-extraction"):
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

    for name, value in EXTRACTION_THREAD_LIMITS.items():
        cpu_extraction_task.set_env_variable(name, value)
        gpu_extraction_task.set_env_variable(name, value)

    extracted_text = dsl.OneOf(
        gpu_extraction_task.outputs["extracted_text"], cpu_extraction_task.outputs["extracted_text"]
    )

    def index_documents():
        task = documents_indexing(
            db_provider=db_provider,
            embedding_params=validated_inputs.outputs["embedding_params"],
            embedding_model_id=embedding_model_id,
            foundation_model_id=foundation_model_id,
            foundation_model_params=validated_inputs.outputs["foundation_model_params"],
            extracted_text=extracted_text,
            chunking_method=chunking_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            collection_name=collection_name,
            graph_extraction_config=validated_inputs.outputs["graph_extraction_config"],
            model_connections=validated_inputs.outputs["model_connections"],
            report_context=validated_inputs.outputs["report_context"],
        )
        task.set_caching_options(False)
        task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(MAX_MEMORY)
        use_secret_as_env(task, db_secret_name, SECRET_KEY_TO_ENV, optional=True)
        return task

    with dsl.If(model_mode == "maas", name="indexing-with-maas-model"):
        task = index_documents()
        use_secret_as_env(task, maas_secret_name, MAAS_SECRET_KEYS)
    with dsl.Elif(model_mode == "direct-graph", name="indexing-graph-with-direct-model"):
        task = index_documents()
        mount_direct_model(task, "embedding", embedding_model_secret_name)
        mount_direct_model(task, "generation", generation_model_secret_name)
    with dsl.Else(name="indexing-with-direct-model"):
        task = index_documents()
        mount_direct_model(task, "embedding", embedding_model_secret_name)


if __name__ == "__main__":
    import pathlib

    from kfp.compiler import Compiler

    output_path = pathlib.Path(__file__).with_name("documents_indexing_pipeline.yaml")
    Compiler().compile(pipeline_func=documents_indexing_pipeline, package_path=str(output_path))
    print(f"Pipeline compiled to {output_path}")
