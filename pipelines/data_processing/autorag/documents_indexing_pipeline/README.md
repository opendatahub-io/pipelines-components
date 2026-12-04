# Documents Indexing Pipeline ✨

## Overview 🧾

Build a production vector index from documents for AutoRAG.

Discovers documents from object storage, extracts text, and indexes chunks into a vector database. Intended for post-optimization deploy when applying an optimized RAG pattern's indexing settings to a production corpus.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `db_secret_name` | `str` | `None` | Name of the database configuration secret. Set ``db_provider`` for DCH or shared PostgreSQL keys. Existing ``MILVUS_*``, ``PGVECTOR_*``, and ``NEO4J_*`` secrets remain supported. |
| `embedding_model_id` | `str` | `None` | Embedding model ID from the blueprint. |
| `input_data_secret_name` | `str` | `None` | Name of the secret with S3 credentials for input data ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT", "AWS_DEFAULT_REGION"). |
| `input_data_bucket_name` | `str` | `None` | Name of the S3 bucket containing input data. |
| `input_data_keys` | `Optional[list[str]]` | `None` | Paths to folders with input documents within bucket, 1-10 of them. Every one is discovered and merged into a single corpus deduplicated by object key; leave empty to use the whole bucket. More than 10 fails the run. |
| `collection_name` | `str` | `""` | Vector store collection to reuse (aligned with ``pattern.json`` ``settings.store_binding.collection_name``). Omit to create a new collection. |
| `embedding_params` | `Optional[dict]` | `None` | Dict passed to OpenAIEmbeddingParams (default: {}). |
| `foundation_model_id` | `str` | `""` | Generation model used to rebuild Neo4j graph entities. It is supplied by an optimized graph-mode pattern; ignored by non-Neo4j stores. |
| `foundation_model_params` | `Optional[dict]` | `None` | Generation parameters (for example, ``temperature`` and ``max_completion_tokens``) for Neo4j graph extraction. Supplied by an optimized graph-mode pattern; ignored by non-Neo4j stores. |
| `chunking_method` | `str` | `recursive` | Chunking method (e.g. "recursive"). |
| `chunk_size` | `int` | `1024` | Maximum chunk size in tokens (128--1024). |
| `chunk_overlap` | `int` | `0` | Token overlap between consecutive chunks (recursive method only). |
| `batch_size` | `int` | `20` | Number of documents per batch. Defaults to ``20``; ``0`` processes all documents in a single batch. |
| `ocr_lang` | `str` | `""` | Language used to pick the RapidOCR model bundle. Pass ``pattern.json`` ``settings.generation.language.code`` from the optimization run so indexing OCRs the corpus the same way the experiment did. Note that AutoRAG derives that code from the benchmark questions, not from the documents themselves, so override it when the corpus is in a different language. Chinese selects the Chinese bundle; omitting it selects the English bundle, which covers all Latin-script languages. |
| `graph_extraction_config` | `Optional[dict]` | `None` | Neo4j graph-extraction settings from an optimized pattern. Ignored by other vector stores. |
| `preset` | `str` | `speed` | Text extraction quality tier from the optimization run. "speed" (default) disables table structure parsing; "balanced" enables TableFormer table reconstruction. Independent of ``gpu_acceleration``. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. Required for DCH and shared PostgreSQL secrets. Omit for legacy prefixed secrets. |
| `maas_secret_name` | `str` | `""` | MaaS Secret with MAAS_BASE_URL and MAAS_API_KEY. Leave empty in direct mode. |
| `embedding_model_secret_name` | `str` | `""` | Direct embedding Secret named by the indexing blueprint. |
| `generation_model_secret_name` | `str` | `""` | Direct generation Secret named by a Neo4j indexing blueprint. |
| `embedding_model_base_url` | `str` | `""` | Expected direct embedding endpoint from the blueprint. |
| `generation_model_base_url` | `str` | `""` | Expected direct generation endpoint for Neo4j graph extraction. |
| `gpu_acceleration` | `bool` | `False` | When True, run Docling text extraction on one NVIDIA GPU (the extraction task requests ``nvidia.com/gpu``). Defaults to False. |

## Metadata 🗂️

- **Name**: documents-indexing-pipeline
- **Stability**: stable
- **Managed**: Yes
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
  - External Services:
    - Name: boto3, Version: >=1.42.34
    - Name: ai4rag, Version: ~=0.27.0
    - Name: RHOAI Connections API, Version: >=1.0.0
    - Name: MaaS, Version: >=1.0.0
    - Name: Milvus, Version: >=2.0.0
    - Name: PGVector, Version: >=0.5.0
- **Tags**:
  - data_processing
  - text_extraction
  - documents_discovery
  - data_indexing
  - autorag
- **Last Verified**: 2026-11-30 00:00:00+00:00
- **Owners**:
  - No Parent Owners: Yes
  - Approvers:
    - LukaszCmielowski
    - Mateusz-Switala
    - jakub-walaszczyk
  - Reviewers:
    - LukaszCmielowski
    - Wojciech-Rebisz
    - Mateusz-Switala

<!-- custom-content -->

## Text extraction resources

| Mode | CPU request | Host memory request | GPU request |
| --- | --- | --- | --- |
| CPU (default) | 2 CPUs | 8 GiB | 0 |
| GPU (`gpu_acceleration=true`) | 2 CPUs | 8 GiB | 1 `nvidia.com/gpu` |

Both modes have limits of 32 CPUs and 64 GiB of host memory. GPU memory depends
on the NVIDIA device assigned to the pod.

## DCH and shared database connections

Set `db_provider` to `postgres`, `milvus`, or `neo4j` alongside `db_secret_name`.
See the [connection contract and property mapping](../../../../components/training/autorag/shared/README.md).

## Model connections

The shared ADR covers the direct Secret format and deployment handoff.
[ODH-ADR-0008](https://github.com/LukaszCmielowski/architecture-decision-records/blob/autox_3.7_refresh/architecture-decision-records/autorag/ODH-ADR-0008-openai-compatible-model-support.md)
