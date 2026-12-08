# Documents Indexing ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Chunk, embed, and index extracted documents into a vector store.

Reads DoclingDocument JSON files from the *extracted_text* artifact, splits them into chunks, computes embeddings via MaaS or a direct OpenAI-compatible model, and inserts the resulting vectors into the configured vector store. Documents are processed in batches to bound memory consumption.

The ``db_provider`` input selects the backend for DCH and shared PostgreSQL secrets. Omitting it preserves inference from legacy ``MILVUS_*``, ``PGVECTOR_*``, or ``NEO4J_*`` secret keys.

Individual document failures (corrupt JSON, chunking errors) are recorded in the indexing report and skipped — they do not abort the pipeline. Systemic failures (MaaS API unreachable, vector database unreachable, embedding model errors) propagate normally.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `embedding_model_id` | `str` | `None` | Embedding model ID from the indexing blueprint. |
| `extracted_text` | `dsl.Input[dsl.Artifact]` | `None` | Input artifact (directory) containing DoclingDocument JSON files from text extraction.  Searched recursively, since extraction preserves the nested source key of each document. |
| `indexing_report` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact containing ``indexing_report.json`` with per-document indexing status and pipeline settings. |
| `indexing_report_html` | `dsl.Output[dsl.HTML]` | `None` | Output HTML artifact containing a styled rendering of the indexing results (summary stats, settings, per-document table). |
| `embedding_params` | `Optional[dict]` | `None` | Optional parameters forwarded to :class:`OpenAIEmbeddingParams` (e.g. ``embedding_dimension``, ``context_length``). |
| `foundation_model_id` | `Optional[str]` | `None` | Optional generation model ID used to extract entities when indexing into Neo4j. Set this from a graph-mode optimized pattern to reproduce its knowledge graph; ignored by other vector stores. |
| `foundation_model_params` | `Optional[dict]` | `None` | Optional generation parameters (for example, ``temperature`` and ``max_completion_tokens``) used with ``foundation_model_id`` for Neo4j entity extraction. Set this from a graph-mode optimized pattern to reproduce its knowledge graph; ignored by other vector stores. |
| `chunking_method` | `str` | `recursive` | Chunking strategy: ``"recursive"`` (LangChain) or ``"hybrid"`` (Docling structure-aware). |
| `chunk_size` | `int` | `1024` | Maximum chunk size in tokens (128--1024). |
| `chunk_overlap` | `int` | `0` | Token overlap between consecutive chunks (recursive method only). |
| `batch_size` | `int` | `20` | Number of documents loaded and processed per batch. Controls peak memory usage, not API payload sizes. Defaults to ``20``; ``0`` processes all documents in a single batch. |
| `collection_name` | `Optional[str]` | `None` | Vector store collection to reuse (matches ``pattern.json`` ``settings.store_binding.collection_name``). Omit to create a new collection. |
| `graph_extraction_config` | `Optional[dict]` | `None` | Neo4j graph-extraction settings from an optimized pattern. Requires ``foundation_model_id`` when indexing into Neo4j; ignored by other vector stores. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. Omit only for legacy provider-prefixed secrets. |
| `maas_secret_name` | `str` | `""` | MaaS Secret reference recorded in the report. Standalone MaaS callers can omit it when ``MAAS_BASE_URL`` and ``MAAS_API_KEY`` are already mounted. |
| `embedding_model_secret_name` | `str` | `""` | Secret reference for the direct embedding model. Required for direct indexing. Mount its ``OPENAI_BASE_URL``, ``OPENAI_MODEL``, and optional ``OPENAI_API_KEY`` with the ``EMBEDDING_`` prefix. |
| `generation_model_secret_name` | `str` | `""` | Secret reference for the direct generation model. Required for direct Neo4j indexing. Mount the same keys with the ``GENERATION_`` prefix. Omit for Milvus and PGVector. |

## Usage Examples 🧪

```python
"""Example pipelines demonstrating usage of documents_indexing."""

from kfp import dsl
from kfp_components.components.data_processing.autorag.documents_indexing import documents_indexing


@dsl.pipeline(name="documents-indexing-example")
def example_pipeline(
    embedding_model_id: str = "all-MiniLM-L6-v2",
    collection_name: str = "",
    chunking_method: str = "recursive",
    chunk_size: int = 1024,
    chunk_overlap: int = 0,
    batch_size: int = 20,
):
    """Example pipeline using documents_indexing.

    Args:
        embedding_model_id: ID of the embedding model.
        collection_name: Vector store collection to reuse (empty creates a new one).
        chunking_method: Method for text chunking.
        chunk_size: Size of each text chunk.
        chunk_overlap: Overlap between chunks.
        batch_size: Number of documents per batch.
    """
    extracted_text = dsl.importer(
        artifact_uri="gs://placeholder/extracted_text",
        artifact_class=dsl.Artifact,
    )
    documents_indexing(
        embedding_model_id=embedding_model_id,
        extracted_text=extracted_text.output,
        collection_name=collection_name,
        chunking_method=chunking_method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
    )

```

## Metadata 🗂️

- **Name**: documents_indexing
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
  - External Services:
    - Name: RHOAI Connections API, Version: >=1.0.0
    - Name: ai4rag, Version: ~=0.27.0
    - Name: MaaS, Version: >=1.0.0
    - Name: Milvus, Version: >=2.0.0
    - Name: PGVector, Version: >=0.5.0
- **Tags**:
  - data-indexing
  - autorag
- **Last Verified**: 2026-11-30 00:00:00+00:00
- **Owners**:
  - No Parent Owners: Yes
  - Approvers:
    - LukaszCmielowski
    - Mateusz-Switala
    - jakub-walaszczyk
  - Reviewers:
    - jakub-walaszczyk
    - Wojciech-Rebisz
    - Mateusz-Switala
