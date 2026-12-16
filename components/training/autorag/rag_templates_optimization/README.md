# Rag Templates Optimization ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

RAG Templates Optimization component.

Runs search-space construction, evaluator setup, and the optimization experiment directly against ``ai4rag`` primitives (``AI4RAGSearchSpace``, ``AI4RAGExperiment``, and the ``ragas``/``unitxt`` evaluators), since ``ai4rag`` no longer ships a single orchestration entry point for this flow.

Generated indexing specs forward ``settings.generation.language.code`` as ``ocr_lang`` so production extraction uses the optimization run's OCR language.

Generated ``pattern.json`` indexing specs include ``gpu_acceleration`` and list it in ``overrides_allowed``. Use them with an indexing pipeline version whose signature supports ``gpu_acceleration``; older compiled pipelines and strict validators do not recognize the field.

Each ``pattern.json`` includes a top-level integer ``rank`` (1 = best), also included in artifact metadata. Ranking uses the emitted optimization mean before HTML formatting, which may already be rounded to four decimal places.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `extracted_text` | `dsl.InputPath(dsl.Artifact)` | `None` | Path to extracted text documents. |
| `test_data` | `dsl.InputPath(dsl.Artifact)` | `None` | Path to benchmark test data JSON. |
| `search_space_mps_report` | `dsl.InputPath(dsl.Artifact)` | `None` | Path to the JSON search space report. |
| `rag_patterns` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact for generated RAG patterns. |
| `test_data_key` | `str` | `None` | Path to benchmark JSON in object storage. |
| `db_secret_name` | `str` | `None` | Name of the K8s secret holding the database configuration. Set ``db_provider`` for DCH or shared PostgreSQL keys; legacy ``MILVUS_*``, ``PGVECTOR_*``, and ``NEO4J_*`` keys remain supported. Propagated into each generated ``pattern.json`` indexing spec. |
| `input_data_secret_name` | `str` | `None` | Name of the K8s secret with S3 credentials for input data. |
| `input_data_bucket_name` | `str` | `None` | S3 bucket containing input documents. |
| `leaderboard` | `dsl.Output[dsl.HTML]` | `None` | Output HTML artifact; the leaderboard table is written to leaderboard_html.path (single file). |
| `starter_kit` | `dsl.Output[dsl.Artifact]` | `None` | Output ZIP artifact containing the generated starter kit for the best-performing RAG pattern. |
| `optimization_settings` | `Optional[dict]` | `None` | Additional experiment settings. The ``max_number_of_rag_patterns`` setting (4-10, default 5) limits optimization iterations and published patterns. |
| `input_data_keys` | `Optional[list[str]]` | `None` | Paths to documents dirs within bucket, 1-10 of them. The full list is propagated both to the generated indexing notebook and to the indexing pipeline blueprint, so either route reingests the same corpus. |
| `component_status` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact containing stage-level progress tracking. |
| `preset` | `str` | `speed` | Pipeline quality tier. "speed" (default) uses 10 benchmark query threads. "balanced" uses 4 threads (reduced due to larger per-request context). |
| `pipeline_name` | `str` | `""` | Pipeline identifier, logged to MLflow as a param and tag. |
| `run_id` | `str` | `""` | KFP run ID (``dsl.PIPELINE_JOB_ID_PLACEHOLDER``), logged to MLflow. |
| `run_name` | `str` | `""` | KFP run name (``dsl.PIPELINE_JOB_NAME_PLACEHOLDER``). Logged to MLflow, and used to name the fallback experiment/run when the platform supplies no parent run. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. Omit only for legacy provider-prefixed secrets. |
| `maas_secret_name` | `str` | `""` | Name of the K8s secret with MaaS inference credentials ("MAAS_BASE_URL", "MAAS_API_KEY"). Propagated into each generated ``pattern.json`` indexing spec for downstream deployment. |
| `model_bindings` | `dsl.InputPath(dsl.Artifact)` | `None` | Endpoint URLs, Secret names, and candidate model IDs recorded by search-space preparation. Direct runs compare the mounted models against this artifact before restoring the search space. |
| `embedding_model_secret_name` | `str` | `""` | Direct embedding Secret selected for the run. |
| `generation_model_secret_name` | `str` | `""` | Direct generation Secret selected for the run. |
| `gpu_acceleration` | `bool` | `False` | Whether optimization used GPU extraction. Saved as the default in each generated ``pattern.json`` indexing pipeline spec. |

## Usage Examples 🧪

```python
"""Example pipelines demonstrating usage of rag_templates_optimization."""

from kfp import dsl
from kfp_components.components.training.autorag.rag_templates_optimization import (
    rag_templates_optimization,
)


@dsl.pipeline(name="rag-templates-optimization-example")
def example_pipeline(
    test_data_key: str = "questions",
    maas_secret_name: str = "maas-connection",
    db_secret_name: str = "vector-db-connection",
    input_data_secret_name: str = "s3-input-connection",
    input_data_bucket_name: str = "my-bucket",
    input_data_keys: list[str] = [],
):
    """Example pipeline using rag_templates_optimization.

    Args:
        test_data_key: Key for the test data.
        maas_secret_name: Name of the K8s secret with MaaS inference credentials.
        db_secret_name: Name of the K8s secret with the vector database
            configuration (MILVUS_* selects Milvus, PGVECTOR_* selects PGVector,
            NEO4J_* selects Neo4j).
        input_data_secret_name: Name of the K8s secret with S3 credentials.
        input_data_bucket_name: S3 bucket containing input documents.
        input_data_keys: Up to ten input path prefixes. They are all propagated to
            the indexing pipeline and generated notebook.
    """
    extracted_text = dsl.importer(
        artifact_uri="gs://placeholder/extracted_text",
        artifact_class=dsl.Artifact,
    )
    test_data = dsl.importer(
        artifact_uri="gs://placeholder/test_data",
        artifact_class=dsl.Artifact,
    )
    search_space_mps_report = dsl.importer(
        artifact_uri="gs://placeholder/search_space_mps_report",
        artifact_class=dsl.Artifact,
    )
    rag_templates_optimization(
        extracted_text=extracted_text.output,
        test_data=test_data.output,
        search_space_mps_report=search_space_mps_report.output,
        test_data_key=test_data_key,
        maas_secret_name=maas_secret_name,
        db_secret_name=db_secret_name,
        input_data_secret_name=input_data_secret_name,
        input_data_bucket_name=input_data_bucket_name,
        input_data_keys=input_data_keys,
    )

```

## Metadata 🗂️

- **Name**: rag_templates_optimization
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
  - External Services:
    - Name: ai4rag, Version: ~=0.28.1
    - Name: MaaS, Version: >=1.0.0
    - Name: Milvus, Version: >=2.0.0
    - Name: PGVector, Version: >=0.5.0
- **Tags**:
  - training
  - autorag
  - optimization
  - rag-patterns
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
