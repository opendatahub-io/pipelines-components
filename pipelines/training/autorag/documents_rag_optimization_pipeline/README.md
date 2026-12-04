# Documents Rag Optimization Pipeline ✨

## Overview 🧾

Automated system for building and optimizing Retrieval-Augmented Generation (RAG) applications.

The Documents RAG Optimization Pipeline is an automated system for building and optimizing Retrieval-Augmented Generation (RAG) applications within Red Hat OpenShift AI. It leverages Kubeflow Pipelines to orchestrate the optimization workflow, using the ai4rag optimization engine to systematically
explore RAG configurations and identify the best performing parameter settings based on an upfront-specified quality metric.

The system integrates with MaaS (Models-as-a-Service) or direct OpenAI-compatible endpoints and a vector database (Milvus, PGVector, or Neo4j) for retrieval, producing optimized RAG patterns as artifacts that can be deployed and used for production RAG applications. Each optimized pattern contains a
``pattern.json`` (with deployment settings), executable notebooks, and evaluation results.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `test_data_secret_name` | `str` | `None` | Name of the Kubernetes secret holding S3-compatible credentials for test data access. The following environment variables are required: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_ENDPOINT. AWS_DEFAULT_REGION is optional. |
| `test_data_bucket_name` | `str` | `None` | S3 (or compatible) bucket name for the test data file. |
| `test_data_key` | `str` | `None` | Object key (path) of the test data JSON file in the test data bucket. |
| `input_data_secret_name` | `str` | `None` | Name of the Kubernetes secret holding S3-compatible credentials for input document data access. The following environment variables are required: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_ENDPOINT. AWS_DEFAULT_REGION is optional. |
| `input_data_bucket_name` | `str` | `None` | S3 (or compatible) bucket name for the input documents. |
| `db_secret_name` | `str` | `None` | Name of the database configuration secret. Set ``db_provider`` for DCH or shared PostgreSQL keys. Existing ``MILVUS_*``, ``PGVECTOR_*``, and ``NEO4J_*`` secrets remain supported. |
| `maas_secret_name` | `str` | `""` | Name of the MaaS Secret (MAAS_BASE_URL, MAAS_API_KEY). Leave empty for direct mode. |
| `embedding_models` | `Optional[list[str]]` | `None` | Embedding candidate IDs required for MaaS. Omit or pass an empty list for direct mode. |
| `generation_models` | `Optional[list[str]]` | `None` | Generation candidate IDs required for MaaS. Omit or pass an empty list for direct mode. |
| `input_data_keys` | `list[str]` | `[]` | Up to ten object-key prefixes for input documents in the input data bucket. Every location is discovered and merged into one deduplicated corpus. |
| `optimization_metric` | `str` | `overall_score` | Quality metric used to rank RAG patterns. Use an evaluator-qualified value such as ``"unitxt:faithfulness"``, ``"ragas:context_precision"``, or ``"custom:overall_score"`` (default). The ``speed`` preset supports Unitxt and custom metrics; ``balanced`` also supports RAGAS metrics. ``custom:overall_score`` aggregates Unitxt outputs for ``speed`` and Unitxt plus RAGAS outputs for ``balanced``. |
| `optimization_max_rag_patterns` | `int` | `5` | Maximum number of optimization iterations and published RAG patterns (4-10, default 5). |
| `preset` | `str` | `speed` | Extraction and optimization quality tier. "speed" (default) uses recursive chunking, no table structure parsing, and no contextual enrichment. "balanced" enables Docling table layout parsing, hybrid chunking, and LLM contextual enrichment. Orthogonal to ``gpu_acceleration``. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. Required for DCH and shared PostgreSQL secrets. Omit for legacy prefixed secrets. |
| `embedding_model_secret_name` | `str` | `""` | Direct embedding Secret with OPENAI_BASE_URL, OPENAI_MODEL and optional OPENAI_API_KEY. |
| `generation_model_secret_name` | `str` | `""` | Direct generation Secret with the same fields. |
| `gpu_acceleration` | `bool` | `False` | When True, run Docling text extraction on one NVIDIA GPU. Only the extraction task requests ``nvidia.com/gpu``. Defaults to False (CPU extraction) and works with either quality preset. The pipeline saves this choice as the indexing default in ``pattern.json``. |

## Metadata 🗂️

- **Name**: documents-rag-optimization-pipeline
- **Stability**: stable
- **Managed**: Yes
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: ==2.18.2
  - External Services:
    - Name: ai4rag, Version: ~=0.27.0
    - Name: MaaS, Version: >=1.0.0
    - Name: RHOAI Connections API, Version: >=1.0.0
    - Name: Milvus, Version: >=2.0.0
    - Name: PGVector, Version: >=0.5.0
    - Name: MLFlow, Version: >=2.0.0
- **Tags**:
  - training
  - pipeline
  - autorag
  - rag-optimization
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

<!-- custom-content -->

### Text extraction resources

| Mode | CPU request | Host memory request | GPU request |
| --- | --- | --- | --- |
| CPU (default) | 4 CPUs | 16 GiB | 0 |
| GPU (`gpu_acceleration=true`) | 4 CPUs | 16 GiB | 1 `nvidia.com/gpu` |

Both modes have limits of 32 CPUs and 64 GiB of host memory. GPU memory depends
on the NVIDIA device assigned to the pod.

### CUDA image build

The training image uses the Red Hat CUDA 13.0 / PyTorch 2.15 base image.
`requirements-gpu.txt` pins Torch, TorchVision, and Triton from the CUDA Torch
2.15 index and references ONNX Runtime GPU 1.25 wheels directly. AutoRAG's
ai4rag 0.27 dependency expects ONNX Runtime 1.25, and the Torch 2.15 index starts
at 1.26. The CUDA base and GPU wheels are published for Linux AMD64 and ARM64.

The application `requirements.txt` installs AutoRAG and its other dependencies
from the RHOAI CPU Torch 2.15 index. It omits the packages supplied by the GPU
lockfile. The installs use `--no-deps` to preserve the locked versions. The
image build checks CUDA support without requiring a GPU on the build worker.

Regenerate the application lockfile with:

```bash
make pipeline-requirements PIPELINE=pipelines/training/autorag/documents_rag_optimization_pipeline
```

To regenerate the GPU lockfile, run this from the pipeline directory.

```bash
uv pip compile requirements-gpu.in --no-deps --generate-hashes --emit-index-url \
  --no-header --universal --python-version 3.12 --output-file requirements-gpu.txt
```

The CUDA package index URL ends in `/simple`. The `/simple/torch/` URL is only
the package listing for Torch. The inference image uses its own CPU requirements.

### Progress and dashboard artifacts

Besides RAG pattern and data artifacts below, each run publishes:

| KFP task | Output | File | Purpose |
| -------- | ------ | ---- | ------- |
| `publish-component-stage-map` | `component_stage_map` | `component_stage_map.json` | Static component-to-stage-to-step catalog for the RAG pipeline (published once at run start). |
| `documents-discovery` | `component_status` | `component_status.json` | Stage progress for benchmark test data download, sampling, and document discovery. |
| `text-extraction` | `component_status` | `component_status.json` | Stage progress for docling text extraction. |
| `search-space-preparation` | `component_status` | `component_status.json` | Stage progress for search-space preparation and model pre-selection. |
| `rag-templates-optimization` | `component_status` | `component_status.json` | Stage progress for RAG template optimization (including sub-steps). |
| `rag-templates-optimization` | `leaderboard` | `*.html` | Leaderboard HTML comparing optimized RAG patterns. |

Example artifact-store layout (task folder names are kebab-case):

```text
<pipeline_name>/<run_id>/
├── publish-component-stage-map/<task_id>/component_stage_map/component_stage_map.json
├── documents-discovery/<task_id>/component_status/component_status.json
├── text-extraction/<task_id>/component_status/component_status.json
├── search-space-preparation/<task_id>/component_status/component_status.json
├── rag-templates-optimization/<task_id>/component_status/component_status.json
└── rag-templates-optimization/<task_id>/leaderboard_html/<leaderboard>.html
```

See [AutoRAG training components README](../../../components/training/autorag/README.md) for JSON field details.

#### Dashboard join keys

Dashboards join the static map (`component_stage_map.json`) to live progress (`component_status.json`) using **snake_case component ids**, not KFP task names:

| Layer | Naming | Documents discovery example |
| ----- | ------ | --------------------------- |
| Template `components[].id` | snake_case | `documents_discovery` |
| Runtime `component_status.json` → `component_id` | snake_case | `documents_discovery` |
| KFP root DAG task id (compiled YAML) | kebab-case | `documents-discovery` |
| KFP output parameter | snake_case | `component_status` |
| Artifact file | snake_case | `component_status.json` |

Use `component_id` (and stage `id` fields inside each file) to correlate artifacts. KFP task names are only for locating artifact paths in the store.

Canonical component ids are defined in the pipeline JSON templates under
[`run_status_templates/pipelines/`](../../../components/training/autorag/shared/run_status_templates/pipelines/)
(`documents-rag-optimization-pipeline.json` for Milvus/PGVector and
`documents-rag-optimization-pipeline-graph.json` for Neo4j). The publisher selects the
template using the database connection, preserving the same component and stage IDs.
Only the Neo4j template includes `graph_extraction` and knowledge-graph descriptions.

### Pattern artifact names

New runs use names such as `PatternA`, `PatternB`, and `PatternAA`. Warm-start
candidates use the `-warm-start` suffix, and the selected warm-start pattern is
published as `PatternA`. Use the names in the run's `rag_patterns` metadata or the
MLflow artifact URI parameters to locate each pattern. Older runs may use numeric
suffixes such as `Pattern1`.

## Breaking Changes (ai4rag 0.8.0)

This version introduces breaking changes to the pipeline's artifact format and
task topology. Existing pipeline runs cached against the previous version are
incompatible and must be re-run.

| Change | Before | After | Action required |
| ------ | ------ | ----- | --------------- |
| Extracted text format | Flat text / markdown files | DoclingDocument JSON files | Invalidate KFP step caches; re-run text extraction. |
| Leaderboard task | Separate `leaderboard-evaluation` task | Built-in stage of `rag-templates-optimization` | Update dashboard artifact path expectations. |
| Responses API payload | Separate `v1_responses_body.json` via `prepare_responses_api_requests` | `settings.responses_template` inside `pattern.json` | Update downstream consumers to read from `pattern.json`. |

## Optimization Engine: ai4rag 🚀

The pipeline uses [ai4rag](https://github.com/IBM/ai4rag), a RAG Templates Optimization Engine that
provides an automated approach to optimizing Retrieval-Augmented Generation (RAG) systems. The
engine is designed to be LLM and Vector Database provider agnostic, making it flexible and
adaptable to various RAG implementations.

ai4rag accepts a variety of RAG templates and search space definitions, then systematically
explores different parameter configurations to find optimal settings. The engine returns initialized
RAG templates with optimal parameter values, which are referred to as RAG Patterns.

## Supported Features ✨

**Status**: Tech Preview - MVP (May 2026)

### RAG Configuration

- **RAG Type**: Documents (documents provided as input)
- **Supported Languages**: English
- **Supported Document Types**: PDF, DOCX, PPTX, Markdown (.md, .qmd, .Rmd), HTML (.html, .xhtml), Plain text, ODT, ODP, AsciiDoc, LaTeX, EPUB, EML
- **Document Data Sources**: S3 (Amazon S3), Local filesystem (FS)

### Infrastructure Components

- **Vector Databases**: Milvus, PGVector, Neo4j
- **LLM Provider**: MaaS (Models-as-a-Service, OpenAI-compatible inference)
- **Experiment Tracking**: MLFlow (optional) - For experiment tracking, metrics logging, and
  artifact management

### Processing Methods

- **Chunking Method**: Recursive
- **Retrieval Methods**: Simple, Simple with hybrid ranker

### Interfaces

- **API**: Programmatic access to AutoRAG functionality
- **UI**: User interface for interacting with AutoRAG

## Glossary 📚

### RAG Configuration Definition

A **RAG Configuration** is a specific set of parameter values that define how a
Retrieval-Augmented Generation system operates. It includes settings for:

- **Chunking**: Method and parameters for splitting documents (e.g., recursive method with
  chunk_size=1024, chunk_overlap=256)
- **Embeddings**: The embedding model used (e.g., `intfloat/multilingual-e5-large`)
- **Generation**: The language model used (e.g., `ibm/granite-13b-instruct-v2`) along with its
  parameters
- **Retrieval**: The method for retrieving relevant document chunks (e.g., simple retrieval or
  hybrid ranker)

### RAG Pattern

A **RAG Pattern** is an optimized RAG configuration that has been evaluated and ranked by
AutoRAG. It represents a complete, deployable RAG system with:

- Validated parameter settings that have been tested and evaluated
- Performance metrics (e.g., answer_correctness, faithfulness, context_correctness)
- Executable notebooks for indexing and inference operations
- A position in the leaderboard based on performance

### RAG Template

A **RAG Template** is a reusable blueprint that defines the structure and workflow of a RAG
system. Templates are parameterized and AutoRAG uses templates as the foundation, optimizing the
parameter values to create RAG Patterns.

## Additional Resources 📚

- **ai4rag Documentation**: [ai4rag GitHub](https://github.com/IBM/ai4rag)
- **Issue Tracker**: [GitHub Issues](https://github.com/kubeflow/pipelines-components/issues)

## DCH and shared database connections

Set `db_provider` to `postgres`, `milvus`, or `neo4j` alongside `db_secret_name`.
See the [connection contract and property mapping](../../../../components/training/autorag/shared/README.md).

## Model connections

The shared ADR covers the direct Secret format and deployment handoff.
[ODH-ADR-0008](https://github.com/LukaszCmielowski/architecture-decision-records/blob/autox_3.7_refresh/architecture-decision-records/autorag/ODH-ADR-0008-openai-compatible-model-support.md)
