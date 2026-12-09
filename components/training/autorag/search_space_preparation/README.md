# Search Space Preparation ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Search space preparation and validation for AutoRAG experiments.

Resolves and validates the requested MaaS or direct models, builds the AutoRAG search space, and writes it as a JSON report. This step runs *before* text extraction so that unresponsive or misconfigured models fail the experiment fast, before any heavy document processing is performed.

It also surfaces the language AutoRAG detects from the benchmark questions, so text extraction can pick the matching OCR model bundle.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `test_data` | `dsl.Input[dsl.Artifact]` | `None` | Input artifact with benchmark questions and expected answers. Used for language detection during search-space preparation. |
| `search_space_report` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact for the JSON search space report. |
| `model_bindings` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact with the selected endpoint URLs, Secret names, and candidate model IDs. |
| `embedding_models` | `Optional[List[str]]` | `None` | MaaS embedding candidate IDs. Omit or pass an empty list in direct mode. |
| `generation_models` | `Optional[List[str]]` | `None` | MaaS generation candidate IDs. Omit or pass an empty list in direct mode. |
| `component_status` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact containing stage-level progress tracking. |
| `preset` | `str` | `speed` | Pipeline quality tier. "speed" (default) uses recursive chunking without contextual enrichment. "balanced" uses hybrid chunking with LLM contextual enrichment in the search space. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. Omit only for legacy provider-prefixed secrets. |
| `maas_secret_name` | `str` | `""` | MaaS connection Secret reference. |
| `embedding_model_secret_name` | `str` | `""` | Direct embedding Secret reference. |
| `generation_model_secret_name` | `str` | `""` | Direct generation Secret reference. |

## Outputs 📤

| Name | Type | Description |
| ---- | ---- | ----------- |
| Output | `NamedTuple('SearchSpacePreparationOutputs', [('detected_ocr_lang', str)])` | ISO 639-1 code of the language AutoRAG detected from the benchmark questions, or an empty string when detection did not run or failed. Intended as the ``ocr_lang`` input of text extraction. |

## Usage Examples 🧪

```python
"""Example pipelines demonstrating usage of search_space_preparation."""

from kfp import dsl
from kfp_components.components.training.autorag.search_space_preparation import search_space_preparation


@dsl.pipeline(name="search-space-preparation-example")
def example_pipeline():
    """Example pipeline using search_space_preparation."""
    test_data = dsl.importer(
        artifact_uri="gs://placeholder/test_data",
        artifact_class=dsl.Artifact,
    )
    search_space_preparation(
        test_data=test_data.output,
        embedding_models=["ibm-granite/granite-embedding-278m-multilingual"],
        generation_models=["ibm-granite/granite-3.3-8b-instruct"],
    )

```

## Metadata 🗂️

- **Name**: search_space_preparation
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
  - External Services:
    - Name: ai4rag, Version: ~=0.27.0
    - Name: MaaS, Version: >=1.0.0
    - Name: pyYaml, Version: >=6.0.0
    - Name: pandas, Version: >=2.0.0
- **Tags**:
  - training
  - autorag
  - search-space
  - optimization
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
