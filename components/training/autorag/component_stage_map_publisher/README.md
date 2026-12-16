# Component Stage Map Publisher ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Publish the component-to-stage map for dashboard consumption.

Reads the packaged static JSON template from ``run_status_templates/pipelines/`` and publishes it as a KFP artifact. Neo4j optimization runs use the graph template; other providers use the vector template. Dashboards use this map to show expected components, stages, and steps before pipeline
execution begins. An ``mlflow`` block is added from the platform-injected ``KFP_MLFLOW_CONFIG``, so the dashboard can deep-link the run into the MLflow UI (``tracking_enabled: false`` when the platform integration is off).

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `pipeline_id` | `str` | `None` | Pipeline identifier matching the template filename (e.g. ``documents-rag-optimization-pipeline``). |
| `run_id` | `str` | `None` | KFP run ID for tracking (from ``dsl.PIPELINE_JOB_ID_PLACEHOLDER``). |
| `component_stage_map` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact containing the component-to-stage map. |
| `db_provider` | `str` | `""` | DCH provider: postgres (PGVector), milvus, or neo4j. When omitted, infer graph mode from legacy database secret keys. |
| `model_mode` | `str` | `maas` | Selects the expected Dashboard stages and their KFP task IDs. Direct mode skips model pre-selection and uses the direct preparation and optimization tasks. |
| `gpu_acceleration` | `bool` | `False` | Selects the active text-extraction task. GPU runs use the second compiled extraction task ID. |

## Outputs 📤

| Name | Type | Description |
| ---- | ---- | ----------- |
| Output | `None` |  |

## Metadata 🗂️

- **Name**: component_stage_map_publisher
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
- **Tags**:
  - autorag
  - run-status
- **Last Verified**: 2026-11-30 00:00:00+00:00
- **Owners**:
  - Approvers:
    - LukaszCmielowski
    - Mateusz-Switala
    - jakub-walaszczyk
  - Reviewers:
    - Mateusz-Switala
    - Wojciech-Rebisz
