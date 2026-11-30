# Text Extraction ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Text Extraction component.

Thin wrapper that delegates to ``ai4rag.utils.data.text_extraction.extract_text``.

OCR is enabled when the selected corpus contains a PDF or image. For a PDF page with an embedded text layer, Docling extracts that text directly. For a scanned PDF page or an image without embedded text, Docling uses RapidOCR to recognize the text. Audio and Office formats use their dedicated
extraction pipelines without RapidOCR.

Audio extraction uses the approved local Hugging Face Transformers Whisper model exposed through ``HF_MODEL_DIR``. The component validates the mounted modelcar before starting extraction; ai4rag does not download ASR weights at runtime.

The four RapidOCR model paths are pinned explicitly from ``$DOCLING_ARTIFACTS_PATH`` rather than left to Docling. Docling resolves an unpinned language to PP-OCRv6 and looks for flat filenames directly under ``RapidOcr/``, but the AutoRAG image ships the PP-OCRv4 bundle in its nested
``RapidOcr/onnx/PP-OCRv4/...`` layout, so leaving the paths unset fails with ``FileNotFoundError`` at conversion time. Pinning them makes Docling skip resolution and use the models that are actually present.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `documents_descriptor` | `dsl.Input[dsl.Artifact]` | `None` | Input artifact containing documents_descriptor.json with bucket, prefix, and documents list. Each document entry's ``key`` also names the extracted document, so the prefix is not passed on separately. |
| `extracted_text` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact directory where DoclingDocument JSON files will be written. |
| `component_status` | `dsl.Output[dsl.Artifact]` | `None` | Output artifact containing stage-level progress tracking, extraction outcomes, and configured-engine candidate counts. |
| `error_tolerance` | `Optional[float]` | `None` | Fraction of documents (0.0-1.0) allowed to fail without raising an error. None (the default) means zero tolerance. |
| `max_extraction_workers` | `Optional[int]` | `None` | Number of parallel worker processes used for text extraction. None uses half the available CPUs (including container quota), at least one and at most eight, capped by the supported document count. Each worker loads its own models. Explicit overrides can exceed the CPU budget. |
| `preset` | `str` | `speed` | Extraction quality tier shared by the optimization and indexing pipelines. "speed" (default) disables Docling table structure parsing. "balanced" enables TableFormer table reconstruction. This is orthogonal to ``gpu_acceleration``: any preset can run on CPU or GPU. |
| `gpu_acceleration` | `bool` | `False` | When True, run Docling extraction on a CUDA-capable GPU. Requires the task to request an NVIDIA GPU and a CUDA-enabled AutoRAG image; the component fails fast if CUDA is unavailable. Defaults to False (CPU extraction). Does not change the quality tier selected by ``preset``. |
| `ocr_lang` | `Optional[str]` | `None` | Language of the document text, used only to pick the RapidOCR model bundle. Accepts a language name or ISO 639-1 code. Chinese ("chinese", "zh", "ch") selects the Chinese bundle; everything else, including None (the default), selects the English bundle, which covers all Latin-script languages. In the optimization pipeline this is filled from the language AutoRAG detects; for the indexing pipeline pass ``pattern.json`` ``settings.generation.language.code``. |
| `ssl_cert_path` | `Optional[str]` | `None` | Optional path to a PEM-encoded CA bundle used to verify the S3 endpoint. The filename extension is not significant; ``.pem`` and ``.crt`` are both common. It overrides ``AWS_CA_BUNDLE`` for this component. A wrong or unreadable bundle fails with an actionable error; TLS verification is never disabled. |
| `worker_startup_timeout` | `float` | `300.0` | Maximum seconds for each conversion worker to initialize, including imports. Must be positive and finite. Defaults to 300 seconds. |
| `document_timeout` | `float` | `600.0` | Maximum seconds to convert one document, including lazy model loading. Must be positive and finite. Defaults to 600 seconds. Worker loss or timeout fails extraction regardless of error_tolerance. |

## Usage Examples 🧪

```python
"""Example pipelines demonstrating usage of text_extraction."""

from kfp import dsl
from kfp_components.components.data_processing.autorag.text_extraction import text_extraction


@dsl.pipeline(name="text-extraction-example")
def example_pipeline():
    """Example pipeline using text_extraction."""
    documents_descriptor = dsl.importer(
        artifact_uri="gs://placeholder/documents_descriptor",
        artifact_class=dsl.Artifact,
    )
    text_extraction(documents_descriptor=documents_descriptor.output)

```

## Metadata 🗂️

- **Name**: text_extraction
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.15.2
  - External Services:
    - Name: ai4rag, Version: ~=0.27.0
- **Tags**:
  - data-processing
  - autorag
  - text-extraction
- **Last Verified**: 2026-11-27 00:00:00+00:00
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
