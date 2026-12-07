# Notebooks & Templates

Programmatic notebook generation from RAG pattern definitions.

## Notebook Builder

API module: `kfp_components.components.training.autorag.shared.assets_generator.notebook`

## Template Rendering

The vector indexing template installs `ai4rag[text-extraction]` for the generated
notebook's ai4rag version. That extra supplies `rapidocr~=3.9.2` and
`onnxruntime~=1.25.0`, replacing separate OCR package installation commands.

Both vector and knowledge-graph indexing templates use this extra and default to
connected mode. Set `RHOAI_NOTEBOOK_CLUSTER_MODE=disconnected` in a workbench;
`NOTEBOOK_CLUSTER_MODE` takes precedence when set, including in AutoX Jobs. Both
variables accept `connected` or `disconnected`. Run All uses the selected mode
without skipping cells; disconnected mode sets Hugging Face and Transformers
offline flags, while connected mode clears them.

After document discovery, the notebooks call `prepare_extraction()` to select only
the models needed by the corpus. Connected runs download pinned PP-OCRv4 or Whisper
Tiny models when local paths are unset. Disconnected runs validate the mounted
`DOCLING_ARTIFACTS_PATH` and `HF_MODEL_DIR` bundles for PDF/image and audio inputs,
respectively; text-only inputs require neither. The pattern language selects Chinese
OCR for Chinese codes and English otherwise. Extraction uses one worker to reduce
memory use. See [Text Extraction](https://ibm.github.io/ai4rag/user-guide/pipeline-components/#text-extraction).

`create_placeholder_mapping()` reads the pattern's `template_id` and resolves it
through the template registry. Standard and graph inference notebooks instantiate
that template. Patterns without an ID emit a `UserWarning` and use `SequentialRAG`;
unsupported IDs raise `ValueError`. Regenerate older patterns to persist the selected
template before generating new notebooks.

For agentic templates, `settings.agentic.enable_context_compression` controls the
generated constructor's boolean `enable_context_compression` argument and defaults
to `True` when absent. Set it to `False` in the pattern dictionary before rendering
to disable the [context-overflow fallback](https://ibm.github.io/ai4rag/architecture/rag-components/#context-overflow-fallback).
Sequential templates receive no compression argument.

For graph indexing, `KG_EXTRACTION_CONFIG` comes from `settings.graph_extraction`,
then `indexing.pipeline_spec.parameters.graph_extraction_config`, with
`{"mode": "constrained"}` as the fallback. The previous `settings.knowledge_graph`
block is not read: migrate its `extraction_config` into `settings.graph_extraction`
or regenerate the pattern.

The knowledge-graph templates are named `mass_creating_knowledge_graph` and
`mass_inference_knowledge_graph` (the `mass_` prefix is part of their names).
Indexing includes S3 discovery, extraction, chunking, and graph construction; inference
includes query examples and optional benchmark evaluation snippets.

API module: `kfp_components.components.training.autorag.shared.assets_generator.templates`

## Model connections

MaaS notebooks prompt for `MAAS_BASE_URL` and `MAAS_API_KEY` when those variables
are unset. Direct notebooks use the endpoint URL and model ID supplied in the
role variables listed in the setup cell. Select an embedding model compatible
with the collection you query. Vector indexing needs only the embedding role.
Graph indexing and both inference notebooks also need the generation role.
Provide a non-empty API key or omit the variable for an unauthenticated endpoint.
A blank value raises an error during notebook setup. The setup instructions
cover custom CA trust and when to use a fresh collection.

## RAG Template Registry

The registry maps stable IDs to allowed template classes and import paths:

| ID | Class | Use |
|---|---|---|
| `sequential_rag` | `SequentialRAG` | Single-pass retrieval and generation |
| `agentic_rag` | `AgenticRAG` | Agent-driven retrieval and query rewriting |
| `agentic_graph_rag` | `AgenticRAG` | Neo4j graph retrieval |

Experiments publish the candidate’s selected ID, including `agentic_graph_rag` for Neo4j.

API module: `ai4rag.rag.template.registry`
