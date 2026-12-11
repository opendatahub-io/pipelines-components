from typing import List, NamedTuple, Optional

from kfp import dsl
from kfp.compiler import Compiler
from kfp_components.utils.consts import AUTORAG_IMAGE  # pyright: ignore[reportMissingImports]


@dsl.component(
    base_image=AUTORAG_IMAGE,  # noqa: E501
    install_kfp_package=False,
)
def search_space_preparation(
    test_data: dsl.Input[dsl.Artifact],
    search_space_report: dsl.Output[dsl.Artifact],
    model_bindings: dsl.Output[dsl.Artifact] = None,
    embedding_models: Optional[List[str]] = None,
    generation_models: Optional[List[str]] = None,
    component_status: dsl.Output[dsl.Artifact] = None,
    preset: str = "speed",
    db_provider: str = "",
    maas_secret_name: str = "",
    embedding_model_secret_name: str = "",
    generation_model_secret_name: str = "",
) -> NamedTuple("SearchSpacePreparationOutputs", [("detected_ocr_lang", str)]):
    """Search space preparation and validation for AutoRAG experiments.

    Resolves and validates the requested MaaS or direct models, builds the AutoRAG search
    space, and writes it as a JSON report. This step runs *before* text
    extraction so that unresponsive or misconfigured models fail the experiment
    fast, before any heavy document processing is performed.

    It also surfaces the language AutoRAG detects from the benchmark questions, so
    text extraction can pick the matching OCR model bundle.

    Args:
        test_data: Input artifact with benchmark questions and expected answers.
            Used for language detection during search-space preparation.
        search_space_report: Output artifact for the JSON search space report.
        model_bindings: Output artifact with the selected endpoint URLs, Secret names, and candidate model IDs.
        embedding_models: MaaS embedding candidate IDs. Omit or pass an empty list in direct mode.
        generation_models: MaaS generation candidate IDs. Omit or pass an empty list in direct mode.
        maas_secret_name: MaaS connection Secret reference.
        embedding_model_secret_name: Direct embedding Secret reference.
        generation_model_secret_name: Direct generation Secret reference.
        component_status: Output artifact containing stage-level progress tracking.
        preset: Pipeline quality tier. "speed" (default) uses recursive chunking
            without contextual enrichment. "balanced" uses hybrid chunking with
            LLM contextual enrichment in the search space.
        db_provider: DCH provider: postgres (PGVector), milvus, or neo4j. Omit only
            for legacy provider-prefixed secrets.

    Returns:
        detected_ocr_lang: ISO 639-1 code of the language AutoRAG detected from the
            benchmark questions, or an empty string when detection did not run or
            failed. Intended as the ``ocr_lang`` input of text extraction.

    Environment variables (required):
        MAAS_BASE_URL and MAAS_API_KEY, or the direct EMBEDDING_OPENAI_* and GENERATION_OPENAI_* fields.
    """
    import json
    import logging
    import os
    import ssl
    from collections import namedtuple
    from pathlib import Path

    import pandas as pd
    from ai4rag.search_space.prepare import build_search_space_report, prepare_search_space_with_maas
    from ai4rag.utils.clients import create_maas_client

    logging.basicConfig(level=logging.INFO)

    VALID_PRESETS = {"speed", "balanced"}
    PRESET_CHUNKING_METHODS = {"speed": ["recursive"], "balanced": ["recursive", "hybrid"]}
    PRESET_CHUNK_SIZES = {"speed": [128, 256, 512], "balanced": [512, 1024]}
    PRESET_CHUNK_OVERLAPS = {"speed": [32, 64], "balanced": [0, 128, 256]}

    preset = (preset or "").strip() or "speed"
    if preset not in VALID_PRESETS:
        raise ValueError(f"preset must be one of {VALID_PRESETS}; got {preset!r}.")

    from kfp_components.components.training.autorag.shared.component_status import component_status_tracker
    from kfp_components.components.training.autorag.shared.database_connection import normalize_connection
    from kfp_components.components.training.autorag.shared.model_selection import (
        maas_binding,
        validate_candidates,
        validate_model_selection,
    )

    direct = bool(embedding_model_secret_name or generation_model_secret_name)
    if direct:
        validate_model_selection(maas_secret_name, embedding_model_secret_name, generation_model_secret_name)
    generation_models = validate_candidates("generation_models", generation_models, direct=direct)
    embedding_models = validate_candidates("embedding_models", embedding_models, direct=direct)

    chunking_methods = PRESET_CHUNKING_METHODS[preset]

    status = component_status_tracker(component_status, "search_space_preparation")
    with status:
        if component_status is not None:
            status.set_metadata(display_name="Search Space Preparation Status")
            component_status.metadata["display_name"] = "Search Space Preparation Status"
        with status.stage("prepare_search_space"):
            vector_store_type = normalize_connection(db_provider, allow_missing=True)
            logging.info("Detected vector store type: %s", vector_store_type)

            payload = {"chunking_methods": chunking_methods}
            if vector_store_type == "neo4j":
                # Neo4j owns its chunk geometry. Do not let a generic quality
                # preset override ai4rag's graph-safe defaults (1024 tokens and
                # its supported overlaps).
                logging.info(
                    "Preset %r: chunking_methods=%s; using ai4rag Neo4j chunk defaults.",
                    preset,
                    chunking_methods,
                )
            else:
                chunk_sizes = PRESET_CHUNK_SIZES[preset]
                chunk_overlaps = PRESET_CHUNK_OVERLAPS[preset]
                payload["chunk_sizes"] = chunk_sizes
                payload["chunk_overlaps"] = chunk_overlaps
                logging.info(
                    "Preset %r: chunking_methods=%s, chunk_sizes=%s, chunk_overlaps=%s",
                    preset,
                    chunking_methods,
                    chunk_sizes,
                    chunk_overlaps,
                )

            benchmark_df = pd.read_json(test_data.path)

            if direct:
                from ai4rag.rag.embedding.openai_model import OpenAIEmbeddingModel
                from ai4rag.rag.foundation_models.openai_model import OpenAIFoundationModel
                from ai4rag.search_space.prepare import prepare_search_space_with_models
                from kfp_components.components.training.autorag.shared.direct_models import (
                    create_direct_client,
                    direct_model_operation,
                )

                embedding_client, embedding_id, embedding_url = create_direct_client("embedding")
                generation_client, generation_id, generation_url = create_direct_client("generation")
                with direct_model_operation("embedding", "capability detection"):
                    embedding = OpenAIEmbeddingModel(embedding_client, embedding_id)
                with direct_model_operation("generation", "wrapper construction"):
                    generation = OpenAIFoundationModel(generation_client, generation_id)
                search_space = prepare_search_space_with_models(
                    payload,
                    foundation_models=[generation],
                    embedding_models=[embedding],
                    benchmark_data=benchmark_df,
                    vector_store_type=vector_store_type,
                )
                bindings = {
                    "type": "direct",
                    "embedding": {
                        "base_url": embedding_url,
                        "secret_name": embedding_model_secret_name,
                        "model_ids": [embedding_id],
                    },
                    "generation": {
                        "base_url": generation_url,
                        "secret_name": generation_model_secret_name,
                        "model_ids": [generation_id],
                    },
                }
            else:
                try:
                    maas_client = create_maas_client(
                        base_url=os.environ["MAAS_BASE_URL"],
                        api_key=os.environ["MAAS_API_KEY"],
                    )
                except Exception as exc:
                    error = exc
                    seen = set()
                    while error is not None and id(error) not in seen:
                        seen.add(id(error))
                        if (
                            isinstance(error, ssl.SSLCertVerificationError)
                            or "CERTIFICATE_VERIFY_FAILED" in str(error).upper()
                        ):
                            raise RuntimeError(
                                "MaaS TLS certificate verification failed. Configure the CA ConfigMap in DSPA via "
                                "spec.apiServer.cABundle.configMapName and spec.apiServer.cABundle.configMapKey."
                            ) from exc
                        error = error.__cause__ or error.__context__
                    raise

                search_space = prepare_search_space_with_maas(
                    {
                        **payload,
                        "foundation_models": [{"model_id": model_id} for model_id in generation_models],
                        "embedding_models": [{"model_id": model_id} for model_id in embedding_models],
                    },
                    client=maas_client,
                    benchmark_data=benchmark_df,
                    vector_store_type=vector_store_type,
                )
                bindings = maas_binding(os.environ["MAAS_BASE_URL"], maas_secret_name)
                bindings = {
                    "type": "maas",
                    "embedding": {
                        "base_url": bindings["base_url"],
                        "secret_name": maas_secret_name,
                        "model_ids": embedding_models,
                    },
                    "generation": {
                        "base_url": bindings["base_url"],
                        "secret_name": maas_secret_name,
                        "model_ids": generation_models,
                    },
                }

            build_search_space_report(search_space).save_json(search_space_report.path)
            if model_bindings is not None:
                path = Path(model_bindings.path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(bindings, indent=2), encoding="utf-8")

            # ai4rag detects the language per foundation model from the same benchmark
            # questions, so the values normally agree; pick the first and warn otherwise.
            detected_codes = []
            for model in search_space["foundation_model"].values:
                code = getattr(getattr(model, "language", None), "code", "")
                # Normalize before the emptiness check: a whitespace-only code is
                # truthy but normalizes to "", which would sort ahead of a real
                # code below and silently downgrade detection to English.
                normalized = code.strip().lower() if code else ""
                if normalized:
                    detected_codes.append(normalized)

            distinct_codes = sorted(set(detected_codes))
            if len(distinct_codes) > 1:
                logging.warning(
                    "Foundation models disagree on the detected language (%s); using %r.",
                    ", ".join(distinct_codes),
                    distinct_codes[0],
                )
            detected_ocr_lang = distinct_codes[0] if distinct_codes else ""
            logging.info("Detected language for OCR: %r", detected_ocr_lang)

    outputs = namedtuple("SearchSpacePreparationOutputs", ["detected_ocr_lang"])
    return outputs(detected_ocr_lang)


if __name__ == "__main__":
    Compiler().compile(
        search_space_preparation,
        package_path=__file__.replace(".py", "_component.yaml"),
    )
