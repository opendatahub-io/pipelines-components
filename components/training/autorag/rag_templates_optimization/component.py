from typing import Any, Optional

from kfp import dsl
from kfp_components.utils.consts import AUTORAG_IMAGE  # pyright: ignore[reportMissingImports]


@dsl.component(
    base_image=AUTORAG_IMAGE,
    install_kfp_package=False,
)
def rag_templates_optimization(
    extracted_text: dsl.InputPath(dsl.Artifact),
    test_data: dsl.InputPath(dsl.Artifact),
    search_space_mps_report: dsl.InputPath(dsl.Artifact),
    rag_patterns: dsl.Output[dsl.Artifact],
    test_data_key: str,
    db_secret_name: str,
    input_data_secret_name: str,
    input_data_bucket_name: str,
    leaderboard: dsl.Output[dsl.HTML],
    starter_kit: dsl.Output[dsl.Artifact],
    optimization_settings: Optional[dict] = None,
    input_data_keys: Optional[list[str]] = None,
    component_status: dsl.Output[dsl.Artifact] = None,
    preset: str = "speed",
    pipeline_name: str = "",
    run_id: str = "",
    run_name: str = "",
    db_provider: str = "",
    maas_secret_name: str = "",
    model_bindings: dsl.InputPath(dsl.Artifact) = None,
    embedding_model_secret_name: str = "",
    generation_model_secret_name: str = "",
    gpu_acceleration: bool = False,
):
    """RAG Templates Optimization component.

    Runs search-space construction, evaluator setup, and the optimization
    experiment directly against ``ai4rag`` primitives (``AI4RAGSearchSpace``,
    ``AI4RAGExperiment``, and the ``ragas``/``unitxt`` evaluators), since
    ``ai4rag`` no longer ships a single orchestration entry point for this flow.

    Generated indexing specs forward ``settings.generation.language.code`` as
    ``ocr_lang`` so production extraction uses the optimization run's OCR language.

    Generated ``pattern.json`` indexing specs include ``gpu_acceleration`` and list
    it in ``overrides_allowed``. Use them with an indexing pipeline version whose
    signature supports ``gpu_acceleration``; older compiled pipelines and strict
    validators do not recognize the field.

    Each ``pattern.json`` includes a top-level integer ``rank`` (1 = best), also
    included in artifact metadata. Ranking uses the emitted optimization mean before HTML formatting,
    which may already be rounded to four decimal places.

    Args:
        extracted_text: Path to extracted text documents.
        test_data: Path to benchmark test data JSON.
        search_space_mps_report: Path to the JSON search space report.
        rag_patterns: Output artifact for generated RAG patterns.
        test_data_key: Path to benchmark JSON in object storage.
        maas_secret_name: Name of the K8s secret with MaaS inference credentials
            ("MAAS_BASE_URL", "MAAS_API_KEY"). Propagated into each generated
            ``pattern.json`` indexing spec for downstream deployment.
        db_secret_name: Name of the K8s secret holding the database
            configuration. Set ``db_provider`` for DCH or shared PostgreSQL keys;
            legacy ``MILVUS_*``, ``PGVECTOR_*``, and ``NEO4J_*`` keys remain supported.
            Propagated into each generated ``pattern.json`` indexing spec.
        input_data_secret_name: Name of the K8s secret with S3 credentials for
            input data.
        input_data_bucket_name: S3 bucket containing input documents.
        leaderboard: Output HTML artifact; the leaderboard table is written to
            leaderboard_html.path (single file).
        starter_kit: Output ZIP artifact containing the generated starter kit for
            the best-performing RAG pattern.
        component_status: Output artifact containing stage-level progress tracking.
        optimization_settings: Additional experiment settings. The
            ``max_number_of_rag_patterns`` setting (4-10, default 5) limits
            optimization iterations and published patterns.
        input_data_keys: Paths to documents dirs within bucket, 1-10 of them. The full list
            is propagated both to the generated indexing notebook and to the indexing
            pipeline blueprint, so either route reingests the same corpus.
        preset: Pipeline quality tier. "speed" (default) uses 10 benchmark query
            threads. "balanced" uses 4 threads (reduced due to larger per-request
            context).
        pipeline_name: Pipeline identifier, logged to MLflow as a param and tag.
        run_id: KFP run ID (``dsl.PIPELINE_JOB_ID_PLACEHOLDER``), logged to MLflow.
        run_name: KFP run name (``dsl.PIPELINE_JOB_NAME_PLACEHOLDER``). Logged to
            MLflow, and used to name the fallback experiment/run when the platform
            supplies no parent run.
        model_bindings: Endpoint URLs, Secret names, and candidate model IDs recorded by search-space preparation.
            Direct runs compare the mounted models against this artifact before restoring the search space.
        embedding_model_secret_name: Direct embedding Secret selected for the run.
        generation_model_secret_name: Direct generation Secret selected for the run.
        db_provider: DCH provider: postgres (PGVector), milvus, or neo4j. Omit only
            for legacy provider-prefixed secrets.
        gpu_acceleration: Whether optimization used GPU extraction. Saved as the
            default in each generated ``pattern.json`` indexing pipeline spec.
    MLflow logging:
        Tracking is server-configured, not parameter-driven: it activates only when the
        platform injects ``KFP_MLFLOW_CONFIG`` into the step (RHOAI supplies the
        endpoint, workspace, experiment, and parent run). When it is absent, or the
        ``mlflow`` package is missing from the image, optimization runs unchanged and
        nothing is logged. When it is present, the parent KFP run is resumed and each
        RAG pattern gets a nested child run written *as the optimizer evaluates it*,
        so the experiment fills in live rather than in one batch at the end.

    Environment variables (required):
        MaaS or role-specific OpenAI-compatible inference credentials. Plus the vector database
        configuration injected from ``db_secret_name``: ``MILVUS_*`` keys
        (at least ``MILVUS_URI``) select Milvus, ``PGVECTOR_*`` keys select
        PGVector, ``NEO4J_*`` keys (at least ``NEO4J_URI`` and ``NEO4J_PASSWORD``)
        select Neo4j.

    Environment variables (optional):
        KFP_MLFLOW_CONFIG, injected by the platform MLflow integration. See
        "MLflow logging" above.
    """
    import json
    import logging
    import math
    import os
    import shutil
    import tempfile
    from pathlib import Path
    from zipfile import ZipFile

    import pandas as pd
    from ai4rag import handler
    from ai4rag.core.experiment.experiment import AI4RAGExperiment
    from ai4rag.core.hpo.gam_opt import GAMOptSettings
    from ai4rag.evaluator import BaseEvaluator, RagasEvaluator, UnitxtEvaluator
    from ai4rag.evaluator.metric import Metrics, RAGMetric
    from ai4rag.rag.embedding.openai_model import OpenAIEmbeddingModel
    from ai4rag.rag.foundation_models.openai_model import OpenAIFoundationModel
    from ai4rag.rag.vector_store import get_vector_store_config
    from ai4rag.search_space.prepare.models import get_embedding_models, get_foundation_models
    from ai4rag.search_space.src.parameter import Parameter
    from ai4rag.search_space.src.search_space import AI4RAGSearchSpace
    from ai4rag.utils.clients.maas_client import create_maas_client
    from ai4rag.utils.docling_io import load_docling_documents
    from ai4rag.utils.event_handler import KFPEventHandler
    from kfp_components.components.training.autorag.shared.assets_generator import (
        build_leaderboard_html,
        generate_notebook_from_template,
        generate_starter_kit,
    )
    from kfp_components.components.training.autorag.shared.direct_models import (
        create_direct_client,
        direct_model_operation,
    )
    from kfp_components.components.training.autorag.shared.model_selection import (
        bind_pattern_models,
        maas_binding,
        validate_model_selection,
    )
    from kfp_components.utils.consts import DEFAULT_AUTORAG_INFERENCE_IMAGE

    logging.basicConfig(level=logging.INFO)
    _logger = logging.getLogger("rag-templates-optimization")
    _logger.addHandler(handler)

    DEFAULT_METRIC = Metrics.OVERALL_SCORE.name

    DEFAULT_MAX_RAG_PATTERNS = 5
    MIN_MAX_RAG_PATTERNS_RANGE = (4, 10)

    # custom:overall_score aggregates the outputs of the evaluators enabled for the preset.
    PRESET_EVALUATORS = {
        "speed": frozenset({"unitxt", "custom"}),
        "balanced": frozenset({"unitxt", "ragas", "custom"}),
    }
    LEGACY_METRIC_PREFERENCES = {"faithfulness": "ragas"}
    PRESET_SETTINGS = {
        "speed": {"inference_max_threads": 10, "warm_start_strategy": "greedy"},
        "balanced": {
            "inference_max_threads": 4,
            "warm_start_strategy": "balanced",
            "fields_to_balance": ["foundation_model", "embedding_model", "chunking_method"],
        },
    }
    PRESET_KG_EXTRACTION_CONFIG = {
        "speed": {"mode": "constrained"},
        "balanced": {
            "mode": "free",
            "max_entities_per_chunk": 5,
            "max_relationships_per_chunk": 5,
        },
    }
    PRESET_GRAPH_RETRIEVAL_CONFIG = {
        # Use AI4RAG's Neo4j graph-retrieval defaults for the speed preset.
        "speed": {},
        "balanced": {
            "entity_pivot_limit": 3,
            "entity_relationship_hops": 2,
            "relationship_neighbor_limit": 5,
        },
    }

    def _build_evaluators(
        foundation_models: list[OpenAIFoundationModel],
        embedding_models: list[OpenAIEmbeddingModel],
        active_evaluators: frozenset[str],
    ) -> list[BaseEvaluator]:
        """Build the evaluators enabled by the selected preset.

        Args:
            foundation_models: Foundation models from the search space; the
                first is used as the RAGAS generation model.
            embedding_models: Embedding models from the search space; the
                first is used by RAGAS.
            active_evaluators: Evaluators enabled by the selected preset.

        Returns:
            Unitxt, plus RAGAS when it is enabled by the selected preset.
        """
        evaluators = [UnitxtEvaluator()]
        if "ragas" in active_evaluators:
            ragas_model = foundation_models[0]
            _logger.info("RAGAS evaluator enabled with model: %s", ragas_model.model_id)
            evaluators.append(RagasEvaluator(model=ragas_model, embedding_model=embedding_models[0]))
        return evaluators

    def _optimization_score(pattern_data: dict) -> float:
        """Return the finite optimization mean, or rank missing/non-finite scores last."""
        evaluation = pattern_data.get("evaluation") or {}
        metrics = evaluation.get("metrics", []) if isinstance(evaluation, dict) else []
        for metric in metrics:
            if not isinstance(metric, dict) or not metric.get("optimization_metric"):
                continue
            scores = metric.get("scores") or {}
            score = scores.get("mean") if isinstance(scores, dict) else None
            if score is not None:
                score = float(score)
                return score if math.isfinite(score) else float("-inf")
        return float("-inf")

    def _replace_nonfinite_values(value):
        """Replace non-finite numbers with null for strict JSON exports."""
        if isinstance(value, dict):
            return {key: _replace_nonfinite_values(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_replace_nonfinite_values(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _generate_output_artifacts(
        patterns_raw: list[dict],
        output_dir: Path,
        input_data_keys: list[str],
        test_data_key: str,
        indexing_pipeline_params: dict,
        bindings: dict,
    ) -> list[dict]:
        """Write per-pattern artefacts (JSON, notebooks, evaluation results)."""
        patterns: list[dict] = []

        ranked_patterns = sorted(
            patterns_raw, key=lambda pattern: _optimization_score(pattern["payload"]), reverse=True
        )
        for rank, pattern in enumerate(ranked_patterns, start=1):
            patt_dir = output_dir / pattern.get("payload").get("name")
            patt_dir.mkdir(parents=True, exist_ok=True)

            pattern_data = pattern.get("payload")
            pattern_data["rank"] = rank
            settings = pattern_data["settings"]
            # Retry with excerpts after a context-window overflow so a large
            # retrieval result does not make the deployed agent unusable.
            settings.setdefault("agentic", {})["enable_context_compression"] = True
            store_binding = settings["store_binding"]
            is_graph_pattern = store_binding["provider_type"] == "neo4j"
            pattern_data["inference"] = {
                "runtime_spec": {
                    "framework": "langgraph",
                    "protocol": "responses",
                    "image": os.getenv("RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE") or DEFAULT_AUTORAG_INFERENCE_IMAGE,
                    "connections": {
                        "maas_secret_name": indexing_pipeline_params.get("maas_secret_name"),
                        "db_secret_name": indexing_pipeline_params.get("db_secret_name"),
                    },
                    "config_map": {
                        "data_key": "agent_config.json",
                        "pattern_fields": [
                            "template_id",
                            "settings.store_binding",
                            "settings.embedding",
                            "settings.retrieval",
                            "settings.generation",
                            "settings.agentic",
                            "inference.runtime_spec.connections",
                        ],
                    },
                }
            }
            pattern_data["indexing"] = {
                "pipeline_spec": {
                    "pipeline_name": indexing_pipeline_params.get("pipeline_name", "documents-indexing-pipeline"),
                    "parameters": {
                        "maas_secret_name": indexing_pipeline_params.get("maas_secret_name"),
                        "db_secret_name": indexing_pipeline_params.get("db_secret_name"),
                        "input_data_secret_name": indexing_pipeline_params.get("input_data_secret_name"),
                        "input_data_bucket_name": indexing_pipeline_params.get("input_data_bucket_name"),
                        "input_data_keys": indexing_pipeline_params.get("input_data_keys"),
                        "batch_size": indexing_pipeline_params.get("batch_size"),
                        "preset": indexing_pipeline_params["preset"],
                        "gpu_acceleration": indexing_pipeline_params["gpu_acceleration"],
                        "ocr_lang": (settings["generation"].get("language") or {}).get("code") or "",
                        "db_provider": indexing_pipeline_params["db_provider"],
                        "collection_name": store_binding["collection_name"],
                        "embedding_model_id": settings["embedding"]["model_id"],
                        "embedding_params": settings["embedding"]["embedding_params"],
                        "foundation_model_id": settings["generation"]["model_id"],
                        "foundation_model_params": {
                            "temperature": settings["generation"]["temperature"],
                            "max_completion_tokens": settings["generation"]["max_completion_tokens"],
                        },
                        "chunking_method": settings["chunking"]["method"],
                        "chunk_size": settings["chunking"]["chunk_size"],
                        "chunk_overlap": settings["chunking"]["chunk_overlap"],
                    },
                    "overrides_allowed": [
                        "input_data_secret_name",
                        "input_data_bucket_name",
                        "input_data_keys",
                        "collection_name",
                        "batch_size",
                        "gpu_acceleration",
                    ],
                }
            }
            if is_graph_pattern:
                pattern_data["indexing"]["pipeline_spec"]["parameters"]["graph_extraction_config"] = settings[
                    "graph_extraction"
                ]

            bind_pattern_models(pattern_data, bindings)

            # Neo4j patterns build and query a knowledge graph, rather than a
            # plain embedding index.  Their notebooks therefore need the graph
            # construction and graph-retrieval flows; other providers retain
            # the standard MaaS notebook pair.
            is_knowledge_graph_pattern = is_graph_pattern
            indexing_notebook_template = (
                "mass_creating_knowledge_graph" if is_knowledge_graph_pattern else "maas_indexing"
            )
            inference_notebook_template = (
                "mass_inference_knowledge_graph" if is_knowledge_graph_pattern else "maas_inference"
            )

            generate_notebook_from_template(
                indexing_notebook_template,
                pattern_data,
                patt_dir / "indexing.ipynb",
                input_data_keys=input_data_keys,
                test_data_key=test_data_key,
            )
            generate_notebook_from_template(
                inference_notebook_template,
                pattern_data,
                patt_dir / "inference.ipynb",
                test_data_key=test_data_key,
            )

            pattern_data = _replace_nonfinite_values(pattern_data)
            with (patt_dir / "pattern.json").open("w", encoding="utf-8") as f:
                json.dump(pattern_data, f, indent=2, ensure_ascii=False, allow_nan=False)

            with (patt_dir / "evaluation_results.json").open("w", encoding="utf-8") as f:
                json.dump(pattern.get("evaluation_results", []), f, indent=2, ensure_ascii=False)

            conversations = pattern.get("conversations")
            if conversations:
                with (patt_dir / "conversations.json").open("w", encoding="utf-8") as f:
                    json.dump(conversations, f, indent=2, ensure_ascii=False)

            patterns.append(pattern_data)

        return patterns

    def _validate_optimization_settings(optimization_settings: dict | None) -> dict:
        """Validate and normalize optimization settings.

        Returns:
            Validated settings dictionary, including the default evaluation limit
            when input is ``None``.

        Raises:
            TypeError: If settings or ``max_number_of_rag_patterns`` have
                wrong types.
            ValueError: If ``max_number_of_rag_patterns`` cannot be parsed as
                an integer or is outside its allowed range.
        """
        if optimization_settings is None:
            return {
                "max_number_of_rag_patterns": DEFAULT_MAX_RAG_PATTERNS,
            }

        if not isinstance(optimization_settings, dict):
            raise TypeError("optimization_settings must be a dictionary.")

        max_rag_patterns = optimization_settings.get("max_number_of_rag_patterns", DEFAULT_MAX_RAG_PATTERNS)
        if isinstance(max_rag_patterns, str):
            try:
                max_rag_patterns = int(max_rag_patterns.strip())
            except ValueError as exc:
                raise ValueError(
                    "optimization_settings.max_number_of_rag_patterns must be a valid integer "
                    f"(e.g. from the pipeline UI); got {max_rag_patterns!r}."
                ) from exc

        if not isinstance(max_rag_patterns, int):
            raise TypeError("optimization_settings.max_number_of_rag_patterns must be an integer.")

        if not MIN_MAX_RAG_PATTERNS_RANGE[0] <= max_rag_patterns <= MIN_MAX_RAG_PATTERNS_RANGE[1]:
            raise ValueError(
                f"optimization_settings.max_number_of_rag_patterns must be in range "
                f"{MIN_MAX_RAG_PATTERNS_RANGE[0]} to {MIN_MAX_RAG_PATTERNS_RANGE[1]}."
            )

        return {
            **optimization_settings,
            "max_number_of_rag_patterns": max_rag_patterns,
        }

    def _get_optimization_metric(metric_id: str | None, *, active_evaluators: frozenset[str]) -> RAGMetric:
        """Resolve a preset-supported ``evaluator:metric`` ID to a ``RAGMetric``.

        Args:
            metric_id: Metric requested via ``optimization_settings.metric``.
                Qualified IDs (for example, ``"unitxt:faithfulness"``) avoid
                ambiguity between evaluator metric names. Unqualified IDs use
                the established RAGAS preference for ``"faithfulness"`` when
                RAGAS is enabled, and otherwise require one enabled metric.
            active_evaluators: Evaluators enabled by the selected preset.

        Returns:
            The resolved metric.

        Raises:
            ValueError: If the metric is unknown, unsupported by the selected
                preset, or ambiguous without an evaluator prefix.
        """
        if metric_id is not None and not isinstance(metric_id, str):
            raise TypeError("optimization_settings.metric must be a string.")
        metric_id = metric_id or DEFAULT_METRIC
        evaluator, separator, metric_name = metric_id.partition(":")
        if not separator:
            metric_name = evaluator
        candidates = [m for m in Metrics if m.name == metric_name and (not separator or m.evaluator == evaluator)]
        if not candidates:
            raise ValueError(
                f"Optimization metric {metric_id!r} is not supported. "
                f"Select one of {sorted(f'{m.evaluator}:{m.name}' for m in Metrics)}."
            )

        available = [m for m in candidates if m.evaluator in active_evaluators]
        if not available:
            raise ValueError(
                f"Optimization metric {metric_id!r} is unavailable for this preset. "
                f"It requires evaluator(s) {sorted({m.evaluator for m in candidates})}, "
                f"but this preset enables {sorted(active_evaluators)}."
            )
        if len(available) > 1:
            preferred_evaluator = LEGACY_METRIC_PREFERENCES.get(metric_name)
            preferred_metric = next((m for m in available if m.evaluator == preferred_evaluator), None)
            if preferred_metric is not None:
                return preferred_metric
            raise ValueError(
                f"Optimization metric {metric_id!r} is ambiguous. Select one of "
                f"{sorted(f'{m.evaluator}:{m.name}' for m in available)}."
            )

        return available[0]

    # -------------------------------------------------------------------------
    # Component logic starts here
    # -------------------------------------------------------------------------

    preset = (preset or "").strip() or "speed"
    if preset not in PRESET_SETTINGS:
        raise ValueError(f"preset must be one of {set(PRESET_SETTINGS)}; got {preset!r}.")

    active_evaluators = PRESET_EVALUATORS[preset]
    preset_cfg = PRESET_SETTINGS[preset]
    inference_max_threads = preset_cfg["inference_max_threads"]
    kg_extraction_config = PRESET_KG_EXTRACTION_CONFIG[preset]
    graph_retrieval_config = PRESET_GRAPH_RETRIEVAL_CONFIG[preset]
    logging.info(
        "Preset %r: inference_max_threads=%d, KG extraction=%s",
        preset,
        inference_max_threads,
        kg_extraction_config,
    )

    from kfp_components.components.training.autorag.shared import database_connection as _database_connection
    from kfp_components.components.training.autorag.shared import mlflow_tracking as _mlflow_tracking
    from kfp_components.components.training.autorag.shared.component_status import component_status_tracker

    status = component_status_tracker(component_status, "rag_templates_optimization")

    # MLflow logging is best-effort and self-disabling: when the platform injects no
    # KFP_MLFLOW_CONFIG, run_logger is a no-op and optimization proceeds unchanged.
    with (
        status,
        _mlflow_tracking.experiment_run_logger(
            run_name=run_name or pipeline_name,
        ) as run_logger,
    ):
        if component_status is not None:
            status.set_metadata(display_name="RAG Templates Optimization Status")
            component_status.metadata["display_name"] = "RAG Templates Optimization Status"
        with status.stage("optimize_templates"):
            direct = bool(embedding_model_secret_name or generation_model_secret_name)
            if direct:
                validate_model_selection(maas_secret_name, embedding_model_secret_name, generation_model_secret_name)
            else:
                maas_base_url, maas_api_key = os.environ["MAAS_BASE_URL"], os.environ["MAAS_API_KEY"]
            backend = _database_connection.normalize_connection(db_provider)

            vector_store_config = get_vector_store_config(backend)
            logging.info("Selected %s database provider.", backend)

            output_dir = Path(rag_patterns.path)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Deployment blueprint stamped into every pattern.json so the indexing
            # pipeline can be reproduced. provider_type/collection_name are added
            # by ai4rag from each pattern's store_binding.
            indexing_pipeline_params = {
                "pipeline_name": "documents-indexing-pipeline",
                "maas_secret_name": maas_secret_name,
                "db_secret_name": db_secret_name,
                "db_provider": db_provider,
                "input_data_secret_name": input_data_secret_name,
                "input_data_bucket_name": input_data_bucket_name,
                "input_data_keys": input_data_keys or [],
                "batch_size": 20,
                "preset": preset,
                "gpu_acceleration": gpu_acceleration,
            }

            if (
                not isinstance(test_data_key, str)
                or not test_data_key.strip()
                or not test_data_key.lower().endswith(".json")
            ):
                raise ValueError("test_data_key must point to a JSON file.")

            settings = _validate_optimization_settings(optimization_settings)
            optimization_metric = _get_optimization_metric(settings.get("metric"), active_evaluators=active_evaluators)

            documents = load_docling_documents(extracted_text)
            benchmark_data = pd.read_json(Path(test_data))

            # --- Reconstruct search space from report ---
            with open(search_space_mps_report, "r", encoding="utf-8") as f:
                search_space_raw: dict[str, Any] = json.load(f)

            bindings = json.loads(Path(model_bindings).read_text(encoding="utf-8")) if model_bindings else None
            if direct:
                if not bindings or bindings.get("type") != "direct":
                    raise ValueError("model_bindings must contain the prepared direct model bindings.")
                clients = {}
                for role, secret_name, dimension in (
                    ("embedding", embedding_model_secret_name, "embedding_model"),
                    ("generation", generation_model_secret_name, "foundation_model"),
                ):
                    role_binding = bindings.get(role, {})
                    ids = role_binding.get("model_ids", [])
                    specs = search_space_raw.get(dimension, [])
                    if not secret_name or len(ids) != 1 or len(specs) != 1 or specs[0].get("model_id") != ids[0]:
                        raise ValueError(
                            f"model_bindings and search-space report must describe one direct {role} model."
                        )
                    clients[role], _, _ = create_direct_client(
                        role,
                        expected_binding={**role_binding, "type": "direct"},
                        expected_model_id=ids[0],
                        secret_name=secret_name,
                    )
                with direct_model_operation("generation", "report restoration"):
                    foundation_models = get_foundation_models(
                        clients["generation"], search_space_raw["foundation_model"], validate=False
                    )
                with direct_model_operation("embedding", "report restoration"):
                    embedding_models = get_embedding_models(
                        clients["embedding"], search_space_raw["embedding_model"], validate=False
                    )
            else:
                maas_client = create_maas_client(base_url=maas_base_url, api_key=maas_api_key)
                foundation_models = get_foundation_models(
                    maas_client, search_space_raw.get("foundation_model", []), validate=False
                )
                embedding_models = get_embedding_models(
                    maas_client, search_space_raw.get("embedding_model", []), validate=False
                )
                if bindings is None:
                    connection = maas_binding(maas_base_url, maas_secret_name)
                    bindings = {
                        "type": "maas",
                        "embedding": {**connection, "model_ids": [model.model_id for model in embedding_models]},
                        "generation": {**connection, "model_ids": [model.model_id for model in foundation_models]},
                    }
                elif bindings.get("type") != "maas":
                    raise ValueError("model_bindings must describe the selected MaaS mode.")

            params: list[Parameter] = []
            for param_name, values in search_space_raw.items():
                if param_name == "foundation_model":
                    values = foundation_models
                elif param_name == "embedding_model":
                    values = embedding_models
                params.append(Parameter(param_name, "C", values=values))

            search_space = AI4RAGSearchSpace(params=params, vector_store_type=backend)

            evaluators = _build_evaluators(
                foundation_models=foundation_models,
                embedding_models=embedding_models,
                active_evaluators=active_evaluators,
            )

            # --- Configure experiment ---
            max_rag_patterns = settings["max_number_of_rag_patterns"]
            # In the worst balanced-preset case, 3 embedding models, 2 LLMs, and
            # 2 chunking methods require 12 warm-start evaluations. Reserve the
            # maximum allowed number of RAG patterns (10) beyond those evaluations.
            optimizer_settings = GAMOptSettings(
                max_evals=12 + MIN_MAX_RAG_PATTERNS_RANGE[1],
                max_iterations=max_rag_patterns,
                warm_start_strategy=preset_cfg["warm_start_strategy"],
                fields_to_balance=preset_cfg.get("fields_to_balance"),
            )

            run_logger.log_header(
                pipeline_name=pipeline_name,
                kfp_run_id=run_id,
                kfp_run_name=run_name,
                preset=preset,
                optimization_metric=f"{optimization_metric.evaluator}:{optimization_metric.name}",
                max_rag_patterns=max_rag_patterns,
                active_evaluators=active_evaluators,
                embedding_models=search_space_raw.get("embedding_model", []),
                generation_models=search_space_raw.get("foundation_model", []),
                model_bindings=bindings,
                test_data_key=test_data_key,
                input_data_bucket_name=input_data_bucket_name,
                input_data_keys=input_data_keys or [],
            )

            # Wrapped so every evaluated pattern is mirrored into a nested MLflow child run
            # the moment ai4rag emits it, rather than in one batch after search() returns.
            event_handler = _mlflow_tracking.MlflowPatternEventHandler(KFPEventHandler(), run_logger)

            rag_exp = AI4RAGExperiment(
                event_handler=event_handler,
                optimizer_settings=optimizer_settings,
                search_space=search_space,
                benchmark_data=benchmark_data,
                vector_store_config=vector_store_config,
                documents=documents,
                optimization_metric=optimization_metric,
                inference_max_threads=inference_max_threads,
                kg_extraction_config=kg_extraction_config,
                graph_retrieval_config=graph_retrieval_config,
                evaluators=evaluators,
            )

            # --- Run the optimization loop ---
            rag_exp.search()

            # --- Generate output artefacts ---
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            patterns = _generate_output_artifacts(
                patterns_raw=event_handler.patterns,
                output_dir=output_dir,
                input_data_keys=input_data_keys or [],
                test_data_key=test_data_key,
                indexing_pipeline_params=indexing_pipeline_params,
                bindings=bindings,
            )
            if patterns:
                run_logger.log_winning_models(patterns[0]["settings"])
            run_logger.log_pattern_artifact_pointers(
                str(rag_patterns.uri),
                [str(pattern.get("name", "")) for pattern in patterns],
            )

            # Keep the ZIP in the task artifact directory, next to the
            # leaderboard and executor logs. ``rag_patterns`` is the
            # directory-shaped output in that directory, so its parent is
            # the stable task-artifact root. The default path assigned to
            # the starter-kit output may point to a separate output directory.
            rag_patterns_path = Path(rag_patterns.path)
            starter_kit_path = rag_patterns_path.parent / "starter_kit" / "starter_kit.zip"
            starter_kit_path.parent.mkdir(parents=True, exist_ok=True)

            rag_patterns_uri = str(rag_patterns.uri).rstrip("/")
            artifact_root_uri = rag_patterns_uri.rsplit("/", 1)[0] if "/" in rag_patterns_uri else rag_patterns_uri
            starter_kit.uri = f"{artifact_root_uri}/starter_kit/starter_kit.zip"
            starter_kit.set_path(str(starter_kit_path))

            if patterns:
                best_pattern = patterns[0]
                with tempfile.TemporaryDirectory() as temp_dir:
                    generated_zip = generate_starter_kit(best_pattern, temp_dir)
                    shutil.copyfile(generated_zip, starter_kit_path)
            else:
                with ZipFile(starter_kit_path, "w"):
                    pass
            starter_kit.metadata["display_name"] = "starter_kit.zip"

            status.record(
                "optimize_templates",
                "completed",
                metrics={
                    "max_rag_patterns": len(patterns),
                    "selected_patterns": [p.get("name", "") for p in patterns],
                },
            )

            rag_patterns.metadata["name"] = "rag_patterns_artifact"
            rag_patterns.metadata["uri"] = rag_patterns.uri
            rag_patterns.metadata["metadata"] = {"patterns": patterns}

        with status.stage("build_leaderboard"):
            html_content = build_leaderboard_html(
                patterns_dir=output_dir,
                optimization_metric=optimization_metric.name,
                optimization_metric_evaluator=optimization_metric.evaluator,
            )

            Path(leaderboard.path).parent.mkdir(parents=True, exist_ok=True)
            with open(leaderboard.path, "w", encoding="utf-8") as f:
                f.write(html_content)
            leaderboard.metadata["display_name"] = "autorag_leaderboard"

        with status.stage("log_mlflow_results"):
            # Child runs were already written live during search(); this closes out the
            # parent with job-level aggregates. KFP owns output artifacts in S3, so
            # MLflow records metrics and metadata only, without copying those files.
            run_logger.finalize()
            mlflow_logged, mlflow_tracking_info = run_logger.result()
            for _key, _value in mlflow_tracking_info.items():
                rag_patterns.metadata[_key] = _value
            status.record(
                "log_mlflow_results",
                "completed",
                metrics={
                    "mlflow_tracking_enabled": run_logger.configured,
                    "mlflow_logged": mlflow_logged,
                    **mlflow_tracking_info,
                },
            )


if __name__ == "__main__":
    from kfp.compiler import Compiler

    Compiler().compile(
        rag_templates_optimization,
        package_path=__file__.replace(".py", "_component.yaml"),
    )
