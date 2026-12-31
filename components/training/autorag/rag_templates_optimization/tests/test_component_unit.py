"""Unit tests for the rag_templates_optimization component.

ai4rag is mocked via ``sys.modules`` so the pure orchestration (metric
resolution, evaluator wiring, artifact generation) is exercised without the
real (heavy) library or any network access.
"""

import inspect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest import mock

import pytest

from ..component import rag_templates_optimization


def test_runtime_uses_installed_kfp_components():
    """Executor imports helpers from the image-installed package."""
    component_dir = Path(__file__).parents[1]
    source = (component_dir / "component.py").read_text(encoding="utf-8")

    assert "embedded_artifact_path" not in source
    assert "dsl.EmbeddedInput" not in source
    assert "kfp_components.components.training.autorag.shared" in source


MOCKED_ENV_VARIABLES = {
    "MAAS_BASE_URL": "https://maas.example.com/v1",
    "MAAS_API_KEY": "test-api-key",
    "MILVUS_URI": "https://milvus.example.com:19530",
}


@dataclass(frozen=True)
class _RAGMetric:
    """Stand-in for ``ai4rag.evaluator.metric.RAGMetric``."""

    name: str
    evaluator: Literal["unitxt", "judge", "ragas", "custom"]
    description: str = ""


class _Metrics:
    """Stand-in for ``ai4rag.evaluator.metric.Metrics``, mirroring its real members.

    Mirrors the production set closely enough to exercise ambiguous names
    (``faithfulness`` scored by both unitxt and RAGAS), an evaluator this
    component never runs (``judge``), and the ``custom`` aggregate.
    """

    ANSWER_CORRECTNESS = _RAGMetric("answer_correctness", "unitxt")
    FAITHFULNESS = _RAGMetric("faithfulness", "unitxt")
    CONTEXT_CORRECTNESS = _RAGMetric("context_correctness", "unitxt")
    JUDGE_ANSWER_RELEVANCE = _RAGMetric("answer_relevance", "judge")
    RAGAS_FAITHFULNESS = _RAGMetric("faithfulness", "ragas")
    RAGAS_ANSWER_RELEVANCY = _RAGMetric("answer_relevancy", "ragas")
    RAGAS_CONTEXT_PRECISION = _RAGMetric("context_precision", "ragas")
    RAGAS_CONTEXT_RECALL = _RAGMetric("context_recall", "ragas")
    OVERALL_SCORE = _RAGMetric("overall_score", "custom")

    def __iter__(self):
        return (v for v in vars(type(self)).values() if isinstance(v, _RAGMetric))


def _make_ai4rag_mocks() -> SimpleNamespace:
    """Build mock ai4rag modules wired into sys.modules for the component body."""
    experiment_cls = mock.MagicMock(name="AI4RAGExperiment")
    gam_opt_settings_cls = mock.MagicMock(name="GAMOptSettings")
    unitxt_evaluator_cls = mock.MagicMock(name="UnitxtEvaluator")
    ragas_evaluator_cls = mock.MagicMock(name="RagasEvaluator")
    get_vector_store_config = mock.MagicMock(name="get_vector_store_config")
    get_foundation_models = mock.MagicMock(name="get_foundation_models", return_value=[mock.MagicMock(model_id="fm-0")])
    get_embedding_models = mock.MagicMock(name="get_embedding_models", return_value=[mock.MagicMock(model_id="em-0")])
    parameter_cls = mock.MagicMock(name="Parameter")
    search_space_cls = mock.MagicMock(name="AI4RAGSearchSpace")
    build_leaderboard_html = mock.MagicMock(name="build_leaderboard_html", return_value="<html></html>")
    generate_notebook_from_template = mock.MagicMock(name="generate_notebook_from_template")
    load_docling_documents = mock.MagicMock(name="load_docling_documents", return_value=["doc"])
    create_maas_client = mock.MagicMock(name="create_maas_client")
    event_handler_cls = mock.MagicMock(name="KFPEventHandler")
    event_handler_cls.return_value.patterns = []
    # Real pandas/numpy must never be imported inside a `sys.modules` patch: exiting the
    # patch restores the *entire* dict snapshot, purging whatever got cached during the
    # `with` block (including numpy's C extension) and breaking the next test's import.
    pandas_mock = mock.MagicMock(name="pandas")

    experiment_module = mock.MagicMock()
    experiment_module.AI4RAGExperiment = experiment_cls

    gam_opt_module = mock.MagicMock()
    gam_opt_module.GAMOptSettings = gam_opt_settings_cls

    evaluator_module = mock.MagicMock()
    evaluator_module.BaseEvaluator = mock.MagicMock(name="BaseEvaluator")
    evaluator_module.UnitxtEvaluator = unitxt_evaluator_cls
    evaluator_module.RagasEvaluator = ragas_evaluator_cls

    metric_module = mock.MagicMock()
    metric_module.Metrics = _Metrics()
    metric_module.RAGMetric = _RAGMetric

    embedding_model_module = mock.MagicMock()
    embedding_model_module.OpenAIEmbeddingModel = mock.MagicMock(name="OpenAIEmbeddingModel")

    foundation_model_module = mock.MagicMock()
    foundation_model_module.OpenAIFoundationModel = mock.MagicMock(name="OpenAIFoundationModel")

    vector_store_module = mock.MagicMock()
    vector_store_module.get_vector_store_config = get_vector_store_config

    search_space_models_module = mock.MagicMock()
    search_space_models_module.get_foundation_models = get_foundation_models
    search_space_models_module.get_embedding_models = get_embedding_models

    parameter_module = mock.MagicMock()
    parameter_module.Parameter = parameter_cls

    search_space_module = mock.MagicMock()
    search_space_module.AI4RAGSearchSpace = search_space_cls

    assets_generator_module = mock.MagicMock()
    assets_generator_module.build_leaderboard_html = build_leaderboard_html
    assets_generator_module.generate_notebook_from_template = generate_notebook_from_template

    def _mock_generate_starter_kit(_pattern, output_dir):
        generated_zip = Path(output_dir) / "starter_kit.zip"
        generated_zip.write_bytes(b"generated zip")
        return generated_zip

    assets_generator_module.generate_starter_kit = mock.MagicMock(name="generate_starter_kit")
    assets_generator_module.generate_starter_kit.side_effect = _mock_generate_starter_kit

    maas_client_module = mock.MagicMock()
    maas_client_module.create_maas_client = create_maas_client

    docling_io_module = mock.MagicMock()
    docling_io_module.load_docling_documents = load_docling_documents

    event_handler_module = mock.MagicMock()
    event_handler_module.KFPEventHandler = event_handler_cls

    ai4rag_top = mock.MagicMock()
    # A real handler avoids `record.levelno >= hdlr.level` blowing up on a
    # MagicMock when the component logs through it.
    ai4rag_top.handler = logging.NullHandler()

    modules = {
        "ai4rag": ai4rag_top,
        "ai4rag.core": mock.MagicMock(),
        "ai4rag.core.experiment": mock.MagicMock(),
        "ai4rag.core.experiment.experiment": experiment_module,
        "ai4rag.core.hpo": mock.MagicMock(),
        "ai4rag.core.hpo.gam_opt": gam_opt_module,
        "ai4rag.evaluator": evaluator_module,
        "ai4rag.evaluator.metric": metric_module,
        "ai4rag.rag": mock.MagicMock(),
        "ai4rag.rag.embedding": mock.MagicMock(),
        "ai4rag.rag.embedding.openai_model": embedding_model_module,
        "ai4rag.rag.foundation_models": mock.MagicMock(),
        "ai4rag.rag.foundation_models.openai_model": foundation_model_module,
        "ai4rag.rag.template": mock.MagicMock(),
        "ai4rag.rag.vector_store": vector_store_module,
        "ai4rag.search_space": mock.MagicMock(),
        "ai4rag.search_space.prepare": mock.MagicMock(),
        "ai4rag.search_space.prepare.models": search_space_models_module,
        "ai4rag.search_space.src": mock.MagicMock(),
        "ai4rag.search_space.src.parameter": parameter_module,
        "ai4rag.search_space.src.search_space": search_space_module,
        "ai4rag.utils": mock.MagicMock(),
        "kfp_components.components.training.autorag.shared.assets_generator": assets_generator_module,
        "ai4rag.utils.clients": mock.MagicMock(),
        "ai4rag.utils.clients.maas_client": maas_client_module,
        "ai4rag.utils.docling_io": docling_io_module,
        "ai4rag.utils.event_handler": event_handler_module,
        "pandas": pandas_mock,
    }

    return SimpleNamespace(
        modules=modules,
        AI4RAGExperiment=experiment_cls,
        UnitxtEvaluator=unitxt_evaluator_cls,
        RagasEvaluator=ragas_evaluator_cls,
        get_vector_store_config=get_vector_store_config,
        get_foundation_models=get_foundation_models,
        get_embedding_models=get_embedding_models,
        build_leaderboard_html=build_leaderboard_html,
        generate_notebook_from_template=generate_notebook_from_template,
        generate_starter_kit=assets_generator_module.generate_starter_kit,
        create_maas_client=create_maas_client,
        KFPEventHandler=event_handler_cls,
        AI4RAGSearchSpace=search_space_cls,
        pandas=pandas_mock,
    )


def _write_json(path: Path, data) -> None:
    """Write ``data`` as JSON to ``path``."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _pattern_payload(name: str, optimization_score: float | None = None) -> dict:
    """Build a pattern payload with the ai4rag ``settings`` shape used for artifact generation."""
    payload = {
        "name": name,
        "template_id": "agentic_rag",
        "settings": {
            "store_binding": {"provider_type": "milvus", "collection_name": f"{name}-collection"},
            "embedding": {"model_id": "em-0", "embedding_params": {}},
            "generation": {"model_id": "fm-0", "temperature": 0.2, "max_completion_tokens": 2048},
            "chunking": {"method": "recursive", "chunk_size": 512, "chunk_overlap": 64},
        },
    }
    if optimization_score is not None:
        payload["evaluation"] = {
            "metrics": [{"name": "overall_score", "scores": {"mean": optimization_score}, "optimization_metric": True}]
        }
    return payload


def _artifacts(tmp_path: Path):
    """Build Output[Artifact]/HTML mocks with real, writable ``.path`` values."""
    rag_patterns = mock.MagicMock()
    rag_patterns.path = str(tmp_path / "rag_patterns")
    rag_patterns.uri = "gs://bucket/rag_patterns"
    rag_patterns.metadata = {}

    leaderboard_html = mock.MagicMock()
    leaderboard_html.path = str(tmp_path / "leaderboard.html")
    leaderboard_html.metadata = {}

    return rag_patterns, leaderboard_html


def _write_search_space_report(tmp_path: Path) -> str:
    """Write a minimal, valid search_space_mps_report fixture; return its path.

    ``test_data`` needs no fixture of its own: ``pandas`` is mocked, so
    ``pd.read_json`` never touches the filesystem.
    """
    search_space_path = tmp_path / "search_space_report.json"
    _write_json(
        search_space_path,
        {
            "foundation_model": [{"model_id": "fm-0"}],
            "embedding_model": [{"model_id": "em-0"}],
            "chunk_size": [256, 512],
        },
    )
    return str(search_space_path)


class TestRagTemplatesOptimizationInterface:
    """Static interface checks."""

    def test_component_function_exists(self):
        """Component factory exists and exposes python_func."""
        assert callable(rag_templates_optimization)
        assert hasattr(rag_templates_optimization, "python_func")

    def test_component_has_expected_interface(self):
        """Component has the expected parameters; evaluators is no longer configurable."""
        sig = inspect.signature(rag_templates_optimization.python_func)
        params = list(sig.parameters)
        for name in (
            "extracted_text",
            "test_data",
            "search_space_mps_report",
            "rag_patterns",
            "test_data_key",
            "maas_secret_name",
            "db_secret_name",
            "input_data_secret_name",
            "input_data_bucket_name",
            "leaderboard",
            "optimization_settings",
            "input_data_keys",
            "component_status",
            "preset",
        ):
            assert name in params
        assert "evaluators" not in params
        for name in ("db_secret_name", "input_data_secret_name", "input_data_bucket_name"):
            assert sig.parameters[name].default is inspect.Parameter.empty
        assert sig.parameters["preset"].default == "speed"
        assert sig.parameters["component_status"].default is None
        assert sig.parameters["db_provider"].default == ""
        assert "provider" not in params


class TestRagTemplatesOptimizationValidation:
    """Validation failures that must surface before any ai4rag work is done."""

    def test_preset_validation_rejects_invalid(self, tmp_path):
        """Invalid preset raises ValueError before touching env vars or ai4rag."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match="preset must be one of"):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "td.json"),
                    search_space_mps_report=str(tmp_path / "r.json"),
                    rag_patterns=rag_patterns,
                    test_data_key="key.json",
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                    preset="invalid",
                )

    def test_missing_maas_env_raises_key_error(self, tmp_path):
        """Missing MaaS env vars raise KeyError."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch.dict("sys.modules", mocks.modules):
                with pytest.raises(KeyError):
                    rag_templates_optimization.python_func(
                        extracted_text=str(tmp_path / "ext"),
                        test_data=str(tmp_path / "td.json"),
                        search_space_mps_report=str(tmp_path / "r.json"),
                        rag_patterns=rag_patterns,
                        test_data_key="key.json",
                        maas_secret_name="maas-secret",
                        db_secret_name="vector-db-secret",
                        input_data_secret_name="s3-secret",
                        input_data_bucket_name="bucket",
                        leaderboard=leaderboard_html,
                    )

    @mock.patch.dict("os.environ", {"MAAS_BASE_URL": "https://maas.example.com/v1", "MAAS_API_KEY": "key"}, clear=True)
    def test_missing_vector_db_env_raises_value_error(self, tmp_path):
        """Absent MILVUS_*/PGVECTOR_* env vars raise a descriptive ValueError."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match="No vector database configuration found"):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "td.json"),
                    search_space_mps_report=str(tmp_path / "r.json"),
                    rag_patterns=rag_patterns,
                    test_data_key="key.json",
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                )

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    @pytest.mark.parametrize("test_data_key", [None, "", "  ", "data/test.txt"])
    def test_invalid_test_data_key_raises_value_error(self, tmp_path, test_data_key):
        """test_data_key must be a non-empty string pointing at a .json file."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match="test_data_key must point to a JSON file"):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "td.json"),
                    search_space_mps_report=str(tmp_path / "r.json"),
                    rag_patterns=rag_patterns,
                    test_data_key=test_data_key,
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                )

    @pytest.mark.parametrize("limit", [1, 3, 11])
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_invalid_max_rag_patterns_raises_value_error(self, tmp_path, limit):
        """Out-of-range max_number_of_rag_patterns raises before any ai4rag work."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match="max_number_of_rag_patterns must be in range"):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "td.json"),
                    search_space_mps_report=str(tmp_path / "r.json"),
                    rag_patterns=rag_patterns,
                    test_data_key="key.json",
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                    optimization_settings={"max_number_of_rag_patterns": limit},
                )


class TestRagTemplatesOptimizationMetricResolution:
    """Metric resolution enforces the evaluator policy for each preset."""

    @pytest.mark.parametrize(
        ("preset", "metric_id", "expected_evaluator", "expects_ragas"),
        [
            ("speed", "unitxt:faithfulness", "unitxt", False),
            ("speed", "faithfulness", "unitxt", False),
            ("speed", "custom:overall_score", "custom", False),
            ("balanced", "unitxt:faithfulness", "unitxt", True),
            ("balanced", "faithfulness", "ragas", True),
            ("balanced", "ragas:context_precision", "ragas", True),
            ("balanced", "custom:overall_score", "custom", True),
        ],
    )
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_resolves_to_expected_evaluator(self, tmp_path, preset, metric_id, expected_evaluator, expects_ragas):
        """The resolved RAGMetric is the one this component actually optimizes for."""
        mocks = _make_ai4rag_mocks()
        search_space_path = _write_search_space_report(tmp_path)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
                optimization_settings={"metric": metric_id} if metric_id else None,
                preset=preset,
            )

        resolved_metric = mocks.AI4RAGExperiment.call_args.kwargs["optimization_metric"]
        assert resolved_metric.evaluator == expected_evaluator
        mocks.UnitxtEvaluator.assert_called_once_with()
        if expects_ragas:
            mocks.RagasEvaluator.assert_called_once_with(
                model=mocks.get_foundation_models.return_value[0],
                embedding_model=mocks.get_embedding_models.return_value[0],
            )
        else:
            mocks.RagasEvaluator.assert_not_called()

        # The evaluator must travel with the name, or the leaderboard can't tell apart
        # metrics that collide across evaluators (e.g. unitxt vs RAGAS "faithfulness")
        # and ends up pinning/labeling the wrong evaluator's column.
        leaderboard_kwargs = mocks.build_leaderboard_html.call_args.kwargs
        assert leaderboard_kwargs["optimization_metric"] == resolved_metric.name
        assert leaderboard_kwargs["optimization_metric_evaluator"] == resolved_metric.evaluator

    @pytest.mark.parametrize(
        ("preset", "metric_id", "match"),
        [
            ("speed", "ragas:context_precision", "is unavailable for this preset"),
            ("balanced", "answer_relevance", "is unavailable for this preset"),
            ("speed", "nonexistent_metric", "is not supported"),
        ],
    )
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_rejects_invalid_metric_for_preset(self, tmp_path, preset, metric_id, match):
        """Unknown, ambiguous, and preset-disabled metrics are rejected."""
        mocks = _make_ai4rag_mocks()
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match=match):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "td.json"),
                    search_space_mps_report=str(tmp_path / "r.json"),
                    rag_patterns=rag_patterns,
                    test_data_key="key.json",
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                    optimization_settings={"metric": metric_id},
                    preset=preset,
                )


class TestRagTemplatesOptimizationRun:
    """End-to-end orchestration: evaluator wiring, artifact generation, leaderboard."""

    @pytest.mark.parametrize("invalid_score", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize(
        ("inference_image", "expected_image"),
        [
            (None, "quay.io/opendatahub/odh-autorag-inference:odh-stable"),
            ("", "quay.io/opendatahub/odh-autorag-inference:odh-stable"),
            ("quay.io/example/autorag-inference:test", "quay.io/example/autorag-inference:test"),
        ],
    )
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_nonfinite_scores_rank_last_and_do_not_select_starter_kit(
        self, tmp_path, invalid_score, inference_image, expected_image
    ):
        """Execute KFP's component code and verify exported ranks and inference images."""
        from kfp_components.components.training.autorag.shared.assets_generator.leaderboard import (
            build_leaderboard_html,
        )

        mocks = _make_ai4rag_mocks()
        mocks.build_leaderboard_html.side_effect = build_leaderboard_html
        mocks.KFPEventHandler.return_value.patterns = [
            {"payload": _pattern_payload(name, optimization_score=score)}
            for name, score in [("pattern_weak", 0.1), ("pattern_invalid", invalid_score), ("pattern_best", 0.9)]
        ]
        search_space_path = _write_search_space_report(tmp_path)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)
        starter_kit = mock.MagicMock()
        starter_kit.path = str(tmp_path / "starter_kit" / "starter_kit.zip")
        starter_kit.uri = "gs://bucket/starter_kit"
        starter_kit.metadata = {}
        generated_namespace = {}
        exec(rag_templates_optimization.component_spec.implementation.container.command[-1], generated_namespace)

        def reject_constant(value):
            raise ValueError(f"Non-standard JSON constant: {value}")

        with (
            mock.patch.dict("sys.modules", mocks.modules),
            mock.patch.dict(
                "os.environ",
                {"RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE": inference_image} if inference_image is not None else {},
            ),
        ):
            generated_namespace["rag_templates_optimization"](
                extracted_text=str(tmp_path / "extracted"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="data/test.json",
                maas_secret_name="maas-connection",
                db_secret_name="vector-db-connection",
                input_data_secret_name="s3-input-connection",
                input_data_bucket_name="customer-docs",
                leaderboard=leaderboard_html,
                starter_kit=starter_kit,
            )

        expected_order = ["pattern_best", "pattern_weak", "pattern_invalid"]
        patterns = rag_patterns.metadata["metadata"]["patterns"]
        assert [pattern["name"] for pattern in patterns] == expected_order
        for rank, pattern in enumerate(patterns, start=1):
            assert pattern["rank"] == rank
            pattern_path = Path(rag_patterns.path) / pattern["name"] / "pattern.json"
            exported = json.loads(pattern_path.read_text(encoding="utf-8"), parse_constant=reject_constant)
            runtime_spec = exported["inference"]["runtime_spec"]
            assert runtime_spec["image"] == expected_image
            assert runtime_spec["framework"] == "langgraph"
            assert runtime_spec["protocol"] == "responses"
            assert runtime_spec["connections"] == {
                "maas_secret_name": "maas-connection",
                "db_secret_name": "vector-db-connection",
            }
            assert runtime_spec["config_map"] == {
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
            }
            assert exported["rank"] == rank
            mean = exported["evaluation"]["metrics"][0]["scores"]["mean"]
            assert mean == {"pattern_best": 0.9, "pattern_weak": 0.1, "pattern_invalid": None}[pattern["name"]]
            assert exported == pattern

        mocks.generate_starter_kit.assert_called_once()
        assert mocks.generate_starter_kit.call_args.args[0]["name"] == "pattern_best"
        html = Path(leaderboard_html.path).read_text(encoding="utf-8")
        positions = [html.index(name) for name in expected_order]
        assert positions == sorted(positions)

    @pytest.mark.parametrize("template_id", ["agentic_rag", "sequential_rag"])
    @pytest.mark.parametrize(
        ("score_a", "score_b", "expected_order"),
        [
            (0.9, 0.95, ["pattern_b", "pattern_a"]),
            (0.90002, 0.90001, ["pattern_a", "pattern_b"]),
            (0.9, 0.9, ["pattern_b", "pattern_a"]),
            (None, 0.95, ["pattern_b", "pattern_a"]),
            (0.9, None, ["pattern_a", "pattern_b"]),
        ],
    )
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_full_run_speed_wires_unitxt_and_writes_patterns(
        self, tmp_path, template_id, score_a, score_b, expected_order
    ):
        """Exported ranks agree with the HTML leaderboard and selected starter kit."""
        from kfp_components.components.training.autorag.shared.assets_generator.leaderboard import (
            build_leaderboard_html,
        )

        mocks = _make_ai4rag_mocks()
        mocks.build_leaderboard_html.side_effect = build_leaderboard_html
        mocks.get_vector_store_config.return_value = mock.MagicMock(name="vector_store_config")
        search_space_path = _write_search_space_report(tmp_path)
        mocks.KFPEventHandler.return_value.patterns = [
            {
                "payload": _pattern_payload("pattern_b", optimization_score=score_b),
                "evaluation_results": [{"metric": "faithfulness", "score": score_b}],
            },
            {
                "payload": _pattern_payload("pattern_a", optimization_score=score_a),
                "evaluation_results": [{"metric": "faithfulness", "score": score_a}],
                "conversations": [{"conversation_id": "case-0000", "question": "What is RAG?"}],
            },
        ]
        for pattern in mocks.KFPEventHandler.return_value.patterns:
            pattern["payload"]["template_id"] = template_id
        rag_patterns, leaderboard_html = _artifacts(tmp_path)
        starter_kit = mock.MagicMock()
        starter_kit.path = str(tmp_path / "starter_kit" / "starter_kit.zip")
        starter_kit.uri = "gs://bucket/starter_kit"
        starter_kit.metadata = {}

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "extracted"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="data/test.json",
                maas_secret_name="maas-connection",
                db_secret_name="vector-db-connection",
                input_data_secret_name="s3-input-connection",
                input_data_bucket_name="customer-docs",
                leaderboard=leaderboard_html,
                starter_kit=starter_kit,
                input_data_keys=["data/docs/", "data/manuals/"],
            )

        mocks.create_maas_client.assert_called_once_with(
            base_url="https://maas.example.com/v1",
            api_key="test-api-key",
        )
        mocks.get_vector_store_config.assert_called_once_with("milvus")
        assert mocks.AI4RAGSearchSpace.call_args.kwargs["vector_store_type"] == "milvus"

        mocks.UnitxtEvaluator.assert_called_once_with()
        mocks.RagasEvaluator.assert_not_called()
        exp_kwargs = mocks.AI4RAGExperiment.call_args.kwargs
        assert exp_kwargs["evaluators"] == [mocks.UnitxtEvaluator.return_value]
        assert exp_kwargs["optimization_metric"].name == "overall_score"
        assert exp_kwargs["kg_extraction_config"] == {"mode": "constrained"}
        mocks.AI4RAGExperiment.return_value.search.assert_called_once()

        pattern_dir = Path(rag_patterns.path) / "pattern_a"
        assert (pattern_dir / "pattern.json").exists()
        assert (pattern_dir / "evaluation_results.json").exists()
        assert (pattern_dir / "conversations.json").exists()
        assert json.loads((pattern_dir / "conversations.json").read_text(encoding="utf-8")) == [
            {"conversation_id": "case-0000", "question": "What is RAG?"}
        ]
        assert not (Path(rag_patterns.path) / "pattern_b" / "conversations.json").exists()
        mocks.generate_starter_kit.assert_called_once()
        selected_pattern, generated_dir = mocks.generate_starter_kit.call_args.args
        assert selected_pattern["name"] == expected_order[0]
        assert selected_pattern["rank"] == 1
        assert selected_pattern["template_id"] == template_id
        assert generated_dir != str(rag_patterns.path)
        assert Path(starter_kit.path).read_bytes() == b"generated zip"
        assert starter_kit.uri == "gs://bucket/starter_kit/starter_kit.zip"
        assert starter_kit.metadata["display_name"] == "starter_kit.zip"

        # The whole list reaches both the indexing blueprint and the notebook.
        pattern_json = json.loads((pattern_dir / "pattern.json").read_text(encoding="utf-8"))
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["input_data_keys"] == [
            "data/docs/",
            "data/manuals/",
        ]
        assert pattern_json["indexing"]["pipeline_spec"]["pipeline_name"] == "documents-indexing-pipeline"
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["preset"] == "speed"
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["gpu_acceleration"] is False
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["foundation_model_id"] == "fm-0"
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["foundation_model_params"] == {
            "temperature": 0.2,
            "max_completion_tokens": 2048,
        }
        assert pattern_json["template_id"] == template_id
        assert pattern_json["settings"]["agentic"]["enable_context_compression"] is True
        assert "graph_extraction_config" not in pattern_json["indexing"]["pipeline_spec"]["parameters"]
        indexing_notebook_call = next(
            call for call in mocks.generate_notebook_from_template.call_args_list if call.args[0] == "maas_indexing"
        )
        assert all(
            call.args[1]["template_id"] == template_id for call in mocks.generate_notebook_from_template.call_args_list
        )
        assert indexing_notebook_call.kwargs["input_data_keys"] == ["data/docs/", "data/manuals/"]
        assert indexing_notebook_call.kwargs["test_data_key"] == "data/test.json"
        assert rag_patterns.metadata["name"] == "rag_patterns_artifact"
        assert rag_patterns.metadata["uri"] == "gs://bucket/rag_patterns"
        exported_patterns = rag_patterns.metadata["metadata"]["patterns"]
        assert [pattern["name"] for pattern in exported_patterns] == expected_order
        for expected_rank, pattern in enumerate(exported_patterns, start=1):
            assert type(pattern["rank"]) is int
            assert pattern["rank"] == expected_rank
            pattern_path = Path(rag_patterns.path) / pattern["name"] / "pattern.json"
            assert json.loads(pattern_path.read_text(encoding="utf-8")) == pattern

        mocks.build_leaderboard_html.assert_called_once()
        html = Path(leaderboard_html.path).read_text(encoding="utf-8")
        assert html.index(expected_order[0]) < html.index(expected_order[1])
        assert leaderboard_html.metadata["display_name"] == "autorag_leaderboard"

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_balanced_preset_uses_free_capped_kg_extraction(self, tmp_path):
        """Balanced uses free-form KG extraction capped at five nodes and edges per chunk."""
        mocks = _make_ai4rag_mocks()
        mocks.get_vector_store_config.return_value = mock.MagicMock(name="vector_store_config")
        search_space_path = _write_search_space_report(tmp_path)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "extracted"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="data/test.json",
                maas_secret_name="maas-connection",
                db_secret_name="vector-db-connection",
                input_data_secret_name="s3-input-connection",
                input_data_bucket_name="customer-docs",
                leaderboard=leaderboard_html,
                preset="balanced",
            )

        assert mocks.AI4RAGExperiment.call_args.kwargs["kg_extraction_config"] == {
            "mode": "free",
            "max_entities_per_chunk": 5,
            "max_relationships_per_chunk": 5,
        }
        assert mocks.AI4RAGExperiment.call_args.kwargs["graph_retrieval_config"] == {
            "entity_pivot_limit": 3,
            "entity_relationship_hops": 2,
            "relationship_neighbor_limit": 5,
        }

    @mock.patch.dict(
        "os.environ",
        {
            "MAAS_BASE_URL": "https://maas.example.com/v1",
            "MAAS_API_KEY": "test-api-key",
            "PGVECTOR_HOST": "pg.example.com",
        },
        clear=True,
    )
    def test_pgvector_provider_detected_from_env(self, tmp_path):
        """PGVECTOR_* env vars select the pgvector backend when no MILVUS_* keys are set."""
        mocks = _make_ai4rag_mocks()
        search_space_path = _write_search_space_report(tmp_path)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
            )

        mocks.get_vector_store_config.assert_called_once_with("pgvector")
        assert mocks.AI4RAGSearchSpace.call_args.kwargs["vector_store_type"] == "pgvector"

    @mock.patch.dict(
        "os.environ",
        {
            "MAAS_BASE_URL": "https://maas.example.com/v1",
            "MAAS_API_KEY": "test-api-key",
            "NEO4J_URI": "neo4j://neo4j.example.com:7687",
            "NEO4J_PASSWORD": "s3cr3t",
        },
        clear=True,
    )
    def test_neo4j_provider_detected_from_env(self, tmp_path):
        """Neo4j patterns use graph notebooks when no MILVUS_* or PGVECTOR_* keys are set."""
        mocks = _make_ai4rag_mocks()
        mocks.create_maas_client.return_value = mock.MagicMock()
        search_space_path = _write_search_space_report(tmp_path)
        neo4j_pattern = _pattern_payload("pattern_a")
        neo4j_pattern["template_id"] = "agentic_graph_rag"
        neo4j_pattern["settings"]["store_binding"]["provider_type"] = "neo4j"
        neo4j_pattern["settings"]["graph_extraction"] = {"mode": "constrained"}
        mocks.KFPEventHandler.return_value.patterns = [
            {"payload": neo4j_pattern, "evaluation_results": []},
        ]
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "td.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
            )

        mocks.get_vector_store_config.assert_called_once_with("neo4j")
        assert mocks.AI4RAGSearchSpace.call_args.kwargs["vector_store_type"] == "neo4j"
        assert [call.args[0] for call in mocks.generate_notebook_from_template.call_args_list] == [
            "mass_creating_knowledge_graph",
            "mass_inference_knowledge_graph",
        ]
        pattern_json = json.loads((Path(rag_patterns.path) / "pattern_a" / "pattern.json").read_text(encoding="utf-8"))
        assert pattern_json["template_id"] == "agentic_graph_rag"
        assert pattern_json["indexing"]["pipeline_spec"]["parameters"]["graph_extraction_config"] == {
            "mode": "constrained"
        }

    def test_missing_vector_db_env_raises_value_error(self, tmp_path):
        """Absent MILVUS_*/PGVECTOR_* env vars raise a descriptive ValueError."""
        mocks = _make_ai4rag_mocks()
        mocks.create_maas_client.return_value = mock.MagicMock()

        rag_patterns = mock.MagicMock()
        rag_patterns.path = str(tmp_path / "out")
        rag_patterns.metadata = {}

        leaderboard_html = mock.MagicMock()
        leaderboard_html.path = str(tmp_path / "leaderboard.html")
        leaderboard_html.metadata = {}

        with mock.patch.dict(
            "os.environ",
            {
                "MAAS_BASE_URL": "https://maas.example.com/v1",
                "MAAS_API_KEY": "test-api-key",
                "NEO4J_HOME": "/opt/neo4j",
            },
            clear=True,
        ):
            with mock.patch.dict("sys.modules", mocks.modules):
                with pytest.raises(ValueError, match="No vector database configuration found"):
                    rag_templates_optimization.python_func(
                        extracted_text=str(tmp_path / "ext"),
                        test_data=str(tmp_path / "td.json"),
                        search_space_mps_report=str(tmp_path / "r.yml"),
                        rag_patterns=rag_patterns,
                        test_data_key="key.json",
                        maas_secret_name="maas-secret",
                        db_secret_name="vector-db-secret",
                        input_data_secret_name="s3-secret",
                        input_data_bucket_name="bucket",
                        leaderboard=leaderboard_html,
                    )

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_none_input_data_keys_defaults_to_empty_list(self, tmp_path):
        """A None input_data_keys is normalized to [] in the indexing pipeline params."""
        mocks = _make_ai4rag_mocks()
        search_space_path = _write_search_space_report(tmp_path)
        mocks.KFPEventHandler.return_value.patterns = [
            {"payload": _pattern_payload("pattern_a"), "evaluation_results": []},
        ]
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
                input_data_keys=None,
            )

        pattern_json = json.loads((Path(rag_patterns.path) / "pattern_a" / "pattern.json").read_text(encoding="utf-8"))
        indexing_params = pattern_json["indexing"]["pipeline_spec"]["parameters"]
        assert indexing_params["input_data_keys"] == []

        indexing_notebook_call = next(
            call for call in mocks.generate_notebook_from_template.call_args_list if call.args[0] == "maas_indexing"
        )
        assert indexing_notebook_call.kwargs["input_data_keys"] == []

    @pytest.mark.parametrize("preset", ["speed", "balanced"])
    @pytest.mark.parametrize("language_code", ["en", "zh", None])
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_indexing_blueprint_preserves_extraction_settings_and_input_data_keys(
        self, tmp_path, preset, language_code
    ):
        """Deployment retains the extraction preset, GPU choice, OCR language and every document location.

        The notebook is the manual route to the same corpus the pipeline built,
        so dropping locations here would silently produce a smaller index.
        """
        mocks = _make_ai4rag_mocks()
        search_space_path = _write_search_space_report(tmp_path)
        mocks.KFPEventHandler.return_value.patterns = [
            {"payload": _pattern_payload("pattern_a"), "evaluation_results": []},
        ]
        if language_code is not None:
            mocks.KFPEventHandler.return_value.patterns[0]["payload"]["settings"]["generation"]["language"] = {
                "code": language_code,
            }
        rag_patterns, leaderboard_html = _artifacts(tmp_path)
        keys = ["data/manuals/", "data/reports/"]

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=search_space_path,
                rag_patterns=rag_patterns,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
                input_data_keys=keys,
                preset=preset,
                gpu_acceleration=True,
            )

        pattern_json = json.loads((Path(rag_patterns.path) / "pattern_a" / "pattern.json").read_text(encoding="utf-8"))
        indexing_spec = pattern_json["indexing"]["pipeline_spec"]
        assert indexing_spec["parameters"]["input_data_keys"] == keys
        assert indexing_spec["parameters"]["preset"] == preset
        assert indexing_spec["parameters"]["gpu_acceleration"] is True
        assert indexing_spec["parameters"]["ocr_lang"] == (language_code or "")
        assert "gpu_acceleration" in indexing_spec["overrides_allowed"]

        indexing_notebook_call = next(
            call for call in mocks.generate_notebook_from_template.call_args_list if call.args[0] == "maas_indexing"
        )
        assert indexing_notebook_call.kwargs["input_data_keys"] == keys

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_propagates_ai4rag_exception(self, tmp_path):
        """Exceptions raised by the ai4rag search loop propagate to the caller."""
        mocks = _make_ai4rag_mocks()
        mocks.AI4RAGExperiment.return_value.search.side_effect = ValueError("search failed")
        search_space_path = _write_search_space_report(tmp_path)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)

        with mock.patch.dict("sys.modules", mocks.modules):
            with pytest.raises(ValueError, match="search failed"):
                rag_templates_optimization.python_func(
                    extracted_text=str(tmp_path / "ext"),
                    test_data=str(tmp_path / "test_data.json"),
                    search_space_mps_report=search_space_path,
                    rag_patterns=rag_patterns,
                    test_data_key="key.json",
                    maas_secret_name="maas-secret",
                    db_secret_name="vector-db-secret",
                    input_data_secret_name="s3-secret",
                    input_data_bucket_name="bucket",
                    leaderboard=leaderboard_html,
                )


class TestPresetWarmStartConfiguration:
    """Verify that each preset wires the correct warm-start strategy into GAMOptSettings."""

    def _run_component(
        self,
        tmp_path,
        mocks,
        preset: str,
        search_space_raw: dict | None = None,
        optimization_settings: dict | None = None,
    ):
        if search_space_raw is None:
            search_space_raw = {
                "foundation_model": [{"model_id": "fm-0"}],
                "embedding_model": [{"model_id": "em-0"}],
                "chunk_size": [256, 512],
            }
        search_space_path = tmp_path / "ss.json"
        _write_json(search_space_path, search_space_raw)
        rag_patterns, leaderboard_html = _artifacts(tmp_path)
        starter_kit = mock.MagicMock()
        starter_kit.metadata = {}

        with mock.patch.dict("sys.modules", mocks.modules):
            rag_templates_optimization.python_func(
                extracted_text=str(tmp_path / "ext"),
                test_data=str(tmp_path / "test_data.json"),
                search_space_mps_report=str(search_space_path),
                rag_patterns=rag_patterns,
                starter_kit=starter_kit,
                test_data_key="key.json",
                maas_secret_name="maas-secret",
                db_secret_name="vector-db-secret",
                input_data_secret_name="s3-secret",
                input_data_bucket_name="bucket",
                leaderboard=leaderboard_html,
                preset=preset,
                optimization_settings=optimization_settings,
            )
        return rag_patterns

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_speed_preset_uses_greedy_warm_start(self, tmp_path):
        """Speed preset passes greedy warm-start settings to GAMOptSettings."""
        mocks = _make_ai4rag_mocks()
        self._run_component(tmp_path, mocks, preset="speed")

        gam_call_kwargs = mocks.modules["ai4rag.core.hpo.gam_opt"].GAMOptSettings.call_args.kwargs
        assert gam_call_kwargs["warm_start_strategy"] == "greedy"
        assert gam_call_kwargs.get("fields_to_balance") is None
        assert gam_call_kwargs["max_evals"] == 22
        assert gam_call_kwargs["max_iterations"] == 5

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_balanced_preset_uses_balanced_warm_start(self, tmp_path):
        """Balanced preset passes warm_start_strategy='balanced' and fields_to_balance."""
        mocks = _make_ai4rag_mocks()
        self._run_component(tmp_path, mocks, preset="balanced")

        gam_call_kwargs = mocks.modules["ai4rag.core.hpo.gam_opt"].GAMOptSettings.call_args.kwargs
        assert gam_call_kwargs["warm_start_strategy"] == "balanced"
        assert gam_call_kwargs["fields_to_balance"] == ["foundation_model", "embedding_model", "chunking_method"]
        assert gam_call_kwargs["max_evals"] == 22
        assert gam_call_kwargs["max_iterations"] == 5

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_preset_speed_with_3_embeddings_and_2_llm_models(self, tmp_path):
        """Speed preset correctly configures warm start with 3 embedding models and 2 LLM models."""
        mocks = _make_ai4rag_mocks()
        mocks.get_foundation_models.return_value = [
            mock.MagicMock(model_id="fm-0"),
            mock.MagicMock(model_id="fm-1"),
        ]
        mocks.get_embedding_models.return_value = [
            mock.MagicMock(model_id="em-0"),
            mock.MagicMock(model_id="em-1"),
            mock.MagicMock(model_id="em-2"),
        ]
        search_space_raw = {
            "foundation_model": [{"model_id": "fm-0"}, {"model_id": "fm-1"}],
            "embedding_model": [{"model_id": "em-0"}, {"model_id": "em-1"}, {"model_id": "em-2"}],
            "chunk_size": [256, 512],
            "chunking_method": ["recursive", "hybrid"],
        }
        self._run_component(tmp_path, mocks, preset="speed", search_space_raw=search_space_raw)

        gam_call_kwargs = mocks.modules["ai4rag.core.hpo.gam_opt"].GAMOptSettings.call_args.kwargs
        assert gam_call_kwargs["warm_start_strategy"] == "greedy"
        assert gam_call_kwargs.get("fields_to_balance") is None
        parameter_calls = mocks.modules["ai4rag.search_space.src.parameter"].Parameter.call_args_list
        assert len(parameter_calls[0].kwargs["values"]) == 2
        assert len(parameter_calls[1].kwargs["values"]) == 3

    @pytest.mark.parametrize("limit", [4, 10])
    @pytest.mark.parametrize("preset", ["speed", "balanced"])
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_publishes_all_event_handler_patterns(self, tmp_path, limit, preset):
        """All patterns published by ai4rag are written to the component outputs."""
        mocks = _make_ai4rag_mocks()
        mocks.KFPEventHandler.return_value.patterns = [
            {"payload": _pattern_payload(f"pattern_{index}"), "evaluation_results": []} for index in range(limit + 1)
        ]

        rag_patterns = self._run_component(
            tmp_path,
            mocks,
            preset=preset,
            optimization_settings={"max_number_of_rag_patterns": str(limit)},
        )

        gam_call_kwargs = mocks.modules["ai4rag.core.hpo.gam_opt"].GAMOptSettings.call_args.kwargs
        assert gam_call_kwargs["max_evals"] == 22
        assert gam_call_kwargs["max_iterations"] == limit
        assert len(rag_patterns.metadata["metadata"]["patterns"]) == limit + 1
        assert len(list(Path(rag_patterns.path).glob("*/pattern.json"))) == limit + 1


@pytest.mark.parametrize(
    ("provider", "database_env", "backend"),
    [
        (
            "postgres",
            {"AUTORAG_DB_URI": "postgresql://rag:private-password@database:5432/documents"},
            "pgvector",
        ),
        ("", {"MILVUS_URI": "https://milvus:19530", "PGVECTOR_HOST": "database"}, "milvus"),
        ("", {"PGVECTOR_HOST": "database", "NEO4J_URI": "neo4j://graph:7687"}, "pgvector"),
    ],
)
def test_connection_provider_survives_optimization_and_indexing(tmp_path, provider, database_env, backend):
    """Generated indexing inputs preserve explicit selection and legacy precedence."""
    mocks = _make_ai4rag_mocks()
    pattern = _pattern_payload("PatternA")
    pattern["settings"]["store_binding"]["provider_type"] = backend
    mocks.KFPEventHandler.return_value.patterns = [{"payload": pattern, "evaluation_results": []}]
    report = _write_search_space_report(tmp_path)
    rag_patterns, leaderboard = _artifacts(tmp_path)
    with (
        mock.patch.dict(
            "os.environ",
            {key: value for key, value in MOCKED_ENV_VARIABLES.items() if key.startswith("MAAS_")} | database_env,
            clear=True,
        ),
        mock.patch.dict("sys.modules", mocks.modules),
    ):
        rag_templates_optimization.python_func(
            extracted_text=str(tmp_path / "ext"),
            test_data=str(tmp_path / "test.json"),
            search_space_mps_report=report,
            rag_patterns=rag_patterns,
            test_data_key="test.json",
            maas_secret_name="maas",
            db_secret_name="dch-db",
            input_data_secret_name="s3",
            input_data_bucket_name="docs",
            leaderboard=leaderboard,
            db_provider=provider,
        )
    mocks.get_vector_store_config.assert_called_once_with(backend)
    assert mocks.AI4RAGSearchSpace.call_args.kwargs["vector_store_type"] == backend
    payload = json.loads((Path(rag_patterns.path) / "PatternA" / "pattern.json").read_text())
    assert payload["name"] == "PatternA"
    params = payload["indexing"]["pipeline_spec"]["parameters"]
    assert params["db_provider"] == provider
    assert "provider" not in params
    assert params["db_secret_name"] == "dch-db"
    assert "provider_type" not in params
    assert "private-password" not in json.dumps(payload)
    mocks.generate_starter_kit.assert_called_once()
    assert (Path(rag_patterns.path).parent / "starter_kit" / "starter_kit.zip").read_bytes() == b"generated zip"

    from ...shared.database_connection import normalize_connection

    assert normalize_connection(params["db_provider"], database_env.copy()) == backend


@pytest.mark.parametrize(
    ("database_env", "message"),
    [
        ({"AUTORAG_DB_URI": "postgres://user:password@db:invalid/docs"}, "Invalid PostgreSQL URI"),
        ({"MILVUS_URI": "https://milvus:19530"}, "db_provider does not match"),
    ],
)
def test_connection_validation_publishes_failed_stage_before_api_calls(tmp_path, database_env, message):
    """Optimization reports invalid secrets through stage tracking without contacting services."""
    mocks = _make_ai4rag_mocks()
    rag_patterns, leaderboard = _artifacts(tmp_path)
    status = SimpleNamespace(path=str(tmp_path / "status"), metadata={})
    maas_env = {"MAAS_BASE_URL": "https://maas.example.com/v1", "MAAS_API_KEY": "key"}
    with (
        mock.patch.dict("os.environ", maas_env | database_env, clear=True),
        mock.patch.dict("sys.modules", mocks.modules),
        pytest.raises(ValueError, match=message),
    ):
        rag_templates_optimization.python_func(
            extracted_text=str(tmp_path / "extracted"),
            test_data=str(tmp_path / "test.json"),
            search_space_mps_report=str(tmp_path / "search-space.json"),
            rag_patterns=rag_patterns,
            test_data_key="test.json",
            maas_secret_name="maas",
            db_secret_name="db",
            input_data_secret_name="s3",
            input_data_bucket_name="documents",
            leaderboard=leaderboard,
            db_provider="postgres",
            component_status=status,
        )
    report = json.loads((Path(status.path) / "component_status.json").read_text())
    stage = next(stage for stage in report["stages"] if stage["id"] == "optimize_templates")
    assert stage["status"]["state"] == "failed"
    assert message in stage["error"]
    assert "user:password" not in json.dumps(report)
    mocks.create_maas_client.assert_not_called()
    mocks.AI4RAGExperiment.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("GENERATION_OPENAI_BASE_URL", "https://changed.example/chat", "GENERATION_OPENAI_BASE_URL"),
        ("EMBEDDING_OPENAI_MODEL", "different-model", "EMBEDDING_OPENAI_MODEL"),
        ("generation_model_secret_name", "different-secret", "generation_model_secret_name"),
    ],
)
def test_direct_optimization_rejects_secret_drift(tmp_path, monkeypatch, field, value, match):
    """Validate both runtime bindings before restoring either model wrapper."""
    mocks = _make_ai4rag_mocks()
    mocks.modules["ai4rag.utils.network"] = SimpleNamespace(ensure_safe_url=mock.Mock())
    search_space = _write_search_space_report(tmp_path)
    bindings = tmp_path / "model_bindings.json"
    _write_json(
        bindings,
        {
            "type": "direct",
            "embedding": {"base_url": "https://example.com/embed", "secret_name": "embed", "model_ids": ["em-0"]},
            "generation": {"base_url": "https://example.com/chat", "secret_name": "chat", "model_ids": ["fm-0"]},
        },
    )
    rag_patterns, leaderboard = _artifacts(tmp_path)
    connection = {"embedding_model_secret_name": "embed", "generation_model_secret_name": "chat"}
    for key, env_value in {
        "MILVUS_URI": "https://milvus.example",
        "EMBEDDING_OPENAI_BASE_URL": "https://example.com/embed/",
        "EMBEDDING_OPENAI_MODEL": "em-0",
        "GENERATION_OPENAI_BASE_URL": "https://example.com/chat",
        "GENERATION_OPENAI_MODEL": "fm-0",
    }.items():
        monkeypatch.setenv(key, env_value)
    if field in connection:
        connection[field] = value
    else:
        monkeypatch.setenv(field, value)
    with mock.patch.dict("sys.modules", mocks.modules), pytest.raises(ValueError, match=match):
        rag_templates_optimization.python_func(
            extracted_text=str(tmp_path / "ext"),
            test_data=str(tmp_path / "test.json"),
            search_space_mps_report=search_space,
            model_bindings=str(bindings),
            rag_patterns=rag_patterns,
            test_data_key="test.json",
            db_secret_name="db",
            input_data_secret_name="corpus",
            input_data_bucket_name="bucket",
            leaderboard=leaderboard,
            **connection,
        )
    mocks.get_foundation_models.assert_not_called()
    mocks.get_embedding_models.assert_not_called()
    mocks.create_maas_client.assert_not_called()
