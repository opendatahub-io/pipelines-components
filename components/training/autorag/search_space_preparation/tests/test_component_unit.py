"""Tests for the search_space_preparation component.

The component inlines the search-space orchestration: it builds a MaaS payload
from the preset and model lists, calls
``ai4rag.search_space.prepare.prepare_search_space_with_maas`` (where model
discovery + responsiveness validation happen — the fail-fast checkpoint), then
serializes the result with ``build_search_space_report``. Model pre-selection is
no longer part of this component.
"""

import inspect
import json
import ssl
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from ..component import search_space_preparation

MOCKED_ENV_VARIABLES = {
    "MAAS_BASE_URL": "https://maas.example.com/v1",
    "MAAS_API_KEY": "test-api-key",
}


def _make_ai4rag_mocks() -> SimpleNamespace:
    """Build mock ai4rag modules wired into sys.modules for the component body."""
    create_maas_client = mock.MagicMock(name="create_maas_client")
    prepare_search_space_with_maas = mock.MagicMock(name="prepare_search_space_with_maas")
    build_search_space_report = mock.MagicMock(name="build_search_space_report")
    utils = mock.MagicMock()
    utils.create_maas_client = create_maas_client

    prepare_module = mock.MagicMock()
    prepare_module.prepare_search_space_with_maas = prepare_search_space_with_maas
    prepare_module.build_search_space_report = build_search_space_report

    modules = {
        "ai4rag": mock.MagicMock(),
        "ai4rag.utils.clients": utils,
        "ai4rag.search_space": mock.MagicMock(),
        "ai4rag.search_space.prepare": prepare_module,
        "ai4rag.utils": mock.MagicMock(),
        "pandas": mock.MagicMock(name="pandas"),
    }
    return SimpleNamespace(
        modules=modules,
        create_maas_client=create_maas_client,
        prepare=prepare_search_space_with_maas,
        build=build_search_space_report,
    )


def _make_search_space(*language_codes) -> dict:
    """Build a stand-in search space whose foundation models carry detected languages.

    A code of ``None`` models a foundation model for which ai4rag ran no detection.
    """
    models = [SimpleNamespace(language=None if code is None else SimpleNamespace(code=code)) for code in language_codes]
    return {"foundation_model": SimpleNamespace(values=models)}


class TestSearchSpacePreparationUnitTests:
    """Unit tests for the search_space_preparation component."""

    def test_component_function_exists(self):
        """Component factory exists and exposes python_func."""
        assert callable(search_space_preparation)
        assert hasattr(search_space_preparation, "python_func")

    def test_component_has_expected_interface(self):
        """Component has expected parameters and no longer takes extracted_text."""
        sig = inspect.signature(search_space_preparation.python_func)
        params = list(sig.parameters)
        assert "test_data" in params
        assert "extracted_text" not in params
        assert "search_space_report" in params
        assert "embedding_models" in params
        assert "generation_models" in params
        assert "preset" in params
        assert sig.parameters["preset"].default == "speed"
        assert sig.parameters["db_provider"].default == ""
        assert "provider" not in params

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_delegates_to_prepare_search_space_with_maas(self, tmp_path):
        """Delegates to create_maas_client, prepare_search_space_with_maas, and build_search_space_report."""
        m = _make_ai4rag_mocks()
        client = mock.MagicMock(name="maas_client_instance")
        m.create_maas_client.return_value = client
        search_space = mock.MagicMock(name="search_space")
        m.prepare.return_value = search_space
        report = mock.MagicMock(name="report")
        m.build.return_value = report

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test_data.json")
        report_artifact = mock.MagicMock()
        report_artifact.path = str(tmp_path / "report.json")

        with mock.patch.dict("sys.modules", m.modules):
            search_space_preparation.python_func(
                test_data=test_data,
                search_space_report=report_artifact,
                embedding_models=["embed-1", "embed-2"],
                generation_models=["gen-1"],
            )

        m.create_maas_client.assert_called_once_with(
            base_url="https://maas.example.com/v1",
            api_key="test-api-key",
        )

        m.prepare.assert_called_once()
        payload = m.prepare.call_args.args[0]
        assert payload["foundation_models"] == [{"model_id": "gen-1"}]
        assert payload["embedding_models"] == [{"model_id": "embed-1"}, {"model_id": "embed-2"}]
        assert payload["chunking_methods"] == ["recursive"]
        assert m.prepare.call_args.kwargs["client"] is client
        assert "benchmark_data" in m.prepare.call_args.kwargs
        assert m.prepare.call_args.kwargs["vector_store_type"] == "milvus"

        m.build.assert_called_once_with(search_space)
        report.save_json.assert_called_once_with(str(tmp_path / "report.json"))

    def test_embedding_and_generation_models_default_to_none(self):
        """The model lists are required only for MaaS runs."""
        sig = inspect.signature(search_space_preparation.python_func)
        assert sig.parameters["embedding_models"].default is None
        assert sig.parameters["generation_models"].default is None

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_empty_model_list_raises_value_error(self, tmp_path):
        """An empty model list is rejected before any MaaS work."""
        m = _make_ai4rag_mocks()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("sys.modules", m.modules):
            with pytest.raises(ValueError, match="non-empty list"):
                search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=[],
                    generation_models=["gen-1"],
                )
        m.create_maas_client.assert_not_called()

    def test_missing_maas_env_raises_key_error(self, tmp_path):
        """Missing MaaS env vars raise KeyError."""
        m = _make_ai4rag_mocks()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch.dict("sys.modules", m.modules):
                with pytest.raises(KeyError):
                    search_space_preparation.python_func(
                        test_data=test_data,
                        search_space_report=report,
                        embedding_models=["embed-1"],
                        generation_models=["gen-1"],
                    )

    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_propagates_ai4rag_exception(self, tmp_path):
        """Exceptions from ai4rag are propagated to the caller."""
        m = _make_ai4rag_mocks()
        m.create_maas_client.return_value = mock.MagicMock()
        m.prepare.side_effect = ValueError("models do not respond")

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("sys.modules", m.modules):
            with pytest.raises(ValueError, match="models do not respond"):
                search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=["embed-1"],
                    generation_models=["gen-1"],
                )

    def test_component_status_defaults_to_none(self):
        """component_status defaults to None, enabling direct notebook usage."""
        sig = inspect.signature(search_space_preparation.python_func)
        assert sig.parameters["component_status"].default is None

    @pytest.mark.parametrize("preset", ["invalid", "", " ", " speed ", None, 0])
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_preset_validation_rejects_invalid(self, tmp_path, preset):
        """Invalid preset raises ValueError."""
        m = _make_ai4rag_mocks()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("sys.modules", m.modules):
            with pytest.raises(ValueError, match="preset must be one of"):
                search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=["embed-1"],
                    generation_models=["gen-1"],
                    preset=preset,
                )

    @pytest.mark.parametrize(
        ("env_vars", "expected_vector_store_type", "expects_fallback_warning"),
        [
            ({"MILVUS_URI": "http://milvus:19530"}, "milvus", False),
            ({"PGVECTOR_HOST": "pg-host"}, "pgvector", False),
            ({"NEO4J_URI": "neo4j://neo4j:7687", "NEO4J_PASSWORD": "s3cr3t"}, "neo4j", False),
            ({}, "milvus", True),
            ({"NEO4J_HOME": "/opt/neo4j"}, "milvus", True),
        ],
    )
    def test_vector_db_env_selects_ai4rag_backend(
        self, tmp_path, caplog, env_vars, expected_vector_store_type, expects_fallback_warning
    ):
        """Only underscore-qualified database-secret keys select an ai4rag backend."""
        m = _make_ai4rag_mocks()
        m.create_maas_client.return_value = mock.MagicMock()
        m.prepare.return_value = mock.MagicMock()
        m.build.return_value = mock.MagicMock()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        full_env = {**MOCKED_ENV_VARIABLES, **env_vars}
        with mock.patch.dict("os.environ", full_env, clear=True):
            with mock.patch.dict("sys.modules", m.modules):
                search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=["embed-1"],
                    generation_models=["gen-1"],
                )

        assert m.prepare.call_args.kwargs["vector_store_type"] == expected_vector_store_type
        if expects_fallback_warning:
            assert "defaulting to milvus" in caplog.text
        else:
            assert "defaulting to milvus" not in caplog.text

    @pytest.mark.parametrize(
        ("preset_value", "expected_chunking", "expected_chunk_sizes", "expected_chunk_overlaps"),
        [
            ("speed", ["recursive"], [128, 256, 512], [32, 64]),
            ("balanced", ["recursive", "hybrid"], [512, 1024], [0, 128, 256]),
        ],
    )
    @mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True)
    def test_preset_sets_payload_chunking(
        self, tmp_path, preset_value, expected_chunking, expected_chunk_sizes, expected_chunk_overlaps
    ):
        """Preset controls the chunking dimensions of the MaaS payload."""
        m = _make_ai4rag_mocks()
        m.create_maas_client.return_value = mock.MagicMock()
        m.prepare.return_value = mock.MagicMock()
        m.build.return_value = mock.MagicMock()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("sys.modules", m.modules):
            search_space_preparation.python_func(
                test_data=test_data,
                search_space_report=report,
                embedding_models=["embed-1"],
                generation_models=["gen-1"],
                preset=preset_value,
            )

        payload = m.prepare.call_args.args[0]
        assert payload["chunking_methods"] == expected_chunking
        assert payload["chunk_sizes"] == expected_chunk_sizes
        assert payload["chunk_overlaps"] == expected_chunk_overlaps

    def _run_and_get_detected_lang(self, tmp_path, search_space):
        """Run the component over a stand-in search space and return detected_ocr_lang."""
        m = _make_ai4rag_mocks()
        m.create_maas_client.return_value = mock.MagicMock()
        m.prepare.return_value = search_space
        m.build.return_value = mock.MagicMock()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        with mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True):
            with mock.patch.dict("sys.modules", m.modules):
                result = search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=["embed-1"],
                    generation_models=["gen-1"],
                )
        return result.detected_ocr_lang

    @pytest.mark.parametrize("preset_value", ["speed", "balanced"])
    def test_neo4j_delegates_backend_defaults_to_ai4rag(self, tmp_path, preset_value):
        """Neo4j preserves ai4rag chunk defaults regardless of preset."""
        m = _make_ai4rag_mocks()
        m.create_maas_client.return_value = mock.MagicMock()
        m.prepare.return_value = mock.MagicMock()
        m.build.return_value = mock.MagicMock()

        test_data = mock.MagicMock()
        test_data.path = str(tmp_path / "test.json")
        report = mock.MagicMock()
        report.path = str(tmp_path / "report.json")

        neo4j_env = {
            **MOCKED_ENV_VARIABLES,
            "NEO4J_URI": "neo4j://neo4j:7687",
            "NEO4J_PASSWORD": "s3cr3t",
        }
        with mock.patch.dict("os.environ", neo4j_env, clear=True):
            with mock.patch.dict("sys.modules", m.modules):
                search_space_preparation.python_func(
                    test_data=test_data,
                    search_space_report=report,
                    embedding_models=["embed-1"],
                    generation_models=["gen-1"],
                    preset=preset_value,
                )

        payload = m.prepare.call_args.args[0]
        assert m.prepare.call_args.kwargs["vector_store_type"] == "neo4j"
        expected_methods = ["recursive"] if preset_value == "speed" else ["recursive", "hybrid"]
        assert payload["chunking_methods"] == expected_methods
        assert "chunk_sizes" not in payload
        assert "chunk_overlaps" not in payload

    @pytest.mark.parametrize(("code", "expected"), [("en", "en"), ("ZH", "zh"), (" pl ", "pl")])
    def test_detected_language_is_returned_normalized(self, tmp_path, code, expected):
        """The detected language is surfaced lowercased and stripped for text extraction."""
        assert self._run_and_get_detected_lang(tmp_path, _make_search_space(code)) == expected

    @pytest.mark.parametrize("codes", [(), (None,), ("",), ("   ",)])
    def test_missing_detection_returns_empty_string(self, tmp_path, codes):
        """No detected language yields an empty string, which text extraction reads as English."""
        assert self._run_and_get_detected_lang(tmp_path, _make_search_space(*codes)) == ""

    def test_blank_code_does_not_override_a_real_detection(self, tmp_path, caplog):
        """A whitespace-only code is discarded, not normalized into a winning empty string."""
        with caplog.at_level("WARNING"):
            detected = self._run_and_get_detected_lang(tmp_path, _make_search_space(" ", "zh"))

        assert detected == "zh"
        assert "disagree on the detected language" not in caplog.text

    def test_disagreeing_models_pick_one_and_warn(self, tmp_path, caplog):
        """Foundation models should agree; if they don't, pick deterministically and say so."""
        with caplog.at_level("WARNING"):
            detected = self._run_and_get_detected_lang(tmp_path, _make_search_space("zh", "en"))

        assert detected == "en"
        assert "disagree on the detected language" in caplog.text


@mock.patch.dict(
    "os.environ",
    MOCKED_ENV_VARIABLES
    | {
        "AUTORAG_DB_URI": "neo4j://graph:7687",
        "AUTORAG_DB_PASSWORD": "password",
    },
    clear=True,
)
def test_explicit_dch_provider_uses_graph_search_defaults(tmp_path):
    """DCH Neo4j gets graph-safe chunking even without NEO4J_URI in the secret."""
    mocks = _make_ai4rag_mocks()
    with mock.patch.dict("sys.modules", mocks.modules):
        search_space_preparation.python_func(
            test_data=SimpleNamespace(path=str(tmp_path / "test.json")),
            search_space_report=SimpleNamespace(path=str(tmp_path / "report.json")),
            embedding_models=["embedding"],
            generation_models=["generation"],
            db_provider="neo4j",
        )
    assert mocks.prepare.call_args.kwargs["vector_store_type"] == "neo4j"
    assert "chunk_sizes" not in mocks.prepare.call_args.args[0]


@pytest.mark.parametrize(
    ("database_env", "message"),
    [
        ({"AUTORAG_DB_URI": "postgres://user:password@db:invalid/docs"}, "Invalid PostgreSQL URI"),
        ({"MILVUS_URI": "https://milvus:19530"}, "db_provider does not match"),
    ],
)
def test_connection_validation_publishes_failed_stage_before_api_calls(tmp_path, database_env, message):
    """Bad connection configuration must be visible in Dashboard's status artifact."""
    mocks = _make_ai4rag_mocks()
    status = SimpleNamespace(path=str(tmp_path / "status"), metadata={})
    with (
        mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES | database_env, clear=True),
        mock.patch.dict("sys.modules", mocks.modules),
        pytest.raises(ValueError, match=message),
    ):
        search_space_preparation.python_func(
            test_data=SimpleNamespace(path=str(tmp_path / "test.json")),
            search_space_report=SimpleNamespace(path=str(tmp_path / "report.json")),
            embedding_models=["embedding"],
            generation_models=["generation"],
            db_provider="postgres",
            component_status=status,
        )
    report = json.loads((Path(status.path) / "component_status.json").read_text())
    stage = next(stage for stage in report["stages"] if stage["id"] == "prepare_search_space")
    assert stage["status"]["state"] == "failed"
    assert message in stage["error"]
    assert "user:password" not in json.dumps(report)
    mocks.create_maas_client.assert_not_called()
    mocks.prepare.assert_not_called()


@pytest.mark.parametrize("link", [None, "__cause__", "__context__"])
@pytest.mark.parametrize(
    "certificate_error",
    [
        ssl.SSLCertVerificationError(1, "certificate verify failed"),
        RuntimeError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"),
    ],
)
def test_maas_certificate_failure_publishes_dspa_hint(tmp_path, link, certificate_error):
    """The executor and Dashboard status both expose the actionable CA guidance."""
    mocks = _make_ai4rag_mocks()
    error = certificate_error
    if link is not None:
        error = RuntimeError("Connection error")
        setattr(error, link, certificate_error)
    mocks.create_maas_client.side_effect = error
    status = SimpleNamespace(path=str(tmp_path / "status"), metadata={})
    with (
        mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True),
        mock.patch.dict("sys.modules", mocks.modules),
        pytest.raises(RuntimeError, match="spec.apiServer.cABundle.configMapName") as caught,
    ):
        search_space_preparation.python_func(
            test_data=SimpleNamespace(path=str(tmp_path / "test.json")),
            search_space_report=SimpleNamespace(path=str(tmp_path / "report.json")),
            embedding_models=["embedding"],
            generation_models=["generation"],
            component_status=status,
        )
    assert caught.value.__cause__ is error
    report = json.loads((Path(status.path) / "component_status.json").read_text())
    stage = next(stage for stage in report["stages"] if stage["id"] == "prepare_search_space")
    assert stage["status"]["state"] == "failed"
    assert "spec.apiServer.cABundle.configMapName" in stage["error"]
    mocks.prepare.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Connection error"),
        TimeoutError("timed out"),
        ssl.SSLError(ssl.SSL_ERROR_SSL, "[SSL: WRONG_VERSION_NUMBER] wrong version number"),
        ssl.SSLEOFError(ssl.SSL_ERROR_EOF, "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_other_maas_errors_remain_unchanged(tmp_path, error, wrapped):
    """Network and TLS protocol errors must not suggest a CA configuration fix."""
    if wrapped:
        outer = RuntimeError("Connection error")
        outer.__cause__ = error
        error = outer
    else:
        error.__context__ = error  # A cycle must not trap the exception traversal.
    mocks = _make_ai4rag_mocks()
    mocks.create_maas_client.side_effect = error
    with (
        mock.patch.dict("os.environ", MOCKED_ENV_VARIABLES, clear=True),
        mock.patch.dict("sys.modules", mocks.modules),
        pytest.raises(type(error)) as caught,
    ):
        search_space_preparation.python_func(
            test_data=SimpleNamespace(path=str(tmp_path / "test.json")),
            search_space_report=SimpleNamespace(path=str(tmp_path / "report.json")),
            embedding_models=["embedding"],
            generation_models=["generation"],
        )
    assert caught.value is error
    mocks.prepare.assert_not_called()
