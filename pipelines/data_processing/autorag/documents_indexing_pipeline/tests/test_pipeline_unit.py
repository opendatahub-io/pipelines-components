"""Unit tests for the documents_indexing_pipeline pipeline."""

import inspect
import tempfile
from pathlib import Path

import pytest
from kfp import compiler
from kfp_components.components.data_processing.autorag.documents_indexing.component import documents_indexing
from kfp_components.components.data_processing.autorag.text_extraction.extraction_inputs import (
    prepare_extraction_inputs,
)
from kfp_components.utils.pipeline_dag_tasks import (
    assert_compiled_pipeline_root_dag_task_ids,
    load_pipeline_spec_document,
)

from ..pipeline import documents_indexing_pipeline

_EXPECTED_ROOT_DAG_TASK_IDS = (
    "documents-discovery",
    "prepare-extraction-inputs",
    "condition-branches-1",
    "documents-indexing",
)


class TestDocumentsIndexingPipelineUnit:
    """Unit tests for pipeline structure, wiring, and compile stability."""

    def test_pipeline_is_callable(self):
        """Pipeline is a GraphComponent with expected inputs."""
        assert callable(documents_indexing_pipeline)
        assert hasattr(documents_indexing_pipeline, "_component_inputs")

    def test_pipeline_required_parameters(self):
        """Pipeline declares S3, MaaS, vector-DB, and indexing parameters."""
        inputs = getattr(documents_indexing_pipeline, "_component_inputs", set())
        for name in (
            "maas_secret_name",
            "db_secret_name",
            "embedding_model_id",
            "input_data_secret_name",
            "input_data_bucket_name",
            "chunk_size",
            "chunk_overlap",
            "collection_name",
            "ocr_lang",
            "graph_extraction_config",
            "preset",
            "gpu_acceleration",
        ):
            assert name in inputs

    def test_pipeline_compiles(self):
        """Pipeline compiles to a valid YAML package."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            assert Path(tmp_path).is_file()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_compiled_pipeline_root_dag_task_ids(self):
        """Root DAG task IDs match discovery → extraction → indexing order."""
        assert_compiled_pipeline_root_dag_task_ids(
            pipeline_func=documents_indexing_pipeline,
            expected_task_ids=_EXPECTED_ROOT_DAG_TASK_IDS,
        )

    def test_compiled_pipeline_task_dependencies(self):
        """Extraction consumes discovery and the resolved inputs; indexing follows it."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            tasks = spec["root"]["dag"]["tasks"]
            assert set(tasks["condition-branches-1"]["dependentTasks"]) == {
                "documents-discovery",
                "prepare-extraction-inputs",
            }
            assert tasks["documents-indexing"]["dependentTasks"] == ["condition-branches-1"]
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_compiled_pipeline_disables_document_sampling(self, tmp_path):
        """Production indexing discovers the full corpus without the default size cap."""
        tmp_file = tmp_path / "full-corpus-indexing.yaml"
        compiler.Compiler().compile(
            pipeline_func=documents_indexing_pipeline,
            package_path=str(tmp_file),
        )
        spec = load_pipeline_spec_document(tmp_file)
        discovery_inputs = spec["root"]["dag"]["tasks"]["documents-discovery"]["inputs"]["parameters"]

        assert discovery_inputs["sampling_enabled"] == {"runtimeValue": {"constant": False}}

    def test_compiled_pipeline_wires_preset_to_text_extraction(self, tmp_path):
        """Indexing preserves the optimization preset instead of defaulting extraction to speed."""
        tmp_file = tmp_path / "preset-indexing.yaml"
        compiler.Compiler().compile(
            pipeline_func=documents_indexing_pipeline,
            package_path=str(tmp_file),
        )
        spec = load_pipeline_spec_document(tmp_file)
        preset_input = spec["root"]["inputDefinitions"]["parameters"]["preset"]
        extraction_inputs = spec["root"]["dag"]["tasks"]["condition-branches-1"]["inputs"]["parameters"]

        assert preset_input["defaultValue"] == "speed"
        assert extraction_inputs["pipelinechannel--prepare-extraction-inputs-preset"] == {
            "taskOutputParameter": {
                "producerTask": "prepare-extraction-inputs",
                "outputParameterKey": "preset",
            }
        }

    def test_compiled_pipeline_wires_indexing_parameters(self):
        """Chunking and embedding pipeline inputs reach the indexing component."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            content = Path(tmp_path).read_text(encoding="utf-8")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        assert "componentInputParameter: chunk_size" in content
        assert "componentInputParameter: chunk_overlap" in content
        assert "componentInputParameter: embedding_model_id" in content
        assert "componentInputParameter: foundation_model_id" in content
        assert "componentInputParameter: foundation_model_params" in content
        assert "componentInputParameter: collection_name" in content
        assert "componentInputParameter: preset" in content
        assert "comp-documents-indexing:" in content

    def test_compiled_pipeline_wires_graph_extraction_config(self, tmp_path):
        """The pattern's public graph settings reach the indexing component unchanged."""
        tmp_file = tmp_path / "graph-indexing.yaml"
        compiler.Compiler().compile(
            pipeline_func=documents_indexing_pipeline,
            package_path=str(tmp_file),
        )
        spec = load_pipeline_spec_document(tmp_file)
        root_inputs = spec["root"]["inputDefinitions"]["parameters"]
        component_inputs = spec["components"]["comp-documents-indexing"]["inputDefinitions"]["parameters"]
        task_inputs = spec["root"]["dag"]["tasks"]["documents-indexing"]["inputs"]["parameters"]

        assert root_inputs["graph_extraction_config"]["parameterType"] == "STRUCT"
        assert component_inputs["graph_extraction_config"]["parameterType"] == "STRUCT"
        assert task_inputs["graph_extraction_config"] == {"componentInputParameter": "graph_extraction_config"}
        for inputs in (root_inputs, component_inputs, task_inputs):
            assert "kg_extraction_config" not in inputs

    def test_compiled_pipeline_wires_ocr_lang_to_text_extraction(self):
        """ocr_lang reaches text extraction so indexing OCRs the corpus the way the experiment did."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            content = Path(tmp_path).read_text(encoding="utf-8")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        assert "componentInputParameter: ocr_lang" in content

    def test_compiled_pipeline_declares_gpu_only_for_gpu_branch(self):
        """The GPU branch has a literal GPU limit and the CPU branch has none."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        executors = spec["deploymentSpec"]["executors"]
        gpu = executors["exec-text-extraction"]["container"]["resources"]["accelerator"]
        cpu = executors["exec-text-extraction-2"]["container"]["resources"]
        assert gpu["resourceType"] == "nvidia.com/gpu"
        assert gpu["resourceCount"] == "1"
        assert "accelerator" not in cpu

    @pytest.mark.parametrize(
        ("preset", "expected"),
        [
            (None, "speed"),
            ("", "speed"),
            ("speed", "speed"),
            ("balanced", "balanced"),
        ],
    )
    def test_normalizes_extraction_preset(self, preset, expected):
        """Missing and empty presets keep extraction at the speed tier."""
        assert prepare_extraction_inputs.python_func(preset=preset).preset == expected

    def test_rejects_invalid_extraction_preset(self):
        """Extraction preset validation names the supported values."""
        with pytest.raises(ValueError, match="speed.*balanced"):
            prepare_extraction_inputs.python_func(preset="turbo")

    @pytest.mark.parametrize(("gpu_acceleration", "expected_count"), [(False, 0), (True, 1)])
    def test_gpu_acceleration_maps_to_accelerator_count(self, gpu_acceleration, expected_count):
        """The preparation output retains its GPU count for compatibility."""
        assert prepare_extraction_inputs.python_func(gpu_acceleration=gpu_acceleration).gpu_count == expected_count

    def test_compiled_pipeline_wires_s3_maas_and_vector_db_secrets(self):
        """S3 secrets attach to discovery/extraction; MaaS + vector-DB secrets attach to indexing."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            content = Path(tmp_path).read_text(encoding="utf-8")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        assert "AWS_ACCESS_KEY_ID" in content
        assert "MAAS_BASE_URL" in content
        assert "MAAS_API_KEY" in content
        # Union of vector-DB backends is mapped as optional env vars.
        assert "MILVUS_URI" in content
        assert "PGVECTOR_HOST" in content
        assert "NEO4J_URI" in content
        assert "NEO4J_CA_CERT" in content

    def test_compiled_pipeline_declares_component_resource_tiers(self):
        """All indexing pipeline steps declare the workload CPU/memory tier."""
        from kfp_components.utils.pipeline_task_resources import (
            assert_executor_resources,
            compile_executor_resources,
        )

        from .pipeline_resource_expectations import AUTORAG_INDEXING_EXECUTOR_RESOURCES

        assert_executor_resources(
            compile_executor_resources(documents_indexing_pipeline),
            AUTORAG_INDEXING_EXECUTOR_RESOURCES,
            pipeline_name="documents_indexing_pipeline",
        )

    def test_chunk_defaults_match_component(self):
        """Pipeline chunk_size/chunk_overlap defaults stay in sync with the component."""
        pipeline_sig = inspect.signature(documents_indexing_pipeline.pipeline_func)
        component_sig = inspect.signature(documents_indexing.python_func)
        for param in ("chunk_size", "chunk_overlap"):
            assert pipeline_sig.parameters[param].default == component_sig.parameters[param].default, (
                f"pipeline default for {param} ({pipeline_sig.parameters[param].default}) "
                f"diverged from component ({component_sig.parameters[param].default})"
            )


def test_indexing_receives_provider_and_shared_database_secret(tmp_path):
    """Production indexing uses the same DCH provider and secret contract as optimization."""
    path = tmp_path / "provider.yaml"
    compiler.Compiler().compile(documents_indexing_pipeline, str(path))
    spec = load_pipeline_spec_document(path)
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["defaultValue"] == ""
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["isOptional"] is True
    assert "provider" not in spec["root"]["inputDefinitions"]["parameters"]
    task = spec["root"]["dag"]["tasks"]["documents-indexing"]
    assert task["inputs"]["parameters"]["db_provider"] == {"componentInputParameter": "db_provider"}
    component = spec["components"][task["componentRef"]["name"]]
    provider_input = component["inputDefinitions"]["parameters"]["db_provider"]
    assert provider_input["isOptional"] is True
    assert provider_input["defaultValue"] == ""
    content = path.read_text()
    for env in ("AUTORAG_DB_URI", "AUTORAG_DB_password", "AUTORAG_DB_ca_crt", "AUTORAG_DB_schema"):
        assert content.count(f"envVar: {env}\n") == 1


def test_native_thread_limits_apply_only_to_extraction(tmp_path):
    """Bound native threads before parent imports without constraining other tasks."""
    output = tmp_path / "thread-limits.yaml"
    compiler.Compiler().compile(documents_indexing_pipeline, package_path=str(output))
    spec = load_pipeline_spec_document(output)
    executors = spec["deploymentSpec"]["executors"]
    expected = {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    for name, executor in executors.items():
        environment = {item["name"]: item["value"] for item in executor["container"].get("env", [])}
        if name in {"exec-text-extraction", "exec-text-extraction-2"}:
            assert expected.items() <= environment.items()
        else:
            assert not expected.keys() & environment.keys()
