"""Unit tests for the documents_rag_optimization_pipeline pipeline."""

import tempfile
from pathlib import Path

from kfp import compiler
from kfp_components.utils.pipeline_dag_tasks import (
    assert_compiled_pipeline_root_dag_task_ids,
    load_pipeline_spec_document,
)

from ..pipeline import documents_rag_optimization_pipeline

_EXPECTED_ROOT_DAG_TASK_IDS = (
    "publish-component-stage-map",
    "documents-discovery",
    "rag-templates-optimization",
    "search-space-preparation",
    "condition-branches-1",
    "models-pre-selector",
)


class TestDocumentsRagOptimizationPipelineUnit:
    """Unit tests for pipeline structure and interface."""

    def test_pipeline_is_callable(self):
        """Pipeline is a GraphComponent (callable with _component_inputs)."""
        assert callable(documents_rag_optimization_pipeline)
        assert hasattr(documents_rag_optimization_pipeline, "_component_inputs")

    def test_pipeline_required_parameters(self):
        """Pipeline declares expected required parameters."""
        inputs = getattr(documents_rag_optimization_pipeline, "_component_inputs", set())
        assert "test_data_secret_name" in inputs
        assert "test_data_bucket_name" in inputs
        assert "test_data_key" in inputs
        assert "input_data_secret_name" in inputs
        assert "input_data_bucket_name" in inputs
        assert "input_data_keys" in inputs
        assert "maas_secret_name" in inputs
        assert "db_secret_name" in inputs
        assert "ogx_secret_name" not in inputs
        assert "vector_io_provider_id" not in inputs
        assert "preset" in inputs
        assert "gpu_acceleration" in inputs
        assert "responses_request_default_question" not in inputs

    def test_compiled_pipeline_root_dag_task_ids(self):
        """Root-level step IDs are stable; renames or add/remove steps require updating expectations."""
        assert_compiled_pipeline_root_dag_task_ids(
            pipeline_func=documents_rag_optimization_pipeline,
            expected_task_ids=_EXPECTED_ROOT_DAG_TASK_IDS,
        )

    def test_documents_discovery_runs_after_stage_map_publisher(self):
        """Stage map publisher must complete before downstream components start."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            dd_task = spec["root"]["dag"]["tasks"]["documents-discovery"]
            assert "publish-component-stage-map" in dd_task["dependentTasks"]
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_text_extraction_runs_after_search_space_preparation(self):
        """Heavy text extraction is gated behind the fail-fast search-space validation."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            branches = spec["root"]["dag"]["tasks"]["condition-branches-1"]
            assert "search-space-preparation" in branches["dependentTasks"]
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_text_extraction_consumes_the_detected_ocr_language(self):
        """The OCR bundle follows the language AutoRAG detected from the benchmark questions."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            branches = spec["root"]["dag"]["tasks"]["condition-branches-1"]
            detected_language = branches["inputs"]["parameters"][
                "pipelinechannel--search-space-preparation-detected_ocr_lang"
            ]["taskOutputParameter"]
            assert detected_language["producerTask"] == "search-space-preparation"
            assert detected_language["outputParameterKey"] == "detected_ocr_lang"
            for component_name in ("comp-condition-2", "comp-condition-3"):
                extraction = next(iter(spec["components"][component_name]["dag"]["tasks"].values()))
                assert extraction["inputs"]["parameters"]["ocr_lang"] == {
                    "componentInputParameter": "pipelinechannel--search-space-preparation-detected_ocr_lang"
                }
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_gpu_branch_requests_one_gpu_and_cpu_branch_requests_none(self, tmp_path):
        """The KFP driver can apply the literal GPU limit only to GPU extraction."""
        pipeline_path = tmp_path / "optimization.yaml"
        compiler.Compiler().compile(documents_rag_optimization_pipeline, package_path=str(pipeline_path))
        spec = load_pipeline_spec_document(pipeline_path)
        executors = spec["deploymentSpec"]["executors"]

        gpu = executors["exec-text-extraction"]["container"]["resources"]["accelerator"]
        cpu = executors["exec-text-extraction-2"]["container"]["resources"]
        assert gpu["resourceType"] == "nvidia.com/gpu"
        assert gpu["resourceCount"] == "1"
        assert "accelerator" not in cpu

    def test_optimization_consumes_model_report_and_extraction_settings(self):
        """Optimization receives the report, preset, and extraction's GPU choice."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            opt_task = spec["root"]["dag"]["tasks"]["rag-templates-optimization"]
            assert "models-pre-selector" in opt_task["dependentTasks"]
            parameters = opt_task["inputs"]["parameters"]
            assert parameters["preset"] == {"componentInputParameter": "preset"}
            assert parameters["gpu_acceleration"] == {"componentInputParameter": "gpu_acceleration"}
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_compiled_pipeline_wires_neo4j_ca_cert_to_ai4rag_tasks(self):
        """The optional private CA reaches both tasks that initialize Neo4j."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            content = Path(tmp_path).read_text(encoding="utf-8")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        assert content.count("envVar: NEO4J_CA_CERT") == 2
        assert content.count("secretKey: NEO4J_CA_CERT") == 2

    def test_stage_map_publisher_receives_only_database_provider_selectors(self, tmp_path):
        """Expose provider selectors without database passwords."""
        import yaml

        output_path = tmp_path / "pipeline.yaml"
        compiler.Compiler().compile(documents_rag_optimization_pipeline, package_path=str(output_path))
        documents = list(yaml.safe_load_all(output_path.read_text(encoding="utf-8")))
        platform_spec = next(doc for doc in documents if "platforms" in doc)
        executor = platform_spec["platforms"]["kubernetes"]["deploymentSpec"]["executors"][
            "exec-publish-component-stage-map"
        ]
        assert executor["secretAsEnv"] == [
            {
                "keyToEnv": [{"envVar": key, "secretKey": key} for key in ("MILVUS_URI", "PGVECTOR_HOST", "NEO4J_URI")],
                "optional": True,
                "secretNameParameter": {"componentInputParameter": "db_secret_name"},
            }
        ]

    def test_compiled_pipeline_declares_component_resource_tiers(self):
        """Every AutoRAG optimization step declares the expected CPU/memory tier."""
        from kfp_components.utils.pipeline_task_resources import (
            assert_executor_resources,
            compile_executor_resources,
        )

        from .pipeline_resource_expectations import AUTORAG_OPTIMIZATION_EXECUTOR_RESOURCES

        assert_executor_resources(
            compile_executor_resources(documents_rag_optimization_pipeline),
            AUTORAG_OPTIMIZATION_EXECUTOR_RESOURCES,
            pipeline_name="documents_rag_optimization_pipeline",
        )


class TestDocumentsRagOptimizationPipelineMlflow:
    """MLflow tracking wiring at the pipeline level."""

    def test_optimization_receives_run_identity_placeholders(self):
        """The optimization step gets the run identity and image MLflow records."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            params = spec["root"]["dag"]["tasks"]["rag-templates-optimization"]["inputs"]["parameters"]
            assert params["pipeline_name"]["runtimeValue"]["constant"] == "documents-rag-optimization-pipeline"
            assert params["run_id"]["runtimeValue"]["constant"] == "{{$.pipeline_job_uuid}}"
            assert params["run_name"]["runtimeValue"]["constant"] == "{{$.pipeline_job_name}}"
            container = spec["deploymentSpec"]["executors"]["exec-rag-templates-optimization"]["container"]
            env = {item["name"]: item["value"] for item in container["env"]}
            assert env["RELATED_IMAGE_ODH_AUTORAG_IMAGE"] == container["image"]
        finally:
            Path(tmp_path).unlink(missing_ok=True)


def test_provider_and_generic_secret_refs_reach_only_database_consumers(tmp_path):
    """DCH/shared secrets reach both consumers; stage publishing receives no generic credentials."""
    path = tmp_path / "provider.yaml"
    compiler.Compiler().compile(documents_rag_optimization_pipeline, str(path))
    spec = load_pipeline_spec_document(path)
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["defaultValue"] == ""
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["isOptional"] is True
    assert "provider" not in spec["root"]["inputDefinitions"]["parameters"]
    tasks = spec["root"]["dag"]["tasks"]
    for task in ("publish-component-stage-map", "search-space-preparation", "rag-templates-optimization"):
        assert tasks[task]["inputs"]["parameters"]["db_provider"] == {"componentInputParameter": "db_provider"}
        component = spec["components"][tasks[task]["componentRef"]["name"]]
        provider_input = component["inputDefinitions"]["parameters"]["db_provider"]
        assert provider_input["isOptional"] is True
        assert provider_input["defaultValue"] == ""
    content = path.read_text()
    for env in ("AUTORAG_DB_URI", "AUTORAG_DB_password", "AUTORAG_DB_ca_crt", "AUTORAG_DB_schema"):
        assert content.count(f"envVar: {env}\n") == 2


def test_native_thread_limits_apply_only_to_extraction(tmp_path):
    """Bound native threads before parent imports without constraining other tasks."""
    output = tmp_path / "thread-limits.yaml"
    compiler.Compiler().compile(documents_rag_optimization_pipeline, package_path=str(output))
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
