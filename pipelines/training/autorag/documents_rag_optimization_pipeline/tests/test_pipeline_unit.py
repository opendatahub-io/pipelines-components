"""Unit tests for the documents_rag_optimization_pipeline pipeline."""

import importlib
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest
from kfp import compiler
from kfp_components.utils.consts import AUTORAG_CUDA_IMAGE, AUTORAG_IMAGE, AUTORAG_INFERENCE_IMAGE
from kfp_components.utils.pipeline_dag_tasks import (
    assert_compiled_pipeline_root_dag_task_ids,
    load_pipeline_spec_document,
)

from ..pipeline import documents_rag_optimization_pipeline

_EXPECTED_ROOT_DAG_TASK_IDS = (
    "publish-component-stage-map",
    "documents-discovery",
    "condition-branches-1",
    "condition-branches-4",
    "condition-branches-7",
    "validate-optimization-models",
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
            assert spec["root"]["dag"]["tasks"]["publish-component-stage-map"]["dependentTasks"] == [
                "validate-optimization-models"
            ]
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
            extraction = spec["root"]["dag"]["tasks"]["condition-branches-4"]
            assert "condition-branches-1" in extraction["dependentTasks"]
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
            extraction = spec["root"]["dag"]["tasks"]["condition-branches-4"]
            ocr_lang = extraction["inputs"]["parameters"][
                "pipelinechannel--condition-branches-1-pipelinechannel--condition-branches-1-oneof-1"
            ]["taskOutputParameter"]
            assert ocr_lang["producerTask"] == "condition-branches-1"
            prep_dag = spec["components"]["comp-condition-branches-1"]["dag"]
            sources = prep_dag["outputs"]["parameters"][ocr_lang["outputParameterKey"]]["valueFromOneof"][
                "parameterSelectors"
            ]
            assert {source["producerSubtask"] for source in sources} == {"condition-2", "condition-3"}
            assert all(source["outputParameterKey"].endswith("-detected_ocr_lang") for source in sources)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_optimization_consumes_model_report_and_extraction_settings(self):
        """Optimization consumes the selected extraction, preset, and GPU choice."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_rag_optimization_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            maas_tasks = spec["components"]["comp-condition-8"]["dag"]["tasks"]
            opt_task = maas_tasks["rag-templates-optimization"]
            assert "models-pre-selector" in opt_task["dependentTasks"]
            direct_task = spec["components"]["comp-condition-9"]["dag"]["tasks"]["rag-templates-optimization-2"]
            branch = spec["root"]["dag"]["tasks"]["condition-branches-7"]
            extraction_channel = next(
                name
                for name, source in branch["inputs"]["artifacts"].items()
                if source["taskOutputArtifact"]["producerTask"] == "condition-branches-4"
            )
            for task in (maas_tasks["models-pre-selector"], opt_task, direct_task):
                assert task["inputs"]["artifacts"]["extracted_text"] == {"componentInputArtifact": extraction_channel}
            opt_branches = spec["components"]["comp-condition-branches-7"]["dag"]["tasks"]
            for branch_id, task in (("condition-8", opt_task), ("condition-9", direct_task)):
                child_param = task["inputs"]["parameters"]["preset"]["componentInputParameter"]
                group_param = opt_branches[branch_id]["inputs"]["parameters"][child_param]["componentInputParameter"]
                assert branch["inputs"]["parameters"][group_param] == {"componentInputParameter": "preset"}
            for task in (opt_task, direct_task):
                assert task["inputs"]["parameters"]["gpu_acceleration"] == {
                    "componentInputParameter": "pipelinechannel--gpu_acceleration"
                }

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_gpu_branch_requests_one_gpu_and_cpu_branch_requests_none(self, tmp_path):
        """The KFP driver can apply the literal GPU limit only to GPU extraction."""
        import yaml

        pipeline_path = tmp_path / "optimization.yaml"
        compiler.Compiler().compile(documents_rag_optimization_pipeline, package_path=str(pipeline_path))
        spec = load_pipeline_spec_document(pipeline_path)
        platform_spec = next(
            document
            for document in yaml.safe_load_all(pipeline_path.read_text(encoding="utf-8"))
            if "platforms" in document
        )
        executors = spec["deploymentSpec"]["executors"]
        platform_executors = platform_spec["platforms"]["kubernetes"]["deploymentSpec"]["executors"]

        cpu = executors["exec-text-extraction"]["container"]["resources"]
        gpu = executors["exec-text-extraction-2"]["container"]["resources"]["accelerator"]
        assert gpu["resourceType"] == "nvidia.com/gpu"
        assert gpu["resourceCount"] == "1"
        assert "accelerator" not in cpu
        assert executors["exec-text-extraction"]["container"]["image"] == AUTORAG_IMAGE
        assert executors["exec-text-extraction-2"]["container"]["image"] == AUTORAG_CUDA_IMAGE
        assert platform_executors["exec-text-extraction-2"]["nodeAffinity"] == [
            {"matchExpressions": [{"key": "kubernetes.io/arch", "operator": "In", "values": ["amd64", "arm64"]}]}
        ]
        assert "nodeAffinity" not in platform_executors["exec-text-extraction"]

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

        assert content.count("envVar: NEO4J_CA_CERT") == 4
        assert content.count("secretKey: NEO4J_CA_CERT") == 4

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
            params = spec["components"]["comp-condition-8"]["dag"]["tasks"]["rag-templates-optimization"]["inputs"][
                "parameters"
            ]
            assert params["pipeline_name"]["runtimeValue"]["constant"] == "documents-rag-optimization-pipeline"
            assert params["run_id"]["runtimeValue"]["constant"] == "{{$.pipeline_job_uuid}}"
            assert params["run_name"]["runtimeValue"]["constant"] == "{{$.pipeline_job_name}}"
            container = spec["deploymentSpec"]["executors"]["exec-rag-templates-optimization"]["container"]
            env = {item["name"]: item["value"] for item in container["env"]}
            assert env["RELATED_IMAGE_ODH_AUTORAG_IMAGE"] == container["image"]
            assert env["RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE"] == AUTORAG_INFERENCE_IMAGE
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @pytest.mark.parametrize(
        ("image", "expected_image"),
        [
            ("quay.io/example/odh-autorag-inference@sha256:test", "quay.io/example/odh-autorag-inference@sha256:test"),
            ("", "quay.io/opendatahub/odh-autorag-inference:odh-stable"),
        ],
    )
    def test_managed_inference_image_reaches_compiled_pipeline(self, tmp_path, image, expected_image):
        """Recompilation embeds the injected image or the default for an empty value."""
        environment_variable = "RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE"
        pipeline_package = __package__.rsplit(".", 1)[0]
        pipeline_module = importlib.import_module(f"{pipeline_package}.pipeline")
        consts_module = importlib.import_module("kfp_components.utils.consts")

        try:
            with mock.patch.dict(os.environ, {environment_variable: image}):
                importlib.reload(consts_module)
                importlib.reload(pipeline_module)
                package_path = tmp_path / "pipeline.yaml"
                compiler.Compiler().compile(
                    pipeline_func=pipeline_module.documents_rag_optimization_pipeline,
                    package_path=str(package_path),
                )
                spec = load_pipeline_spec_document(package_path)
                container = spec["deploymentSpec"]["executors"]["exec-rag-templates-optimization"]["container"]
                env = {item["name"]: item["value"] for item in container["env"]}
                assert env[environment_variable] == expected_image
        finally:
            importlib.reload(consts_module)
            importlib.reload(pipeline_module)


def test_provider_and_generic_secret_refs_reach_only_database_consumers(tmp_path):
    """DCH/shared secrets reach both consumers; stage publishing receives no generic credentials."""
    path = tmp_path / "provider.yaml"
    compiler.Compiler().compile(documents_rag_optimization_pipeline, str(path))
    spec = load_pipeline_spec_document(path)
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["defaultValue"] == ""
    assert spec["root"]["inputDefinitions"]["parameters"]["db_provider"]["isOptional"] is True
    assert "provider" not in spec["root"]["inputDefinitions"]["parameters"]
    for task in ("publish-component-stage-map", "search-space-preparation", "rag-templates-optimization"):
        component = spec["components"][f"comp-{task}"]
        provider_input = component["inputDefinitions"]["parameters"]["db_provider"]
        assert provider_input["isOptional"] is True
        assert provider_input["defaultValue"] == ""
    content = path.read_text()
    for env in ("AUTORAG_DB_URI", "AUTORAG_DB_password", "AUTORAG_DB_ca_crt", "AUTORAG_DB_schema"):
        assert content.count(f"envVar: {env}\n") == 4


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


def test_direct_model_branches_and_stage_map(tmp_path):
    """Only the selected model tasks run and the stage map identifies their compiled IDs."""
    import json

    import yaml
    from kfp.dsl import Artifact
    from kfp_components.components.training.autorag.component_stage_map_publisher import publish_component_stage_map

    path = tmp_path / "pipeline.yaml"
    compiler.Compiler().compile(documents_rag_optimization_pipeline, str(path))
    spec, platform = list(yaml.safe_load_all(path.read_text()))
    executors = platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    params = spec["root"]["inputDefinitions"]["parameters"]
    for name in ("maas_secret_name", "embedding_model_secret_name", "generation_model_secret_name"):
        assert params[name]["defaultValue"] == ""
    validation = spec["components"]["comp-validate-optimization-models"]
    preparation_group = spec["root"]["dag"]["tasks"]["condition-branches-1"]
    maas_preparation = spec["components"]["comp-condition-2"]["dag"]["tasks"]["search-space-preparation"]
    for name in ("embedding_models", "generation_models"):
        assert params[name]["isOptional"] and "defaultValue" not in params[name]
        assert validation["inputDefinitions"]["parameters"][name]["isOptional"]
        assert validation["outputDefinitions"]["parameters"][name]["parameterType"] == "LIST"
        channel = f"pipelinechannel--validate-optimization-models-{name}"
        assert preparation_group["inputs"]["parameters"][channel]["taskOutputParameter"] == {
            "producerTask": "validate-optimization-models",
            "outputParameterKey": name,
        }
        assert maas_preparation["inputs"]["parameters"][name] == {"componentInputParameter": channel}

    for group_id in ("comp-condition-branches-1", "comp-condition-branches-7"):
        group_tasks = spec["components"][group_id]["dag"]["tasks"].values()
        maas, direct = (task["triggerPolicy"]["condition"] for task in group_tasks)
        assert maas.endswith("== 'maas'")
        assert direct == f"!({maas})"

    for name in ("search-space-preparation-2", "rag-templates-optimization-2"):
        mounts = executors[f"exec-{name}"]["secretAsEnv"]
        role_mounts = [mapping for mapping in mounts if any("OPENAI" in k["envVar"] for k in mapping["keyToEnv"])]
        assert len(role_mounts) == 4
        assert all("maas_secret_name" not in str(mapping) for mapping in mounts)
        for role in ("embedding", "generation"):
            required, optional = [m for m in role_mounts if role in str(m["secretNameParameter"])]
            assert not required["optional"]
            assert required["keyToEnv"] == [
                {"secretKey": key, "envVar": f"{role.upper()}_{key}"} for key in ("OPENAI_BASE_URL", "OPENAI_MODEL")
            ]
            assert optional["optional"]
            assert optional["keyToEnv"] == [{"secretKey": "OPENAI_API_KEY", "envVar": f"{role.upper()}_OPENAI_API_KEY"}]
    direct_tasks = spec["components"]["comp-condition-9"]["dag"]["tasks"]
    assert set(direct_tasks) == {"rag-templates-optimization-2"}
    assert "oneof-2" in str(
        direct_tasks["rag-templates-optimization-2"]["inputs"]["artifacts"]["search_space_mps_report"]
    )
    for mode, gpu_acceleration, branch_ids in (
        ("maas", False, ("comp-condition-2", "comp-condition-5", "comp-condition-8")),
        ("maas", True, ("comp-condition-2", "comp-condition-6", "comp-condition-8")),
        ("direct", False, ("comp-condition-3", "comp-condition-5", "comp-condition-9")),
        ("direct", True, ("comp-condition-3", "comp-condition-6", "comp-condition-9")),
    ):
        artifact = Artifact(uri=str(tmp_path / f"{mode}-{gpu_acceleration}"))
        publish_component_stage_map.python_func(
            pipeline_id="documents-rag-optimization-pipeline",
            run_id="test",
            component_stage_map=artifact,
            model_mode=mode,
            gpu_acceleration=gpu_acceleration,
        )
        stage_map = json.loads((Path(artifact.path) / "component_stage_map.json").read_text())
        expected_tasks = {"documents-discovery"}
        for branch_id in branch_ids:
            expected_tasks.update(spec["components"][branch_id]["dag"]["tasks"])
        assert {component["task_id"] for component in stage_map["components"]} == expected_tasks
        extraction_task = next(
            component["task_id"] for component in stage_map["components"] if component["id"] == "text_extraction"
        )
        if gpu_acceleration:
            assert extraction_task == "text-extraction-2"
        else:
            assert extraction_task == "text-extraction"
