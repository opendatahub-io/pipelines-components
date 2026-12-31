"""Unit tests for the documents_indexing_pipeline pipeline."""

import inspect
import tempfile
from pathlib import Path

from kfp import compiler
from kfp_components.components.data_processing.autorag.documents_indexing.component import documents_indexing
from kfp_components.utils.consts import AUTORAG_CUDA_IMAGE, AUTORAG_IMAGE
from kfp_components.utils.pipeline_dag_tasks import (
    assert_compiled_pipeline_root_dag_task_ids,
    load_pipeline_spec_document,
)

from ..pipeline import documents_indexing_pipeline

_EXPECTED_ROOT_DAG_TASK_IDS = (
    "documents-discovery",
    # KFP numbers condition groups across the pipeline: extraction's two branches
    # consume IDs 2 and 3, so the indexing branch group gets ID 4.
    "condition-branches-1",
    "condition-branches-4",
    "validate-indexing-models",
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
        """Extraction consumes document discovery and indexing follows extraction."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            tasks = spec["root"]["dag"]["tasks"]
            assert tasks["documents-discovery"]["dependentTasks"] == ["validate-indexing-models"]
            assert tasks["condition-branches-1"]["dependentTasks"] == ["documents-discovery"]
            assert tasks["condition-branches-4"]["dependentTasks"] == [
                "condition-branches-1",
                "validate-indexing-models",
            ]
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
        assert extraction_inputs["pipelinechannel--preset"] == {"componentInputParameter": "preset"}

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
        task_inputs = spec["components"]["comp-condition-6"]["dag"]["tasks"]["documents-indexing-2"]["inputs"][
            "parameters"
        ]

        assert root_inputs["graph_extraction_config"]["parameterType"] == "STRUCT"
        assert component_inputs["graph_extraction_config"]["parameterType"] == "STRUCT"
        assert task_inputs["graph_extraction_config"] == {
            "componentInputParameter": "pipelinechannel--validate-indexing-models-graph_extraction_config"
        }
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
        import yaml

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            compiler.Compiler().compile(
                pipeline_func=documents_indexing_pipeline,
                package_path=tmp_path,
            )
            spec = load_pipeline_spec_document(Path(tmp_path))
            platform_spec = next(
                document
                for document in yaml.safe_load_all(Path(tmp_path).read_text(encoding="utf-8"))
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
        finally:
            Path(tmp_path).unlink(missing_ok=True)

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
    task = spec["components"]["comp-condition-5"]["dag"]["tasks"]["documents-indexing"]
    assert task["inputs"]["parameters"]["db_provider"] == {"componentInputParameter": "pipelinechannel--db_provider"}
    component = spec["components"][task["componentRef"]["name"]]
    provider_input = component["inputDefinitions"]["parameters"]["db_provider"]
    assert provider_input["isOptional"] is True
    assert provider_input["defaultValue"] == ""
    content = path.read_text()
    for env in ("AUTORAG_DB_URI", "AUTORAG_DB_password", "AUTORAG_DB_ca_crt", "AUTORAG_DB_schema"):
        assert content.count(f"envVar: {env}\n") == 4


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


def test_indexing_branch_secret_contract(tmp_path):
    """Each model branch consumes the selected extraction and mounts only its own Secrets."""
    import yaml

    path = tmp_path / "indexing.yaml"
    compiler.Compiler().compile(documents_indexing_pipeline, str(path))
    spec, platform = list(yaml.safe_load_all(path.read_text()))
    group = spec["components"]["comp-condition-branches-4"]
    branches = group["dag"]["tasks"].values()
    maas, graph, vector = (task["triggerPolicy"]["condition"] for task in branches)
    assert maas.endswith("== 'maas'")
    assert graph.startswith(f"!({maas}) && ") and graph.endswith("== 'direct-graph'")
    assert vector == f"!({maas}) && !({graph.split(' && ')[1]})"
    root_params = spec["root"]["inputDefinitions"]["parameters"]
    validation = spec["components"]["comp-validate-indexing-models"]
    for role in ("embedding", "generation"):
        assert f"{role}_model_secret_name" in root_params
        assert f"{role}_model_base_url" not in root_params
        assert f"{role}_model_base_url" not in validation["inputDefinitions"]["parameters"]
    for name, parameter_type in (
        ("input_data_keys", "LIST"),
        ("embedding_params", "STRUCT"),
        ("foundation_model_params", "STRUCT"),
        ("graph_extraction_config", "STRUCT"),
        ("collection_name", "STRING"),
        ("foundation_model_id", "STRING"),
    ):
        param = root_params[name]
        assert param["isOptional"] and "defaultValue" not in param
        assert param["parameterType"] == parameter_type
        assert validation["inputDefinitions"]["parameters"][name]["isOptional"]
        assert validation["outputDefinitions"]["parameters"][name]["parameterType"] == parameter_type

    indexing_inputs = spec["root"]["dag"]["tasks"]["condition-branches-4"]["inputs"]
    branch_inputs = indexing_inputs["parameters"]
    for name in (
        "embedding_params",
        "foundation_model_params",
        "graph_extraction_config",
        "collection_name",
        "foundation_model_id",
    ):
        assert branch_inputs[f"pipelinechannel--validate-indexing-models-{name}"]["taskOutputParameter"] == {
            "producerTask": "validate-indexing-models",
            "outputParameterKey": name,
        }

    executors = platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    (extracted_text_input,) = indexing_inputs["artifacts"]
    assert indexing_inputs["artifacts"][extracted_text_input]["taskOutputArtifact"] == {
        "outputArtifactKey": "pipelinechannel--condition-branches-1-oneof-1",
        "producerTask": "condition-branches-1",
    }
    model_secret_inputs = {"maas_secret_name", "embedding_model_secret_name", "generation_model_secret_name"}
    for component, task, roles in (
        ("comp-condition-5", "documents-indexing", ()),
        ("comp-condition-6", "documents-indexing-2", ("EMBEDDING", "GENERATION")),
        ("comp-condition-7", "documents-indexing-3", ("EMBEDDING",)),
    ):
        task_inputs = spec["components"][component]["dag"]["tasks"][task]["inputs"]
        assert task_inputs["artifacts"]["extracted_text"] == {"componentInputArtifact": extracted_text_input}
        for name in ("collection_name", "foundation_model_id"):
            assert task_inputs["parameters"][name] == {
                "componentInputParameter": f"pipelinechannel--validate-indexing-models-{name}"
            }
        secret_names = {f"{role.lower()}_model_secret_name" for role in roles} if roles else {"maas_secret_name"}
        assert {name: source for name, source in task_inputs["parameters"].items() if name in model_secret_inputs} == {
            name: {"componentInputParameter": f"pipelinechannel--{name}"} for name in secret_names
        }
        env = {
            item["envVar"]: mount["optional"]
            for mount in executors[f"exec-{task}"]["secretAsEnv"]
            for item in mount["keyToEnv"]
            if "OPENAI" in item["envVar"] or "MAAS" in item["envVar"]
        }
        if roles:
            assert env == {
                f"{role}_OPENAI_{field}": field == "API_KEY"
                for role in roles
                for field in ("BASE_URL", "MODEL", "API_KEY")
            }
        else:
            assert env == {"MAAS_BASE_URL": False, "MAAS_API_KEY": False}
