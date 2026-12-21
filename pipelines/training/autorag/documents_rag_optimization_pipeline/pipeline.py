from typing import NamedTuple, Optional

from kfp import dsl, kubernetes
from kfp.kubernetes import use_secret_as_env
from kfp_components.components.data_processing.autorag.documents_discovery import (
    documents_discovery,
)
from kfp_components.components.data_processing.autorag.text_extraction.component import (
    EXTRACTION_THREAD_LIMITS,
    text_extraction,
)
from kfp_components.components.training.autorag.component_stage_map_publisher import (
    publish_component_stage_map,
)
from kfp_components.components.training.autorag.models_pre_selector.component import (
    models_pre_selector,
)
from kfp_components.components.training.autorag.rag_templates_optimization.component import (
    rag_templates_optimization,
)
from kfp_components.components.training.autorag.search_space_preparation.component import (
    search_space_preparation,
)
from kfp_components.components.training.autorag.shared.database_connection import SECRET_KEY_TO_ENV
from kfp_components.components.training.autorag.shared.model_tasks import (
    MAAS_SECRET_KEYS,
    mount_direct_model,
)
from kfp_components.utils.consts import AUTORAG_CUDA_IMAGE, AUTORAG_IMAGE, AUTORAG_INFERENCE_IMAGE

MAX_CPUS = "32"
MAX_MEMORY = "64Gi"
GPU_RESOURCE = "nvidia.com/gpu"
CUDA_ARCH_AFFINITY = [
    {
        "key": "kubernetes.io/arch",
        "operator": "In",
        "values": ["amd64", "arm64"],
    }
]

S3_SECRET_ENV_KEYS = {
    "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
    "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
    "AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION",
}

# Template name; Neo4j uses the -graph variant.
PIPELINE_NAME = "documents-rag-optimization-pipeline"


@dsl.component(base_image=AUTORAG_IMAGE, install_kfp_package=False)
def validate_optimization_models(
    maas_secret_name: str,
    embedding_model_secret_name: str,
    generation_model_secret_name: str,
    embedding_models: Optional[list[str]] = None,
    generation_models: Optional[list[str]] = None,
) -> NamedTuple(
    "OptimizationModels", [("mode", str), ("embedding_models", list[str]), ("generation_models", list[str])]
):
    """Validate optimization model inputs before document discovery.

    Args:
        maas_secret_name: MaaS Secret name for candidate-based optimization.
        embedding_model_secret_name: Secret name for the direct embedding model.
        generation_model_secret_name: Secret name for the direct generation model.
        embedding_models: Embedding candidate IDs required for MaaS.
        generation_models: Generation candidate IDs required for MaaS.

    Returns:
        Named tuple containing the selected ``mode`` (``maas`` or ``direct``),
        the validated ``embedding_models`` and the validated ``generation_models``.
        Both candidate lists are empty in direct mode.
    """
    from kfp_components.components.training.autorag.shared.model_selection import (
        validate_candidates,
        validate_model_selection,
    )

    direct = (
        validate_model_selection(maas_secret_name, embedding_model_secret_name, generation_model_secret_name) != "maas"
    )
    return (
        "direct" if direct else "maas",
        validate_candidates("embedding_models", embedding_models, direct=direct),
        validate_candidates("generation_models", generation_models, direct=direct),
    )


@dsl.pipeline(
    name=PIPELINE_NAME,
    description=(
        "AutoRAG pipeline for building high-quality RAG applications from your documents with minimal "
        "configuration. Powered by ai4rag, it explores and optimizes retrieval and generation design choices "
        "against your quality goals. Delivers ranked, production-ready patterns, deployment-ready settings, "
        "and a leaderboard of the best configurations."
    ),
)
def documents_rag_optimization_pipeline(
    test_data_secret_name: str,
    test_data_bucket_name: str,
    test_data_key: str,
    input_data_secret_name: str,
    input_data_bucket_name: str,
    db_secret_name: str,
    maas_secret_name: str = "",
    embedding_models: Optional[list[str]] = None,
    generation_models: Optional[list[str]] = None,
    input_data_keys: list[str] = [],
    optimization_metric: str = "overall_score",
    optimization_max_rag_patterns: int = 5,
    preset: str = "speed",
    db_provider: str = "",
    embedding_model_secret_name: str = "",
    generation_model_secret_name: str = "",
    gpu_acceleration: bool = False,
):
    """Automated system for building and optimizing Retrieval-Augmented Generation (RAG) applications.

    The Documents RAG Optimization Pipeline is an automated system for building and optimizing
    Retrieval-Augmented Generation (RAG) applications within Red Hat OpenShift AI. It leverages
    Kubeflow Pipelines to orchestrate the optimization workflow, using the ai4rag optimization
    engine to systematically explore RAG configurations and identify the best performing parameter
    settings based on an upfront-specified quality metric.

    The system integrates with MaaS (Models-as-a-Service) or direct OpenAI-compatible endpoints and a vector database
    (Milvus, PGVector, or Neo4j) for retrieval, producing optimized RAG patterns as artifacts that can
    be deployed and used for production RAG applications. Each optimized pattern contains a
    ``pattern.json`` (with deployment settings), executable notebooks, and evaluation results.

    The first task validates the model selection. MaaS mode requires a MaaS Secret and non-empty
    candidate lists for both roles. Direct mode requires an embedding Secret and a generation Secret.

    Args:
        test_data_secret_name: Name of the Kubernetes secret holding S3-compatible credentials for
            test data access. The following environment variables are required:
            AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_ENDPOINT.
            AWS_DEFAULT_REGION is optional.
        test_data_bucket_name: S3 (or compatible) bucket name for the test data file.
        test_data_key: Object key (path) of the test data JSON file in the test data bucket.
        input_data_secret_name: Name of the Kubernetes secret holding S3-compatible credentials
            for input document data access. The following environment variables are required:
            AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_ENDPOINT.
            AWS_DEFAULT_REGION is optional.
        input_data_bucket_name: S3 (or compatible) bucket name for the input documents.
        maas_secret_name: Name of the MaaS Secret (MAAS_BASE_URL, MAAS_API_KEY).
            Required for MaaS mode. Omit for direct mode.
        db_secret_name: Name of the database configuration secret. Set ``db_provider``
            for DCH or shared PostgreSQL keys. Existing ``MILVUS_*``,
            ``PGVECTOR_*``, and ``NEO4J_*`` secrets remain supported.
        embedding_models: Embedding candidate IDs required for MaaS. Omit or pass an empty list for direct mode.
        generation_models: Generation candidate IDs required for MaaS. Omit or pass an empty list for direct mode.
        embedding_model_secret_name: Direct embedding Secret with OPENAI_BASE_URL,
            OPENAI_MODEL and optional OPENAI_API_KEY.
        generation_model_secret_name: Direct generation Secret with the same fields.
        input_data_keys: Up to ten object-key prefixes for input documents in the input
            data bucket. Every location is discovered and merged into one deduplicated corpus.
        optimization_metric: Quality metric used to rank RAG patterns. Use an
            evaluator-qualified value such as ``"unitxt:faithfulness"``,
            ``"ragas:context_precision"``, or ``"custom:overall_score"`` (default).
            The ``speed`` preset supports Unitxt and custom metrics; ``balanced`` also
            supports RAGAS metrics. ``custom:overall_score`` aggregates Unitxt outputs
            for ``speed`` and Unitxt plus RAGAS outputs for ``balanced``.
        optimization_max_rag_patterns: Maximum number of optimization iterations
            and published RAG patterns (4-10, default 5).
        preset: Extraction and optimization quality tier. "speed" (default) uses
            recursive chunking, no table structure parsing, and no contextual
            enrichment. "balanced" enables Docling table layout parsing, hybrid
            chunking, and LLM contextual enrichment. Orthogonal to
            ``gpu_acceleration``.
        db_provider: DCH provider: postgres (PGVector), milvus, or neo4j. Required
            for DCH and shared PostgreSQL secrets. Omit for legacy prefixed secrets.
        gpu_acceleration: When True, run Docling text extraction on one NVIDIA GPU.
            Only the extraction task requests ``nvidia.com/gpu``. Defaults to False
            (CPU extraction) and works with either quality preset. The pipeline
            saves this choice as the indexing default in ``pattern.json``.
    MLflow logging:
        Runs are tracked in MLflow automatically when the cluster's MLflow integration
        is enabled; there is no parameter to turn it on. The platform injects the
        tracking endpoint, workspace, experiment, and parent run into every step, and
        authentication uses the pod's ServiceAccount token, so no connection secret is
        needed. Optimization parameters and results land on the pipeline's parent run,
        and each discovered RAG pattern gets a nested child run written *as the
        optimizer evaluates it*, so the experiment fills in live during the run. When
        MLflow is not enabled, the pipeline behaves exactly as before.
    """
    validated_models = validate_optimization_models(
        maas_secret_name=maas_secret_name,
        embedding_model_secret_name=embedding_model_secret_name,
        generation_model_secret_name=generation_model_secret_name,
        embedding_models=embedding_models,
        generation_models=generation_models,
    )
    validated_models.set_caching_options(False)
    validated_models.set_cpu_request("0.5").set_memory_request("512Mi").set_cpu_limit("1").set_memory_limit("1Gi")
    model_mode = validated_models.outputs["mode"]

    component_stage_map_task = publish_component_stage_map(
        model_mode=model_mode,
        db_provider=db_provider,
        gpu_acceleration=gpu_acceleration,
        pipeline_id=PIPELINE_NAME,
        run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
    )
    component_stage_map_task.set_caching_options(False)
    component_stage_map_task.set_cpu_request("0.5").set_memory_request("512Mi").set_cpu_limit("1").set_memory_limit(
        "1Gi"
    )

    documents_discovery_task = documents_discovery(
        input_data_bucket_name=input_data_bucket_name,
        test_data_bucket_name=test_data_bucket_name,
        test_data_path_key=test_data_key,
        input_data_keys=input_data_keys,
    )
    documents_discovery_task.after(component_stage_map_task)

    documents_discovery_task.set_caching_options(False)
    documents_discovery_task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
        MAX_MEMORY
    )

    def prepare(**model_inputs):
        task = search_space_preparation(
            db_provider=db_provider,
            test_data=documents_discovery_task.outputs["test_data"],
            preset=preset,
            **model_inputs,
        )
        task.set_caching_options(False)
        task.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(MAX_MEMORY)
        use_secret_as_env(task, db_secret_name, SECRET_KEY_TO_ENV, optional=True)
        return task

    with dsl.If(model_mode == "maas", name="prepare-search-space-with-maas"):
        maas_preparation = prepare(
            maas_secret_name=maas_secret_name,
            embedding_models=validated_models.outputs["embedding_models"],
            generation_models=validated_models.outputs["generation_models"],
        )
        use_secret_as_env(maas_preparation, maas_secret_name, MAAS_SECRET_KEYS)
    with dsl.Else(name="prepare-search-space-with-direct-models"):
        direct_preparation = prepare(
            embedding_model_secret_name=embedding_model_secret_name,
            generation_model_secret_name=generation_model_secret_name,
        )
        mount_direct_model(direct_preparation, "embedding", embedding_model_secret_name)
        mount_direct_model(direct_preparation, "generation", generation_model_secret_name)

    ocr_lang = dsl.OneOf(maas_preparation.outputs["detected_ocr_lang"], direct_preparation.outputs["detected_ocr_lang"])
    search_space_report = dsl.OneOf(
        maas_preparation.outputs["search_space_report"], direct_preparation.outputs["search_space_report"]
    )
    model_bindings = dsl.OneOf(maas_preparation.outputs["model_bindings"], direct_preparation.outputs["model_bindings"])

    # Consuming the detected language orders extraction after model preparation.
    with dsl.If(gpu_acceleration == False, name="cpu-extraction"):  # noqa: E712
        cpu_extraction_task = text_extraction(
            documents_descriptor=documents_discovery_task.outputs["discovered_documents"],
            preset=preset,
            gpu_acceleration=False,
            ocr_lang=ocr_lang,
        )
        cpu_extraction_task.set_caching_options(False)
        cpu_extraction_task.set_cpu_request("4").set_memory_request("16Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
            MAX_MEMORY
        )
        use_secret_as_env(cpu_extraction_task, input_data_secret_name, S3_SECRET_ENV_KEYS, optional=True)

    with dsl.Else(name="gpu-extraction"):
        gpu_extraction_task = text_extraction(
            documents_descriptor=documents_discovery_task.outputs["discovered_documents"],
            preset=preset,
            gpu_acceleration=True,
            ocr_lang=ocr_lang,
        )
        gpu_extraction_task.set_caching_options(False)
        gpu_extraction_task.set_cpu_request("2").set_memory_request("16Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(
            MAX_MEMORY
        )
        use_secret_as_env(gpu_extraction_task, input_data_secret_name, S3_SECRET_ENV_KEYS, optional=True)
        gpu_extraction_task.set_accelerator_type(GPU_RESOURCE).set_accelerator_limit(1)
        gpu_extraction_task.set_container_image(AUTORAG_CUDA_IMAGE)
        kubernetes.add_node_affinity(gpu_extraction_task, match_expressions=CUDA_ARCH_AFFINITY)

    for task in (gpu_extraction_task, cpu_extraction_task):
        for name, value in EXTRACTION_THREAD_LIMITS.items():
            task.set_env_variable(name, value)

    extracted_text = dsl.OneOf(
        cpu_extraction_task.outputs["extracted_text"], gpu_extraction_task.outputs["extracted_text"]
    )

    def optimize(report, **model_inputs):
        task = rag_templates_optimization(
            db_provider=db_provider,
            extracted_text=extracted_text,
            test_data=documents_discovery_task.outputs["test_data"],
            search_space_mps_report=report,
            model_bindings=model_bindings,
            db_secret_name=db_secret_name,
            input_data_secret_name=input_data_secret_name,
            input_data_bucket_name=input_data_bucket_name,
            optimization_settings={
                "metric": optimization_metric,
                "max_number_of_rag_patterns": optimization_max_rag_patterns,
            },
            test_data_key=test_data_key,
            input_data_keys=input_data_keys,
            preset=preset,
            gpu_acceleration=gpu_acceleration,
            pipeline_name=PIPELINE_NAME,
            run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
            run_name=dsl.PIPELINE_JOB_NAME_PLACEHOLDER,
            **model_inputs,
        )
        task.set_env_variable("RELATED_IMAGE_ODH_AUTORAG_IMAGE", task.container_spec.image)
        task.set_env_variable("RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE", AUTORAG_INFERENCE_IMAGE)
        task.set_caching_options(False)
        task.set_cpu_request("4").set_memory_request("16Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(MAX_MEMORY)
        use_secret_as_env(task, db_secret_name, SECRET_KEY_TO_ENV, optional=True)
        return task

    with dsl.If(model_mode == "maas", name="optimize-with-maas"):
        pre_selector = models_pre_selector(
            search_space_report=search_space_report,
            extracted_text=extracted_text,
            test_data=documents_discovery_task.outputs["test_data"],
            preset=preset,
        )
        pre_selector.set_caching_options(False)
        pre_selector.set_cpu_request("2").set_memory_request("8Gi").set_cpu_limit(MAX_CPUS).set_memory_limit(MAX_MEMORY)
        use_secret_as_env(pre_selector, maas_secret_name, MAAS_SECRET_KEYS)
        task = optimize(pre_selector.outputs["search_space_mps_report"], maas_secret_name=maas_secret_name)
        use_secret_as_env(task, maas_secret_name, MAAS_SECRET_KEYS)
    with dsl.Else(name="optimize-with-direct-models"):
        task = optimize(
            search_space_report,
            embedding_model_secret_name=embedding_model_secret_name,
            generation_model_secret_name=generation_model_secret_name,
        )
        mount_direct_model(task, "embedding", embedding_model_secret_name)
        mount_direct_model(task, "generation", generation_model_secret_name)

    # Object storage credentials for document discovery; extraction branches attach their own.
    use_secret_as_env(
        documents_discovery_task,
        secret_name=input_data_secret_name,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "INPUT_DATA_AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "INPUT_DATA_AWS_SECRET_ACCESS_KEY",
            "AWS_S3_ENDPOINT": "INPUT_DATA_AWS_S3_ENDPOINT",
            "AWS_DEFAULT_REGION": "INPUT_DATA_AWS_DEFAULT_REGION",
        },
        optional=True,
    )
    use_secret_as_env(
        documents_discovery_task,
        secret_name=test_data_secret_name,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "TEST_DATA_AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "TEST_DATA_AWS_SECRET_ACCESS_KEY",
            "AWS_S3_ENDPOINT": "TEST_DATA_AWS_S3_ENDPOINT",
            "AWS_DEFAULT_REGION": "TEST_DATA_AWS_DEFAULT_REGION",
        },
        optional=True,
    )
    use_secret_as_env(
        component_stage_map_task,
        db_secret_name,
        {key: key for key in ("MILVUS_URI", "PGVECTOR_HOST", "NEO4J_URI")},
        optional=True,
    )


if __name__ == "__main__":
    from kfp.compiler import Compiler

    Compiler().compile(
        documents_rag_optimization_pipeline,
        package_path=__file__.replace(".py", ".yaml"),
    )
