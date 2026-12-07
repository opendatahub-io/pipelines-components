"""KFP validation and Secret mappings shared by the AutoRAG pipelines."""

from typing import NamedTuple, Optional

from kfp import dsl
from kfp.kubernetes import use_secret_as_env
from kfp_components.utils.consts import AUTORAG_IMAGE

MAAS_SECRET_KEYS = {"MAAS_BASE_URL": "MAAS_BASE_URL", "MAAS_API_KEY": "MAAS_API_KEY"}


def mount_direct_model(task, role, secret_name):
    """Inject URL and model ID as required keys, with an optional API key."""
    use_secret_as_env(task, secret_name, {key: f"{role.upper()}_{key}" for key in ("OPENAI_BASE_URL", "OPENAI_MODEL")})
    use_secret_as_env(task, secret_name, {"OPENAI_API_KEY": f"{role.upper()}_OPENAI_API_KEY"}, optional=True)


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
    """Select MaaS or direct mode and supply concrete candidate lists to the nested DAG."""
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


@dsl.component(base_image=AUTORAG_IMAGE, install_kfp_package=False)
def validate_indexing_models(
    maas_secret_name: str,
    embedding_model_secret_name: str,
    generation_model_secret_name: str,
    embedding_model_id: str,
    db_provider: str,
    foundation_model_id: Optional[str] = None,
    embedding_params: Optional[dict] = None,
    foundation_model_params: Optional[dict] = None,
    graph_extraction_config: Optional[dict] = None,
    input_data_keys: Optional[list[str]] = None,
) -> NamedTuple(
    "IndexingInputs",
    [
        ("mode", str),
        ("model_connections", dict),
        ("input_data_keys", list[str]),
        ("embedding_params", dict),
        ("foundation_model_params", dict),
        ("graph_extraction_config", dict),
    ],
):
    """Validate model selection and resolve concrete inputs for the indexing branches."""
    from kfp_components.components.training.autorag.shared.database_connection import normalize_connection
    from kfp_components.components.training.autorag.shared.model_selection import require_text, validate_model_selection

    graph = normalize_connection(db_provider) == "neo4j"
    mode = validate_model_selection(
        maas_secret_name, embedding_model_secret_name, generation_model_secret_name, graph=graph
    )
    require_text("embedding_model_id", embedding_model_id)
    if mode == "maas":
        connections = {"maas_secret_name": maas_secret_name}
    else:
        connections = {"embedding": {"secret_name": embedding_model_secret_name}}
        if mode == "direct-graph":
            require_text("foundation_model_id", foundation_model_id)
            connections["generation"] = {"secret_name": generation_model_secret_name}

    return (
        mode,
        connections,
        input_data_keys or [],
        embedding_params or {},
        foundation_model_params or {},
        graph_extraction_config or {},
    )
