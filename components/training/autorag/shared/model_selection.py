"""Validate model selection and publish noncredential model provenance."""

from urllib.parse import urlsplit


def require_text(name, value, *, required=True):
    """Validate a name or ID, permitting an empty string for optional inputs."""
    if not isinstance(value, str) or (not value and required) or (value and not value.strip()):
        raise ValueError(f"{name} must be a non-empty string.")


def validate_model_selection(
    maas_secret_name, embedding_model_secret_name, generation_model_secret_name, *, graph=True
):
    """Check Secret inputs and return the selected execution mode."""
    names = {
        "maas_secret_name": maas_secret_name,
        "embedding_model_secret_name": embedding_model_secret_name,
        "generation_model_secret_name": generation_model_secret_name,
    }
    for name, value in names.items():
        require_text(name, value, required=False)
        if value != value.strip():
            raise ValueError(f"{name} must not contain surrounding whitespace.")
    if maas_secret_name:
        for name in ("embedding_model_secret_name", "generation_model_secret_name"):
            if names[name]:
                raise ValueError(f"{name} must be empty when maas_secret_name is set.")
        return "maas"
    if not (embedding_model_secret_name or generation_model_secret_name):
        raise ValueError("Specify maas_secret_name or the direct embedding_model_secret_name.")
    require_text("embedding_model_secret_name", embedding_model_secret_name)
    if graph:
        require_text("generation_model_secret_name", generation_model_secret_name)
        return "direct-graph"
    if generation_model_secret_name:
        raise ValueError("generation_model_secret_name must be empty for direct vector indexing.")
    return "direct"


def validate_candidates(name, models, *, direct):
    """Return MaaS candidate IDs or an empty list for direct mode."""
    if models is None:
        models = []
    if direct:
        if models != []:
            raise ValueError(f"{name} must be empty for direct models.")
    elif not isinstance(models, list) or not models or any(not isinstance(m, str) or not m.strip() for m in models):
        raise ValueError(f"{name} must be a non-empty list of non-empty model identifiers for MaaS.")
    return models


def maas_binding(base_url, secret_name):
    """Publish the MaaS endpoint without URL credentials or request parameters."""
    url = urlsplit(base_url)
    endpoint = url._replace(netloc=url.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl().rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    return {"type": "maas", "base_url": endpoint, "secret_name": secret_name}


def bind_pattern_models(pattern, bindings, db_secret_name):
    """Populate model bindings, managed indexing inputs and inference connections."""
    settings = pattern["settings"]
    mode = bindings["type"]
    graph = settings["store_binding"]["provider_type"] == "neo4j"
    parameters = pattern["indexing"]["pipeline_spec"]["parameters"]
    connections = {"db_secret_name": db_secret_name}
    for role in ("embedding", "generation"):
        binding = bindings[role]
        settings[role]["binding"] = {
            "type": mode,
            "base_url": binding["base_url"],
            "secret_name": binding["secret_name"],
        }
        if mode == "direct":
            name = f"{role}_model_secret_name"
            connections[name] = binding["secret_name"]
            if role == "embedding" or graph:
                parameters[name] = binding["secret_name"]
                parameters[f"{role}_model_base_url"] = binding["base_url"]
    if mode == "maas":
        connections["maas_secret_name"] = bindings["generation"]["secret_name"]
    else:
        parameters.pop("maas_secret_name", None)
        if not graph:
            parameters.pop("foundation_model_id", None)
            parameters.pop("foundation_model_params", None)
    if graph:
        settings["knowledge_graph"] = {
            "model_id": settings["generation"]["model_id"],
            "binding": settings["generation"]["binding"],
            "model_params": parameters["foundation_model_params"],
            "graph_extraction_config": parameters["graph_extraction_config"],
        }
    runtime = pattern.setdefault("inference", {}).setdefault("runtime_spec", {})
    runtime.update(framework="langgraph", protocol="responses", connections=connections)


def pattern_model_mode(embedding_binding, generation_binding):
    """Treat legacy role settings without bindings as MaaS."""
    modes = [(binding or {}).get("type", "maas") for binding in (embedding_binding, generation_binding)]
    if modes == ["maas", "maas"]:
        return "maas"
    if modes == ["direct", "direct"]:
        return "direct"
    raise ValueError("Embedding and generation bindings must both select MaaS or both select direct mode.")


def public_role_binding(binding, role):
    """Render only the noncredential fields of a role binding in generated assets."""
    if binding["type"] == "maas":
        return maas_binding(binding["base_url"], binding["secret_name"])
    from kfp_components.components.training.autorag.shared.direct_models import direct_binding, validate_direct_base_url

    require_text(f"{role}_model_secret_name", binding.get("secret_name"))
    return direct_binding(validate_direct_base_url(binding.get("base_url"), role), binding["secret_name"])
