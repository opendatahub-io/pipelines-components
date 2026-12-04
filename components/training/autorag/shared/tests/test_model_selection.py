"""Model-selection validation for AutoRAG pipeline submissions."""

import pytest
from kfp_components.components.training.autorag.shared.model_tasks import (
    validate_indexing_models,
    validate_optimization_models,
)


@pytest.mark.parametrize(
    ("names", "embedding", "generation", "error"),
    [
        (("", "", ""), [], [], "maas_secret_name"),
        (("", "embed", ""), [], [], "generation_model_secret_name"),
        (("", "", "chat"), [], [], "embedding_model_secret_name"),
        (("maas", "embed", "chat"), ["e"], ["g"], "embedding_model_secret_name"),
        ((" ", "", ""), ["e"], ["g"], "maas_secret_name"),
        (("", "embed", " "), [], [], "generation_model_secret_name"),
        (("maas", "", ""), [], ["g"], "embedding_models"),
        (("maas", "", ""), None, ["g"], "embedding_models"),
        (("maas", "", ""), ["e"], None, "generation_models"),
        (("maas", "", ""), ["e"], [" "], "generation_models"),
        (("", "embed", "chat"), ["e"], [], "embedding_models"),
    ],
)
def test_optimization_rejects_invalid_mode(names, embedding, generation, error):
    """Reject missing, mixed and whitespace-only inputs before discovery."""
    with pytest.raises(ValueError, match=error):
        validate_optimization_models.python_func(*names, embedding, generation)


def test_valid_optimization_modes():
    """Keep MaaS multi-model search and accept a pair of direct role Secrets."""
    validate = validate_optimization_models.python_func
    assert validate("maas", "", "", ["e1", "e2"], ["g1", "g2"]) == ("maas", ["e1", "e2"], ["g1", "g2"])
    assert validate("", "embed", "chat") == ("direct", [], [])
    assert validate("", "embed", "chat", [], []) == ("direct", [], [])


def test_valid_legacy_indexing(monkeypatch):
    """Existing MaaS vector submissions resolve without binding inputs."""
    monkeypatch.setenv("MILVUS_URI", "https://milvus.example")
    mode, connections, context, prefixes, embedding_params, foundation_model_params, graph_config = (
        validate_indexing_models.python_func("maas", "", "", "embed", "")
    )
    assert mode == "maas"
    assert connections == {"maas_secret_name": "maas"}
    assert prefixes == [] and context["corpus"]["input_data_keys"] == []
    assert embedding_params == foundation_model_params == graph_config == {}


def test_indexing_rejects_direct_modes_with_the_wrong_secret_count(monkeypatch):
    """Graph indexing requires a generation Secret and vector indexing uses embedding alone."""
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://neo4j.example")
    with pytest.raises(ValueError, match="generation_model_secret_name"):
        validate_indexing_models.python_func("", "embed", "", "embed", "neo4j")
    monkeypatch.delenv("NEO4J_URI")
    monkeypatch.setenv("MILVUS_URI", "https://milvus.example")
    with pytest.raises(ValueError, match="generation_model_secret_name"):
        validate_indexing_models.python_func("", "embed", "chat", "embed", "milvus")
