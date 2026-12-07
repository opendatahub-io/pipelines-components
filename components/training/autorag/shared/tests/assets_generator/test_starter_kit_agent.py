import importlib
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def agent_module(monkeypatch, mocker):
    """Import the agent module from the starter kit source tree."""
    template_src = Path(
        str(
            files("kfp_components.components.training.autorag.shared.assets_generator").joinpath(
                "starter_kit_templates/agentic_rag/src"
            )
        )
    )
    monkeypatch.syspath_prepend(str(template_src))
    module = importlib.import_module("agentic_rag.agent")
    config = SimpleNamespace(
        template_id="agentic_rag",
        graph_retrieval={},
        model_id="test-model",
        temperature=0.2,
        max_completion_tokens=128,
        system_message="Answer using context.",
        user_message_template="{question}: {reference_documents}",
        context_template="{document}",
        language_code="en",
        language_name="English",
        embedding_model_id="embedding-model",
        embedding_dimension=768,
        embedding_context_length=None,
        model_mode="maas",
        collection_name="test-collection",
        provider_type="milvus",
        retrieval_method="simple",
        number_of_chunks=5,
        search_mode="vector",
        ranker_strategy="",
        ranker_k=None,
        ranker_alpha=None,
        enable_context_compression=True,
    )
    mocker.patch.object(module.AgentConfig, "from_env", return_value=config)
    return module


@pytest.mark.parametrize("template_id", ["agentic_rag", "sequential_rag"])
def test_create_rag_reuses_one_maas_client(agent_module, monkeypatch, mocker, template_id):
    """Load credentials before building a MaaS client and pass template-specific settings."""
    client = mocker.sentinel.client
    rag = mocker.sentinel.rag
    retriever = mocker.sentinel.retriever
    config = agent_module.AgentConfig.from_env()
    config.template_id = template_id
    monkeypatch.delenv("MAAS_BASE_URL", raising=False)
    monkeypatch.delenv("MAAS_API_KEY", raising=False)

    def load_credentials(runtime_config):
        assert runtime_config is config
        monkeypatch.setenv("MAAS_BASE_URL", "https://maas.example/v1/")
        monkeypatch.setenv("MAAS_API_KEY", "secret")

    mocker.patch.object(agent_module, "load_credentials", side_effect=load_credentials)
    openai = mocker.patch.object(agent_module, "OpenAI", return_value=client)
    foundation_model = mocker.patch.object(agent_module, "OpenAIFoundationModel")
    initialize_retriever = mocker.patch.object(agent_module, "initialize_retriever", return_value=retriever)
    rag_class = mocker.Mock(return_value=rag)
    mocker.patch.object(agent_module, "get_template_spec", return_value=SimpleNamespace(template_class=rag_class))

    result = agent_module.create_rag(config=config)

    assert result is rag
    openai.assert_called_once_with(api_key="secret", base_url="https://maas.example/v1")
    assert foundation_model.call_args.kwargs["client"] is client
    assert initialize_retriever.call_args.kwargs["client"] is client
    assert initialize_retriever.call_args.kwargs["config"].model_id == "test-model"
    template_kwargs = {"enable_context_compression": True} if template_id == "agentic_rag" else {}
    rag_class.assert_called_once_with(
        foundation_model=foundation_model.return_value,
        retriever=retriever,
        **template_kwargs,
    )


def test_rrf_ranker_k_reaches_retriever(agent_module, mocker):
    config = agent_module.AgentConfig.from_env()
    config.ranker_strategy = "rrf"
    config.ranker_k = 42
    tools_module = importlib.import_module("agentic_rag.tools")
    embedding_model = mocker.patch.object(tools_module, "OpenAIEmbeddingModel")
    mocker.patch.object(tools_module, "get_vector_store_config")
    mocker.patch.object(tools_module, "get_vector_store")
    retriever = mocker.patch.object(tools_module, "Retriever")

    tools_module.initialize_retriever(mocker.sentinel.client, config)

    assert retriever.call_args.kwargs["ranker_k"] == 42
    assert embedding_model.call_args.kwargs["params"].context_length is None


def test_create_rag_rejects_remote_http(agent_module, mocker):
    """Credentials must not be sent to a remote plaintext MaaS endpoint."""
    openai = mocker.patch.object(agent_module, "OpenAI")

    with pytest.raises(ValueError, match="HTTPS"):
        agent_module.create_rag(base_url="http://maas.example", api_key="secret")

    openai.assert_not_called()


def test_create_rag_rejects_url_without_host(agent_module, mocker):
    """A URL scheme without a host cannot identify a MaaS endpoint."""
    openai = mocker.patch.object(agent_module, "OpenAI")

    with pytest.raises(ValueError, match="host"):
        agent_module.create_rag(base_url="https://", api_key="secret")

    openai.assert_not_called()


def test_create_rag_allows_local_http(agent_module, mocker):
    """Local development can use HTTP without an API key."""
    openai = mocker.patch.object(agent_module, "OpenAI", return_value=mocker.sentinel.client)
    mocker.patch.object(agent_module, "OpenAIFoundationModel")
    mocker.patch.object(agent_module, "initialize_retriever")
    mocker.patch.object(agent_module, "get_template_spec")

    agent_module.create_rag(base_url="http://localhost:8000")

    openai.assert_called_once_with(api_key="not-needed-for-local-development", base_url="http://localhost:8000/v1")
