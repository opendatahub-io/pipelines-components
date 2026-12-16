from contextlib import nullcontext
from os import environ, getenv
from urllib.parse import urlsplit

from openai import OpenAI

from ai4rag.rag.foundation_models.base_model import Language
from ai4rag.rag.foundation_models.openai_model import OpenAIFoundationModel
from ai4rag.rag.template.base_template import BaseRAGTemplate
from ai4rag.rag.template.registry import get_template_spec

from .config import AgentConfig
from .secret_loader import load_credentials
from .tools import initialize_retriever


def create_rag(
    model_id: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    config: AgentConfig | None = None,
) -> BaseRAGTemplate:
    """Create the configured RAG template and its model and vector-store clients.

    Parameters
    ----------
    model_id : str | None, default=None
        Chat model identifier. Defaults to the value in ``agent_config.json``.
    base_url : str | None, default=None
        OpenAI-compatible MaaS endpoint. Defaults to ``MAAS_BASE_URL``.
    api_key : str | None, default=None
        MaaS API key. Defaults to ``MAAS_API_KEY``.
    config : AgentConfig | None, default=None
        Preloaded runtime configuration. Omit to load it from the environment.

    Returns
    -------
    BaseRAGTemplate
        Configured RAG template using the MaaS chat model and vector-store retriever.

    Raises
    ------
    ValueError
        If the model identifier, MaaS endpoint, or required API key is missing,
        or if the endpoint is not HTTPS (except for localhost).
    """
    config = config or AgentConfig.from_env()
    load_credentials(config)
    operation = nullcontext()
    if config.model_mode == "direct":
        from .direct_models import create_direct_client, direct_model_operation

        if (model_id is not None and model_id != config.model_id) or base_url is not None or api_key is not None:
            raise ValueError("Direct models use the model IDs and endpoints configured in the role bindings.")
        generation_client, model_id, _ = create_direct_client(
            "generation", expected_binding=config.generation_binding, expected_model_id=config.model_id,
        )
        embedding_client, _, _ = create_direct_client(
            "embedding", expected_binding=config.embedding_binding, expected_model_id=config.embedding_model_id,
        )
        operation = direct_model_operation("generation", "wrapper construction")
    else:
        model_id = model_id or config.model_id
        maas_base_url = (base_url or getenv("MAAS_BASE_URL", "")).strip().rstrip("/")
        api_key = api_key or getenv("MAAS_API_KEY")

        if not model_id:
            raise ValueError("MODEL_ID is required for the chat model.")
        if not maas_base_url:
            raise ValueError("MAAS_BASE_URL is required for the MaaS models.")
        parsed_url = urlsplit(maas_base_url)
        if not parsed_url.hostname:
            raise ValueError("MaaS base URL must include a host.")
        is_local = parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed_url.scheme != "https" and not (parsed_url.scheme == "http" and is_local):
            raise ValueError("MaaS base URL must use HTTPS unless it points to localhost.")
        if not maas_base_url.endswith("/v1"):
            maas_base_url += "/v1"

        if not is_local and not api_key:
            raise ValueError("MAAS_API_KEY is required for non-local environments.")

        generation_client = embedding_client = OpenAI(api_key=api_key or "not-needed-for-local-development", base_url=maas_base_url)
    if any(name.startswith("AUTORAG_DB_") for name in environ):
        from .database_connection import normalize_connection

        normalize_connection("postgres" if config.provider_type == "pgvector" else config.provider_type)

    with operation:
        foundation_model = OpenAIFoundationModel(
            client=generation_client,
            model_id=model_id,
            params={
                "temperature": config.temperature,
                "max_completion_tokens": config.max_completion_tokens,
            },
            system_message_text=config.system_message,
            user_message_text=config.user_message_template,
            context_template_text=config.context_template,
            language=Language(code=config.language_code, name=config.language_name),
        )

    # Only agentic templates accept the context-overflow fallback option;
    # SequentialRAG rejects it (ai4rag 0.27).
    template_kwargs = (
        {"enable_context_compression": config.enable_context_compression}
        if config.template_id.startswith("agentic")
        else {}
    )
    return get_template_spec(config.template_id).template_class(
        foundation_model=foundation_model,
        retriever=initialize_retriever(
            client=embedding_client,
            config=config,
        ),
        **template_kwargs,
    )
