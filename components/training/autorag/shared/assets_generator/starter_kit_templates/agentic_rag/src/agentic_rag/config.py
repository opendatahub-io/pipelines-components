import base64
import binascii
import json
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from typing import NotRequired, TypedDict, cast


class GenerationConfig(TypedDict):
    """Generated foundation-model settings."""

    model_id: str
    temperature: float
    max_completion_tokens: int
    language_code: str
    language_name: str
    binding: NotRequired[dict[str, str]]


class PromptConfig(TypedDict):
    """Generated prompt templates."""

    system_message: str
    user_message_template: str
    context_template: str


class EmbeddingConfig(TypedDict):
    """Generated embedding settings."""

    model_id: str
    dimension: int
    context_length: NotRequired[int]
    binding: NotRequired[dict[str, str]]


class RetrievalConfig(TypedDict):
    """Generated retriever settings."""

    method: str
    number_of_chunks: int
    search_mode: str
    ranker_strategy: str
    ranker_k: int | None
    ranker_alpha: float | None


class VectorStoreConfig(TypedDict):
    """Generated vector-store settings."""

    provider_type: str
    collection_name: str


class AgenticConfig(TypedDict):
    """Agentic RAG runtime settings."""

    enable_context_compression: bool


class SecretConfig(TypedDict):
    """Kubernetes Secrets with the MaaS and database credentials."""

    maas_secret_name: str
    db_secret_name: str


class AgentConfigData(TypedDict):
    """Expected structure of the generated agent_config.json."""

    template_id: str
    generation: GenerationConfig
    prompts: PromptConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    agentic: AgenticConfig
    vector_store: VectorStoreConfig
    secrets: SecretConfig


def _load_agent_config() -> AgentConfigData:
    """Load generated settings from deployment environment or a local file."""
    encoded_config = getenv("AGENT_CONFIG_B64", "").strip()
    if encoded_config:
        try:
            data = json.loads(base64.b64decode(encoded_config, validate=True).decode("utf-8"))
        except (binascii.Error, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("AGENT_CONFIG_B64 must contain valid base64-encoded JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("AGENT_CONFIG_B64 must decode to a JSON object")
        return cast(AgentConfigData, data)

    # Local fallback keeps ``make run-app`` convenient. OpenShell deployments
    # inject the configuration through AGENT_CONFIG_B64 instead of copying the
    # JSON file into the sandbox.
    candidates = (
        Path.cwd() / "agent_config.json",
        Path(__file__).resolve().parents[2] / "agent_config.json",
    )
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Could not read agent configuration from {path}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"Agent configuration in {path} must be a JSON object")
            return cast(AgentConfigData, data)
    raise ValueError("AGENT_CONFIG_B64 or agent_config.json is required")


# pylint: disable=too-many-instance-attributes
@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration generated from an optimized RAG pattern."""

    model_id: str
    temperature: float
    max_completion_tokens: int
    system_message: str
    user_message_template: str
    context_template: str
    language_code: str
    language_name: str
    embedding_model_id: str
    embedding_dimension: int
    provider_type: str
    collection_name: str
    retrieval_method: str
    number_of_chunks: int
    search_mode: str
    ranker_strategy: str
    ranker_k: int | None
    ranker_alpha: float | None
    enable_context_compression: bool

    template_id: str = "agentic_rag"
    graph_retrieval: dict[str, int | bool] = field(default_factory=dict)
    maas_secret_name: str = ""
    db_secret_name: str = ""

    embedding_binding: dict[str, str] = field(default_factory=dict)
    generation_binding: dict[str, str] = field(default_factory=dict)
    embedding_context_length: int | None = None

    @property
    def model_mode(self) -> str:
        """Return the mode shared by both model bindings."""
        embedding = self.embedding_binding.get("type", "maas")
        generation = self.generation_binding.get("type", "maas")
        if embedding != generation or embedding not in {"maas", "direct"}:
            raise ValueError("Embedding and generation must select the same model mode.")
        return embedding

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load generated RAG settings."""
        file_config = _load_agent_config()
        try:
            generation = file_config["generation"]
            prompts = file_config["prompts"]
            embedding = file_config["embedding"]
            retrieval = file_config["retrieval"]
            agentic = file_config.get("agentic", {"enable_context_compression": True})
            vector_store = file_config["vector_store"]
            secrets = file_config.get("secrets") or {}
            from ai4rag.rag.template.registry import get_template_spec
            from ai4rag.rag.vector_store.neo4j import Neo4jGraphRetrievalConfig

            template_id = get_template_spec(file_config["template_id"]).template_id
            config = cls(
                template_id=template_id,
                graph_retrieval=(
                    Neo4jGraphRetrievalConfig.from_mapping(
                        {k: v for k, v in retrieval.items() if k in Neo4jGraphRetrievalConfig.keys()}
                    ).to_search_kwargs()
                    if retrieval["search_mode"] == "graph"
                    else {}
                ),
                model_id=generation["model_id"],
                temperature=float(generation["temperature"]),
                max_completion_tokens=int(generation["max_completion_tokens"]),
                system_message=prompts["system_message"],
                user_message_template=prompts["user_message_template"],
                context_template=prompts["context_template"],
                language_code=generation["language_code"],
                language_name=generation["language_name"],
                embedding_model_id=embedding["model_id"],
                embedding_dimension=int(embedding["dimension"]),
                embedding_context_length=embedding.get("context_length"),
                embedding_binding=embedding.get("binding", {}),
                generation_binding=generation.get("binding", {}),
                provider_type=vector_store["provider_type"],
                collection_name=vector_store["collection_name"],
                retrieval_method=retrieval["method"],
                number_of_chunks=int(retrieval["number_of_chunks"]),
                search_mode=retrieval["search_mode"],
                ranker_strategy=retrieval["ranker_strategy"],
                ranker_k=int(retrieval["ranker_k"]) if retrieval["ranker_k"] is not None else None,
                ranker_alpha=float(retrieval["ranker_alpha"]) if retrieval["ranker_alpha"] is not None else None,
                enable_context_compression=agentic["enable_context_compression"],
                maas_secret_name=str(secrets.get("maas_secret_name") or ""),
                db_secret_name=str(secrets.get("db_secret_name") or ""),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid agent configuration: {exc}") from exc
        for name in (
            "model_id",
            "user_message_template",
            "context_template",
            "embedding_model_id",
            "collection_name",
            "provider_type",
            "retrieval_method",
            "search_mode",
        ):
            if not isinstance(getattr(config, name), str) or not getattr(config, name).strip():
                raise ValueError(f"Agent configuration requires a non-empty {name}")
        if min(config.max_completion_tokens, config.embedding_dimension, config.number_of_chunks) < 1:
            raise ValueError("Token limit, embedding dimension, and chunk count must be positive")
        if config.model_mode == "direct" and (
            type(config.embedding_context_length) is not int or config.embedding_context_length < 1
        ):
            raise ValueError("Direct models require a resolved embedding context length.")
        if not isinstance(config.enable_context_compression, bool):
            raise ValueError("Agent configuration requires a boolean enable_context_compression")
        return config
