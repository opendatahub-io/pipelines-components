import json
import warnings
from importlib.resources import files
from inspect import getsource
from pathlib import Path
from typing import Any

from kfp_components.components.training.autorag.shared.assets_generator.notebook import Notebook
from kfp_components.components.training.autorag.shared.direct_models import _direct_tls_context
from kfp_components.components.training.autorag.shared.model_selection import pattern_model_mode

_SHARED = "kfp_components.components.training.autorag.shared"
_NOTEBOOK_CLIENT_SOURCE = """\
def create_direct_client(role):
    prefix = f"{role.upper()}_OPENAI_"
    url_name = prefix + "BASE_URL"
    base_url = os.environ[url_name]
    ensure_safe_url(base_url, context=url_name)

    key_name = prefix + "API_KEY"
    api_key = os.getenv(key_name)
    if api_key is not None:
        api_key = api_key.strip()
        if not api_key:
            raise ValueError(f"{key_name} must contain an API key or be unset.")

    def authorize(request):
        request.headers.pop("Authorization", None)
        if api_key is not None:
            request.headers["Authorization"] = f"Bearer {api_key}"
        return request

    # The SDK requires a placeholder when the endpoint accepts unauthenticated requests.
    return OpenAI(
        base_url=base_url,
        api_key=api_key or "unused-for-unauthenticated-endpoints",
        admin_api_key="",
        organization="",
        project="",
        http_client=DefaultHttpxClient(
            verify=_direct_tls_context(),
            follow_redirects=False,
            auth=authorize,
        ),
    )"""


def shared_module_source(name: str) -> str:
    """Read a shared runtime module from the installed wheel."""
    return files(_SHARED).joinpath(f"{name}.py").read_text(encoding="utf-8")


def _model_setup(notebook_template: str, settings: dict[str, Any]) -> dict[str, str]:
    """Render the model setup cell and instructions for the roles used by the notebook."""
    roles = ("embedding",) if notebook_template == "maas_indexing" else ("embedding", "generation")
    mode = pattern_model_mode(*(settings.get(role, {}).get("binding") for role in ("embedding", "generation")))
    if mode == "direct":
        instructions = [
            "Set the role variables below in the workbench environment. Use the full API base URL",
            "including any gateway path, and set the model ID to the model you want to use.",
            "Provide a non-empty API key or omit the variable if the endpoint accepts unauthenticated requests.",
            "Add private CA certificates to the workbench trust store or set `SSL_CERT_FILE`.",
            "",
        ]
        code = [
            "import os",
            "import ssl",
            "from pathlib import Path",
            "",
            "from ai4rag.utils.network import ensure_safe_url",
            "from openai import DefaultHttpxClient, OpenAI",
            "",
            getsource(_direct_tls_context).strip(),
            "",
            _NOTEBOOK_CLIENT_SOURCE,
            "",
        ]
        for role in roles:
            prefix = f"{role.upper()}_OPENAI_"
            secret_name = settings[role]["binding"]["secret_name"]
            instructions.append(
                f"- `{prefix}BASE_URL`, `{prefix}MODEL`, and optional `{prefix}API_KEY` from "
                f"a workbench connection such as Secret `{secret_name}`."
            )
            code.extend(
                [
                    f"{role}_client = create_direct_client({role!r})",
                    f"{role}_model_id = os.environ[{prefix + 'MODEL'!r}]",
                ]
            )
    else:
        instructions = [
            "Set `MAAS_BASE_URL` and `MAAS_API_KEY` for OpenShift AI Models-as-a-Service (MaaS)",
            "or enter them when prompted. All models use the same MaaS client.",
        ]
        code = [
            "import getpass",
            "import os",
            "from ai4rag.utils.clients.maas_client import create_maas_client",
            "",
            'MAAS_API_KEY = os.getenv("MAAS_API_KEY") or getpass.getpass("Please enter MAAS_API_KEY: ")',
            'MAAS_BASE_URL = os.getenv("MAAS_BASE_URL") or getpass.getpass("Please enter MAAS_BASE_URL: ")',
            "embedding_client = create_maas_client(base_url=MAAS_BASE_URL, api_key=MAAS_API_KEY)",
        ]
        if "generation" in roles:
            code.append("generation_client = embedding_client")
        for role in roles:
            code.append(f"{role}_model_id = {settings.get(role, {}).get('model_id', '')!r}")
    if "indexing" in notebook_template or notebook_template == "mass_creating_knowledge_graph":
        instructions.extend(
            [
                "",
                "Use a fresh collection and reindex if the embedding model, endpoint, or embedding behavior changes.",
                "Confirm that any reused collection was indexed with matching settings before running.",
            ]
        )
    return {"MODEL_SETUP_INSTRUCTIONS": "\n".join(instructions), "MODEL_SETUP_CODE": "\n".join(code)}


def _format_required_env_vars(provider: str) -> str:
    """Render a provider's environment variables as a Markdown bullet list.

    Parameters
    ----------
    provider : str
        Vector store backend discriminator (e.g. ``"milvus"``). An empty or
        unsupported value yields an empty string so notebook generation never
        fails on partial pattern data.

    Returns
    -------
    str
        One ``- `NAME` — description`` bullet per variable, joined by newlines;
        empty string when *provider* is unknown or missing.
    """
    from ai4rag.rag.vector_store import get_vector_store_env_vars

    if not provider:
        return ""
    try:
        env_vars = get_vector_store_env_vars(provider)
    except ValueError:
        return ""
    return "\n".join(f"- `{name}` — {description}" for name, description in env_vars)


def _template_placeholder_mapping(output_data: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Return notebook placeholders determined by the selected RAG template."""
    from ai4rag.rag.template.registry import get_template_spec

    template_id = output_data.get("template_id")
    if template_id is None:
        # Patterns written before template_id was added generated SequentialRAG
        # notebooks. Retain that behaviour during the schema transition.
        warnings.warn(
            "Pattern has no template_id; generating a legacy SequentialRAG notebook. "
            "Regenerate the pattern to persist its selected template.",
            UserWarning,
            stacklevel=3,
        )
        template_id = "sequential_rag"
    template_spec = get_template_spec(template_id)
    enable_context_compression = settings.get("agentic", {}).get("enable_context_compression", True)
    return {
        "TEMPLATE_ID": template_spec.template_id,
        "RAG_TEMPLATE_IMPORT": f"from {template_spec.import_path} import {template_spec.template_class.__name__}",
        "RAG_TEMPLATE_CLASS": template_spec.template_class.__name__,
        "RAG_TEMPLATE_ARGUMENTS": (
            f", enable_context_compression={enable_context_compression!r}"
            if template_spec.template_id in {"agentic_rag", "agentic_graph_rag"}
            else ""
        ),
    }


def _generation_placeholder_mapping(settings: dict[str, Any]) -> dict[str, Any]:
    """Return notebook placeholders for the foundation model configuration."""
    foundation_model = settings.get("generation", {})
    return {
        "FM_MODEL_ID": foundation_model.get("model_id", ""),
        "SYSTEM_MESSAGE": foundation_model.get("system_message_text", ""),
        "USER_MESSAGE": foundation_model.get("user_message_text", ""),
        "CONTEXT_TEXT": foundation_model.get("context_template_text", ""),
        "FM_PARAMS": {
            key: foundation_model[key] for key in ("temperature", "max_completion_tokens") if key in foundation_model
        },
        "LANGUAGE": foundation_model.get("language", {"code": "", "name": "auto"}),
    }


def _store_placeholder_mapping(settings: dict[str, Any]) -> dict[str, Any]:
    """Return notebook placeholders for the embedding and vector store configuration."""
    embedding_model = settings.get("embedding", {})
    store_binding = settings.get("store_binding", {})
    provider_type = store_binding.get("provider_type", "")
    return {
        "EMBEDDING_MODEL_ID": embedding_model.get("model_id", ""),
        "EMBEDDING_PARAMS": embedding_model.get("embedding_params", {"embedding_dimension": 768}),
        "PROVIDER_TYPE": provider_type,
        "COLLECTION_NAME": store_binding.get("collection_name", ""),
        "REQUIRED_ENV_VARS": _format_required_env_vars(provider_type),
    }


def _retrieval_placeholder_mapping(settings: dict[str, Any]) -> dict[str, Any]:
    """Return notebook placeholders for retrieval configuration."""
    from ai4rag.rag.vector_store.neo4j import Neo4jGraphRetrievalConfig

    retrieval = settings.get("retrieval", {})
    return {
        "RETRIEVAL_METHOD": retrieval.get("method", ""),
        "NUMBER_OF_CHUNKS": retrieval.get("number_of_chunks", 5),
        "SEARCH_MODE": retrieval.get("search_mode"),
        "RANKER_STRATEGY": retrieval.get("ranker_strategy"),
        "RANKER_K": retrieval.get("ranker_k"),
        "RANKER_ALPHA": retrieval.get("ranker_alpha"),
        "GRAPH_RETRIEVAL_CONFIG": {key: retrieval[key] for key in Neo4jGraphRetrievalConfig.keys() if key in retrieval},
    }


def _chunking_placeholder_mapping(output_data: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Return notebook placeholders for chunking and graph extraction configuration."""
    chunking = settings.get("chunking", {})
    graph_extraction = settings.get("graph_extraction") or {}
    indexing_parameters = output_data.get("indexing", {}).get("pipeline_spec", {}).get("parameters", {})
    return {
        "CHUNKING_METHOD": chunking.get("method", ""),
        "CHUNK_SIZE": chunking.get("chunk_size", 512),
        "CHUNK_OVERLAP": chunking.get("chunk_overlap", 50),
        "KG_EXTRACTION_CONFIG": graph_extraction
        or indexing_parameters.get("graph_extraction_config")
        or {"mode": "constrained"},
    }


def create_placeholder_mapping(
    output_data: dict[str, Any],
    test_data_key: str = "",
    input_data_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Create a mapping from placeholder names to their values from a pattern definition.

    Extracts values from the ``pattern.json`` structure produced by the
    optimisation pipeline and returns a flat dictionary suitable for
    ``NotebookCell.format_source()``.

    Parameters
    ----------
    output_data : dict[str, Any]
        The parsed ``pattern.json`` data.
    test_data_key : str, default=""
        S3 key of the test data file used as input to AI4RAG.
    input_data_keys : list[str] | None, default=None
        S3 key prefixes of the document locations used as input to AI4RAG.
        Rendered into the notebook as a Python list literal.

    Returns
    -------
    dict[str, Any]
        Dictionary mapping placeholder names to their values.
    """
    from ai4rag import __version__

    settings = output_data.get("settings", {})
    mapping = {
        "AI4RAG_VERSION": __version__,
        "PATTERN_NAME": output_data.get("name", ""),
        **_template_placeholder_mapping(output_data, settings),
        **_generation_placeholder_mapping(settings),
        **_store_placeholder_mapping(settings),
        **_retrieval_placeholder_mapping(settings),
        **_chunking_placeholder_mapping(output_data, settings),
        "TEST_DATA_KEY": test_data_key,
    }
    # Rendered by ``str.format`` into a bare expression, so it has to carry its
    # own quoting and brackets to become a valid Python list literal.
    mapping["INPUT_DATA_KEYS"] = json.dumps(input_data_keys or [])

    return mapping


def generate_notebook_from_template(
    notebook_template: str,
    output_data: dict[str, Any],
    output_notebook_path: str | Path,
    test_data_key: str = "",
    input_data_keys: list[str] | None = None,
) -> None:
    """Generate a filled notebook from a template and pattern configuration.

    Loads the named template, substitutes all placeholders with values
    extracted from *output_data*, and writes the result to disk.

    Parameters
    ----------
    notebook_template : str
        Template base name without the ``_template.ipynb`` suffix
        (e.g. ``"maas_inference"`` or ``"maas_indexing"``).
    output_data : dict[str, Any]
        The parsed ``pattern.json`` data.
    output_notebook_path : str | Path
        Path where the generated notebook is saved.
    test_data_key : str, default=""
        S3 key of the test data file used as input to AI4RAG.
    input_data_keys : list[str] | None, default=None
        S3 key prefixes of the document locations used as input to AI4RAG.
    """
    placeholder_mapping = create_placeholder_mapping(
        output_data,
        test_data_key=test_data_key,
        input_data_keys=input_data_keys,
    )
    notebook = Notebook.load(
        notebook_name=f"{notebook_template}_template.ipynb",
    )
    placeholder_mapping.update(_model_setup(notebook_template, output_data.get("settings", {})))
    filled_cells = [cell.format_source(placeholder_mapping) for cell in notebook.cells]
    if notebook_template.startswith("mass_"):
        for cell in filled_cells:
            if isinstance(cell.source, list):
                cell.source = "".join(cell.source)

    notebook = Notebook(cells=filled_cells)
    notebook.save(Path(output_notebook_path))
