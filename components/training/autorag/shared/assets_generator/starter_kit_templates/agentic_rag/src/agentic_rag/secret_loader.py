"""Resolve credential env vars from Kubernetes Secrets named in the config.

Values already present in the environment always win (OpenShell kits and
``envFrom`` deployments inject them); this loader only fills what is missing.
Secrets are read through the in-cluster API with the pod's projected
ServiceAccount token, so the token stays kubelet-rotated. Outside a pod
(no service-account files) the loader is a no-op.
"""

import base64
import json
import logging
import os
import ssl
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import AgentConfig

logger = logging.getLogger(__name__)

_SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
_TOKEN_FILE = _SA_DIR / "token"
_NAMESPACE_FILE = _SA_DIR / "namespace"
_CA_FILE = _SA_DIR / "ca.crt"

MAAS_KEYS = ("MAAS_BASE_URL", "MAAS_API_KEY")

# Secret keys for direct model endpoints, shared by both roles' Secrets.
DIRECT_MODEL_KEYS = ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY")

PROVIDER_KEYS = {
    "milvus": ("MILVUS_URI", "MILVUS_TOKEN", "MILVUS_CA_CERT"),
    "pgvector": (
        "PGVECTOR_HOST",
        "PGVECTOR_PORT",
        "PGVECTOR_DB",
        "PGVECTOR_USER",
        "PGVECTOR_PASSWORD",
        "PGVECTOR_CA_CERT",
    ),
    "neo4j": (
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "NEO4J_DATABASE",
        "NEO4J_CA_CERT",
    ),
}


def _running_in_cluster() -> bool:
    return _TOKEN_FILE.is_file() and _NAMESPACE_FILE.is_file()


def _api_url() -> str:
    explicit = os.environ.get("K8S_API_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    host = os.environ.get("KUBERNETES_SERVICE_HOST", "")
    port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
    return f"https://{host}:{port}"


def _get_secret(name: str) -> dict[str, str]:
    """Fetch one Secret through the in-cluster API and decode its values."""
    namespace = _NAMESPACE_FILE.read_text(encoding="utf-8").strip()
    token = _TOKEN_FILE.read_text(encoding="utf-8").strip()
    url = f"{_api_url()}/api/v1/namespaces/{namespace}/secrets/{name}"
    request = Request(url, headers={"Authorization": f"Bearer {token}"})
    context = ssl.create_default_context(cafile=str(_CA_FILE)) if _CA_FILE.is_file() else None
    with urlopen(request, context=context) as response:  # noqa: S310 (cluster CA pinning)
        payload = json.load(response)
    values: dict[str, str] = {}
    for key, encoded in (payload.get("data") or {}).items():
        try:
            values[key] = base64.b64decode(encoded).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            logger.warning("Skipping non-text secret key %s in %s", key, name)
    return values


def load_credentials(config: AgentConfig) -> None:
    """Fill missing credential env vars from the Secrets named in the config.

    MaaS mode reads the Secret named by ``maas_secret_name``; direct mode reads
    each role's Secret (named by the binding's ``secret_name``) and maps its
    ``OPENAI_*`` keys to role-prefixed variables, matching
    ``direct_models.create_direct_client``. ``db_secret_name`` supplies the
    vector database credentials.
    """
    provider_keys = PROVIDER_KEYS.get((config.provider_type or "").lower(), ())
    if config.model_mode == "direct":
        model_keys = tuple(f"{role}_{key}" for role in ("EMBEDDING", "GENERATION") for key in DIRECT_MODEL_KEYS)
    else:
        model_keys = MAAS_KEYS
    missing = [key for key in (*model_keys, *provider_keys) if not os.environ.get(key)]
    if not missing:
        return
    if not _running_in_cluster():
        logger.info(
            "Credentials missing (%s) and no in-cluster service account; skipping secret loading",
            ", ".join(missing),
        )
        return

    if config.model_mode == "direct":
        targets = [
            (str(binding.get("secret_name") or ""), {f"{role.upper()}_{k}": k for k in DIRECT_MODEL_KEYS})
            for role, binding in (("embedding", config.embedding_binding), ("generation", config.generation_binding))
            if str(binding.get("secret_name") or "")
        ]
    else:
        targets = [(config.maas_secret_name, {key: key for key in MAAS_KEYS})] if config.maas_secret_name else []
    if config.db_secret_name:
        targets.append((config.db_secret_name, {key: key for key in provider_keys}))

    for secret_name, keymap in targets:
        if not missing:
            break
        try:
            values = _get_secret(secret_name)
        except (HTTPError, URLError, OSError, ssl.SSLError) as error:
            logger.warning("Could not read secret %s: %s", secret_name, error)
            continue
        for env_key in list(missing):
            secret_key = keymap.get(env_key)
            if secret_key is not None and secret_key in values:
                os.environ[env_key] = values[secret_key]
                missing.remove(env_key)
                logger.info("Loaded %s from secret %s", env_key, secret_name)
    remaining = [key for key in missing if not key.endswith("_OPENAI_API_KEY")]  # API keys are optional
    if remaining:
        logger.warning("Credential values not found for: %s", ", ".join(missing))
