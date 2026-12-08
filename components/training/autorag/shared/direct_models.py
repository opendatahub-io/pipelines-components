"""Runtime for direct OpenAI-compatible models, also embedded in generated assets."""

import os
import ssl
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from httpx import Request, Response
    from openai import APIStatusError, OpenAI


def validate_direct_base_url(base_url: object, role: str) -> str:
    """Validate a complete API base URL without exposing the supplied value."""
    from ai4rag.utils.network import ensure_safe_url

    field = f"{role.upper()}_OPENAI_BASE_URL"
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError(f"{field} is required for the direct {role} model.")
    try:
        parts = urlsplit(base_url)
        if (
            not parts.hostname
            or parts.username is not None
            or "?" in base_url
            or "#" in base_url
            or "\\" in base_url
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in base_url)
            or (parts.port is not None and not 1 <= parts.port <= 65535)
        ):
            raise ValueError
        ensure_safe_url(base_url, context=field)
    except ValueError:
        raise ValueError(
            f"{field} must be an HTTPS API base URL without credentials, query or fragment. "
            "HTTP is allowed for loopback and cluster-local services."
        ) from None
    return base_url.rstrip("/")


def direct_binding(base_url: str, secret_name: str) -> dict[str, str]:
    """Return the public binding fields for a direct model."""
    return {"type": "direct", "base_url": base_url, "secret_name": secret_name}


@contextmanager
def direct_model_operation(role: str, operation: str) -> Iterator[None]:
    """Report configuration, TLS and model errors without provider response data."""
    from ai4rag.utils.clients.maas_client import is_ssl_error
    from openai import APIStatusError

    try:
        yield
    except Exception as exc:
        if is_ssl_error(exc):
            reason = "TLS verification failed. Check the platform CA bundle."
        elif isinstance(exc, APIStatusError):
            reason = f"HTTP {exc.status_code}."
        else:
            reason = f"{type(exc).__name__}."
        raise RuntimeError(f"Direct {role} model {operation} failed. {reason}") from None


def _direct_tls_context() -> ssl.SSLContext:
    """Use platform trust and include DSPA's plain PEM mount in SSL_CERT_DIR."""
    import certifi

    context = ssl.create_default_context()
    if not os.environ.get("SSL_CERT_FILE"):
        context.load_verify_locations(cafile=certifi.where())
    for value in os.environ.get("SSL_CERT_DIR", "").split(os.pathsep):
        if value and (bundle := Path(value) / "ca.crt").is_file():
            context.load_verify_locations(cafile=str(bundle))
    return context


def create_direct_client(
    role: str,
    *,
    expected_binding: dict[str, Any] | None = None,
    expected_model_id: str | None = None,
    secret_name: str | None = None,
) -> tuple["OpenAI", str, str]:
    """Read a role's Secret environment and compare it with its recorded binding.

    Return the synchronous OpenAI client, model ID and noncredential base URL.
    Generated local runtimes compare the mounted URL and ID; managed tasks also
    pass the selected Secret reference for comparison.
    """
    from openai import DefaultHttpxClient, OpenAI

    prefix = f"{role.upper()}_OPENAI_"
    base_url = validate_direct_base_url(os.environ.get(prefix + "BASE_URL", ""), role)
    model_id = os.environ.get(prefix + "MODEL", "")
    if not model_id.strip():
        raise ValueError(f"{prefix}MODEL is required for the direct {role} model.")
    if expected_binding is not None:
        if not isinstance(expected_binding, dict) or expected_binding.get("type") != "direct":
            raise ValueError(f"Expected a direct {role} binding.")
        recorded_url = validate_direct_base_url(expected_binding.get("base_url"), role)
        if recorded_url != base_url:
            raise ValueError(f"{prefix}BASE_URL does not match the recorded {role} binding.")
        if secret_name is not None and expected_binding.get("secret_name") != secret_name:
            raise ValueError(f"{role}_model_secret_name does not match the recorded {role} binding.")
    if expected_model_id is not None and expected_model_id != model_id:
        raise ValueError(f"{prefix}MODEL does not match the recorded {role} model ID.")

    key_name = prefix + "API_KEY"
    key = os.environ.get(key_name)
    if key is not None:
        key = key.strip()
        if not key:
            raise ValueError(f"{key_name} must contain an API key or be unset.")

    def authorize(request: "Request") -> None:
        # SDK copies and per-call headers share these hooks. Restrict authenticated
        # requests to this client's base URL, including its gateway path.
        request.headers.pop("Authorization", None)
        request.headers.pop("OpenAI-Organization", None)
        request.headers.pop("OpenAI-Project", None)
        if not str(request.url).startswith(endpoint_prefix):
            raise ValueError(f"Request is outside the configured direct {role} endpoint.")
        if key:
            request.headers["Authorization"] = f"Bearer {key}"

    class DirectOpenAI(OpenAI):
        def __init__(self, *, default_headers: Mapping[str, str] | None = None, **kwargs: Any) -> None:
            super().__init__(default_headers=default_headers, **kwargs)
            # The SDK merges OPENAI_CUSTOM_HEADERS into the defaults when constructing clients and copies.
            self._custom_headers = default_headers or {}

        def _make_status_error(self, err_msg: str, *, body: object, response: "Response") -> "APIStatusError":
            # Retain the SDK's error types and ai4rag's context-overflow recovery.
            # Provider messages can contain echoed inputs or credentials.
            from ai4rag.rag.embedding.request_executor import is_context_overflow
            from openai import BadRequestError

            original = super()._make_status_error(err_msg, body=body, response=response)
            operation = "embedding request" if response.request.url.path.endswith("/embeddings") else "API request"
            message = f"Direct {role} model {operation} returned HTTP {response.status_code}."
            if isinstance(original, BadRequestError) and is_context_overflow(original):
                message += " Maximum context length exceeded."
            return super()._make_status_error(message, body=None, response=response)

    with direct_model_operation(role, "client construction"):
        client = DirectOpenAI(
            api_key=key or "direct-endpoint-without-api-key",
            base_url=base_url,
            admin_api_key="",
            organization="",
            project="",
            http_client=DefaultHttpxClient(
                verify=_direct_tls_context(),
                follow_redirects=False,
                event_hooks={"request": [authorize]},
            ),
        )
        endpoint_prefix = str(client.base_url)
        return client, model_id, base_url
