import asyncio
import importlib.util
import sys
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest

_TEMPLATE_DIR = Path(
    str(
        files("kfp_components.components.training.autorag.shared.assets_generator").joinpath(
            "starter_kit_templates/agentic_rag"
        )
    )
)


def _import_auth_wrapper(monkeypatch):
    app = SimpleNamespace(add_middleware=lambda middleware: None)
    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(app=app))
    monkeypatch.setitem(sys.modules, "fastapi", SimpleNamespace(Request=object))
    monkeypatch.setitem(sys.modules, "fastapi.responses", SimpleNamespace(JSONResponse=object))
    spec = importlib.util.spec_from_file_location("starter_kit_auth_wrapper", _TEMPLATE_DIR / "auth_wrapper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auth_wrapper_rejects_missing_credentials(monkeypatch):
    """An exposed wrapper cannot accidentally run without authentication."""
    monkeypatch.delenv("K8S_API_URL", raising=False)
    monkeypatch.delenv("K8S_REVIEWER_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="required for the auth wrapper"):
        _import_auth_wrapper(monkeypatch)


def test_auth_wrapper_requires_https(monkeypatch, tmp_path):
    """TokenReview credentials cannot be sent over plaintext HTTP."""
    ca_path = tmp_path / "ca.crt"
    ca_path.write_text("test CA", encoding="utf-8")
    monkeypatch.setenv("K8S_API_URL", "http://kubernetes.default.svc")
    monkeypatch.setenv("K8S_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("K8S_CA_PATH", str(ca_path))

    with pytest.raises(RuntimeError, match="HTTPS"):
        _import_auth_wrapper(monkeypatch)


def test_auth_wrapper_requires_ca_certificate(monkeypatch, tmp_path):
    """TokenReview starts only with a CA file for TLS verification."""
    monkeypatch.setenv("K8S_API_URL", "https://kubernetes.default.svc")
    monkeypatch.setenv("K8S_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("K8S_CA_PATH", str(tmp_path / "missing.crt"))

    with pytest.raises(RuntimeError, match="CA certificate not found"):
        _import_auth_wrapper(monkeypatch)


def test_auth_wrapper_verifies_with_provided_ca(monkeypatch, tmp_path, mocker):
    """The configured CA path is passed to the TokenReview HTTP client."""
    ca_path = tmp_path / "ca.crt"
    ca_path.write_text("test CA", encoding="utf-8")
    monkeypatch.setenv("K8S_API_URL", "https://kubernetes.default.svc")
    monkeypatch.setenv("K8S_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("K8S_CA_PATH", str(ca_path))

    module = _import_auth_wrapper(monkeypatch)
    client = mocker.MagicMock()
    client.__aenter__ = mocker.AsyncMock(return_value=client)
    client.__aexit__ = mocker.AsyncMock(return_value=None)
    client.post = mocker.AsyncMock()
    client.post.return_value = SimpleNamespace(
        status_code=201,
        json=lambda: {"status": {"authenticated": True, "user": {"username": "allowed"}}},
    )
    async_client = mocker.patch.object(module.httpx2, "AsyncClient", return_value=client)

    assert asyncio.run(module._validate_k8s_token("client-token"))
    async_client.assert_called_once_with(verify=str(ca_path), timeout=10.0)
    client.post.assert_awaited_once()
    assert client.post.call_args.args[0] == "https://kubernetes.default.svc/apis/authentication.k8s.io/v1/tokenreviews"
    assert client.post.call_args.kwargs["json"]["spec"]["token"] == "client-token"


def _review_client(mocker, module, *, authenticated, username="allowed"):
    """Patch the TokenReview HTTP client with a fixed verdict."""
    client = mocker.MagicMock()
    client.__aenter__ = mocker.AsyncMock(return_value=client)
    client.__aexit__ = mocker.AsyncMock(return_value=None)
    client.post = mocker.AsyncMock()
    client.post.return_value = SimpleNamespace(
        status_code=201,
        json=lambda: {"status": {"authenticated": authenticated, "user": {"username": username}}},
    )
    mocker.patch.object(module.httpx2, "AsyncClient", return_value=client)
    return client


def _enable_wrapper_environment(monkeypatch, tmp_path):
    ca_path = tmp_path / "ca.crt"
    ca_path.write_text("test CA", encoding="utf-8")
    monkeypatch.setenv("K8S_API_URL", "https://kubernetes.default.svc")
    monkeypatch.setenv("K8S_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("K8S_CA_PATH", str(ca_path))


def test_successful_authentication_is_not_cached(monkeypatch, tmp_path, mocker):
    """A cached success could outlive the token; every request re-runs TokenReview."""
    _enable_wrapper_environment(monkeypatch, tmp_path)
    module = _import_auth_wrapper(monkeypatch)
    client = _review_client(mocker, module, authenticated=True)

    assert asyncio.run(module._validate_k8s_token("client-token"))
    assert asyncio.run(module._validate_k8s_token("client-token"))
    assert client.post.await_count == 2
    assert module._TOKEN_CACHE == {}


def test_denials_are_cached_and_the_cache_is_bounded(monkeypatch, tmp_path, mocker):
    """Distinct invalid tokens reach the cache, which never exceeds its bound."""
    _enable_wrapper_environment(monkeypatch, tmp_path)
    module = _import_auth_wrapper(monkeypatch)
    client = _review_client(mocker, module, authenticated=False, username="unknown")
    bound = module._MAX_CACHE_ENTRIES

    for index in range(bound + 50):
        assert asyncio.run(module._validate_k8s_token(f"bad-{index}")) is False

    assert len(module._TOKEN_CACHE) <= bound
    assert client.post.await_count == bound + 50  # first sight of each distinct token
    # The newest denial stays cached, so a repeat does not run TokenReview again.
    repeated = f"bad-{bound + 49}"
    before = client.post.await_count
    assert asyncio.run(module._validate_k8s_token(repeated)) is False
    assert client.post.await_count == before
