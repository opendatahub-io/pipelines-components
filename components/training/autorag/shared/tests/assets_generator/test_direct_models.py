"""Exercise installed AutoRAG assets against two OpenAI-compatible gateway paths."""

import base64
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from kfp_components.components.training.autorag.shared.assets_generator import (
    generate_notebook_from_template,
    generate_starter_kit,
)
from kfp_components.components.training.autorag.shared.direct_models import create_direct_client

from .test_relocation import NOTEBOOKS, pattern

MODEL_ID = 'shared-"model"\\revision'
TEST_KEY = "test-generation-credential-7bf2"
AMBIENT_KEY = "ambient-openai-credential-48b0"
BASE_URLS = {
    "embedding": "https://gateway.example/embeddings-service/v1",
    "generation": "https://gateway.example/chat-service/v1",
}


@pytest.fixture
def mock_endpoints(monkeypatch):
    """Intercept HTTP while preserving the client's request hooks and SDK behavior."""
    import httpx

    received = []

    def handler(request):
        received.append(request)
        request_data = json.loads(request.content) if request.content else {}
        operation = request.url.path.rsplit("/", 1)[-1]
        if operation == "embeddings":
            texts = request_data["input"]
            if isinstance(texts, str):
                texts = [texts]
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": MODEL_ID,
                    "data": [
                        {"index": i, "embedding": [0.25, -0.25], "object": "embedding"} for i in range(len(texts))
                    ],
                },
            )
        if operation == "completions":
            return httpx.Response(
                200,
                json={
                    "id": "test-chat",
                    "object": "chat.completion",
                    "created": 0,
                    "model": MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"code":"en"}' if request_data.get("response_format") else "Mock answer",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if operation == "models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
        return httpx.Response(400, json={"error": {"message": TEST_KEY + " maximum context length exceeded"}})

    initialize = httpx.Client.__init__

    def mock_client(self, *args, **kwargs):
        if kwargs.get("transport") is None:
            kwargs["transport"] = httpx.MockTransport(handler)
        initialize(self, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", mock_client)
    monkeypatch.setenv("OPENAI_API_KEY", AMBIENT_KEY)
    monkeypatch.setenv("OPENAI_ADMIN_KEY", AMBIENT_KEY)
    monkeypatch.setenv("OPENAI_ORG_ID", AMBIENT_KEY)
    monkeypatch.setenv("OPENAI_PROJECT_ID", AMBIENT_KEY)
    monkeypatch.setenv("MAAS_BASE_URL", "https://maas.example/v1")
    monkeypatch.setenv("MAAS_API_KEY", TEST_KEY)
    for role, url in BASE_URLS.items():
        monkeypatch.setenv(f"{role.upper()}_OPENAI_BASE_URL", url + "/")
        monkeypatch.setenv(f"{role.upper()}_OPENAI_MODEL", MODEL_ID)
    monkeypatch.delenv("EMBEDDING_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GENERATION_OPENAI_API_KEY", TEST_KEY)
    return received


def _pattern(mode, graph=False):
    data = pattern("neo4j" if graph else "milvus", "agentic_graph_rag" if graph else "agentic_rag", True)
    data["settings"]["retrieval"]["search_mode"] = "graph" if graph else "vector"
    data["settings"]["generation"]["user_message_text"] = "Question: {question}\nSources: {reference_documents}"
    data["settings"]["generation"]["context_template_text"] = "{document}"
    for role in ("embedding", "generation"):
        data["settings"][role]["model_id"] = MODEL_ID
        if mode == "direct":
            data["settings"][role]["binding"] = {
                "type": "direct",
                "base_url": BASE_URLS[role],
                "secret_name": f"{role}-secret",
            }
    data["settings"]["embedding"]["embedding_params"] = {"embedding_dimension": 2, "context_length": 4096}
    return data


def _assert_direct_requests(received, roles):
    assert received
    found = set()
    for request in received:
        role = next(role for role, url in BASE_URLS.items() if str(request.url).startswith(url + "/"))
        found.add(role)
        assert request.headers.get("Authorization") == (f"Bearer {TEST_KEY}" if role == "generation" else None)
        assert AMBIENT_KEY not in str(request.headers) and AMBIENT_KEY not in request.content.decode()
        assert json.loads(request.content)["model"] == MODEL_ID
    assert found == roles


def test_sdk_copies_keep_role_auth_and_errors_are_sanitized(mock_endpoints, caplog):
    """Per-call custom headers cannot override role credentials on either client."""
    import openai

    for role in ("embedding", "generation"):
        client, _, _ = create_direct_client(role)
        with client.with_options(default_headers={"Authorization": "Bearer custom-secret"}) as copy:
            if role == "generation":
                copy.chat.completions.create(model=MODEL_ID, messages=[{"role": "user", "content": "test"}])
            else:
                copy.embeddings.create(model=MODEL_ID, input="test", extra_headers={"authorization": "again"})
    _assert_direct_requests(mock_endpoints, {"embedding", "generation"})
    client, _, _ = create_direct_client("generation")
    with pytest.raises(openai.BadRequestError, match="HTTP 400.*Maximum context length") as failure:
        client.get("fail", cast_to=object)
    assert TEST_KEY not in str(failure.value) and TEST_KEY not in caplog.text


@pytest.mark.parametrize("role", ["embedding", "generation"])
def test_direct_client_ignores_environment_custom_headers(monkeypatch, mock_endpoints, role):
    """Original and copied clients keep role authentication and explicit headers."""
    custom_headers = f"X-Ambient-Token: {AMBIENT_KEY}\nAuthorization: Bearer {AMBIENT_KEY}"
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", custom_headers)
    client, _, _ = create_direct_client(role)

    with client:
        client.embeddings.create(model=MODEL_ID, input="test")
        with monkeypatch.context() as env:
            copy_headers = f"X-Ambient-Copy-Token: {AMBIENT_KEY}"
            env.setenv("OPENAI_CUSTOM_HEADERS", copy_headers)
            copied = client.with_options(default_headers={"X-Caller-Header": "explicit"})
            assert os.environ["OPENAI_CUSTOM_HEADERS"] == copy_headers
        copied.embeddings.create(model=MODEL_ID, input="test")

    assert os.environ["OPENAI_CUSTOM_HEADERS"] == custom_headers
    _assert_direct_requests(mock_endpoints, {role})
    original_request, copied_request = mock_endpoints
    assert "X-Ambient-Token" not in original_request.headers
    assert "X-Ambient-Token" not in copied_request.headers
    assert "X-Ambient-Copy-Token" not in copied_request.headers
    assert copied_request.headers["X-Caller-Header"] == "explicit"


@pytest.mark.parametrize("role", ["embedding", "generation"])
@pytest.mark.parametrize("suffix", ["BASE_URL", "MODEL"])
def test_required_role_fields_are_checked(monkeypatch, mock_endpoints, role, suffix):
    """A missing required role key produces a field-specific diagnostic."""
    field = f"{role.upper()}_OPENAI_{suffix}"
    monkeypatch.delenv(field)
    with pytest.raises(ValueError, match=field):
        create_direct_client(role)
    assert mock_endpoints == []


@pytest.mark.parametrize("value", ["", "  "], ids=["empty", "whitespace"])
@pytest.mark.parametrize("role", ["embedding", "generation"])
def test_direct_client_rejects_blank_api_key(monkeypatch, mock_endpoints, role, value):
    """A supplied API key must contain a credential for either role."""
    field = f"{role.upper()}_OPENAI_API_KEY"
    monkeypatch.setenv(field, value)
    with pytest.raises(ValueError, match=field):
        create_direct_client(role)
    assert mock_endpoints == []


@pytest.mark.parametrize(
    "url", ["https://user:secret@host/v1", "https://host/v1?token=secret", "https://host/v1#secret", "http://host/v1"]
)
def test_unsafe_direct_urls_are_rejected_without_echo(monkeypatch, url):
    """Reject credential-bearing, insecure and ambiguous URLs before any request."""
    monkeypatch.setenv("EMBEDDING_OPENAI_BASE_URL", url)
    with pytest.raises(ValueError, match="EMBEDDING_OPENAI_BASE_URL") as failure:
        create_direct_client("embedding")
    assert url not in str(failure.value) and "secret" not in str(failure.value)


@pytest.mark.parametrize("mode", ["maas", "direct"])
@pytest.mark.parametrize("template", NOTEBOOKS)
def test_notebook_setup_and_wrappers(tmp_path, monkeypatch, mock_endpoints, mode, template):
    """Validate generated notebooks and execute the setup and model wrappers from the wheel."""
    import nbformat
    from ai4rag.rag import vector_store
    from ai4rag.rag.vector_store import neo4j
    from ai4rag.rag.vector_store.config import Neo4jConfig
    from openai import APIConnectionError, OpenAI

    graph = template.startswith("mass_")
    data = _pattern(mode, graph)
    if mode == "direct":
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"X-Ambient-Token: {AMBIENT_KEY}")
        for role in ("embedding", "generation"):
            data["settings"][role]["model_id"] = f"original-{role}"
            data["settings"][role]["binding"]["base_url"] = f"https://original.example/{role}/v1"
    path = tmp_path / "notebook.ipynb"
    generate_notebook_from_template(template, data, path)
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    context = {}
    monkeypatch.setattr(vector_store, "get_vector_store", MagicMock())
    monkeypatch.setattr(vector_store, "get_vector_store_config", MagicMock())
    monkeypatch.setattr(neo4j, "Neo4jGraphStore", MagicMock())
    monkeypatch.setattr(Neo4jConfig, "from_env", MagicMock())
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        code = "\n".join(line for line in cell.source.splitlines() if not line.lstrip().startswith(("%", "!")))
        compiled = compile(code, str(path), "exec")
        if any(
            marker in code
            for marker in (
                "embedding_client = create_maas_client",
                "def create_direct_client(",
                "OpenAIEmbeddingModel(",
                "OpenAIFoundationModel(",
            )
        ):
            exec(compiled, context)
    embedding = context["embedding_model"]
    assert embedding.model_id == MODEL_ID and embedding.params.context_length == 4096
    headers = (
        {
            "Authorization": "Bearer caller-supplied-test-token",
            "OpenAI-Organization": AMBIENT_KEY,
            "OpenAI-Project": AMBIENT_KEY,
        }
        if mode == "direct"
        else None
    )
    embedding.client.embeddings.create(model=MODEL_ID, input="test", extra_headers=headers)
    roles = {"embedding"}
    if template != "maas_indexing":
        roles.add("generation")
        generation = context["foundation_model"]
        assert generation.model_id == MODEL_ID
        generation.client.with_options(default_headers=headers).chat.completions.create(
            model=MODEL_ID, messages=[{"role": "user", "content": "test"}]
        )
        assert (embedding.client is generation.client) == (mode == "maas")
    if mode == "direct":
        assert isinstance(embedding.client, OpenAI)
        with pytest.raises(APIConnectionError) as failure:
            embedding.client.with_options(base_url="https://gateway.example/other/v1", max_retries=0).embeddings.create(
                model=MODEL_ID, input="test"
            )
        assert "outside the configured direct embedding endpoint" in str(failure.value.__cause__)
        _assert_direct_requests(mock_endpoints, roles)
    assert TEST_KEY not in path.read_text() and AMBIENT_KEY not in path.read_text()


@pytest.mark.parametrize("value", ["", "  "], ids=["empty", "whitespace"])
def test_notebook_rejects_blank_api_key(tmp_path, monkeypatch, mock_endpoints, value):
    """A role's API key must be supplied or omitted when running a notebook."""
    import nbformat

    path = tmp_path / "inference.ipynb"
    generate_notebook_from_template("maas_inference", _pattern("direct"), path)
    notebook = nbformat.read(path, as_version=4)
    setup = next(cell.source for cell in notebook.cells if "def create_direct_client(" in cell.source)
    monkeypatch.setenv("EMBEDDING_OPENAI_API_KEY", value)

    with pytest.raises(ValueError, match="EMBEDDING_OPENAI_API_KEY must contain an API key or be unset"):
        exec(compile(setup, str(path), "exec"), {})
    assert mock_endpoints == []


@pytest.mark.parametrize("mode", ["maas", "direct"])
def test_generated_responses(tmp_path, monkeypatch, mock_endpoints, caplog, mode):
    """Run the generated app and verify both role clients and the reported model ID."""
    from fastapi.testclient import TestClient

    kit_archive = generate_starter_kit(_pattern(mode), tmp_path)
    with zipfile.ZipFile(kit_archive) as archive:
        archive.extractall(tmp_path)
        for filename in archive.namelist():
            assert TEST_KEY.encode() not in archive.read(filename)
            assert AMBIENT_KEY.encode() not in archive.read(filename)
    kit = tmp_path / "starter_kit"
    monkeypatch.chdir(kit)
    monkeypatch.syspath_prepend(str(kit / "src"))
    monkeypatch.setenv("AGENT_CONFIG_B64", base64.b64encode((kit / "agent_config.json").read_bytes()).decode())
    for name in list(sys.modules):
        if name == "agentic_rag" or name.startswith("agentic_rag."):
            monkeypatch.delitem(sys.modules, name)
    from agentic_rag import agent, tools

    monkeypatch.setattr(tools, "get_vector_store_config", MagicMock())
    monkeypatch.setattr(tools, "get_vector_store", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(tools, "Retriever", SimpleNamespace)
    calls = []

    class RAG:
        def __init__(self, foundation_model, retriever, **_kwargs):
            self.foundation_model = foundation_model
            self.embedding = retriever.vector_store.embedding_model

        def chat(self, messages):
            calls.append(messages)
            self.embedding.client.embeddings.create(model=self.embedding.model_id, input="test")
            return self.foundation_model.client.chat.completions.create(
                model=self.foundation_model.model_id, messages=messages
            ).choices

    monkeypatch.setattr(agent, "get_template_spec", lambda _name: SimpleNamespace(template_class=RAG))
    spec = importlib.util.spec_from_file_location("generated_main", kit / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    try:
        with TestClient(main.app) as client:
            assert client.get("/health").json() == {"status": "healthy", "agent_initialized": True}
            reply = client.post("/v1/responses", json={"input": "Question"})
            assert reply.status_code == 200, reply.text
            assert reply.json()["model"] == MODEL_ID and reply.json()["output_text"] == "Mock answer"
            mismatch = client.post("/v1/responses", json={"input": "Question", "model": "another-model"})
            if mode == "direct":
                assert mismatch.status_code == 400 and len(calls) == 1
                _assert_direct_requests(mock_endpoints, {"embedding", "generation"})
            else:
                assert mismatch.status_code == 200 and len(calls) == 2
            assert TEST_KEY not in caplog.text and AMBIENT_KEY not in caplog.text
    finally:
        for name in list(sys.modules):
            if name == "agentic_rag" or name.startswith("agentic_rag."):
                sys.modules.pop(name)


def test_direct_preparation_probes_both_endpoints_and_exports_bindings(tmp_path, mock_endpoints, caplog):
    """Run the installed preparation component against the real ai4rag wrappers."""
    from kfp.dsl import Artifact
    from kfp_components.components.training.autorag.search_space_preparation import search_space_preparation

    test_data = Artifact(uri=str(tmp_path / "benchmark.json"))
    Path(test_data.path).write_text(json.dumps([{"question": "What is RAG?"}]))
    report = Artifact(uri=str(tmp_path / "report.json"))
    bindings = Artifact(uri=str(tmp_path / "model_bindings.json"))
    status = Artifact(uri=str(tmp_path / "status"))
    output = search_space_preparation.python_func(
        test_data=test_data,
        search_space_report=report,
        model_bindings=bindings,
        component_status=status,
        embedding_model_secret_name="embedding",
        generation_model_secret_name="generation",
        preset="balanced",
    )
    assert output.detected_ocr_lang == "en"
    content = json.loads(Path(report.path).read_text())
    assert content["embedding_model"][0]["params"]["embedding_dimension"] == 2
    assert content["foundation_model"][0]["language"]["code"] == "en"
    assert "model_bindings" not in content
    assert json.loads(Path(bindings.path).read_text()) == {
        "type": "direct",
        **{role: {"base_url": url, "secret_name": role, "model_ids": [MODEL_ID]} for role, url in BASE_URLS.items()},
    }
    _assert_direct_requests(mock_endpoints, {"embedding", "generation"})
    for file in tmp_path.rglob("*.json"):
        assert TEST_KEY not in file.read_text() and AMBIENT_KEY not in file.read_text()
    assert TEST_KEY not in caplog.text and AMBIENT_KEY not in caplog.text


@pytest.fixture
def openshell_cli(tmp_path, monkeypatch):
    """Load the CLI from the extracted kit and discard its modules afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path / "starter_kit"))
    modules = set(sys.modules)
    yield
    for name in set(sys.modules) - modules:
        if name.split(".", 1)[0] in {"openshell", "src"}:
            sys.modules.pop(name)


@pytest.mark.parametrize(
    ("mode", "embedding_key"),
    [("direct", None), ("direct", ""), ("maas", None)],
    ids=["direct-keyless", "direct-blank-key", "maas"],
)
def test_openshell_uses_selected_secrets_for_egress_and_launch(
    mode, embedding_key, tmp_path, monkeypatch, capsys, openshell_cli
):
    """Send credentials through stdin when starting or rotating either generated kit."""
    data = _pattern(mode, graph=True)
    ca = "-----BEGIN CERTIFICATE-----\nprivate-model-ca\n-----END CERTIFICATE-----\n"
    available = {"database": {"URI": "neo4j+s://neo4j.example", "PASSWORD": "database-test-credential"}}
    if mode == "direct":
        model_ports = [("gateway.example", 9443), ("gateway.example", 8443)]
        for role, (_, port) in zip(("embedding", "generation"), model_ports, strict=True):
            url = f"https://gateway.example:{port}/{role}/v1"
            data["settings"][role]["binding"]["base_url"] = url
            available[f"{role}-secret"] = {"OPENAI_BASE_URL": f"{url}/", "OPENAI_MODEL": MODEL_ID}
        if embedding_key is not None:
            available["embedding-secret"]["OPENAI_API_KEY"] = embedding_key
        available["generation-secret"]["OPENAI_API_KEY"] = TEST_KEY
    else:
        model_ports = [("maas.example", 443)]
        available["maas"] = {"MAAS_BASE_URL": "https://maas.example/v1", "MAAS_API_KEY": TEST_KEY}

    with zipfile.ZipFile(generate_starter_kit(data, tmp_path)) as archive:
        archive.extractall(tmp_path)
    kit = tmp_path / "starter_kit"
    if mode == "direct":
        (kit / "model-ca.pem").write_text(ca)
        (kit / ".env").write_text("OPENSHELL_MODEL_CA_BUNDLE=model-ca.pem\n")

    from openshell import cli

    monkeypatch.setenv("APP_NAMESPACE", "target-project")
    monkeypatch.setenv("KIT_DRY_RUN", "0")
    monkeypatch.setenv("EMBEDDING_OPENAI_API_KEY", AMBIENT_KEY)
    monkeypatch.setattr(cli.sandbox, "_sleep", lambda _: None)
    monkeypatch.setattr(cli.KitConfig, "local_cli", "/usr/bin/openshell")
    monkeypatch.setattr(cli.sandbox, "_k8s_ca", lambda *_: ("mock", "api-ca"))
    read_names = []
    policies = []
    launch_scripts = []

    def run_command(argv, *, stdin_text=None, **kwargs):
        assert all(secret not in " ".join(argv) for secret in (TEST_KEY, AMBIENT_KEY, "sandbox-test-credential"))
        output = ""
        if argv[:3] == ["oc", "get", "secret"]:
            _, _, _, name, _, namespace, *_ = argv
            assert namespace == "target-project"
            read_names.append(name)
            encoded = {key: base64.b64encode(value.encode()).decode() for key, value in available[name].items()}
            output = json.dumps({"data": encoded})
        elif argv[:2] == ["oc", "whoami"]:
            output = "https://api.example:6443"
        elif argv[:3] == ["oc", "create", "token"]:
            output = "sandbox-test-credential"
        elif argv[3:5] == ["policy", "get"]:
            output = 'Policy for sandbox\n{"policy":{"network_policies":{"existing":{"name":"existing"}}}}'
        elif argv[3:5] == ["policy", "set"]:
            policies.append(Path(argv[argv.index("--policy") + 1]).read_text())
        elif argv[-2:] == ["bash", "-s"]:
            launch_scripts.append(stdin_text)
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr="")

    monkeypatch.setattr(cli.log, "run", run_command)
    for command in ("egress", "start", "rotate-tokens"):
        read_names.clear()
        assert cli.main([command, "--directory", str(kit)]) == 0
        assert sorted(read_names) == sorted(available)

    (serialized,) = policies
    rules = json.loads(serialized)["network_policies"]
    assert rules["existing"] == {"name": "existing"}
    assert rules["models"]["endpoints"] == [{"host": host, "port": port, "tls": "skip"} for host, port in model_ports]
    assert TEST_KEY not in serialized
    assert rules["k8s_api"]["endpoints"] == [{"host": "api.example", "port": 6443, "tls": "skip"}]
    assert rules["vector_db"]["endpoints"] == [{"host": "neo4j.example", "port": 7687, "tls": "skip"}]
    assert len(launch_scripts) == 2
    monkeypatch.delenv("MAAS_API_KEY", raising=False)
    sandbox_dir = tmp_path / "sandbox"
    for script in launch_scripts:
        exports, separator, _ = script.partition("\ncd /sandbox\n")
        assert separator
        dump_env = shlex.join([sys.executable, "-c", "import json, os; print(json.dumps(dict(os.environ)))"])
        process = subprocess.run(
            ["bash", "-s"],
            input=f"{exports.replace('/sandbox', str(sandbox_dir))}\n{dump_env}\n",
            capture_output=True,
            check=True,
            text=True,
        )
        env = json.loads(process.stdout)
        assert env["NEO4J_PASSWORD"] == available["database"]["PASSWORD"]
        assert env["K8S_REVIEWER_TOKEN"] == "sandbox-test-credential"
        if mode == "direct":
            assert env["GENERATION_OPENAI_API_KEY"] == TEST_KEY
            if embedding_key is None:
                assert "EMBEDDING_OPENAI_API_KEY" not in env
            else:
                assert env["EMBEDDING_OPENAI_API_KEY"] == embedding_key
            assert env["GENERATION_OPENAI_MODEL"] == MODEL_ID
            assert str(sandbox_dir / "model-trust") in env["SSL_CERT_DIR"].split(":")
            assert (sandbox_dir / "model-trust" / "ca.crt").read_text() == ca
        else:
            assert env["MAAS_API_KEY"] == TEST_KEY
    if mode == "direct":
        available["generation-secret"]["OPENAI_MODEL"] = "different-model"
        assert cli.main(["egress", "--directory", str(kit)]) == 1
        assert len(policies) == 1
    captured = capsys.readouterr()
    assert TEST_KEY not in captured.out + captured.err
    if mode == "direct":
        assert "The generation Secret model ID does not match" in captured.err


def test_direct_client_accepts_mounted_private_ca(tmp_path, monkeypatch):
    """Include a DSPA plain ca.crt in the direct client's trust store."""
    import shutil
    import ssl

    import openai

    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is required to mint the test CA")
    bundle = tmp_path / "ca.crt"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=AutoRAG Test CA",
            "-keyout",
            str(tmp_path / "key.pem"),
            "-out",
            str(bundle),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_OPENAI_BASE_URL", BASE_URLS["embedding"])
    monkeypatch.setenv("EMBEDDING_OPENAI_MODEL", MODEL_ID)
    default_client = openai.DefaultHttpxClient
    trust = []

    def record_trust(**kwargs):
        trust.append(kwargs["verify"])
        return default_client(**kwargs)

    monkeypatch.setattr(openai, "DefaultHttpxClient", record_trust)
    client, _, _ = create_direct_client("embedding")
    client.close()
    assert trust[0].verify_mode == ssl.CERT_REQUIRED
    assert ssl.PEM_cert_to_DER_cert(bundle.read_text()) in trust[0].get_ca_certs(binary_form=True)


def test_indexing_reports_the_graph_collection_and_both_bindings(tmp_path, monkeypatch, mock_endpoints, caplog):
    """Managed indexing opens the selected collection only after resolving both role bindings."""
    from contextlib import contextmanager

    from ai4rag.rag import chunking, vector_store
    from docling_core.types.doc.document import DoclingDocument
    from kfp.dsl import Artifact
    from kfp_components.components.data_processing.autorag.documents_indexing.component import documents_indexing
    from kfp_components.components.training.autorag.shared.model_selection import bind_pattern_models
    from kfp_components.pipelines.data_processing.autorag.documents_indexing_pipeline.pipeline import (
        validate_indexing_models,
    )

    monkeypatch.setenv("NEO4J_URI", "neo4j+s://neo4j.example")
    monkeypatch.setenv("NEO4J_PASSWORD", "db-test-credential")
    monkeypatch.setattr(vector_store, "get_vector_store_config", MagicMock())
    monkeypatch.setattr(
        chunking,
        "LangChainChunker",
        MagicMock(
            return_value=SimpleNamespace(
                split_documents=lambda _: ["example-chunk"],
            )
        ),
    )
    monkeypatch.setattr(DoclingDocument, "load_from_json", MagicMock())
    chunk_counts = []

    @contextmanager
    def get_vector_store(embedding_model, foundation_model, collection_name, **_kwargs):
        assert collection_name == "production"

        def add_documents(chunks):
            embedding_model.client.embeddings.create(model=embedding_model.model_id, input="chunk")
            foundation_model.client.chat.completions.create(
                model=foundation_model.model_id,
                messages=[{"role": "user", "content": "Extract entities"}],
            )
            chunk_counts.append(len(chunks))

        yield SimpleNamespace(collection_name=collection_name, add_documents=add_documents)

    monkeypatch.setattr(vector_store, "get_vector_store", get_vector_store)
    pattern_data = _pattern("direct", graph=True)
    data = pattern_data["settings"]
    parameters = pattern_data["indexing"]["pipeline_spec"]["parameters"]
    parameters.update(foundation_model_params={"temperature": 0.2}, graph_extraction_config={"mode": "constrained"})
    bindings = {"type": "direct", **{role: data[role]["binding"] for role in ("embedding", "generation")}}
    bind_pattern_models(pattern_data, bindings)
    assert "inference" not in pattern_data
    assert "embedding_model_base_url" not in parameters
    assert "generation_model_base_url" not in parameters
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    (extracted / "doc.json").write_text("{}")
    report = Artifact(uri=str(tmp_path / "report.json"))
    html = Artifact(uri=str(tmp_path / "report.html"))
    embedding_secret = parameters["embedding_model_secret_name"]
    generation_secret = parameters["generation_model_secret_name"]
    mode, _, _, _, _, collection_name, foundation_model_id = validate_indexing_models.python_func(
        maas_secret_name="",
        embedding_model_secret_name=embedding_secret,
        generation_model_secret_name=generation_secret,
        embedding_model_id=MODEL_ID,
        foundation_model_id=MODEL_ID,
        db_provider="neo4j",
        collection_name="production",
    )
    assert mode == "direct-graph"
    documents_indexing.python_func(
        embedding_model_id=MODEL_ID,
        foundation_model_id=foundation_model_id,
        embedding_model_secret_name=embedding_secret,
        generation_model_secret_name=generation_secret,
        embedding_params=data["embedding"]["embedding_params"],
        foundation_model_params={"temperature": 0.2},
        extracted_text=Artifact(uri=str(extracted)),
        indexing_report=report,
        indexing_report_html=html,
        collection_name=collection_name,
        db_provider="neo4j",
        graph_extraction_config={"mode": "constrained"},
    )
    assert chunk_counts == [1]
    content = json.loads(Path(report.path).read_text())
    assert content["total_chunks"] == 1
    settings = content["settings"]
    assert settings["store_binding"] == {"provider_type": "neo4j", "collection_name": "production"}
    assert settings["embedding"] == data["embedding"]
    assert settings["knowledge_graph"]["binding"] == data["generation"]["binding"]
    assert {"corpus", "preset", "ocr_lang"}.isdisjoint(settings)
    _assert_direct_requests(mock_endpoints, {"embedding", "generation"})
    for text in (Path(report.path).read_text(), Path(html.path).read_text(), caplog.text):
        assert TEST_KEY not in text and "db-test-credential" not in text
