"""OpenShell sandbox lifecycle: create, egress, agent, route."""

import base64
import json
import re
import shlex
import tempfile
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from openshell.core import cluster, log
from openshell.core.config import KitConfig
from openshell.core.log import KitError
from src.agentic_rag.database_connection import SECRET_KEY_TO_ENV, normalize_connection

PYTHON_BIN = "/usr/bin/python3.12"
SANDBOX_PYTHONPATH = (
    "/sandbox/.local/lib/python3.12/site-packages:/sandbox/.local/lib64/python3.12/site-packages:/sandbox"
)
WAIT_MAX_ATTEMPTS = 30
WAIT_POLL_INTERVAL_SECONDS = 5
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_POLICY_FILE = ".openshell-policy.yaml"
AGENT_FRAMEWORK = "langchain"
AGENT_FRAMEWORK_ANNOTATION = "opendatahub.io/agent-framework"
_MODEL_ROLES = ("embedding", "generation")
_DIRECT_FIELDS = ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY")
_MAAS_FIELDS = ("MAAS_BASE_URL", "MAAS_API_KEY")
_STOP_SCRIPT = (
    "import os,signal; from pathlib import Path; pid=Path('/sandbox/agent.pid'); "
    "os.kill(int(pid.read_text().strip()),signal.SIGTERM) if pid.is_file() else None"
)
_HEALTH_SCRIPT = (
    "import sys,urllib.request; response=urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3); "
    "sys.exit(0 if response.status == 200 else 1)"
)
_LAUNCH_SCRIPT = (
    "import subprocess,sys,time; log=open('/sandbox/agent.log','ab',buffering=0); "
    "cmd=['/usr/bin/python3.12','/sandbox/proxychains_entrypoint.py','/usr/bin/python3.12','-m','uvicorn',"
    "'auth_wrapper:app','--host','0.0.0.0','--port','8080']; "
    "process=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,"
    "start_new_session=True,close_fds=True); open('/sandbox/agent.pid','w').write(str(process.pid)); "
    "time.sleep(3); alive=process.poll() is None; "
    "print('Agent process alive' if alive else 'ERROR: Agent died on startup'); sys.exit(0 if alive else 1)"
)


@dataclass
class Context:
    """Resolved runtime inputs shared by the deploy steps."""

    env: dict[str, str]
    model_endpoints: list[tuple[str, int]]
    database_endpoint: tuple[str, int]
    model_ca: str


class OpenShell:
    """Thin wrapper around the local OpenShell CLI."""

    def __init__(self, config: KitConfig) -> None:
        self.config = config
        self._xdg_home: tempfile.TemporaryDirectory | None = None

    def command(self, args: list[str], *, with_gateway: bool = True) -> list[str]:
        """Build the full argv for the OpenShell CLI."""
        executable = "openshell" if log.dry_run() else self.config.local_cli
        if not executable:
            raise KitError(
                "The 'openshell' command was not found on PATH; install it from "
                "https://github.com/NVIDIA/OpenShell/releases."
            )
        prefix = [executable]
        if with_gateway:
            prefix = prefix + ["-g", self.config.gateway_name]
        return prefix + args

    def _local_env(self) -> dict[str, str]:
        """Point a local CLI at the configured state directory."""
        return {
            "OPENSHELL_WORKSPACE": self.config.workspace,
            "XDG_CONFIG_HOME": str(self._config_home()),
        }

    def _config_home(self) -> Path:
        """Return an ``XDG_CONFIG_HOME`` whose ``openshell`` entry is the CLI state."""
        state = self.config.cli_state.resolve()
        if state.name == "openshell":
            return state.parent
        if log.dry_run():
            return Path(tempfile.gettempdir()) / "agentic-rag-kit-preview"
        # The CLI always reads ``<XDG_CONFIG_HOME>/openshell``, so a state
        # directory with another name is exposed through a private link.
        if self._xdg_home is None:
            self._xdg_home = tempfile.TemporaryDirectory(prefix="agentic-rag-kit-")
            (Path(self._xdg_home.name) / "openshell").symlink_to(state, target_is_directory=True)
        return Path(self._xdg_home.name)

    def call(
        self,
        args: list[str],
        *,
        with_gateway: bool = True,
        check: bool = True,
        capture: bool = False,
        stdin_text: str | None = None,
        timeout: float | None = None,
    ):
        """Run the CLI, defaulting to ``-g <gateway>``."""
        return log.run(
            self.command(args, with_gateway=with_gateway),
            check=check,
            capture=capture,
            env=self._local_env(),
            stdin_text=stdin_text,
            timeout=timeout,
        )

    def connected(self) -> bool:
        """Return True when ``openshell status`` reports a connection."""
        if log.dry_run():
            self.call(["status"], check=False, capture=True)
            return True
        result = self.call(["status"], check=False, capture=True)
        return "Connected" in (result.stdout or "")


def _endpoint(uri: str, label: str, default_port: int = 443) -> tuple[str, int]:
    try:
        parsed = urlsplit(uri if "//" in uri else f"//{uri}")
        host, port = parsed.hostname, parsed.port
        if not host or port == 0:
            raise ValueError
    except ValueError:
        raise KitError(f"Invalid host or port for the {label} egress endpoint.") from None
    return host, port or (80 if parsed.scheme == "http" else default_port)


def _model_connections(config: KitConfig, agent_config: dict) -> tuple[dict[str, str], list[tuple[str, int]]]:
    references = config.values.get("secrets", {})
    bindings = {role: agent_config[role].get("binding") or {} for role in _MODEL_ROLES}
    modes = {binding.get("type", "maas") for binding in bindings.values()}
    if modes == {"maas"}:
        name = references.get("maas_secret_name")
        values = cluster.read_secret(config.namespace, name, _MAAS_FIELDS) if name else {}
        env = {key: values.get(key) or config.environ.get(key, "") for key in _MAAS_FIELDS}
        url = env["MAAS_BASE_URL"] or ("maas.example" if log.dry_run() else "")
        return env, [_endpoint(url, "MaaS")]
    if modes != {"direct"}:
        raise KitError("The agent model configuration mixes incompatible binding modes.")

    @cache
    def read_model_secret(name: str) -> dict[str, str]:
        return cluster.read_secret(config.namespace, name, _DIRECT_FIELDS)

    env = {}
    endpoints = []
    for role, binding in bindings.items():
        name = references.get(f"{role}_model_secret_name")
        if not name or binding["secret_name"] != name:
            raise KitError(f"The {role} Secret reference does not match agent_config.json.")
        values = read_model_secret(name)
        if not log.dry_run():
            if values.get("OPENAI_MODEL") != agent_config[role]["model_id"]:
                raise KitError(f"The {role} Secret model ID does not match agent_config.json.")
            if values.get("OPENAI_BASE_URL", "").rstrip("/") != binding["base_url"].rstrip("/"):
                raise KitError(f"The {role} Secret URL does not match agent_config.json.")
        env.update({f"{role.upper()}_{field}": values[field] for field in _DIRECT_FIELDS if field in values})
        endpoints.append(_endpoint(binding["base_url"], role))
    return env, list(dict.fromkeys(endpoints))


def _database_connection(config: KitConfig, provider: str) -> tuple[dict[str, str], tuple[str, int]]:
    references = config.values.get("secrets", {})
    name = config.environ.get("DB_SECRET_NAME") or references.get("db_secret_name")
    values = cluster.read_secret(config.namespace, name, SECRET_KEY_TO_ENV) if name else {}
    env = {
        target: value
        for key, target in SECRET_KEY_TO_ENV.items()
        if (value := config.environ.get(target) or values.get(key))
    }
    if log.dry_run():
        return env, ("vector-db.example", {"pgvector": 5432, "neo4j": 7687}.get(provider, 443))

    normalize_connection("postgres" if provider == "pgvector" else provider, environ=env)
    if provider == "pgvector":
        try:
            port = int(env.setdefault("PGVECTOR_PORT", "5432"))
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            raise KitError("PGVECTOR_PORT must be an integer from 1 to 65535.") from None
        env.setdefault("PGVECTOR_DB", "postgres")
        env.setdefault("PGVECTOR_USER", "postgres")
        endpoint = (env["PGVECTOR_HOST"], port)
    elif provider == "neo4j":
        if not env.get("NEO4J_PASSWORD"):
            raise KitError("NEO4J_PASSWORD is required for Neo4j deployment.")
        env.setdefault("NEO4J_USERNAME", "neo4j")
        env.setdefault("NEO4J_DATABASE", "neo4j")
        endpoint = _endpoint(env["NEO4J_URI"], "Neo4j", default_port=7687)
    else:
        endpoint = _endpoint(env["MILVUS_URI"], "Milvus")
    for key in ("MILVUS_CA_CERT", "PGVECTOR_CA_CERT", "NEO4J_CA_CERT"):
        if key in env:
            env[key] = _decode_cert(env[key])
    return env, endpoint


def prepare(config: KitConfig) -> Context:
    """Resolve the agent settings, selected credentials, and egress destinations."""
    raw = (config.root / "agent_config.json").read_bytes()
    try:
        agent_config = json.loads(raw)
        env, model_endpoints = _model_connections(config, agent_config)
        db_env, database_endpoint = _database_connection(config, agent_config["vector_store"]["provider_type"])
    except (AttributeError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        raise KitError("Could not read the agent configuration.") from None
    except ValueError as error:
        raise KitError(str(error)) from None
    model_ca_path = config.environ.get("OPENSHELL_MODEL_CA_BUNDLE")
    model_ca = (config.root / model_ca_path).read_text(encoding="utf-8") if model_ca_path else ""
    env.update(db_env)
    env["AGENT_CONFIG_B64"] = base64.b64encode(raw).decode("ascii")
    return Context(env, model_endpoints, database_endpoint, model_ca)


def _sleep(seconds: float) -> None:
    if not log.dry_run():
        time.sleep(seconds)


def _sandbox_resource(config: KitConfig) -> str:
    return f"{config.workspace}--{config.sandbox_name}"


def annotate_framework(config: KitConfig) -> None:
    """Tag the Sandbox so Agent Ops reports the agent framework."""
    resource = _sandbox_resource(config)
    result = cluster.oc(
        "annotate",
        "sandbox",
        resource,
        "-n",
        config.openshell_namespace,
        f"{AGENT_FRAMEWORK_ANNOTATION}={AGENT_FRAMEWORK}",
        "--overwrite",
        check=False,
        capture=True,
    )
    if result.returncode != 0:
        reason = (result.stderr or result.stdout or "").strip()
        log.warn(
            f"cannot annotate sandbox {resource} with {AGENT_FRAMEWORK_ANNOTATION}"
            f"{f': {reason}' if reason else '.'}"
        )
        return
    log.detail(f"Sandbox annotated with {AGENT_FRAMEWORK_ANNOTATION}={AGENT_FRAMEWORK}.")


def _wait_gone(config: KitConfig, _cli: OpenShell) -> None:
    if log.dry_run():
        log.run(["oc", "-n", config.openshell_namespace, "get", "sandbox", _sandbox_resource(config)], check=False)
        log.run(["oc", "-n", config.namespace, "get", "pod", config.sandbox_name], check=False)
        return
    for _ in range(30):
        sandbox_present = (
            log.run(
                ["oc", "-n", config.openshell_namespace, "get", "sandbox", _sandbox_resource(config)],
                check=False,
                capture=True,
            ).returncode
            == 0
        )
        pod_present = (
            log.run(
                ["oc", "-n", config.namespace, "get", "pod", config.sandbox_name],
                check=False,
                capture=True,
            ).returncode
            == 0
        )
        if not sandbox_present and not pod_present:
            return
        _sleep(2)
    return


def _create_args(config: KitConfig) -> list[str]:
    """Build the sandbox create argv without any secret values.

    Secret-backed settings reach the sandbox over stdin in the start step
    (``_agent_script`` pipes them through ``bash -s``), so they never appear
    in the local process argv where ``ps`` and host audit logs could see them.
    """
    return [
        "sandbox",
        "create",
        "--name",
        config.sandbox_name,
        "--from",
        config.sandbox_image,
        "--env",
        "PORT=8080",
    ]


def _run_create(config: KitConfig, cli: OpenShell) -> tuple[int, str]:
    result = cli.call(_create_args(config), check=False, capture=True, timeout=80)
    combined = f"{result.stdout or ''}{result.stderr or ''}"
    return result.returncode, combined


def create(config: KitConfig, cli: OpenShell, _ctx: Context) -> None:
    """Recreate the sandbox, retrying when Kyverno rejects the driver Pod update."""
    if not cli.connected():
        raise KitError(
            f"ERROR: OpenShell gateway '{config.gateway_name}' is not available from this machine.\n"
            "       Run 'make refresh-certs' to fetch the mTLS client certificates and register\n"
            "       the cluster gateway, or ask an administrator to run scripts/setup-openshell-gateway.sh."
        )
    cluster.grant_image_pullers(config)
    log.step(f"Deleting old sandbox {config.sandbox_name}...")
    cli.call(["sandbox", "delete", config.sandbox_name], check=False, capture=True)
    log.step("Waiting for the previous sandbox to be removed...")
    _wait_gone(config, cli)
    log.step(f"Creating sandbox {config.sandbox_name} from {config.sandbox_image}...")
    log.detail("(timeout 120s — this may take a minute while the image is pulled)...")
    attempt = 1
    rc = 0
    output = ""
    while True:
        log.detail(f"Attempt {attempt}/{config.create_attempts}...")
        rc, output = _run_create(config, cli)
        if rc == 0:
            break
        if "pod updates may not change fields" not in output:
            break
        if attempt >= config.create_attempts:
            break
        log.detail("Sandbox Pod update was rejected by the cluster Kyverno imagePullSecrets policy")
        log.detail("(duplicate pull secret). Recreating the sandbox and retrying...")
        cli.call(["sandbox", "delete", config.sandbox_name], check=False, capture=True)
        _wait_gone(config, cli)
        _sleep(5)
        attempt += 1
    if rc != 0:
        log.info(output)
        log.detail(f"sandbox create exited with {rc} (may still be starting — wait-sandbox will poll)")
    else:
        log.detail("Sandbox created.")


def wait(config: KitConfig, cli: OpenShell, _ctx: Context) -> None:
    """Poll the sandbox list until the sandbox reports ``Ready``."""
    log.step(f"Waiting for sandbox {config.sandbox_name} to be ready...")
    if log.dry_run():
        cli.call(["sandbox", "list"], check=False, capture=True)
        return
    timeout_seconds = WAIT_MAX_ATTEMPTS * WAIT_POLL_INTERVAL_SECONDS
    for attempt in range(1, WAIT_MAX_ATTEMPTS + 1):
        result = cli.call(["sandbox", "list"], check=False, capture=True)
        phase = ""
        for line in (result.stdout or "").splitlines():
            if config.sandbox_name in line:
                fields = _ANSI_RE.sub("", line).split()
                if fields:
                    phase = fields[-1]
        if phase == "Ready":
            log.detail("Sandbox ready.")
            return
        log.detail(f"status: {phase} (attempt {attempt}/{WAIT_MAX_ATTEMPTS}, waiting {WAIT_POLL_INTERVAL_SECONDS}s...)")
        _sleep(WAIT_POLL_INTERVAL_SECONDS)
    raise KitError(f"sandbox not ready after {timeout_seconds}s")


def egress(config: KitConfig, cli: OpenShell, ctx: Context) -> None:
    """Allow the agent to reach its model endpoints, the K8s API, and the vector database."""
    log.step("Adding egress policies for models, the K8s API, and the vector database...")
    api_url = cluster.api_server_url()
    result = cli.call(["policy", "get", config.sandbox_name, "--full", "-o", "json"], capture=True)
    policy_args = ["policy", "set", config.sandbox_name, "--wait", "--policy"]
    if log.dry_run():
        cli.call([*policy_args, str(config.root / _POLICY_FILE)])
        return
    try:
        policy = json.loads(result.stdout[result.stdout.index("{") :])["policy"]
    except (KeyError, TypeError, ValueError):
        raise KitError("Could not read the current OpenShell policy.") from None
    network = policy.setdefault("network_policies", {})
    for key, endpoints in (
        ("models", ctx.model_endpoints),
        ("k8s_api", [_endpoint(api_url, "Kubernetes API")]),
        ("vector_db", [ctx.database_endpoint]),
    ):
        network[key] = {
            "name": key.replace("_", "-"),
            # TLS is verified by the application, which can use a private CA.
            "endpoints": [{"host": host, "port": port, "tls": "skip"} for host, port in endpoints],
            "binaries": [{"path": PYTHON_BIN}],
        }
    with tempfile.TemporaryDirectory(prefix="agentic-rag-policy-") as directory:
        policy_path = Path(directory) / _POLICY_FILE
        policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
        cli.call([*policy_args, str(policy_path)])
    log.info("Done!")


def _k8s_ca(config: KitConfig, api_url: str) -> tuple[str, str]:
    if log.dry_run():
        log.run(
            ["oc", "get", "configmap", "trusted-ca-bundle", "-n", "openshift-config-managed", "-o", "json"], check=False
        )
        return "dry-run", ""
    candidates = {
        "trusted-ca-bundle": cluster.config_map_value("openshift-config-managed", "trusted-ca-bundle", "ca-bundle.crt"),
        "kube-root-ca": cluster.config_map_value(config.namespace, "kube-root-ca.crt", "ca.crt"),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        for source, content in candidates.items():
            if not content.strip():
                continue
            path = Path(tmpdir) / f"{source}.crt"
            path.write_text(content, encoding="utf-8")
            check = log.run(
                ["curl", "-sS", "--max-time", "10", "--cacert", str(path), "-o", "/dev/null", f"{api_url}/healthz"],
                check=False,
                capture=True,
            )
            if check.returncode == 0:
                return source, content
        combined = candidates["trusted-ca-bundle"] + candidates["kube-root-ca"]
        if combined.strip():
            return f"combined bundles, none validated {api_url}", combined
    raise KitError("Kubernetes API CA certificate not found.")


def _decode_cert(value: str) -> str:
    if not value or "-----BEGIN CERTIFICATE-----" in value:
        return value
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
    except ValueError:
        return value
    return decoded if "-----BEGIN CERTIFICATE-----" in decoded else value


def _agent_script(config: KitConfig, ctx: Context, api_url: str, reviewer_token: str, ca_path: str) -> str:
    env = {
        **ctx.env,
        "K8S_API_URL": api_url,
        "K8S_REVIEWER_TOKEN": reviewer_token,
        "K8S_CA_PATH": ca_path,
        "ALLOWED_SA_USERNAME": f"system:serviceaccount:{config.namespace}:{config.agent_sa_name}",
        "OPENSHELL_GRPC_PROXY_PORT": "18080",
        "PYTHONPATH": SANDBOX_PYTHONPATH,
    }
    lines = ["set -e"]
    if "EMBEDDING_OPENAI_BASE_URL" in env:
        lines.append("unset EMBEDDING_OPENAI_API_KEY GENERATION_OPENAI_API_KEY")
    for key, value in env.items():
        lines.append(f"export {key}={shlex.quote(value or '')}")
    if ctx.model_ca:
        lines += [
            "mkdir -p /sandbox/model-trust",
            f"printf '%s' {shlex.quote(ctx.model_ca)} > /sandbox/model-trust/ca.crt",
            'export SSL_CERT_DIR="${SSL_CERT_DIR:+$SSL_CERT_DIR:}/sandbox/model-trust"',
        ]
    lines += [
        "cd /sandbox",
        ": > /sandbox/agent.log",
        "rm -f /sandbox/agent.pid",
        f"/usr/bin/python3.12 -c {shlex.quote(_LAUNCH_SCRIPT)}",
    ]
    return "\n".join(lines) + "\n"


def start(config: KitConfig, cli: OpenShell, ctx: Context) -> None:
    """Start the agent inside the sandbox with ServiceAccount auth enabled."""
    log.step(f"Creating {config.agent_sa_name} ServiceAccount and token...")
    cluster.ensure_service_account(config.namespace, config.agent_sa_name)
    client_token = cluster.create_token(config.namespace, config.agent_sa_name)
    cluster.upsert_token_secret(config, client_token)
    log.step("Generating sandbox reviewer token...")
    api_url = cluster.api_server_url()
    reviewer_token = cluster.create_token(config.openshell_namespace, config.sandbox_sa)
    ca_source, ca_content = _k8s_ca(config, api_url)
    log.step("Stopping any running agent...")
    cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", PYTHON_BIN, "-c", _STOP_SCRIPT], check=False, capture=True
    )
    _sleep(5)
    log.step(f"Uploading the cluster API CA ({ca_source})...")
    cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", "bash", "-c", "cat > /sandbox/k8s-ca.crt"],
        stdin_text=ca_content,
    )
    log.step("Starting agent (auth: enabled)...")
    script = _agent_script(config, ctx, api_url, reviewer_token, "/sandbox/k8s-ca.crt")
    result = cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", "bash", "-s"], check=False, stdin_text=script
    )
    if result.returncode != 0:
        log.detail("Checking agent health after OpenShell exec transport error...")
        health = cli.call(
            ["sandbox", "exec", "-n", config.sandbox_name, "--", PYTHON_BIN, "-c", _HEALTH_SCRIPT],
            check=False,
            capture=True,
        )
        if health.returncode != 0:
            raise KitError("agent did not start; inspect the sandbox log at /sandbox/agent.log.")
    log.detail("Agent started in background.")


def expose(config: KitConfig, cli: OpenShell, _ctx: Context) -> None:
    """Expose the agent service and front it with a passthrough Route."""
    log.step("Exposing service URL...")
    cli.call(["service", "expose", config.sandbox_name, "8080", "agent"], check=False, capture=True)
    _sleep(2)
    domain = cluster.cluster_domain()
    host = f"{config.workspace}--{config.sandbox_name}--agent.{config.openshell_namespace}.{domain}"
    cluster.apply_route(config, host)
    log.step("Waiting for agent to initialize (10s)...")
    _sleep(10)
    log.step("Checking agent health...")
    health = log.run(["curl", "-sk", "-m", "3", f"https://{host}/health"], check=False, capture=True)
    body = (health.stdout or "").strip()
    log.info(body if body else "Agent not ready yet (check logs)")
    log.info("")
    log.info(f"Agent URL: https://{host}")
    log.info("")
    log.info("Get token:")
    log.info(
        f"  TOKEN=$(oc get secret {config.agent_token_secret} -n {config.namespace} "
        "-o jsonpath='{.data.token}' | base64 -d)"
    )
    log.info("")
    log.info("Query:")
    log.info(f"  curl -sk https://{host}/v1/responses \\")
    log.info('    -H "X-Api-Key: $TOKEN" \\')
    log.info("    -H 'Content-Type: application/json' \\")
    log.info('    -d \'{"input":[{"role":"user","content":"Hello"}]}\'')


def undeploy(config: KitConfig, cli: OpenShell) -> None:
    """Remove the sandbox and its Route."""
    cli.call(["sandbox", "delete", config.sandbox_name], check=False, capture=True)
    cluster.delete_route(config)
    log.info(f"Sandbox {config.sandbox_name} and route {config.route_name} removed.")
    _sleep(10)


def rotate_tokens(config: KitConfig, cli: OpenShell) -> None:
    """Rotate ServiceAccount tokens and restart the agent.

    Generates new client and reviewer tokens (24h duration), updates the
    stored secret, and restarts the agent with fresh credentials.
    """
    ctx = prepare(config)
    log.step("Rotating ServiceAccount tokens...")
    log.step(f"Creating new {config.agent_sa_name} client token...")
    client_token = cluster.create_token(config.namespace, config.agent_sa_name)
    cluster.upsert_token_secret(config, client_token)
    log.step("Generating new sandbox reviewer token...")
    reviewer_token = cluster.create_token(config.openshell_namespace, config.sandbox_sa)
    api_url = cluster.api_server_url()
    ca_source, ca_content = _k8s_ca(config, api_url)
    log.step("Stopping agent...")
    cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", PYTHON_BIN, "-c", _STOP_SCRIPT], check=False, capture=True
    )
    _sleep(5)
    log.step(f"Uploading the cluster API CA ({ca_source})...")
    cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", "bash", "-c", "cat > /sandbox/k8s-ca.crt"],
        stdin_text=ca_content,
    )
    log.step("Starting agent with new tokens...")
    script = _agent_script(config, ctx, api_url, reviewer_token, "/sandbox/k8s-ca.crt")
    cli.call(["sandbox", "exec", "-n", config.sandbox_name, "--", "bash", "-s"], stdin_text=script)
    _sleep(2)
    pid_check = cli.call(
        ["sandbox", "exec", "-n", config.sandbox_name, "--", "bash", "-c", "[ -f /sandbox/agent.pid ]"],
        check=False,
        capture=True,
    )
    if pid_check.returncode == 0:
        log.detail("Agent process alive")
    log.info("Tokens rotated and agent restarted.")


def deploy(config: KitConfig, cli: OpenShell) -> None:
    """Run the full deployment chain."""
    cluster.require_deploy_permissions(config)
    ctx = prepare(config)
    cluster.refresh_certs(config, cli)
    create(config, cli, ctx)
    wait(config, cli, ctx)
    annotate_framework(config)
    egress(config, cli, ctx)
    start(config, cli, ctx)
    expose(config, cli, ctx)


def refresh_certs(config: KitConfig, cli: OpenShell) -> None:
    """Delegate certificate refresh and gateway registration."""
    cluster.refresh_certs(config, cli)
