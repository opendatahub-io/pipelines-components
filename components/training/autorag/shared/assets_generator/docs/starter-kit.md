# Starter Kit

Packages a published RAG pattern into a deployable agentic-RAG microservice project.

API module: `kfp_components.components.training.autorag.shared.assets_generator.starter_kit`

The generated `agent_config.json` includes the pattern's `template_id`. The runtime
resolves it through the template registry, selecting `AgenticRAG` or `SequentialRAG`.
Neo4j configurations retain effective graph retrieval settings and pass them to the
retriever. Graph retrieval also works when these options are omitted: the store
uses its built-in defaults. Persisting the options reproduces any custom graph
settings used during optimization. The application/package name remains
`agentic_rag` for all templates.

`template_id` is required by the generated runtime configuration. Regenerate older
starter kits when upgrading, and migrate explicit `simple_rag` pattern IDs to
`sequential_rag` before generation.

The generator reads the boolean `settings.agentic.enable_context_compression` from
the published pattern, defaulting to `True`, and writes it as
`agentic.enable_context_compression` in `agent_config.json`. Set it to `false` in
that JSON file to disable the agentic
[context-overflow fallback](https://ibm.github.io/ai4rag/architecture/rag-components/#context-overflow-fallback).
This option does not affect sequential execution.

## OpenShell Deployment

Generated starter kits can deploy an agent backed by Milvus, PostgreSQL/pgvector,
or Neo4j. The generated `agent_config.json` selects the provider and existing
collection from the published pattern. Neo4j patterns use graph retrieval and
require a collection that has already been indexed; document indexing is a separate
pipeline step.

Deployment requires an OpenShift cluster with the Agent Sandbox operator, a logged-in
`oc` client, a compatible `openshell` CLI, `uv`, `python3`, and `curl`.
The generated Makefile runs the `openshell` binary and keeps the gateway registration
and the mTLS client certificates in `~/.config/openshell`.
It also requires an OpenShell gateway that is already installed on the cluster.
Setting up the gateway is a one-time cluster prerequisite and is not part of the
generated starter kit. Both model modes require reachable chat and embedding
endpoints. Agentic templates require a chat model that supports tool calling.

### Cluster permissions

Deploying as a cluster user (not an administrator) needs the permissions below.
Verify them with `oc auth can-i` before deploying; a missing entry fails the
corresponding step.

| Scope | Permissions |
|---|---|
| Starter-kit namespace | `get` secrets, configmaps, pods; `create`/`delete` secrets, serviceaccounts, rolebindings; `create`/`patch` buildconfigs, `create` imagestreams, `create` builds, `create` `builds/instantiatebinary`, `get` builds; `create` `serviceaccounts/token` (agent and reviewer tokens) |
| `openshell` gateway namespace | `get` secret `openshell-client-tls`, `get` route `openshell-gateway`, `get`/`patch` sandboxes (Agent Ops framework annotation); `create` `serviceaccounts/token`; `create`/`patch`/`delete` routes |
| Cluster scope | `get` `ingresses.config.openshift.io` (Route domain) |

A cluster administrator can grant the gateway-namespace access with the Role and
RoleBinding below. Save them as `openshell-starter-kit-rbac.yaml`, replacing
`<username>` with the deploying user, `<sandbox-sa>` with the configured sandbox
ServiceAccount (`openshell-sandbox` unless `OPENSHELL_SANDBOX_SA` is
customized), and `<agent-route>` with the kit's agent Route name (the
application name):

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: openshell-starter-kit
rules:
  - apiGroups: [""]
    resources: ["secrets"]
    resourceNames: ["openshell-client-tls"]
    verbs: ["get"]
  - apiGroups: [""]
    resources: ["serviceaccounts/token"]
    resourceNames: ["<sandbox-sa>"]
    verbs: ["create"]
  - apiGroups: ["route.openshift.io"]
    resources: ["routes"]
    verbs: ["create"]
  - apiGroups: ["route.openshift.io"]
    resources: ["routes"]
    resourceNames: ["openshell-gateway", "<agent-route>"]
    verbs: ["get"]
  - apiGroups: ["route.openshift.io"]
    resources: ["routes"]
    resourceNames: ["<agent-route>"]
    verbs: ["patch", "delete"]
  - apiGroups: ["agents.x-k8s.io"]
    resources: ["sandboxes"]
    verbs: ["get", "patch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: openshell-starter-kit
  namespace: openshell
subjects:
  - kind: User
    name: <username>
roleRef:
  kind: Role
  name: openshell-starter-kit
  apiGroup: rbac.authorization.k8s.io
```

```bash
oc -n openshell apply -f openshell-starter-kit-rbac.yaml
```

`make deploy-openshell` refreshes the certificates from `openshell-client-tls`
on every run, so read access to that Secret is required for deployment.

### Gateway registration and certificates

The generated Makefile registers the `openshell-gateway` route as gateway `openshift`
and stores the mTLS client certificates from the `openshell-client-tls` secret when
you run `make refresh-certs`. Run it when a command reports `Unknown gateway
'openshift'` or that the gateway is not registered or reachable, and after the cluster
gateway is recreated or its certificates are rotated.

### Gateway provisioning

Cluster administrators can use the repository's
[`scripts/setup-openshell-gateway.sh`](https://github.com/opendatahub-io/pipelines-components/blob/main/scripts/setup-openshell-gateway.sh)
for one-time gateway provisioning. Run it from the parent of a pipelines-components checkout with `oc`,
Helm, `curl`, `jq`, and `podman` installed and the required cluster permissions:

```bash
bash pipelines-components/scripts/setup-openshell-gateway.sh
```

The script installs the downstream Red Hat OpenShell 3.6 gateway with mTLS
authentication. It reads gateway, sandbox runtime, supervisor, and CLI image
references from the installed RHOAI ClusterServiceVersion (CSV), preserving image
digests. The Helm chart is pinned by `OPENSHELL_CHART_REPO` and
`OPENSHELL_CHART_REF`; these replace the former `OPENSHELL_VERSION` setting.
When `registry.redhat.io` is not logged in, the script uses the same image names and
digests from `quay.io/rhoai` (`OPENSHELL_FALLBACK_REGISTRY`).
Run `bash pipelines-components/scripts/setup-openshell-gateway.sh --help` for all setup overrides.

**Warning:** when migrating an upstream 0.0.99 gateway, the downstream 3.6 gateway
cannot read its database. A cluster administrator must reset that database during
migration with `bash pipelines-components/scripts/setup-openshell-gateway.sh --reset`
(or `OPENSHELL_RESET=true`). This deletes gateway records for sandboxes, policies,
and stored credentials; workspace PVCs are preserved. Recreate the required sandbox
deployments afterward.

Gateway setup automatically mirrors sandbox runtime and supervisor images into the
cluster registry when the `add-imagepullsecrets` Kyverno policy is installed.
`OPENSHELL_MIRROR_RUNTIME_IMAGES=true` or `false` overrides this detection. Sandbox
creation also retries the specific Pod-update failure caused by duplicated pull
secrets, with `SANDBOX_CREATE_ATTEMPTS=3` by default.

The generated Makefile has no `setup-gateway` or `teardown-gateway` targets.
Manage the shared cluster gateway separately from starter-kit deployment.

### Database connections

Set database credentials in `.env` or the Kubernetes secret referenced by
`db_secret_name` in `values.yaml`. Non-empty environment settings take precedence
over database secret values. In MaaS mode, `maas_secret_name` supplies
`MAAS_BASE_URL` and `MAAS_API_KEY`. In direct mode, `embedding_model_secret_name`
and `generation_model_secret_name` supply `OPENAI_BASE_URL`, `OPENAI_MODEL`, and
an optional `OPENAI_API_KEY` for each role. Provide a non-empty key or omit the
field for endpoints that accept unauthenticated requests. The CLI checks both Secrets against
`agent_config.json` and passes credentials through stdin during startup and
token rotation. Set `OPENSHELL_MODEL_CA_BUNDLE` to a local PEM file for direct
endpoints that use a private CA.

| Store | Connection settings | Optional private CA |
|---|---|---|
| Milvus | `MILVUS_URI`, optional `MILVUS_TOKEN` | `MILVUS_CA_CERT` |
| PostgreSQL/pgvector | `PGVECTOR_HOST`, optional `PGVECTOR_PORT`, `PGVECTOR_DB`, `PGVECTOR_USER`, `PGVECTOR_PASSWORD` | `PGVECTOR_CA_CERT` |
| Neo4j | Required `NEO4J_URI` and `NEO4J_PASSWORD`; `NEO4J_USERNAME` and `NEO4J_DATABASE` default to `neo4j` | `NEO4J_CA_CERT` |

CA variables accept inline PEM text or base64-encoded PEM. The CLI sends the PEM
text to the agent through stdin. Use `MILVUS_CA_CERT` in place of the obsolete
`MILVUS_SERVER_CERT` key.
For Neo4j, use a verified TLS URI such as `neo4j+s://host:7687`; egress setup reads
the host and port from that URI, defaulting to port `7687` when it is omitted.

### Sandbox image and runtime settings

The generated OpenShell image includes Python 3.12 and `proxychains4`. The Makefile
sets `OPENSHELL_GRPC_PROXY_PORT=18080` when starting the agent, enabling a local
IPv4 HTTP CONNECT proxy for Milvus gRPC and native pgvector/Neo4j TCP traffic
under OpenShell's egress policies. For Kubernetes service-account authentication,
deployment uses the API endpoint reported by `oc whoami --show-server` and selects
CA material from the cluster trust bundles.

If the entrypoint is used without `OPENSHELL_GRPC_PROXY_PORT`, setting
`PGVECTOR_HOST` or `NEO4J_URI` selects the direct OpenShell proxy mode. That mode
reads `grpc_proxy`, `GRPC_PROXY`, `https_proxy`, `HTTPS_PROXY`, `http_proxy`, or
`HTTP_PROXY` (first non-empty value wins); the proxy must use HTTP, have no
authentication, and resolve to IPv4. With neither a local-proxy setting nor a
native database host, the entrypoint launches the agent directly.

`make build-openshell` assembles the sandbox Python runtime using UBI Python
3.12. Set `OPENSHELL_BASE_IMAGE` to override the build's base image; otherwise
the Containerfile `BASE_IMAGE` default applies. The kit runs the installed
`openshell` command. Failed `registry.redhat.io` sandbox-image pulls are retried
through `quay.io`.

| Setting | Default | Purpose |
|---|---|---|
| `OPENSHELL_BASE_IMAGE` | Containerfile `BASE_IMAGE` | Override the sandbox build's base image |
| `OPENSHELL_NAMESPACE` | `openshell` | Namespace of the gateway, certificates, and agent route |
| `OPENSHELL_GATEWAY_NAME` | `openshift` | Gateway registration selected by the CLI |
| `OPENSHELL_CLI_STATE` | `~/.config/openshell` | Host directory holding gateway registration and mTLS credentials |

Export environment settings before running `make`. Make variables such as
`OPENSHELL_GATEWAY_NAME` and `OPENSHELL_CLI_STATE` can also be passed on its command
line.

### Deploying the kit

Run these commands from the extracted starter-kit directory:

```bash
uv lock --check
make build-openshell
make refresh-certs
make deploy-openshell
```

Upgrading `ai4rag` is a separate, explicit step: bump the `ai4rag==` pin in
`pyproject.toml`, run `uv lock`, then rebuild and redeploy the kit.

Sandbox creation checks gateway connectivity before replacing an existing sandbox.
Run `make undeploy-openshell` to remove the sandbox and agent route; shared gateway
resources and built images remain available.

Regenerate older starter kits to obtain the updated Makefile and deployment guidance.
