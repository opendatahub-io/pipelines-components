# Agentic RAG Starter Kit: `__PATTERN_NAME__`

This project was generated from an optimized RAG pattern. Before deploying the
application, make sure the selected models and vector database are reachable.
The generated model mode is `__MODEL_MODE__`.

The indexed production collection is an input to this starter kit. Do not run
`make load-docs` against it. Re-indexing belongs to the separate document
indexing pipeline and could overwrite or corrupt the shared collection.

The application exposes `POST /v1/responses` and `GET /health`. The agent can
call `rewrite_query` to refine a search, call `retriever` to fetch documents,
and answer using the evidence found.

## Deploy on OpenShift (default)

`make build-native` builds the kit image on the cluster into the namespace's
internal registry; `make deploy-native` runs it as a Deployment, Service, and
Route. No OpenShell gateway, no local container tooling, and the same
`agent_config.json` and project Secrets as the OpenShell path.

### Requirements

- `oc` logged in with edit (or admin) permissions in the target namespace.
- The MaaS and vector-database Secrets named in `agent_config.json`
  (`secrets.maas_secret_name`/`secrets.db_secret_name`) in that namespace,
  with the serving key names (`MAAS_BASE_URL`/`MAAS_API_KEY`,
  `MILVUS_*`/`PGVECTOR_*`/`NEO4J_*`).

### Build, deploy, and verify

The application name and namespace resolve from the same inputs as the
OpenShell path (see [Deployment inputs](#deployment-inputs)). Rebuild after
editing sources or dependencies; `make deploy-native` alone re-applies
`agent_config.json` changes.

```bash
make build-native
make deploy-native
```

`make deploy-native` waits for the rollout and prints the agent URL. Verify:

```bash
TOKEN=$(oc create token <app-name>-caller -n <namespace> --duration=1h)
ROUTE=$(oc get route <app-name> -n <namespace> -o jsonpath='{.spec.host}')

curl -sf "https://$ROUTE/health"
curl -sf "https://$ROUTE/v1/responses" \
  -H "X-Api-Key: $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input": "What is AutoRAG?"}'
```

If `/v1/responses` returns 401 for a valid token, a cluster administrator
must grant the agent ServiceAccount `system:auth-delegator` (one-time,
cluster-scoped):

```bash
oc adm policy add-cluster-role-to-user system:auth-delegator -z <app-name> -n <namespace>
```

Pass `IMAGE=<image>` to `make deploy-native` to deploy another image.

### Undeploy

```bash
make undeploy-native
```

## OpenShell deployment (optional)

The sandbox-based alternative — requires the OpenShell gateway and the
cluster prerequisites below.

### Prerequisites

- An OpenShift cluster with `oc` logged in and the permissions the deployment
  needs:
  - `admin` (or an equivalent role) in the agent namespace, to manage
    BuildConfigs and builds, Secrets, ServiceAccounts, and Routes, to create
    bound ServiceAccount tokens, and to grant `system:image-puller` there.
  - In the `openshell` namespace, read access to the `openshell-client-tls`
    Secret and the `openshell-gateway` Route, plus permission to create
    `serviceaccounts/token` for the sandbox ServiceAccount (`make rotate-tokens`).
  - Cluster-wide read access to `ingresses.config/cluster`.
  - Access to the cluster OpenShell gateway through its registered mTLS
    certificates.
- An OpenShell gateway installed on the cluster by an administrator(one-time
  cluster prerequisite, not part of this starter kit).
- A compatible `openshell` CLI on `PATH`. The gateway registration and
  mTLS client certificates live in `~/.config/openshell` (`OPENSHELL_CLI_STATE`).
- `podman` installed locally for `make build-openshell`.
- `uv` installed locally to update the dependency lockfile.
- `python3` for the deployment CLI, `curl` for API CA checks, and `uv` for local
  runs and lockfile verification.
- MaaS or the two direct model Secrets referenced in `values.yaml`. The chat
  model must support tool calling for agentic RAG. Direct Secrets define
  `OPENAI_BASE_URL`, `OPENAI_MODEL`, and optional `OPENAI_API_KEY`.
- A reachable Milvus, PostgreSQL/pgvector, or Neo4j instance and credentials,
  provided through the Kubernetes secrets referenced by `values.yaml`
  (`db_secret_name`).
  - For Milvus, provide `MILVUS_URI` and optionally `MILVUS_TOKEN` and
    `MILVUS_CA_CERT` for TLS.
  - For pgvector, provide `PGVECTOR_HOST` and optionally `PGVECTOR_PORT`,
    `PGVECTOR_DB`, `PGVECTOR_USER`, `PGVECTOR_PASSWORD`, and `PGVECTOR_CA_CERT`
    (PEM text for a private or self-signed CA).
  - For Neo4j, provide `NEO4J_URI` (for example `neo4j+s://host:7687`) and
    `NEO4J_PASSWORD`. `NEO4J_USERNAME` and `NEO4J_DATABASE` default to `neo4j`.
    For a private or self-signed CA, provide `NEO4J_CA_CERT` as PEM text.
- Neo4j patterns use graph search and require a collection already indexed in
  Neo4j. The starter kit serves retrieval from that collection; it does not
  index documents.
- The Red Hat build of the Agent Sandbox operator installed in the cluster.

`make build-openshell` uses `OPENSHELL_BASE_IMAGE` when set and otherwise keeps
the Containerfile `BASE_IMAGE` default.

### Deployment inputs

Deployment settings live under `deployment:` in `values.yaml`. Application
name and namespace apply to both deployment paths; the rest only affect
`make deploy-openshell`.

| Input | values.yaml key | Environment | Default |
| --- | --- | --- | --- |
| Application name | `app_name` | `APP_NAME` | `nameOverride` slug |
| Agent namespace | `namespace` | `APP_NAMESPACE` | current `oc project` |
| OpenShell workspace | `workspace` | `OPENSHELL_WORKSPACE` | `default` |
| Gateway alias | `gateway_name` | `OPENSHELL_GATEWAY_NAME` | `openshift` |
| Prebuilt image reference | `image` | `OPENSHELL_IMAGE_REF` | build from this kit |
| Sandbox name | `sandbox_name` | `OPENSHELL_SANDBOX_NAME` | application name |

The build image, Route, API ServiceAccount, token secret, and platform
ServiceAccount names derive from the application name; the gateway namespace
stays an environment-only setting (`OPENSHELL_NAMESPACE`, default `openshell`).

### Commands

Run the following commands from the starter-kit root directory:

```bash
uv lock --check
make build-openshell
make refresh-certs
make deploy-openshell
```

### Gateway registration and certificates

`make deploy-openshell` needs a working mTLS connection to the cluster gateway.
If a command reports `Unknown gateway 'openshift'` or that the gateway is not
registered or reachable, refresh the client certificates and the registration:

```bash
make refresh-certs
```

This target pulls the client certificates from the `openshell-client-tls` secret
and registers the `openshell-gateway` route as gateway `openshift`. Re-run it
after the cluster gateway is recreated or the certificates are rotated.
For another gateway namespace, export `OPENSHELL_NAMESPACE` (default `openshell`).
Pass `OPENSHELL_GATEWAY_NAME=<name>` or `OPENSHELL_CLI_STATE=<directory>` to `make`
when using another registration name or host state directory. Use the same settings
as the administrator's gateway setup. The gateway must be compatible with the
downstream RHOAI CLI; an upstream 0.0.99 gateway needs migration by its administrator.

`make deploy-openshell` creates and configures the sandbox, starts the agent,
and exposes it through an OpenShift route.
It also annotates the Sandbox with `opendatahub.io/agent-framework=langchain`
so Agent Ops reports the agent framework.
It checks gateway connectivity before replacing an existing sandbox. The generated
agent startup enables a local CONNECT proxy for Milvus gRPC and native database
connections under OpenShell's egress policies.

To remove the sandbox and the agent route, run `make undeploy-openshell`. The
cluster gateway, the images, and the other cluster prerequisites are left
untouched.

For private model CAs in OpenShell, set `OPENSHELL_MODEL_CA_BUNDLE` to a local
PEM bundle before deploying. The sandbox permits the model host and port pairs
from the selected connections.

The generated `agent_config.json` stays in the starter kit and is injected into
the sandbox during deployment. You can edit values such as `temperature` or
`system_message` and rerun `make deploy-openshell` without rebuilding the image.
Rebuild the image only after changing application code or dependencies.

## API and Swagger

After deployment, the Swagger/OpenAPI documentation is available at
`https://<agent-route>/docs`.

The Responses API can be called at `https://<agent-route>/v1/responses`:

```bash
curl -sk https://<agent-route>/v1/responses \
  -H "X-Api-Key: $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input":"What is vLLM?"}'
```

Additional optimized patterns are available in the RAG patterns artifact:

```text
s3://<bucket>/<run-id>/rag-templates-optimization/<artifact-id>/rag_patterns/
```
