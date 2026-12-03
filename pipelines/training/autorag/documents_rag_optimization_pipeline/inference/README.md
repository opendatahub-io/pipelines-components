# Deploying the AutoRAG Inference Agent on OpenShift

The `odh-autorag-inference` image serves a completed AutoRAG pattern as a RAG
microservice. This guide deploys it directly on OpenShift with `oc` — no
OpenShell sandbox and no per-pattern image build. The pattern is supplied at
deployment time, so the same image digest serves any completed pattern.

This is the ODH serving path: a native OpenShift Deployment. It intentionally
does not satisfy the OpenShell startup contract of the RHOAI release image —
downstream RHOAI packaging (sandbox base image, supervisor startup) is tracked
as separate work.

The pattern's `agent_config.json` should come from the optimization run's
generated `starter_kit.zip` (it matches the top-ranked pattern). Selecting a
different completed pattern requires regenerating the starter kit with the
assets generator; hand-editing the JSON can silently deploy the wrong
settings or collection.

## 1. Configuration and secrets

The pattern's non-secret settings (model, prompts, embedding, retrieval,
vector store) go into a ConfigMap, mounted read-only into the pod as
`agent_config.json` — adjust the pattern settings to your environment:

<!-- markdownlint-disable MD013 -->
```bash
oc apply -n <namespace> -f - <<'EOF'
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: <app-name>-config
data:
  agent_config.json: |
    {
      "template_id": "agentic_rag",
      "generation": {
        "model_id": "<chat-model-id>",
        "temperature": 0.2,
        "max_completion_tokens": 2048,
        "language_code": "en",
        "language_name": "English"
      },
      "prompts": {
        "system_message": "Please answer the user's question based solely on the provided context documents. If the question cannot be answered from the provided context, say you cannot answer. Your answer should be concise.",
        "user_message_template": "\nContext:\n{reference_documents}\n\nQuestion: {question}\nRespond exclusively in English, regardless of any other language used in the provided context. You MUST respond in English.",
        "context_template": "Document {doc_number}:\n{document}"
      },
      "embedding": {
        "model_id": "<embedding-model-id>",
        "dimension": 1024
      },
      "retrieval": {
        "method": "simple",
        "number_of_chunks": 3,
        "search_mode": "hybrid",
        "ranker_strategy": "rrf",
        "ranker_k": 60,
        "ranker_alpha": null
      },
      "agentic": {
        "enable_context_compression": true
      },
      "vector_store": {
        "provider_type": "milvus",
        "collection_name": "<collection-name>"
      }
    }
EOF
```
<!-- markdownlint-enable MD013 -->

## 2. Deploy

All cluster objects (ServiceAccount with `system:auth-delegator`, caller
ServiceAccount, Deployment, Service, Route) come from
[`agent-template.yaml`](agent-template.yaml):

```bash
oc process -f agent-template.yaml \
  -p NS=<namespace> \
  -p APP_NAME=<app-name> \
  -p IMAGE=<image> \
  -p CONFIG_NAME=<app-name>-config \
  -p DB_SECRET_NAME=<db-secret-name> \
  -p MAAS_SECRET_NAME=<maas-secret-name> \
  | oc apply -n <namespace> -f -
```

Use a per-application ConfigMap name (`<app-name>-config`): a shared name lets
a second deployment overwrite the first application's configuration, and
undeploying either application would delete the shared map. SubPath ConfigMap
mounts are not refreshed in place — restart the pods after changing the
configuration (`oc rollout restart deployment/<app-name> -n <namespace>`).

**Administrator prerequisite**: the `system:auth-delegator`
ClusterRoleBinding is cluster-scoped and deliberately kept out of the
template, so a project administrator can apply everything the template
contains. Ask a cluster administrator to grant it once per application:

```bash
oc adm policy add-cluster-role-to-user system:auth-delegator \
  -z <app-name> -n <namespace>
```

Without the grant the pod runs but authenticated requests fail, because
TokenReview is forbidden for the agent's ServiceAccount.

Credential notes:

- `envFrom` passes the secret keys to the container as environment variables
  as-is. The server reads `MAAS_BASE_URL`/`MAAS_API_KEY` and the
  provider-prefixed database keys (`MILVUS_*`, `PGVECTOR_*`, `NEO4J_*`).
  Secrets from Data Connection-style objects with other key names must be
  mapped first (see the
  [AutoRAG property mapping](../../../../../components/training/autorag/shared/README.md#property-mapping)).
- The Route uses edge TLS termination: traffic inside the cluster is plain
  HTTP. That is fine for trusted development clusters; use re-encrypt
  termination with a trusted backend certificate for production.
- For a MaaS endpoint signed by a private CA, mount the trust bundle into the
  pod (for example via a ConfigMap volume) and point `SSL_CERT_FILE` at it.

## 3. Test

The application exposes `GET /health` (unauthenticated) and
`POST /v1/responses` (authenticated with Kubernetes ServiceAccount tokens via
the TokenReview API).

**NOTE**: Wait a moment after deploying before sending the requests — the agent
initializes during startup (connecting to MaaS and the vector database), and
until then `/health` returns `503` and the Route may not answer yet.

```bash
TOKEN=$(oc create token <app-name>-caller -n <namespace> --duration=1h)
ROUTE=$(oc get route <app-name> -n <namespace> -o jsonpath='{.spec.host}')

# Track the deployment status with
oc rollout status deployment/<app-name> -n <namespace>

# Unauthenticated health check (200 once the agent is ready)
curl -sf "https://$ROUTE/health"

# Unauthenticated request is rejected (prints 401)
curl -s -o /dev/null -w "%{http_code}\n" "https://$ROUTE/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{"input": "test"}'

# Authenticated request: use -f so HTTP errors fail the command, and ask a
# question that is answerable only from the indexed corpus — the server also
# returns 200 with a graceful fallback message when the MaaS backend fails,
# so assert an expected fact in the answer.
curl -sf "https://$ROUTE/v1/responses" \
  -H "X-Api-Key: $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input": "<question answerable from the corpus>"}'
```

## Undeploy

Remove deployment resources and the ConfigMap. Removing the cluster-scoped
ClusterRoleBinding is a separate administrator command:

```bash
oc process -f agent-template.yaml -p NS=<namespace> -p APP_NAME=<app-name> \
  | oc delete -n <namespace> --ignore-not-found -f -
oc delete configmap <app-name>-config -n <namespace> --ignore-not-found
# cluster administrator:
oc adm policy remove-cluster-role-from-user system:auth-delegator \
  -z <app-name> -n <namespace>
```
