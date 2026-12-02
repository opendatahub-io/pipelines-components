# Deploying the AutoRAG Inference Agent on OpenShift

The `odh-autorag-inference` image serves a completed AutoRAG pattern as a RAG
microservice. This guide deploys it directly on OpenShift with `oc` — no
OpenShell sandbox and no per-pattern image build. The pattern is supplied at
deployment time, so the same image digest serves any completed pattern.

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
  name: autorag-inference-config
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

All cluster objects (ServiceAccount with `system:auth-delegator`, reviewer
token, caller ServiceAccount, Deployment, Service, Route) come from
[`agent-template.yaml`](agent-template.yaml):

```bash
oc process -f agent-template.yaml \
  -p NS=<namespace> \
  -p APP_NAME=<app-name> \
  -p IMAGE=<image> \
  -p CONFIG_NAME=autorag-inference-config \
  -p DB_SECRET_NAME=<db-secret-name> \
  -p MAAS_SECRET_NAME=<maas-secret-name> \
  | oc apply -n <namespace> -f -
```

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
curl -s "https://$ROUTE/health"

# Authenticated request (200)
curl -s "https://$ROUTE/v1/responses" \
  -H "X-Api-Key: $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input": "What is AutoRAG?"}'

```

## Undeploy

Remove deployment resources and the ConfigMap.

```bash
oc process -f agent-template.yaml -p NS=<namespace> -p APP_NAME=<app-name> \
  | oc delete -n <namespace> --ignore-not-found -f -
oc delete configmap autorag-inference-config -n <namespace> --ignore-not-found
```
