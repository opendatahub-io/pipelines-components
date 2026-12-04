# Deploying the AutoRAG Inference Agent on OpenShift

Deploy the prebuilt `odh-autorag-inference` image as a RAG microservice — no
OpenShell sandbox, no per-pattern image build. Everything the agent needs
(pattern settings and secret names) comes from the starter kit's
`agent_config.json`. This is the ODH serving path; the RHOAI release image
with its OpenShell startup contract is packaged separately downstream.

## 1. Configuration

Create the ConfigMap with the pattern's `agent_config.json` (from the
experiment's starter kit — to serve a different pattern, regenerate the kit
with the assets generator. The `secrets` section names the MaaS and database
Secrets, which must exist in the namespace using the serving key names
(`MAAS_BASE_URL`/`MAAS_API_KEY`, `MILVUS_*`/`PGVECTOR_*`/`NEO4J_*`); map other
Connection key names first (see the
[AutoRAG property mapping](../../../../../components/training/autorag/shared/README.md#property-mapping)):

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
      },
      "secrets": {
        "maas_secret_name": "<maas-secret-name>",
        "db_secret_name": "<db-secret-name>"
      }
    }
EOF
```
<!-- markdownlint-enable MD013 -->

## 2. Deploy

```bash
oc process -f agent-template.yaml \
  -p NS=<namespace> \
  -p APP_NAME=<app-name> \
  -p IMAGE=<image> \
  -p CONFIG_NAME=<app-name>-config \
  | oc apply -n <namespace> -f -
```

## 3. Test

The agent loads its credentials from the Secrets at startup; wait for the
rollout before testing.

```bash
oc rollout status deployment/<app-name> -n <namespace>

TOKEN=$(oc create token <app-name>-caller -n <namespace> --duration=1h)
ROUTE=$(oc get route <app-name> -n <namespace> -o jsonpath='{.spec.host}')

curl -sf "https://$ROUTE/health"
curl -s -o /dev/null -w "%{http_code}\n" "https://$ROUTE/v1/responses" \
  -H 'Content-Type: application/json' -d '{"input": "x"}'
curl -sf "https://$ROUTE/v1/responses" \
  -H "X-Api-Key: $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input": "What is AutoRAG?"}'
```

## Undeploy

```bash
oc process -f agent-template.yaml -p NS=<namespace> -p APP_NAME=<app-name> \
  | oc delete -n <namespace> --ignore-not-found -f -
oc delete configmap <app-name>-config -n <namespace> --ignore-not-found
```

## Troubleshooting

If the pod runs but `/v1/responses` returns 401 for a valid token, the agent's
ServiceAccount is missing the `system:auth-delegator` grant — a cluster
administrator adds it once per app:

```bash
oc adm policy add-cluster-role-to-user system:auth-delegator \
  -z <app-name> -n <namespace>
```

The Route uses edge TLS termination; traffic inside the cluster is plain
HTTP — use re-encrypt termination for production clusters. For a MaaS
endpoint signed by a private CA, mount the trust bundle into the pod and
point `SSL_CERT_FILE` at it.
