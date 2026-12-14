
SHELL := bash

# Cluster-facing targets forward to this CLI. Run `make <target>` for the
# normal flow, or `KIT_DRY_RUN=1 make <target>` to print the commands.
CLI ?= PYTHONPATH=. python3 openshell/cli.py

# The native targets below call `oc` directly; honor KIT_DRY_RUN like the CLI.
# The dry-run echo writes to stderr so the first half of a pipe stays visible.
ifeq ($(KIT_DRY_RUN),1)
OC := echo '[dry-run] oc' >&2
else
OC := oc
endif

.PHONY: help env run-app test build-native deploy-native undeploy-native refresh-certs build-openshell \
	create-sandbox wait-sandbox setup-egress start-agent expose-agent rotate-tokens \
	deploy-openshell undeploy-openshell

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-22s %s\n", $$1, $$2}'

env: ## Create venv and install dependencies
	@echo "==> Creating virtual environment and installing dependencies..." && \
	  rm -rf .venv && \
	  uv sync --locked --python 3.12 && \
	  echo "" && \
	  echo "Done. Activate with: source .venv/bin/activate" && \
	  echo "Set your model and database environment as described in README.md, then run: make run-app"

run-app: ## Run agent locally with hot-reload
	@source .venv/bin/activate && set -a && if [ -f .env ]; then . ./.env; fi && set +a && \
	  if lsof -ti:$${PORT:-8000} >/dev/null 2>&1; then \
	    echo "ERROR: Port $${PORT:-8000} is already in use." && \
	    exit 1; \
	  fi && \
	  uv run --locked uvicorn main:app --host 127.0.0.1 --port $${PORT:-8000} --reload --reload-exclude .venv

test: ## Run unit tests
	uv run --locked --extra dev python -m pytest tests/ $(PYTEST_ARGS)

# ── OpenShift-native deployment (default) ─────────────────────────────────────
_NATIVE_INPUTS = $(shell $(CLI) config 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["app_name"], d["namespace"])' 2>/dev/null || true)
APP_NAME ?= $(word 1,$(_NATIVE_INPUTS))
NAMESPACE ?= $(word 2,$(_NATIVE_INPUTS))
BC_NAME ?= $(APP_NAME)-native
IMAGE ?= image-registry.openshift-image-registry.svc:5000/$(NAMESPACE)/$(BC_NAME):latest
CONFIG_NAME ?= $(APP_NAME)-config

build-native: ## Build the kit image on the cluster into the internal registry
	@test -n "$(NAMESPACE)" || { echo "ERROR: no OpenShift project selected (run 'oc login' or set NAMESPACE=…)"; exit 1; }
	@test -n "$(APP_NAME)" || { echo "ERROR: APP_NAME is empty (set APP_NAME=…)"; exit 1; }
	@rm -rf .native-build-context && mkdir -p .native-build-context/native
	@cp -R pyproject.toml uv.lock main.py auth_wrapper.py src .native-build-context/
	@cp native/Containerfile.native .native-build-context/native/
ifeq ($(KIT_DRY_RUN),1)
	@$(OC) new-build --strategy=docker --binary --name=$(BC_NAME) --to=$(BC_NAME):latest -n $(NAMESPACE)
else
	@oc get bc $(BC_NAME) -n $(NAMESPACE) >/dev/null 2>&1 || \
	  oc new-build --strategy=docker --binary --name=$(BC_NAME) --to=$(BC_NAME):latest -n $(NAMESPACE)
endif
	@$(OC) patch bc $(BC_NAME) -n $(NAMESPACE) \
	  -p '{"spec":{"strategy":{"dockerStrategy":{"dockerfilePath":"native/Containerfile.native","buildArgs":[]}}}}'
	@$(OC) start-build $(BC_NAME) --from-dir=.native-build-context -n $(NAMESPACE) --follow
	@rm -rf .native-build-context

deploy-native: ## Deploy agent as OpenShift Deployment/Service/Route
	@test -n "$(NAMESPACE)" || { echo "ERROR: no OpenShift project selected (run 'oc login' or set NAMESPACE=…)"; exit 1; }
	@test -n "$(APP_NAME)" || { echo "ERROR: APP_NAME is empty (set APP_NAME=…)"; exit 1; }
	@$(OC) create configmap $(CONFIG_NAME) --from-file=agent_config.json -n $(NAMESPACE) --dry-run=client -o yaml \
	  | $(OC) apply -n $(NAMESPACE) -f -
	@$(OC) process -f native/shared-rbac.yaml -p NS=$(NAMESPACE) | $(OC) apply -n $(NAMESPACE) -f -
	@$(OC) process -f native/deploy-native.yaml -p NS=$(NAMESPACE) -p APP_NAME=$(APP_NAME) \
	  -p IMAGE=$(IMAGE) -p CONFIG_NAME=$(CONFIG_NAME) | $(OC) apply -n $(NAMESPACE) -f -
	@$(OC) rollout restart deployment/$(APP_NAME) -n $(NAMESPACE)
	@$(OC) rollout status deployment/$(APP_NAME) -n $(NAMESPACE)
ifeq ($(KIT_DRY_RUN),1)
	@echo "Agent URL: (dry-run — run without KIT_DRY_RUN to resolve the route)"
else
	@echo "Agent URL: https://$$(oc get route $(APP_NAME) -n $(NAMESPACE) -o jsonpath='{.spec.host}')"
endif
	@echo "Get token (see README): oc create token $(APP_NAME)-caller -n $(NAMESPACE) --duration=1h"

undeploy-native: ## Remove the native Deployment, Service, Route, and ConfigMap
	@$(OC) process -f native/deploy-native.yaml -p NS=$(NAMESPACE) -p APP_NAME=$(APP_NAME) -p IMAGE=$(IMAGE) \
	  -p CONFIG_NAME=$(CONFIG_NAME) | $(OC) delete -n $(NAMESPACE) --ignore-not-found -f -
	@$(OC) delete configmap $(CONFIG_NAME) -n $(NAMESPACE) --ignore-not-found

# ── openShell sandbox targets (optional alternative) ─────────────────────────
# Every target below maps 1:1 to a `openshell/cli.py` subcommand:
#   make build-openshell   -> python3 openshell/cli.py build
# Deployment inputs (app name, namespace, workspace, gateway alias, image,
# sandbox name, secret references) live in values.yaml; see README.md.

refresh-certs: ## Refresh openShell mTLS client certificates from the cluster
	@$(CLI) refresh-certs

build-openshell: ## Build openShell sandbox image via OpenShift BuildConfig
	@$(CLI) build

create-sandbox: ## Delete existing sandbox and create a new one (with 120s timeout)
	@$(CLI) create

wait-sandbox: ## Poll until sandbox phase is Ready (max 300s)
	@$(CLI) wait

setup-egress: ## Add model, cluster API, and database egress policies
	@$(CLI) egress

start-agent: ## Start agent with K8s ServiceAccount auth inside sandbox
	@$(CLI) start

expose-agent: ## Expose agent service and create Route
	@$(CLI) expose

rotate-tokens: ## Rotate ServiceAccount tokens and restart the agent
	@$(CLI) rotate-tokens

deploy-openshell: ## Full sandbox deploy: create, wait, egress, start, expose
	@$(CLI) deploy

undeploy-openshell: ## Remove openShell sandbox and route
	@$(CLI) undeploy
