IMAGE       ?= recsys-lab
TAG         ?= v1
CLUSTER     ?= recsys
HOST        ?= recsys.localtest.me
PY          ?= .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help venv train test image cluster ingress metrics deploy load logs status url clean-cluster

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

venv: ## create the virtualenv and install everything
	python3.11 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt -e .

train: ## train the two-stage model and write models/
	OPENBLAS_NUM_THREADS=1 $(PY) scripts/train.py

test: ## run the test suite
	$(PY) -m pytest -q

image: ## build the serving image (bakes in models/)
	docker build -t $(IMAGE):$(TAG) .

cluster: ## create the local kind cluster
	kind create cluster --config k8s/kind-cluster.yaml

ingress: ## install nginx ingress + metrics-server into the cluster
	kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml
	kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
	kubectl patch deployment metrics-server -n kube-system --type=json \
	  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
	kubectl wait --namespace ingress-nginx --for=condition=ready pod \
	  --selector=app.kubernetes.io/component=controller --timeout=180s

deploy: image ## build, load into kind, and apply all manifests
	kind load docker-image $(IMAGE):$(TAG) --name $(CLUSTER)
	kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/ingress.yaml -f k8s/hpa.yaml
	kubectl rollout restart deployment/recsys-api
	kubectl rollout status deployment/recsys-api --timeout=300s

load: ## run the k6 burst test against the cluster
	k6 run load/burst.js

status: ## pods + hpa at a glance
	@kubectl get pods -l app=recsys-api
	@kubectl get hpa recsys-api

logs: ## tail the API logs
	kubectl logs -l app=recsys-api --tail=50 -f

url: ## smoke-test through the ingress
	curl -s -H "Host: $(HOST)" http://localhost/ready; echo
	curl -s -H "Host: $(HOST)" "http://localhost/recommend/1?k=5" | $(PY) -m json.tool

clean-cluster: ## delete the kind cluster
	kind delete cluster --name $(CLUSTER)
