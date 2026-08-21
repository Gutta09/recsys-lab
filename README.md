# recsys-lab *(working title — rename later)*

A two-stage hybrid recommender — **ALS candidate generation → LambdaMART
learning-to-rank** — with offline ranking evaluation, SHAP explanations, and a
containerized inference API that autoscales on Kubernetes.

> Phases 1–5 are implemented and tested (26/26 passing). The model trains,
> persists, serves over HTTP, and scales under load on a local kind cluster.
> Phase 6 (writeup, model card) is open; see the milestone table.

## The pipeline

```
interactions ─▶ Stage 1: candidate generation (ALS / popularity)
                        │  ~200 candidates per user
                        ▼
             Stage 2: ranking (LightGBM LambdaMART)  ◀── engineered features
                        │  top-K ranked
                        ▼
             Serving: FastAPI + SHAP "why this rec"
                        │
                        ▼
             Kubernetes: nginx ingress, 2→10 replicas,
                         KEDA scaling on request rate,
                         Prometheus + Grafana
```

## Results

MovieLens `ml-latest-small`, temporal split, 601 evaluable users. The candidate
set is 200 items; all three models are scored on the same held-out test split.

| model | ndcg@5 | ndcg@10 | recall@10 | recall@20 | coverage |
|---|---|---|---|---|---|
| popularity | 0.0377 | 0.0401 | 0.0392 | 0.0667 | 0.010 |
| als_only | **0.0523** | **0.0601** | 0.0580 | 0.0968 | 0.517 |
| two_stage | 0.0392 | 0.0522 | **0.0636** | **0.1046** | **0.517** |

**Read this honestly:** the two-stage model wins on recall (+9.6% recall@10 over
ALS alone) but *loses* on NDCG@5. The ranker is finding more true positives
inside the candidate set, yet ordering the very top of the list worse than raw
ALS score does.

That is a data-size problem, not a code problem. `ml-latest-small` yields only
526 users with any positive in their candidate set, and 2,017 positives across
105,200 candidate rows — a 1.9% positive rate. LambdaMART is optimizing NDCG
from a very thin signal. The fix is `--dataset ml-25m` (≈500x the interactions),
which is the next experiment; see *Known gaps*.

Reporting the loss rather than quietly dropping the baseline column is the
point. A two-stage system that can't beat its own stage 1 on every metric is a
normal intermediate result, and the ablation is what tells you which stage to
work on.

## Splitting (the part that's easy to get wrong)

ALS is fitted with `filter_already_liked_items`, so every candidate it returns
is by construction an item the user did **not** interact with in ALS's own
training data. Labelling those candidates from that same data gives all-zero
labels and a ranker that learns nothing.

So the train half is split again, in time:

```
interactions ──temporal──▶ train_full ──temporal──▶ als_train   (fits ALS + features)
                    │                         └──▶ rank_train  (labels the ranker)
                    └──────────────────────────▶ test        (scores all 3 models)
```

Validation for early stopping is split by *user*, never by row, so one user's
candidates never straddle train and validation.

## Quickstart

```bash
make venv                            # python3.11 venv + deps
.venv/bin/python scripts/download_data.py
make train                           # ~17s on ml-latest-small
make test                            # 26 passed
.venv/bin/uvicorn recsys.serving.app:app --port 8000
```

```bash
curl "localhost:8000/recommend/1?k=3" | jq
```

```json
{
  "user_id": 1,
  "cold_start": false,
  "items": [
    {
      "item_id": 79132,
      "title": "Inception (2010)",
      "score": 0.577,
      "reasons": [
        "similar users with your taste liked it",
        "it's a widely watched title",
        "it matches the genres you watch most"
      ]
    }
  ]
}
```

Unknown users fall back to the popularity baseline and are flagged
`"cold_start": true` rather than returning an empty list.

## Running on Kubernetes

```bash
make cluster      # kind: 1 control-plane + 2 workers
make ingress      # nginx ingress + metrics-server
make deploy       # build image, load into kind, apply manifests
make monitoring   # Prometheus + Grafana + the app dashboard
make keda         # swap CPU autoscaling for request-rate autoscaling
make url          # smoke-test through the ingress
```

The app is then at `http://recsys.localtest.me` (resolves to 127.0.0.1, so no
`/etc/hosts` edit needed).

**What the manifests actually demonstrate**

- **Baked-in model artifacts.** The trained bundle ships *inside* the image, so
  the image tag is the model version and rollback is one `kubectl` command.
- **Split liveness/readiness.** `/health` says the process is alive; `/ready`
  says the model bundle loaded. A pod that starts with a corrupt bundle gets
  pulled from the Service instead of being restart-looped forever.
- **`maxUnavailable: 0`** — a new model version never costs capacity mid-rollout.
- **Hardened pods** — non-root, read-only root filesystem, all capabilities
  dropped, `RuntimeDefault` seccomp.
- **Two autoscalers, deliberately.** `hpa.yaml` scales on CPU;
  `keda-scaledobject.yaml` scales on request rate pulled from Prometheus. Both
  run 2→10 with fast scale-up and a 5-minute scale-down window, because bursty
  traffic tends to come back. Apply one or the other — KEDA creates its own HPA,
  and two HPAs on one Deployment fight and flap.

### Why scale on request rate rather than CPU

CPU is a *lagging* indicator. A burst fills request queues and raises latency
before it moves average CPU, so a CPU-driven HPA only reacts once users have
already waited. Request rate is the cause rather than the symptom, so scale-up
starts as the burst arrives. That's the whole reason the app exposes `/metrics`.

### Verified under load

```bash
make load     # k6: 2 VUs → 40 VUs → back down, ~3.5 min
```

Measured on the local cluster, once with each autoscaler:

| | CPU (HPA) | request rate (KEDA) |
|---|---|---|
| requests | 14,259 | 14,210 |
| failed | **0** (0.00%) | **0** (0.00%) |
| throughput | 67.9 req/s | 67.6 req/s |
| latency p95 | 24.1 ms | 24.8 ms |
| latency max | 119.8 ms | 140.0 ms |
| replicas | 2 → **6** | 2 → **6** |

The KEDA run converged on the threshold it was given — the metric settles at
~20 req/s per pod against a `threshold: "20"`, which is the autoscaler doing
exactly what it was asked:

```
[02:16:14] target=15156m/20  running_pods=2
[02:16:24] target=35667m/20  running_pods=4     <- burst detected, scaling
[02:16:44] target=26961m/20  running_pods=6
[02:17:35] target=20576m/20  running_pods=6     <- converged at threshold
[02:18:35] target=1112m/20   running_pods=6     <- load gone, 5-min decay begins
```

Watch it live: `kubectl get hpa keda-hpa-recsys-api -w`.

### Dashboards

`make monitoring` provisions a Grafana dashboard (request rate by handler, p50/p95
latency, desired vs available replicas, error rate, CPU per pod) via a labelled
ConfigMap, so there's no manual import step.

```bash
make grafana      # http://localhost:3000, admin/admin
make prometheus   # http://localhost:9090
```

## Layout

```
src/recsys/
  config.py                # all paths + hyperparameters
  artifacts.py             # Bundle: save/load everything serving needs
  data/preprocess.py       # implicit feedback, k-core filter, temporal split
  candidates/              # stage 1: popularity (baseline) + ALS
  ranking/                 # stage 2: features, LambdaMART, SHAP, ablation
  eval/metrics.py          # Recall@K, NDCG@K, MAP, coverage
  serving/inference.py     # two-stage read path (no web framework imports)
  serving/app.py           # FastAPI + Prometheus /metrics
scripts/train.py           # trains, evaluates 3 models, writes the bundle
k8s/                       # cluster, deployment, service, ingress,
                           #   hpa | keda scaledobject, servicemonitor, dashboard
load/burst.js              # k6 burst profile
tests/                     # 26 tests
```

## Milestones

| Phase | What it builds | Status |
|-------|----------------|--------|
| 1. Data + EDA | preprocess, EDA notebook, popularity baseline | done |
| 2. Candidate gen | ALS, Recall@K | done |
| 3. Ranking | features + LambdaMART | done |
| 4. Eval + XAI | metrics suite, SHAP, ablations | done |
| 5. Serving | artifacts, FastAPI, Docker, K8s, autoscaling | done |
| 6. Report | thesis writeup, model card | open |

## Known gaps

Ordered by how much they'd change the story:

- **Ranker quality on a small dataset.** See *Results*. Retrain on `ml-25m` and
  re-run the ablation before drawing conclusions about the two-stage design.
- **Image size — 1.3 GB.** `shap` pulls in `numba` + `llvmlite`, which dominate
  the runtime image. Making explanations an opt-in sidecar (or precomputing
  reasons at training time) would cut this by more than half.
- **The two autoscalers haven't been compared under a *sharp* spike.** Both
  reached 6 replicas on this ramp. The interesting experiment — where CPU should
  visibly lag — is a step function, not a 15-second ramp.
- **Local kind cluster on a laptop** — the load numbers above are directional,
  not a capacity claim.
- **MLflow is wired but optional** (`--mlflow`); there's no model registry
  driving deploys yet.
