# Implementation Roadmap

## Phase 1: Local Fraud Risk MVP

- Generate realistic synthetic transaction streams.
- Engineer behavioral, graph, and text-like features.
- Train a boosted ensemble model.
- Produce risk decisions with reason codes and audit events.
- Add smoke tests and reproducible scripts.

## Phase 2: Stronger Modeling

- Add XGBoost with calibrated probabilities.
- Add Sentence Transformer or BERT embeddings for transaction narratives.
- Add graph embeddings using node2vec, GraphSAGE, or GAT.
- Add SHAP-based reason codes for feature attribution.
- Add threshold optimization by fraud operations capacity.

## Phase 3: MLOps and Governance

- Track experiments, artifacts, datasets, metrics, and model cards in MLflow.
- Add feature store definitions with online/offline consistency checks.
- Add CI checks for unit tests, data-contract tests, and model quality gates.
- Add drift, bias, explainability, and performance dashboards.
- Add approval workflow for model promotion.

## Phase 4: Real-Time Deployment

- Wrap `RiskScorer` in FastAPI.
- Containerize the service.
- Deploy to Kubernetes with readiness/liveness probes.
- Configure autoscaling on CPU, latency, and queue depth.
- Add canary rollout and rollback hooks.

## Phase 5: Agentic Credit Underwriting

- Build a RAG index over policy documents, credit memos, financial statements, and prior decisions.
- Use LangChain or a similar orchestration layer for evidence retrieval.
- Generate draft decisions with citations, risk factors, mitigants, and policy checks.
- Require human approval for adverse actions and regulated decisions.
- Persist all prompts, retrieved evidence, decisions, and reviewer notes for auditability.

