# Enterprise Fraud Detection and Credit Risk Platform

This project is a buildable prototype for an enterprise-grade fraud-detection and risk-scoring platform. It combines graph/entity features, BERT-style transaction text embeddings, gradient-boosted ensembles, real-time scoring contracts, and audit-friendly model governance.

The local version uses synthetic payment streams so you can develop safely without regulated data. The architecture is designed to scale into Databricks, MLflow, a feature store, Kubernetes inference, and RAG-assisted credit underwriting.

## What This Builds

- Fraud and anomaly scoring across high-frequency payment transactions.
- Graph-derived risk signals for account, device, merchant, and IP relationships.
- Text-derived transaction embeddings from descriptions and merchant metadata.
- XGBoost-style ensemble scoring with a scikit-learn fallback for local runs.
- Explainable risk outputs with reason codes and audit events.
- Clear extension points for GNNs, BERT/Sentence Transformers, MLflow, Databricks, Kubernetes, and RAG underwriting agents.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m fraud_risk_platform.pipeline
```

If `xgboost` is unavailable, the pipeline automatically uses `sklearn.ensemble.HistGradientBoostingClassifier`. For a no-install local run, use `PYTHONPATH=src python3 -m fraud_risk_platform.pipeline`.

## Project Layout

```text
src/fraud_risk_platform/
  data.py            Synthetic payment-stream generator
  features.py        Graph, behavior, and text-like feature engineering
  model.py           Ensemble training and evaluation
  scoring.py         Real-time risk-scoring contract
  governance.py      Audit event and model card helpers
  pipeline.py        End-to-end local demo
docs/
  architecture.md    Target enterprise architecture
  roadmap.md         Phased implementation plan
tests/
  test_pipeline.py   Smoke tests for the local pipeline
```

## Local Demo Output

The pipeline prints:

- Model metrics: ROC AUC, PR AUC, recall at alert threshold.
- A sample real-time risk decision with reason codes.
- A model card summary suitable for governance review.
- Audit events that show how decisions can be traced.

## Production Evolution

The local prototype is intentionally modular:

- Replace synthetic data with Kafka/Kinesis payment events and warehouse snapshots.
- Replace local feature engineering with Databricks jobs and an online/offline feature store.
- Replace hashed text signals with BERT or Sentence Transformer embeddings.
- Add PyTorch Geometric/DGL for graph neural network embeddings.
- Register models and metrics in MLflow.
- Serve the scoring contract through FastAPI on Kubernetes with autoscaling.
- Add LangChain/RAG credit underwriting agents backed by policy, financial, and customer evidence stores.
