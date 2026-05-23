# Target Architecture

## Core Flow

```mermaid
flowchart LR
    A["Payment Stream"] --> B["Streaming Validation"]
    B --> C["Feature Service"]
    C --> D["Graph Risk Features"]
    C --> E["Transaction Text Embeddings"]
    C --> F["Behavioral Aggregates"]
    D --> G["Risk Ensemble"]
    E --> G
    F --> G
    G --> H["Real-Time Decision API"]
    H --> I["Case Queue"]
    H --> J["Audit Log"]
    H --> K["Analyst Feedback"]
    K --> L["Training Store"]
    L --> M["MLflow Registry"]
    M --> H
```

## Model Layers

1. Graph model: Learns relationship risk across accounts, devices, merchants, cards, IPs, and shared identifiers.
2. Transaction embedding model: Encodes merchant names, memo fields, MCC/category text, device fingerprints, and policy notes.
3. Ensemble scorer: Combines graph embeddings, text embeddings, behavioral aggregates, and rule-derived indicators.
4. Policy layer: Applies regulatory, fraud-ops, and business constraints around model scores.
5. Human feedback loop: Captures analyst outcomes for retraining, threshold calibration, and drift checks.

## Enterprise Services

- Databricks: Batch feature generation, graph snapshots, offline experimentation, and scheduled retraining.
- MLflow: Experiment tracking, model registry, model cards, lineage, and staged deployment.
- Feature store: Consistent online/offline features with versioned definitions.
- Kubernetes: Low-latency scoring API, canary rollout, HPA autoscaling, and health probes.
- Governance: Bias, explainability, drift, audit trails, approval workflows, and SOC-2/FedCom evidence.
- RAG underwriting agents: Retrieve customer evidence, policies, covenants, bureau data summaries, and prior decisions to draft explainable credit-risk recommendations.

## Decision Contract

Every decision should include:

- `risk_score`: normalized 0-1 fraud or credit risk probability.
- `risk_band`: low, medium, high, or critical.
- `recommended_action`: approve, step-up-auth, manual-review, block.
- `reason_codes`: top drivers suitable for analyst review.
- `model_version`: registry version used for scoring.
- `feature_version`: feature definition version.
- `audit_id`: immutable trace key.

