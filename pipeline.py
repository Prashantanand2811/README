from __future__ import annotations

from pprint import pprint

from fraud_risk_platform.data import SyntheticConfig, generate_transactions
from fraud_risk_platform.features import build_features
from fraud_risk_platform.governance import build_model_card, decision_audit_event
from fraud_risk_platform.model import train_risk_model
from fraud_risk_platform.scoring import RiskScorer


def run_demo() -> dict:
    transactions = generate_transactions(SyntheticConfig(rows=8000))
    features, labels = build_features(transactions)
    model = train_risk_model(features, labels)

    scorer = RiskScorer(model)
    sample_scores = model.estimator.predict_proba(features)[:, 1]
    sample_index = int(sample_scores.argmax())
    decision = scorer.score(features.loc[sample_index])
    audit_event = decision_audit_event(decision, transactions.loc[sample_index, "transaction_id"])
    model_card = build_model_card(model)

    return {
        "metrics": model.metrics,
        "decision": decision,
        "audit_event": audit_event,
        "model_card": model_card,
    }


def main() -> None:
    result = run_demo()
    print("\nModel metrics")
    pprint(result["metrics"])
    print("\nSample risk decision")
    pprint(result["decision"])
    print("\nAudit event")
    pprint(result["audit_event"])
    print("\nModel card")
    pprint(result["model_card"])


if __name__ == "__main__":
    main()
