from fraud_risk_platform.data import SyntheticConfig, generate_transactions
from fraud_risk_platform.features import build_features
from fraud_risk_platform.model import train_risk_model
from fraud_risk_platform.scoring import RiskScorer


def test_local_pipeline_scores_transaction():
    transactions = generate_transactions(SyntheticConfig(rows=1200, seed=99))
    features, labels = build_features(transactions)
    model = train_risk_model(features, labels)
    decision = RiskScorer(model).score(features.iloc[0])

    assert 0.0 <= decision.risk_score <= 1.0
    assert decision.risk_band in {"low", "medium", "high", "critical"}
    assert decision.recommended_action in {"approve", "step-up-auth", "manual-review", "block"}
    assert model.metrics["roc_auc"] >= 0.5

