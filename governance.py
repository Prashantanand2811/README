from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from fraud_risk_platform.model import TrainedRiskModel
from fraud_risk_platform.scoring import RiskDecision


@dataclass(frozen=True)
class AuditEvent:
    event_type: str
    audit_id: str
    timestamp_utc: str
    payload: dict


def build_model_card(model: TrainedRiskModel) -> dict:
    return {
        "model_family": model.model_family,
        "intended_use": "Real-time fraud risk scoring for card and account payment streams.",
        "not_intended_for": "Fully automated adverse credit decisions without human review.",
        "metrics": model.metrics,
        "threshold": model.threshold,
        "feature_count": len(model.feature_names),
        "governance_checks": [
            "data lineage captured",
            "explainability reason codes enabled",
            "threshold review required before production",
            "bias and drift checks required for regulated launch",
        ],
    }


def decision_audit_event(decision: RiskDecision, transaction_id: str) -> AuditEvent:
    return AuditEvent(
        event_type="risk_decision",
        audit_id=decision.audit_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        payload={
            "transaction_id": transaction_id,
            "decision": asdict(decision),
        },
    )

