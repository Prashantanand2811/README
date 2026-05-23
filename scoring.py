from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import pandas as pd

from fraud_risk_platform.model import TrainedRiskModel


@dataclass(frozen=True)
class RiskDecision:
    audit_id: str
    risk_score: float
    risk_band: str
    recommended_action: str
    reason_codes: list[str]
    model_version: str
    feature_version: str


class RiskScorer:
    def __init__(self, model: TrainedRiskModel, model_version: str = "local-0.1.0", feature_version: str = "features-0.1.0"):
        self.model = model
        self.model_version = model_version
        self.feature_version = feature_version

    def score(self, feature_row: pd.Series | pd.DataFrame) -> RiskDecision:
        frame = _as_frame(feature_row, self.model.feature_names)
        score = float(self.model.estimator.predict_proba(frame)[0, 1])
        band = _risk_band(score)
        return RiskDecision(
            audit_id=str(uuid4()),
            risk_score=score,
            risk_band=band,
            recommended_action=_recommended_action(band),
            reason_codes=_reason_codes(frame.iloc[0]),
            model_version=self.model_version,
            feature_version=self.feature_version,
        )


def _as_frame(feature_row: pd.Series | pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    if isinstance(feature_row, pd.Series):
        frame = feature_row.to_frame().T
    else:
        frame = feature_row.copy()
    return frame.reindex(columns=feature_names, fill_value=0.0)


def _risk_band(score: float) -> str:
    if score >= 0.80:
        return "critical"
    if score >= 0.55:
        return "high"
    if score >= 0.25:
        return "medium"
    return "low"


def _recommended_action(band: str) -> str:
    return {
        "low": "approve",
        "medium": "step-up-auth",
        "high": "manual-review",
        "critical": "block",
    }[band]


def _reason_codes(row: pd.Series) -> list[str]:
    reasons: list[str] = []
    if row.get("amount_vs_account_mean", 0.0) >= 2.2:
        reasons.append("amount_above_account_norm")
    if row.get("device_account_degree", 0.0) >= 4:
        reasons.append("device_linked_to_many_accounts")
    if row.get("velocity_10m", 0.0) >= 4:
        reasons.append("high_recent_velocity")
    if row.get("cross_border", 0.0) >= 1:
        reasons.append("cross_border_transaction")
    if row.get("odd_hour", 0.0) >= 1:
        reasons.append("unusual_hour")
    return reasons or ["baseline_model_risk"]

