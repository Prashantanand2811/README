from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class TrainedRiskModel:
    estimator: object
    feature_names: list[str]
    metrics: dict[str, float]
    threshold: float
    model_family: str


def train_risk_model(features: pd.DataFrame, labels: pd.Series, threshold: float = 0.15) -> TrainedRiskModel:
    """Train an XGBoost-style fraud ensemble with local fallback."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=7,
    )

    estimator, model_family = _build_estimator()
    estimator.fit(x_train, y_train)
    probabilities = estimator.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "recall_at_threshold": float(recall_score(y_test, predictions, zero_division=0)),
        "alert_rate": float(np.mean(predictions)),
    }

    return TrainedRiskModel(
        estimator=estimator,
        feature_names=list(features.columns),
        metrics=metrics,
        threshold=threshold,
        model_family=model_family,
    )


def _build_estimator() -> tuple[object, str]:
    try:
        from xgboost import XGBClassifier

        return (
            XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=7,
            ),
            "xgboost",
        )
    except ImportError:
        return (
            HistGradientBoostingClassifier(
                max_iter=160,
                learning_rate=0.06,
                max_leaf_nodes=24,
                random_state=7,
            ),
            "sklearn_hist_gradient_boosting",
        )
