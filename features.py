from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    text_buckets: int = 8


def build_features(
    transactions: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, pd.Series]:
    """Create graph, behavior, and text-like features for model training."""
    frame = transactions.copy()
    frame["amount_log"] = np.log1p(frame["amount"])
    frame["odd_hour"] = ((frame["hour"] <= 4) | (frame["hour"] >= 23)).astype(int)

    account_stats = frame.groupby("account_id")["amount"].agg(["mean", "std", "count"])
    account_stats.columns = ["account_amount_mean", "account_amount_std", "account_txn_count"]
    frame = frame.join(account_stats, on="account_id")
    frame["account_amount_std"] = frame["account_amount_std"].fillna(0.0)
    frame["amount_vs_account_mean"] = frame["amount"] / frame["account_amount_mean"].clip(lower=1.0)

    device_degree = frame.groupby("device_id")["account_id"].nunique().rename("device_account_degree")
    merchant_degree = frame.groupby("merchant_id")["account_id"].nunique().rename("merchant_account_degree")
    ip_degree = frame.groupby("ip_block")["account_id"].nunique().rename("ip_account_degree")
    frame = frame.join(device_degree, on="device_id").join(merchant_degree, on="merchant_id").join(ip_degree, on="ip_block")

    text_features = frame["merchant_term"].apply(lambda value: _hash_text_features(value, config.text_buckets))
    text_frame = pd.DataFrame(text_features.tolist(), index=frame.index)
    text_frame.columns = [f"text_embedding_{idx}" for idx in range(config.text_buckets)]

    numeric_columns = [
        "amount_log",
        "hour",
        "day_of_week",
        "cross_border",
        "card_present",
        "velocity_10m",
        "chargeback_rate_merchant",
        "odd_hour",
        "account_txn_count",
        "amount_vs_account_mean",
        "device_account_degree",
        "merchant_account_degree",
        "ip_account_degree",
    ]
    features = pd.concat([frame[numeric_columns], text_frame], axis=1)
    labels = frame["is_fraud"].astype(int)
    return features.fillna(0.0), labels


def _hash_text_features(value: str, buckets: int) -> list[float]:
    """Small deterministic stand-in for BERT embeddings in the local MVP."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    raw = np.frombuffer(digest[:buckets], dtype=np.uint8).astype(float)
    centered = (raw / 255.0) - 0.5
    return centered.tolist()

