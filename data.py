from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    rows: int = 8000
    accounts: int = 900
    merchants: int = 180
    devices: int = 1200
    seed: int = 42


def generate_transactions(config: SyntheticConfig = SyntheticConfig()) -> pd.DataFrame:
    """Generate a synthetic payment stream with injected fraud patterns."""
    rng = np.random.default_rng(config.seed)

    account_id = rng.integers(1, config.accounts + 1, config.rows)
    merchant_id = rng.integers(1, config.merchants + 1, config.rows)
    device_id = rng.integers(1, config.devices + 1, config.rows)
    ip_block = rng.integers(1, 350, config.rows)

    base_amount = rng.lognormal(mean=3.1, sigma=0.85, size=config.rows)
    hour = rng.integers(0, 24, config.rows)
    day_of_week = rng.integers(0, 7, config.rows)
    cross_border = rng.binomial(1, 0.12, config.rows)
    card_present = rng.binomial(1, 0.58, config.rows)
    velocity_10m = rng.poisson(1.4, config.rows)
    chargeback_rate_merchant = rng.beta(1.2, 35, config.rows)

    merchant_terms = np.array(
        ["grocery", "travel", "electronics", "gaming", "crypto", "fuel", "fashion", "pharmacy"]
    )
    merchant_term = rng.choice(merchant_terms, config.rows)

    risky_term = np.isin(merchant_term, ["crypto", "gaming", "electronics"]).astype(int)
    odd_hour = ((hour <= 4) | (hour >= 23)).astype(int)
    high_amount = (base_amount > np.percentile(base_amount, 92)).astype(int)
    shared_device_burst = rng.binomial(1, 0.03, config.rows)

    fraud_logit = (
        -5.4
        + 2.25 * high_amount
        + 1.55 * cross_border
        + 1.45 * odd_hour
        + 1.35 * risky_term
        + 1.65 * (velocity_10m >= 4)
        + 2.40 * shared_device_burst
        + 22.0 * chargeback_rate_merchant
        - 0.70 * card_present
    )
    fraud_probability = 1.0 / (1.0 + np.exp(-fraud_logit))
    is_fraud = rng.binomial(1, fraud_probability)

    timestamp = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        rng.integers(0, 60 * 60 * 24 * 30, config.rows), unit="s"
    )

    return pd.DataFrame(
        {
            "transaction_id": [f"txn_{idx:08d}" for idx in range(config.rows)],
            "timestamp": timestamp,
            "account_id": [f"acct_{value:05d}" for value in account_id],
            "merchant_id": [f"m_{value:04d}" for value in merchant_id],
            "device_id": [f"dev_{value:06d}" for value in device_id],
            "ip_block": [f"ip_{value:04d}" for value in ip_block],
            "amount": base_amount.round(2),
            "hour": hour,
            "day_of_week": day_of_week,
            "cross_border": cross_border,
            "card_present": card_present,
            "velocity_10m": velocity_10m,
            "merchant_term": merchant_term,
            "chargeback_rate_merchant": chargeback_rate_merchant,
            "is_fraud": is_fraud,
        }
    ).sort_values("timestamp", ignore_index=True)
