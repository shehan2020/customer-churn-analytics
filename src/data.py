"""Synthetic churn dataset with realistic structure.

Generated rather than downloaded so the repository runs end to end with no
external dependency. The generator is deliberately not trivially separable -
churn depends on interactions (short tenure *and* month-to-month contract),
there is genuine noise, and some columns are pure distractors. A dataset where
one feature gives away the answer teaches nothing about modelling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["electronic-check", "mailed-check", "bank-transfer", "credit-card"]
INTERNET = ["dsl", "fibre", "none"]
REGIONS = ["north", "south", "east", "west"]


def generate(n: int = 5000, churn_rate: float = 0.26, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.gamma(2.0, 12.0, n).clip(0, 72).round()
    contract = rng.choice(CONTRACTS, n, p=[0.55, 0.25, 0.20])
    monthly = (rng.normal(65, 25, n).clip(18, 130)).round(2)
    internet = rng.choice(INTERNET, n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(PAYMENT_METHODS, n, p=[0.35, 0.20, 0.23, 0.22])
    support_calls = rng.poisson(1.1, n)
    late_payments = rng.poisson(0.6, n)

    # log-odds built from effects that interact, as they do in reality
    logit = np.full(n, -1.15)
    logit += -0.030 * tenure                                   # loyalty
    logit += 0.011 * (monthly - 65)                            # price sensitivity
    logit += 0.30 * support_calls                              # friction
    logit += 0.34 * late_payments                              # payment trouble
    logit += np.where(contract == "month-to-month", 1.05, 0.0)
    logit += np.where(contract == "two-year", -0.95, 0.0)
    logit += np.where(payment == "electronic-check", 0.45, 0.0)
    logit += np.where(internet == "fibre", 0.38, 0.0)

    # the interaction that makes this non-trivial: new customers on a rolling
    # contract are the real risk, not either factor alone
    logit += np.where((tenure < 12) & (contract == "month-to-month"), 0.85, 0.0)
    logit += rng.normal(0, 0.55, n)                            # irreducible noise

    probability = 1 / (1 + np.exp(-logit))
    probability *= churn_rate / probability.mean()             # hit the target rate
    churn = (rng.random(n) < probability.clip(0, 0.97)).astype(int)

    frame = pd.DataFrame({
        "customer_id": ["C%06d" % i for i in range(n)],
        "tenure_months": tenure.astype(int),
        "contract": contract,
        "monthly_charges": monthly,
        "total_charges": (monthly * np.maximum(tenure, 1)).round(2),
        "internet_service": internet,
        "payment_method": payment,
        "support_calls_6m": support_calls,
        "late_payments_12m": late_payments,
        "paperless_billing": rng.choice([0, 1], n, p=[0.4, 0.6]),
        "has_dependents": rng.choice([0, 1], n, p=[0.7, 0.3]),
        # distractors, present because real extracts always carry them
        "region": rng.choice(REGIONS, n),
        "signup_channel": rng.choice(["web", "store", "phone", "partner"], n),
        "churn": churn,
    })

    # realistic missingness: total_charges is empty for brand-new accounts
    frame.loc[frame["tenure_months"] == 0, "total_charges"] = np.nan
    blank_index = rng.choice(n, size=int(n * 0.02), replace=False)
    frame.loc[blank_index, "internet_service"] = np.nan

    return frame


def split(frame: pd.DataFrame, target: str = "churn", seed: int = 42):
    """Three-way split. Validation is separate from test because calibration is
    fitted on validation - reusing test for that would leak."""
    from sklearn.model_selection import train_test_split

    features = frame.drop(columns=[target, "customer_id"], errors="ignore")
    labels = frame[target]

    x_train, x_hold, y_train, y_hold = train_test_split(
        features, labels, test_size=0.4, stratify=labels, random_state=seed)
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=seed)
    return x_train, x_valid, x_test, y_train, y_valid, y_test


if __name__ == "__main__":
    frame = generate(5000)
    print(frame.head().to_string(index=False))
    print("\nshape:", frame.shape)
    print("churn rate: %.3f" % frame["churn"].mean())
    print("nulls:\n", frame.isna().sum()[frame.isna().sum() > 0].to_string())
    print("\nchurn by contract:")
    print(frame.groupby("contract")["churn"].agg(["mean", "count"]).round(3).to_string())
