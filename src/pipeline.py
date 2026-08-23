"""Customer churn: modelling, calibration, and the decision that follows.

Most churn portfolio projects stop at "0.84 AUC" and call it finished. That
number does not tell an operator anything they can act on. This one carries
through to the part the business actually needs:

  1. **Calibration.** A model that ranks well can still be badly calibrated. If
     it says 70% and the true rate is 40%, every expected-value calculation
     built on it is wrong. Isotonic and Platt calibration are both fitted and
     compared on Brier score.
  2. **The threshold is an economic decision, not 0.5.** The default threshold
     is a statistical artefact. The right one depends on what a retention offer
     costs and what a retained customer is worth. `optimal_threshold` solves for
     it directly.
  3. **What it is worth.** `expected_value` reports the campaign's net return so
     the model can be compared against doing nothing - which is the real
     baseline, not a majority-class classifier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Economics:
    """The four numbers that decide the threshold.

    Defaults describe a typical subscription case: a retention offer costs 25,
    a saved customer is worth 400, and offers only work about 30% of the time.
    Change these before trusting any threshold this module returns.
    """

    offer_cost: float = 25.0
    customer_value: float = 400.0
    offer_success_rate: float = 0.30

    @property
    def value_of_true_positive(self) -> float:
        """Contacting someone who would have churned."""
        return self.customer_value * self.offer_success_rate - self.offer_cost

    @property
    def value_of_false_positive(self) -> float:
        """Contacting someone who was never going to leave: pure cost."""
        return -self.offer_cost


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Impute and encode, fitted inside the pipeline.

    Takes the **feature frame**, not the full dataset. Passing the full frame
    would bake the target and any identifier column into the transformer's
    expected schema, and it would then fail at fit time against the split data.

    Fitting an imputer on the full dataset before splitting also leaks test-set
    statistics into training. Keeping it inside the Pipeline makes that
    impossible by construction.
    """
    numeric = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                      # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", encoder),
        ]), categorical),
    ])


MODELS = {
    "logistic": lambda seed: LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=seed),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    "gradient_boosting": lambda seed: GradientBoostingClassifier(
        n_estimators=250, learning_rate=0.06, max_depth=3, random_state=seed),
}


def build_model(features: pd.DataFrame, algorithm: str = "gradient_boosting",
                seed: int = 42) -> Pipeline:
    """Build the full pipeline from the **training feature frame**."""
    if algorithm not in MODELS:
        raise ValueError("Unknown algorithm %r. Available: %s"
                         % (algorithm, ", ".join(MODELS)))
    return Pipeline([
        ("prepare", build_preprocessor(features)),
        ("model", MODELS[algorithm](seed)),
    ])


def _calibrator(pipeline: Pipeline, method: str):
    """Wrap an already-fitted estimator for calibration.

    `cv="prefit"` is deprecated in scikit-learn 1.6 and removed in 1.8, replaced
    by `FrozenEstimator`. Both spellings are supported here so the repository
    works across the versions CI actually runs.
    """
    try:
        from sklearn.frozen import FrozenEstimator

        return CalibratedClassifierCV(FrozenEstimator(pipeline), method=method)
    except ImportError:
        return CalibratedClassifierCV(pipeline, method=method, cv="prefit")


def calibrate(pipeline: Pipeline, x_valid, y_valid) -> dict:
    """Fit both calibrators and report which actually helps.

    Isotonic is more flexible but needs data - on a small validation set it
    overfits and makes calibration worse. Comparing on Brier score against the
    uncalibrated model is the only way to know, so all three are reported.
    """
    results = {}
    base_probabilities = pipeline.predict_proba(x_valid)[:, 1]
    results["uncalibrated"] = {
        "brier": float(brier_score_loss(y_valid, base_probabilities)),
        "auc": float(roc_auc_score(y_valid, base_probabilities)),
        "model": pipeline,
    }

    for method in ("sigmoid", "isotonic"):
        try:
            calibrated = _calibrator(pipeline, method)
            calibrated.fit(x_valid, y_valid)
            probabilities = calibrated.predict_proba(x_valid)[:, 1]
            results[method] = {
                "brier": float(brier_score_loss(y_valid, probabilities)),
                "auc": float(roc_auc_score(y_valid, probabilities)),
                "model": calibrated,
            }
        except (ValueError, IndexError) as exc:
            results[method] = {"error": str(exc)}

    scored = {k: v for k, v in results.items() if "brier" in v}
    results["best"] = min(scored, key=lambda k: scored[k]["brier"])
    return results


def optimal_threshold(y_true, y_prob, economics: Economics | None = None) -> dict:
    """Sweep every threshold and pick the one that maximises net value.

    This is where the model becomes a business decision. On an imbalanced churn
    problem the value-maximising threshold is usually far below 0.5, because
    missing a churner costs much more than a wasted offer.
    """
    economics = economics or Economics()
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    candidates = np.unique(np.round(np.concatenate([y_prob, [0.0, 1.0]]), 4))
    rows = []
    for threshold in candidates:
        predicted = y_prob >= threshold
        tp = int(np.sum(predicted & (y_true == 1)))
        fp = int(np.sum(predicted & (y_true == 0)))
        fn = int(np.sum(~predicted & (y_true == 1)))
        value = tp * economics.value_of_true_positive + fp * economics.value_of_false_positive
        rows.append({
            "threshold": float(threshold),
            "contacted": tp + fp,
            "true_positives": tp,
            "false_positives": fp,
            "missed": fn,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "net_value": float(value),
        })

    table = pd.DataFrame(rows)
    best = table.loc[table["net_value"].idxmax()]
    at_half = table.iloc[(table["threshold"] - 0.5).abs().argmin()]

    return {
        "best_threshold": float(best["threshold"]),
        "best_net_value": float(best["net_value"]),
        "value_at_0.5": float(at_half["net_value"]),
        "uplift_vs_default": float(best["net_value"] - at_half["net_value"]),
        "contacted": int(best["contacted"]),
        "recall": float(best["recall"]),
        "precision": float(best["precision"]),
        "curve": table,
    }


def expected_value(y_true, y_prob, threshold: float,
                   economics: Economics | None = None) -> dict:
    """Net value of running the campaign at a given threshold.

    The baseline is doing nothing, which is worth zero. A campaign that returns
    less than zero is worse than not running it, and a model can be genuinely
    good by AUC while still landing there.
    """
    economics = economics or Economics()
    y_true = np.asarray(y_true)
    predicted = np.asarray(y_prob) >= threshold

    tp = int(np.sum(predicted & (y_true == 1)))
    fp = int(np.sum(predicted & (y_true == 0)))
    fn = int(np.sum(~predicted & (y_true == 1)))

    value = tp * economics.value_of_true_positive + fp * economics.value_of_false_positive
    return {
        "threshold": threshold,
        "contacted": tp + fp,
        "saved_customers": tp * economics.offer_success_rate,
        "campaign_cost": (tp + fp) * economics.offer_cost,
        "net_value": float(value),
        "value_per_contact": float(value / (tp + fp)) if (tp + fp) else 0.0,
        "churners_missed": fn,
        "beats_doing_nothing": bool(value > 0),
    }


def feature_importance(pipeline: Pipeline, top: int = 15) -> pd.DataFrame:
    """Importances mapped back to readable feature names."""
    prepare = pipeline.named_steps["prepare"]
    model = pipeline.named_steps["model"]
    try:
        names = prepare.get_feature_names_out()
    except AttributeError:
        names = np.array(["f%d" % i for i in range(
            getattr(model, "n_features_in_", 0))])

    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
    elif hasattr(model, "coef_"):
        scores = np.abs(model.coef_[0])
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    frame = pd.DataFrame({"feature": names[:len(scores)], "importance": scores})
    return frame.sort_values("importance", ascending=False).head(top).reset_index(drop=True)
