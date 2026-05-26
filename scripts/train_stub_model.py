"""Stub LightGBM trainer for local MVP bring-up.

Generates a synthetic dataset following the feature order declared in
``cae.scoring.feature_order`` and trains a small LightGBM booster with
just enough structure to produce realistic PD scores. The artefact is
written to::

    models/v0.0.1-stub/
        model.pkl          # joblib-serialised lgb.Booster
        explainer.pkl      # joblib-serialised shap.TreeExplainer
        feature_schema.json
        model_card.md
        metrics.json

The ``models/active`` symlink (or directory copy on Windows) is updated
to point at the new version so :class:`cae.scoring.model_loader.ModelLoader`
picks it up at next start.

This script is intentionally NOT the real trainer (`cae-trainer`); it
exists so developers can run ``cae-api`` end-to-end without waiting for
the offline pipeline to ship.

Run from ``approval-system/`` root::

    python scripts/train_stub_model.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import shap

# Make ``cae`` importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cae.scoring.feature_order import ACTIVE_FEATURE_NAMES  # noqa: E402

REGISTRY_ROOT = Path(__file__).resolve().parents[1] / "models"
VERSION_TAG = "v0.0.1-stub"


# ---------------------------------------------------------------------------
# Synthetic dataset generator
# ---------------------------------------------------------------------------


def _generate_synthetic_dataset(
    n: int = 5000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic synthetic data aligned with feature semantics.

    Defaults are biased toward "applicant looks healthy" so the baseline
    profile in tests scores low PD. Higher DTI/LTV/worst_kolektibilitas
    increase the probability of default in a way that matches the spec's
    decision policy intuition.
    """
    rng = np.random.default_rng(seed)
    n_features = len(ACTIVE_FEATURE_NAMES)
    X = np.zeros((n, n_features), dtype=np.float64)

    def col(name: str) -> int:
        return ACTIVE_FEATURE_NAMES.index(name)

    # ---- Character ----------------------------------------------------
    X[:, col("credit_history_score")] = rng.integers(300, 851, size=n)
    X[:, col("payment_behavior_index")] = np.clip(rng.normal(0.85, 0.15, n), 0, 1)
    X[:, col("on_time_payment_ratio_12m")] = np.clip(
        rng.normal(0.92, 0.10, n), 0, 1
    )
    X[:, col("worst_dpd_12m")] = np.clip(rng.exponential(7, n), 0, 90).astype(int)
    X[:, col("active_facilities_count")] = rng.integers(0, 5, size=n)
    X[:, col("slik_kolektibilitas")] = rng.choice([1, 1, 1, 2, 2, 3, 4], size=n)

    # ---- Capacity -----------------------------------------------------
    X[:, col("dti_ratio")] = np.clip(rng.normal(0.35, 0.15, n), 0, 1)
    X[:, col("disposable_income")] = np.clip(rng.normal(8e6, 3e6, n), 0, None)
    X[:, col("income_stability_score")] = np.clip(rng.normal(0.7, 0.15, n), 0, 1)
    X[:, col("monthly_installment_amount")] = np.clip(
        rng.normal(3.5e6, 1.5e6, n), 0, None
    )
    X[:, col("income_to_installment_ratio")] = np.clip(
        rng.normal(5.5, 2.0, n), 0.5, None
    )

    # ---- Capital ------------------------------------------------------
    X[:, col("dp_ratio")] = np.clip(rng.normal(0.25, 0.08, n), 0.10, 0.60)
    X[:, col("dp_amount")] = X[:, col("dp_ratio")] * 200_000_000
    X[:, col("net_worth_proxy")] = np.clip(rng.normal(2e8, 8e7, n), 0, None)
    X[:, col("home_ownership_score")] = rng.choice([1.0, 0.7, 0.4, 0.3], size=n)

    # ---- Collateral ---------------------------------------------------
    X[:, col("ltv_ratio")] = 1.0 - X[:, col("dp_ratio")]
    X[:, col("vehicle_age_years")] = rng.integers(0, 12, size=n)
    X[:, col("vehicle_age_score")] = np.clip(
        1.0 - 0.06 * X[:, col("vehicle_age_years")], 0, 1
    )
    X[:, col("vehicle_depreciation_rate")] = np.clip(
        0.05 + 0.015 * X[:, col("vehicle_age_years")], 0, 0.30
    )
    X[:, col("vehicle_market_value")] = np.clip(
        rng.normal(2e8, 5e7, n), 5e7, None
    )

    # ---- Condition ----------------------------------------------------
    X[:, col("employment_stability_score")] = np.clip(
        rng.normal(0.65, 0.20, n), 0, 1
    )
    X[:, col("employment_type_encoded")] = rng.integers(1, 6, size=n)
    X[:, col("tenure_months")] = rng.integers(12, 73, size=n)
    X[:, col("economic_segment_index")] = np.clip(
        rng.normal(0.65, 0.15, n), 0, 1
    )
    X[:, col("geographic_risk_score")] = np.clip(
        rng.normal(0.40, 0.15, n), 0, 1
    )
    X[:, col("industry_risk_score")] = np.clip(
        rng.normal(0.30, 0.15, n), 0, 1
    )

    # ---- 7P enrichment ------------------------------------------------
    X[:, col("personality_dependents_count")] = rng.integers(0, 5, size=n)
    X[:, col("purpose_encoded")] = rng.integers(0, 2, size=n)
    X[:, col("prospect_income_growth")] = np.clip(
        rng.normal(0.07, 0.04, n), 0, 0.20
    )
    X[:, col("protection_insurance_score")] = np.clip(
        rng.normal(0.55, 0.15, n), 0, 1
    )

    # ---- Default label generator --------------------------------------
    # Risk score ~ weighted combination of "bad" signals, then sample
    # binary default outcome from a Bernoulli(p) where p = sigmoid(risk).
    risk = (
        2.5 * X[:, col("dti_ratio")]
        + 1.8 * (X[:, col("ltv_ratio")] - 0.7)
        + 1.5 * (X[:, col("slik_kolektibilitas")] - 1) / 4
        + 0.05 * X[:, col("worst_dpd_12m")] / 30
        - 1.5 * X[:, col("on_time_payment_ratio_12m")]
        - 0.8 * X[:, col("income_stability_score")]
        - 0.6 * X[:, col("home_ownership_score")]
        + 0.4 * X[:, col("industry_risk_score")]
    )
    p_default = 1 / (1 + np.exp(-risk))
    y = (rng.uniform(size=n) < p_default).astype(int)

    return X, y


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def train(
    *,
    output_dir: Path,
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Train the stub model and dump artefacts. Returns evaluation metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = _generate_synthetic_dataset(n=n_samples, seed=seed)
    feature_names = list(ACTIVE_FEATURE_NAMES)

    train_size = int(n_samples * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    train_ds = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_ds = lgb.Dataset(
        X_test, label=y_test, reference=train_ds, feature_name=feature_names
    )

    booster = lgb.train(
        params={
            "objective": "binary",
            "metric": ["auc", "binary_logloss"],
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 5,
            "verbose": -1,
            "deterministic": True,
            "seed": seed,
        },
        train_set=train_ds,
        num_boost_round=120,
        valid_sets=[val_ds],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )

    # ---- Metrics ------------------------------------------------------
    pred_test = booster.predict(X_test)
    auc = _auc(y_test, pred_test)
    gini = 2 * auc - 1
    metrics = {
        "rows_train": train_size,
        "rows_test": n_samples - train_size,
        "auc": float(round(auc, 4)),
        "gini": float(round(gini, 4)),
        "best_iteration": int(booster.best_iteration or booster.current_iteration()),
    }

    # ---- Persist artefacts -------------------------------------------
    joblib.dump(booster, output_dir / "model.pkl")

    explainer = shap.TreeExplainer(booster)
    joblib.dump(explainer, output_dir / "explainer.pkl")

    feature_schema = {
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        "version_tag": VERSION_TAG,
        "seed": seed,
    }
    (output_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    model_card = (
        f"# CAE Stub Model {VERSION_TAG}\n\n"
        f"- Trained: {feature_schema['trained_at']}\n"
        f"- Rows train/test: {metrics['rows_train']}/{metrics['rows_test']}\n"
        f"- Validation AUC: {metrics['auc']}\n"
        f"- Validation Gini: {metrics['gini']}\n"
        f"- Best iteration: {metrics['best_iteration']}\n\n"
        "Synthetic data only. **NOT for production decisions.** Replace via\n"
        "`cae-trainer` before going live (spec 3.8).\n"
    )
    (output_dir / "model_card.md").write_text(model_card, encoding="utf-8")

    return metrics


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC computed without sklearn (kept dependency-light).

    Uses the rank-based identity: AUC equals the probability that a
    randomly chosen positive scores higher than a randomly chosen negative.
    """
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    pos = int((y_true_sorted == 1).sum())
    neg = int((y_true_sorted == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5

    cum_neg = np.cumsum(y_true_sorted == 0)
    # For each positive at position i, the number of negatives that come
    # after it (i.e., with strictly lower score, ignoring ties) is
    # ``neg - cum_neg[i]``. Summing across positives gives the count of
    # correctly ordered pairs.
    correctly_ordered = ((neg - cum_neg) * (y_true_sorted == 1)).sum()
    return float(correctly_ordered) / float(pos * neg)


# ---------------------------------------------------------------------------
# Active-version pointer
# ---------------------------------------------------------------------------


def _link_active(version_dir: Path) -> Path:
    """Make ``models/active`` point at ``version_dir``.

    Tries a real symlink first; on Windows without developer mode the
    fallback is a fresh directory copy so the loader logic stays uniform.
    """
    active_path = REGISTRY_ROOT / "active"
    if active_path.exists() or active_path.is_symlink():
        if active_path.is_symlink() or active_path.is_file():
            active_path.unlink()
        else:
            shutil.rmtree(active_path)

    try:
        os.symlink(version_dir, active_path, target_is_directory=True)
        return active_path
    except OSError:
        # Windows without privilege; fall back to copy.
        shutil.copytree(version_dir, active_path)
        return active_path


def main() -> None:
    REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)
    version_dir = REGISTRY_ROOT / VERSION_TAG
    if version_dir.exists():
        shutil.rmtree(version_dir)
    metrics = train(output_dir=version_dir)
    active = _link_active(version_dir)

    print(f"Stub model written to: {version_dir}")
    print(f"  AUC:  {metrics['auc']}")
    print(f"  Gini: {metrics['gini']}")
    print(f"Active pointer: {active}")


if __name__ == "__main__":
    main()
