"""Baseline self-cure prediction model using strictly point-in-time SQL features.

Uses chronological train/test split (cycles 2-4 train, cycles 5-6 test) and evaluates
imbalance-aware ranking and calibration metrics aligned to limited dialing capacity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "loan_amount_inr",
    "emi_amount_inr",
    "monthly_income_inr",
    "emi_to_income_ratio",
    "credit_score",
    "tenure_months",
    "months_on_book",
    "start_dpd_days",
    "overdue_amount_inr",
    "overdue_to_income_ratio",
    "prev_end_dpd_days",
    "prev_payment_ratio",
    "prev_cured_flag",
    "prev_bounced_flag",
    "prior_delinquent_cycles",
    "prev_contacted",
    "prev_ptp",
]

CATEGORICAL_FEATURES = [
    "product_type",
    "employment_type",
    "city_tier",
    "ticket_band",
    "start_dpd_bucket",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FORBIDDEN_LEAKAGE_COLUMNS = {
    "attempts",
    "contacted",
    "rpc",
    "ptp",
    "kept_ptp",
    "escalated_to_human",
    "cost_inr",
    "amount_paid_inr",
    "end_dpd_days",
    "end_dpd_bucket",
    "cured_in_cycle",
    "bounced_in_cycle",
    "variant",
}

TRAIN_CYCLES = (2, 3, 4)
TEST_CYCLES = (5, 6)


def _precision_recall_at_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> tuple[float, float]:
    n_top = max(1, int(round(len(y_true) * frac)))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    hits = int(y_true[top_idx].sum())
    precision_k = hits / n_top
    recall_k = hits / max(1, int(y_true.sum()))
    return float(precision_k), float(recall_k)


def _evaluate_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    p20, r20 = _precision_recall_at_k(y_true, y_prob, 0.20)
    p30, r30 = _precision_recall_at_k(y_true, y_prob, 0.30)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "precision_at_20pct": p20,
        "recall_at_20pct": r20,
        "precision_at_30pct": p30,
        "recall_at_30pct": r30,
    }


def _decile_lift_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
    # Rank descending; decile 1 = highest predicted self-cure propensity
    df["rank_pct"] = df["y_prob"].rank(method="first", ascending=False) / len(df)
    df["decile"] = np.ceil(df["rank_pct"] * 10).clip(1, 10).astype(int)
    base_rate = float(df["y_true"].mean())
    total_pos = float(df["y_true"].sum())

    agg = (
        df.groupby("decile", as_index=False)
        .agg(
            accounts=("y_true", "size"),
            cures=("y_true", "sum"),
            avg_pred_prob=("y_prob", "mean"),
            actual_cure_rate=("y_true", "mean"),
        )
        .sort_values("decile")
    )
    agg["lift"] = agg["actual_cure_rate"] / base_rate
    agg["cum_capture_rate"] = agg["cures"].cumsum() / total_pos
    return agg


def train_and_evaluate_self_cure_models(
    features_df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Train LogisticRegression vs HistGradientBoosting on chronological split."""
    overlap = set(ALL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS
    if overlap:
        raise ValueError(f"Leakage columns detected in feature list: {sorted(overlap)}")

    train_df = features_df[features_df["cycle_id"].isin(TRAIN_CYCLES)].copy()
    test_df = features_df[features_df["cycle_id"].isin(TEST_CYCLES)].copy()

    if int(train_df["cycle_id"].max()) >= int(test_df["cycle_id"].min()):
        raise ValueError("Chronological split violated: train cycle overlaps or follows test cycle.")

    X_train = train_df[ALL_FEATURES]
    y_train = train_df["target_cured"].to_numpy(dtype=int)
    X_test = test_df[ALL_FEATURES]
    y_test = test_df["target_cured"].to_numpy(dtype=int)

    logreg_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    logreg_pipe = Pipeline(
        [
            ("pre", logreg_pre),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]
    )

    hgb_pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    hgb_pipe = Pipeline(
        [
            ("pre", hgb_pre),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.06,
                    max_iter=200,
                    min_samples_leaf=50,
                    random_state=42,
                ),
            ),
        ]
    )

    logreg_pipe.fit(X_train, y_train)
    hgb_pipe.fit(X_train, y_train)

    p_logreg = logreg_pipe.predict_proba(X_test)[:, 1]
    p_hgb = hgb_pipe.predict_proba(X_test)[:, 1]

    metrics_logreg = _evaluate_model(y_test, p_logreg)
    metrics_hgb = _evaluate_model(y_test, p_hgb)

    winner_name = (
        "hist_gradient_boosting"
        if metrics_hgb["pr_auc"] >= metrics_logreg["pr_auc"]
        else "logistic_regression"
    )
    winner_probs = p_hgb if winner_name == "hist_gradient_boosting" else p_logreg
    deciles = _decile_lift_table(y_test, winner_probs)

    # Extract standardized coefficients from LogisticRegression for interpretability
    feature_names = logreg_pipe.named_steps["pre"].get_feature_names_out()
    coefs = logreg_pipe.named_steps["clf"].coef_[0]
    coef_pairs = sorted(
        [
            {"feature": str(name).replace("num__", "").replace("cat__", ""), "coef": float(c)}
            for name, c in zip(feature_names, coefs)
        ],
        key=lambda d: abs(d["coef"]),
        reverse=True,
    )[:10]

    # Calibration curve bins for plotting
    frac_pos_lr, mean_pred_lr = calibration_curve(y_test, p_logreg, n_bins=10, strategy="quantile")
    frac_pos_hgb, mean_pred_hgb = calibration_curve(y_test, p_hgb, n_bins=10, strategy="quantile")

    summary = {
        "split": {
            "train_cycles": list(TRAIN_CYCLES),
            "test_cycles": list(TEST_CYCLES),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "n_features_raw": len(ALL_FEATURES),
        "features": ALL_FEATURES,
        "models": {
            "logistic_regression": metrics_logreg,
            "hist_gradient_boosting": metrics_hgb,
        },
        "winner": winner_name,
        "top_logreg_coefficients": coef_pairs,
        "top_20pct_capture_rate": float(deciles.loc[deciles["decile"] <= 2, "cures"].sum() / y_test.sum()),
        "top_30pct_capture_rate": float(deciles.loc[deciles["decile"] <= 3, "cures"].sum() / y_test.sum()),
    }

    plot_data = {
        "y_test": y_test,
        "p_logreg": p_logreg,
        "p_hgb": p_hgb,
        "cal_logreg": (mean_pred_lr, frac_pos_lr),
        "cal_hgb": (mean_pred_hgb, frac_pos_hgb),
        "winner": winner_name,
    }
    return summary, deciles, plot_data
