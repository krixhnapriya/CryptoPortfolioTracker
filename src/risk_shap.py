"""Dynamic SHAP explainability engine for portfolio risk assessments.

Addresses the static-explanation limitation by dynamically:
1. Building a portfolio-specific background dataset from historical rolling
   risk-factor observations.
2. Wrapping the exact deterministic scoring function f(x) = 100 * (w · x)
   with a model-agnostic SHAP explainer (``shap.KernelExplainer``).
3. Recomputing SHAP values, baseline score, and contributor rankings every time
   portfolio weights or market data change.
4. Validating SHAP values against the exact linear mathematical contribution
   decomposition: exact_k = 100 * w_k * (x_k - E[X_k]).

Scientific note:
    The portfolio risk score is a transparent weighted mathematical formula,
    NOT a trained machine learning risk prediction model. SHAP is applied to
    this deterministic formula to quantify how each factor shifts the current
    portfolio's score relative to its historical baseline distribution.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.risk_scoring import FACTOR_LABELS, FACTOR_ORDER

logger = logging.getLogger(__name__)

SHAP_RECONCILIATION_TOLERANCE = 1e-2  # KernelExplainer sampling tolerance on 0–100 scale
SHAP_EXACT_DIFF_TOLERANCE = 1e-2
MAX_BACKGROUND_SAMPLES = 60

SCIENTIFIC_DISCLAIMER = (
    "Our risk score is a transparent weighted linear mathematical formula, "
    "not a trained machine learning risk prediction model. SHAP values here "
    "dynamically explain the scoring function f(x) relative to the portfolio's "
    "historical risk-factor background distribution and are cross-validated "
    "per feature against the exact mathematical contribution decomposition."
)

BACKGROUND_REFRESH_POLICY = (
    "Deterministic rolling historical window (up to 365 calendar days, uniformly "
    "subsampled up to 60 observations). The background dataset is versioned via "
    "SHA-256 hash of its feature means, standard deviations, row count, and date "
    "range; it refreshes automatically only when historical observations, portfolio "
    "quantities, or normalization settings change, keeping baseline comparisons traceable."
)


@dataclass
class ShapExplanationResult:
    """Structured output of a dynamically computed SHAP explanation."""

    is_available: bool = False
    explainer_type: str = "unavailable"
    baseline_score: float | None = None
    predicted_score: float | None = None
    feature_names: list[str] = field(default_factory=list)
    feature_values: dict[str, float] = field(default_factory=dict)
    background_means: dict[str, float] = field(default_factory=dict)
    shap_values: dict[str, float] = field(default_factory=dict)
    exact_values: dict[str, float] = field(default_factory=dict)
    per_feature_errors: dict[str, float] = field(default_factory=dict)
    per_feature_valid: dict[str, bool] = field(default_factory=dict)
    positive_contributors: list[dict[str, Any]] = field(default_factory=list)
    negative_contributors: list[dict[str, Any]] = field(default_factory=list)
    reconciliation_error: float | None = None
    max_exact_diff: float | None = None
    is_reconciled: bool = False
    background_size: int = 0
    background_start_date: str | None = None
    background_end_date: str | None = None
    background_version: str | None = None
    background_status: str = "initial"  # 'initial' | 'refreshed' | 'reused_unchanged'
    background_policy: str = BACKGROUND_REFRESH_POLICY
    natural_language_explanation: str = ""
    scientific_disclaimer: str = SCIENTIFIC_DISCLAIMER
    unavailable_reason: str | None = None


def _downsample_background(df: pd.DataFrame, max_samples: int = MAX_BACKGROUND_SAMPLES) -> pd.DataFrame:
    """Uniformly subsample background rows chronologically to bound runtime deterministically."""
    if len(df) <= max_samples:
        return df.reset_index(drop=True)
    indices = np.linspace(0, len(df) - 1, max_samples, dtype=int)
    return df.iloc[indices].reset_index(drop=True)


def _compute_background_version(
    bg_df: pd.DataFrame,
    feature_names: list[str],
    start_date: str | None,
    end_date: str | None,
) -> str:
    """Create a version identifier hash for the SHAP background dataset."""
    means = {c: round(float(bg_df[c].mean()), 6) for c in feature_names}
    stds = {c: round(float(bg_df[c].std(ddof=0)), 6) for c in feature_names}
    payload = {
        "features": feature_names,
        "rows": int(len(bg_df)),
        "start": start_date or "",
        "end": end_date or "",
        "means": means,
        "stds": stds,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    if start_date and end_date:
        return f"bg-{end_date}-n{len(bg_df)}-{digest}"
    return f"bg-n{len(bg_df)}-{digest}"


def compute_dynamic_shap_explanation(
    active_factors: dict[str, float],
    active_weights: dict[str, float],
    historical_factors_df: pd.DataFrame,
    current_score: float | None,
    previous_background_version: str | None = None,
) -> ShapExplanationResult:
    """
    Dynamically compute SHAP values for the current portfolio risk score.

    Explains the exact scoring function:
        f(x) = 100 * sum_k (active_weights[k] * x_k)

    Uses ``shap.KernelExplainer`` (model-agnostic) over the refreshed historical
    risk-factor background dataset and validates results against the exact
    linear decomposition:
        exact_k = 100 * active_weights[k] * (x_k - E[background_k])
    """
    if current_score is None or not active_factors or not active_weights:
        return ShapExplanationResult(
            is_available=False,
            unavailable_reason="Risk score is unavailable; cannot compute SHAP explanation.",
        )

    # Maintain canonical feature ordering across all active factors
    feature_names = [f for f in FACTOR_ORDER if f in active_factors and f in active_weights]
    if not feature_names:
        return ShapExplanationResult(
            is_available=False,
            unavailable_reason="No active risk factors available for SHAP explanation.",
        )

    if historical_factors_df is None or historical_factors_df.empty:
        return ShapExplanationResult(
            is_available=False,
            feature_names=feature_names,
            unavailable_reason=(
                "Historical risk-factor background dataset is empty. "
                "More historical price data is required for dynamic SHAP explainability."
            ),
        )

    # Keep only rows that have valid finite values for all active features
    missing_cols = [f for f in feature_names if f not in historical_factors_df.columns]
    if missing_cols:
        return ShapExplanationResult(
            is_available=False,
            feature_names=feature_names,
            unavailable_reason=(
                f"Historical background dataset missing column(s): {', '.join(missing_cols)}."
            ),
        )

    bg_clean = historical_factors_df.dropna(subset=feature_names).copy()
    if bg_clean.empty:
        return ShapExplanationResult(
            is_available=False,
            feature_names=feature_names,
            unavailable_reason=(
                "No complete historical background rows exist for the active risk factors."
            ),
        )

    # Filter strictly finite
    vals_check = bg_clean[feature_names].to_numpy(dtype=float)
    bg_clean = bg_clean.iloc[np.isfinite(vals_check).all(axis=1)].copy()
    if bg_clean.empty:
        return ShapExplanationResult(
            is_available=False,
            feature_names=feature_names,
            unavailable_reason="Historical background dataset contains no finite observations.",
        )

    bg_start_date = str(bg_clean["date"].iloc[0]) if "date" in bg_clean.columns else None
    bg_end_date = str(bg_clean["date"].iloc[-1]) if "date" in bg_clean.columns else None

    bg_sampled = _downsample_background(bg_clean, MAX_BACKGROUND_SAMPLES)
    bg_matrix = bg_sampled[feature_names].to_numpy(dtype=float)
    bg_version = _compute_background_version(bg_sampled, feature_names, bg_start_date, bg_end_date)

    w_vec = np.array([float(active_weights[f]) for f in feature_names], dtype=float)
    x_current = np.array([[float(active_factors[f]) for f in feature_names]], dtype=float)

    def scoring_fn(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        scores = 100.0 * (arr @ w_vec)
        return np.clip(scores, 0.0, 100.0)

    # Exact mathematical baseline and linear contribution decomposition
    bg_means_vec = bg_matrix.mean(axis=0)
    bg_means = {f: float(bg_means_vec[i]) for i, f in enumerate(feature_names)}
    exact_baseline = float(scoring_fn(bg_means_vec.reshape(1, -1))[0])
    exact_values = {
        f: float(100.0 * w_vec[i] * (x_current[0, i] - bg_means_vec[i]))
        for i, f in enumerate(feature_names)
    }

    explainer_type = "exact_linear_decomposition"
    shap_baseline = exact_baseline
    shap_values_map = dict(exact_values)

    try:
        import shap

        # Model-agnostic KernelExplainer over the actual deterministic scoring formula
        # Suppress excessive tqdm/logging noise inside Streamlit runs
        explainer = shap.KernelExplainer(scoring_fn, bg_matrix)
        # For <= 3 features, nsamples='auto' evaluates exact coalition subsets cleanly
        raw_shap = explainer.shap_values(x_current, nsamples="auto", silent=True)
        shap_arr = np.asarray(raw_shap, dtype=float).reshape(-1)
        base_val = np.asarray(explainer.expected_value, dtype=float).reshape(-1)[0]

        if len(shap_arr) == len(feature_names) and np.isfinite(shap_arr).all() and math.isfinite(float(base_val)):
            explainer_type = "shap.KernelExplainer"
            shap_baseline = float(base_val)
            shap_values_map = {f: float(shap_arr[i]) for i, f in enumerate(feature_names)}
        else:
            logger.warning("KernelExplainer produced non-finite values; falling back to exact decomposition.")
    except Exception as exc:
        logger.warning("shap.KernelExplainer failed (%s); falling back to exact decomposition.", exc)

    predicted_score = float(scoring_fn(x_current)[0])
    reconstructed = shap_baseline + sum(shap_values_map.values())
    reconciliation_error = abs(reconstructed - predicted_score)
    per_feature_errors = {
        f: float(abs(shap_values_map[f] - exact_values[f]))
        for f in feature_names
    }
    per_feature_valid = {
        f: bool(per_feature_errors[f] <= SHAP_EXACT_DIFF_TOLERANCE)
        for f in feature_names
    }
    max_exact_diff = max(per_feature_errors.values())
    is_reconciled = (
        reconciliation_error <= SHAP_RECONCILIATION_TOLERANCE
        and all(per_feature_valid.values())
    )

    if not previous_background_version:
        bg_status = "initial"
    elif previous_background_version == bg_version:
        bg_status = "reused_unchanged"
    else:
        bg_status = "refreshed"

    feature_values_map = {f: float(active_factors[f]) for f in feature_names}

    positive_contributors: list[dict[str, Any]] = []
    negative_contributors: list[dict[str, Any]] = []
    for f in feature_names:
        contrib = shap_values_map[f]
        item = {
            "factor": f,
            "label": FACTOR_LABELS.get(f, f),
            "feature_value": feature_values_map[f],
            "background_mean": bg_means[f],
            "weight": float(active_weights[f]),
            "shap_value": contrib,
            "exact_value": exact_values[f],
        }
        if contrib > 1e-6:
            positive_contributors.append(item)
        elif contrib < -1e-6:
            negative_contributors.append(item)

    positive_contributors.sort(key=lambda d: d["shap_value"], reverse=True)
    negative_contributors.sort(key=lambda d: d["shap_value"])

    explanation_text = build_natural_language_explanation(
        predicted_score=predicted_score,
        baseline_score=shap_baseline,
        positive_contributors=positive_contributors,
        negative_contributors=negative_contributors,
        background_size=len(bg_sampled),
        bg_start=bg_start_date,
        bg_end=bg_end_date,
        explainer_type=explainer_type,
    )

    return ShapExplanationResult(
        is_available=True,
        explainer_type=explainer_type,
        baseline_score=shap_baseline,
        predicted_score=predicted_score,
        feature_names=feature_names,
        feature_values=feature_values_map,
        background_means=bg_means,
        shap_values=shap_values_map,
        exact_values=exact_values,
        per_feature_errors=per_feature_errors,
        per_feature_valid=per_feature_valid,
        positive_contributors=positive_contributors,
        negative_contributors=negative_contributors,
        reconciliation_error=float(reconciliation_error),
        max_exact_diff=float(max_exact_diff),
        is_reconciled=is_reconciled,
        background_size=int(len(bg_sampled)),
        background_start_date=bg_start_date,
        background_end_date=bg_end_date,
        background_version=bg_version,
        background_status=bg_status,
        background_policy=BACKGROUND_REFRESH_POLICY,
        natural_language_explanation=explanation_text,
        scientific_disclaimer=SCIENTIFIC_DISCLAIMER,
        unavailable_reason=None,
    )


def build_natural_language_explanation(
    predicted_score: float,
    baseline_score: float,
    positive_contributors: list[dict[str, Any]],
    negative_contributors: list[dict[str, Any]],
    background_size: int,
    bg_start: str | None,
    bg_end: str | None,
    explainer_type: str,
) -> str:
    """Generate a transparent, value-grounded natural-language SHAP explanation."""
    delta = predicted_score - baseline_score
    direction = "above" if delta > 0.05 else ("below" if delta < -0.05 else "in line with")
    window_str = f"{bg_start} to {bg_end}" if bg_start and bg_end else "available history"

    parts = [
        f"The current portfolio risk score is **{predicted_score:.2f}/100**, which is "
        f"**{abs(delta):.2f} points {direction}** the dynamic historical baseline of "
        f"**{baseline_score:.2f}/100** (computed from {background_size} historical observations "
        f"spanning {window_str} using `{explainer_type}`)."
    ]

    if positive_contributors:
        top_pos = ", ".join(
            f"**{c['label']}** ({c['shap_value']:+.2f} pts; normalized value {c['feature_value']:.3f} vs baseline avg {c['background_mean']:.3f})"
            for c in positive_contributors
        )
        parts.append(f"Factors pushing risk **higher** than baseline: {top_pos}.")

    if negative_contributors:
        top_neg = ", ".join(
            f"**{c['label']}** ({c['shap_value']:+.2f} pts; normalized value {c['feature_value']:.3f} vs baseline avg {c['background_mean']:.3f})"
            for c in negative_contributors
        )
        parts.append(f"Factors pulling risk **lower** than baseline: {top_neg}.")

    if not positive_contributors and not negative_contributors:
        parts.append(
            "All active risk factors are currently close to their historical baseline averages."
        )

    return " ".join(parts)


def compute_global_shap_summary(assessments: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Aggregate SHAP contributions across stored historical risk assessments.

    Returns a DataFrame with mean absolute SHAP value, mean signed SHAP value,
    min/max contribution, and count of assessments per factor.
    """
    records: dict[str, list[float]] = {f: [] for f in FACTOR_ORDER}

    for rec in assessments:
        shap_vals = rec.get("shap_values") or {}
        if not isinstance(shap_vals, dict):
            continue
        for f in FACTOR_ORDER:
            val = shap_vals.get(f)
            if val is not None and math.isfinite(float(val)):
                records[f].append(float(val))

    rows = []
    for f in FACTOR_ORDER:
        vals = records[f]
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        rows.append(
            {
                "Factor": f,
                "Label": FACTOR_LABELS.get(f, f),
                "Assessments": int(len(arr)),
                "Mean |SHAP| (pts)": float(np.mean(np.abs(arr))),
                "Mean Signed SHAP (pts)": float(np.mean(arr)),
                "Min SHAP (pts)": float(np.min(arr)),
                "Max SHAP (pts)": float(np.max(arr)),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by="Mean |SHAP| (pts)", ascending=False).reset_index(drop=True)


def compute_global_shap_metadata(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    """Return provenance metadata for the global SHAP summary across stored assessments."""
    valid = [
        rec for rec in assessments
        if isinstance(rec.get("shap_values"), dict) and len(rec.get("shap_values") or {}) > 0
    ]
    if not valid:
        return {
            "assessment_count": 0,
            "time_start": None,
            "time_end": None,
            "background_versions": [],
            "unique_background_count": 0,
        }
    timestamps = sorted(str(r.get("assessment_timestamp", "")) for r in valid if r.get("assessment_timestamp"))
    bg_versions = sorted({str(r.get("shap_background_version")) for r in valid if r.get("shap_background_version")})
    return {
        "assessment_count": len(valid),
        "time_start": timestamps[0] if timestamps else None,
        "time_end": timestamps[-1] if timestamps else None,
        "background_versions": bg_versions,
        "unique_background_count": len(bg_versions),
    }
