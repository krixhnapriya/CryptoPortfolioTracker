"""Deterministic portfolio risk scoring, categorization, and fingerprinting engine.

Implements:
    Risk = alpha * R_v + beta * R_c + gamma * R_corr
    RiskScore = 100 * Risk

Default weights: alpha = beta = gamma = 1/3.

Project-defined risk categories (NOT validated financial risk thresholds):
    0 to 30        -> Low Risk
    Above 30 to 60 -> Medium Risk
    Above 60 to 80 -> High Risk
    Above 80 to 100 -> Very High Risk

Missing-factor policy:
    Unavailable factors are NEVER silently replaced with zero. By default,
    ``equal_with_valid_factor_reweighting`` redistributes equal weight strictly
    across available valid factors, and the exact active weights are documented
    and passed to the SHAP explainer so explanations match the displayed score.
    Strict mode (``allow_reweighting=False``) marks the score as Unavailable if
    any factor is missing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from src.risk_features import CALCULATION_VERSION

FACTOR_ORDER = ("volatility", "concentration", "correlation")
FACTOR_LABELS = {
    "volatility": "Volatility Risk (R_v)",
    "concentration": "Concentration Risk (R_c)",
    "correlation": "Correlation Risk (R_corr)",
}

BASE_WEIGHTS: dict[str, float] = {
    "volatility": 1.0 / 3.0,
    "concentration": 1.0 / 3.0,
    "correlation": 1.0 / 3.0,
}

POLICY_EQUAL_FULL = "equal_weights_all_factors"
POLICY_REWEIGHTED = "equal_with_valid_factor_reweighting"
POLICY_STRICT_UNAVAILABLE = "strict_all_factors_required"

RISK_CATEGORY_DISCLAIMER = (
    "These risk categories (0–30 Low, >30–60 Medium, >60–80 High, >80–100 Very High) "
    "are project-defined interpretive bands for portfolio comparison and are NOT "
    "validated financial or regulatory risk thresholds."
)


@dataclass
class RiskScoreResult:
    """Structured output of the deterministic portfolio risk score formula."""

    risk_score: float | None = None
    risk_category: str = "Unavailable"
    raw_composite: float | None = None
    active_factors: dict[str, float] = field(default_factory=dict)
    active_weights: dict[str, float] = field(default_factory=dict)
    unavailable_factors: list[str] = field(default_factory=list)
    reweighting_policy: str = POLICY_EQUAL_FULL
    formula_display: str = ""
    weighted_components: dict[str, float] = field(default_factory=dict)
    note: str = ""


def classify_risk_category(score: float | None) -> str:
    """
    Map a normalized risk score (0–100) to its project-defined category.

    Boundaries:
        [0, 30]   -> Low Risk
        (30, 60]  -> Medium Risk
        (60, 80]  -> High Risk
        (80, 100] -> Very High Risk
    """
    if score is None or not math.isfinite(score):
        return "Unavailable"
    s = float(max(0.0, min(100.0, score)))
    if s <= 30.0:
        return "Low Risk"
    if s <= 60.0:
        return "Medium Risk"
    if s <= 80.0:
        return "High Risk"
    return "Very High Risk"


def deterministic_risk_score(
    factors: dict[str, float],
    weights: dict[str, float],
) -> float:
    """
    Evaluate the exact transparent linear risk score formula:

        f(x) = 100 * sum_k (w_k * x_k)

    Output is clipped to [0.0, 100.0].
    """
    score_0_1 = 0.0
    for key, w in weights.items():
        x_val = float(factors[key])
        score_0_1 += float(w) * x_val
    return float(max(0.0, min(100.0, 100.0 * score_0_1)))


def _format_formula_display(active_weights: dict[str, float]) -> str:
    """Format a human-readable formula string matching the active weights."""
    if not active_weights:
        return "RiskScore = Unavailable (no valid risk factors)"
    symbol_map = {
        "volatility": "R_v",
        "concentration": "R_c",
        "correlation": "R_corr",
    }
    terms = [
        f"{w:.4f} × {symbol_map.get(k, k)}"
        for k, w in active_weights.items()
    ]
    return f"RiskScore = 100 × ({' + '.join(terms)})"


def compute_risk_score(
    normalized_volatility: float | None,
    normalized_concentration: float | None,
    normalized_correlation: float | None,
    base_weights: dict[str, float] | None = None,
    allow_reweighting: bool = True,
) -> RiskScoreResult:
    """
    Compute the composite portfolio risk score (0–100) from normalized factors.

    Never substitutes zero for unavailable factors.
    """
    configured_weights = dict(base_weights or BASE_WEIGHTS)
    candidate_factors = {
        "volatility": normalized_volatility,
        "concentration": normalized_concentration,
        "correlation": normalized_correlation,
    }

    active_factors: dict[str, float] = {}
    unavailable_factors: list[str] = []

    for key in FACTOR_ORDER:
        val = candidate_factors.get(key)
        if val is None or not math.isfinite(float(val)):
            unavailable_factors.append(key)
        else:
            active_factors[key] = float(max(0.0, min(1.0, float(val))))

    if not active_factors:
        return RiskScoreResult(
            risk_score=None,
            risk_category="Unavailable",
            unavailable_factors=unavailable_factors,
            reweighting_policy=POLICY_STRICT_UNAVAILABLE if not allow_reweighting else POLICY_REWEIGHTED,
            formula_display=_format_formula_display({}),
            note="No valid risk factors are available to calculate a risk score.",
        )

    if unavailable_factors and not allow_reweighting:
        return RiskScoreResult(
            risk_score=None,
            risk_category="Unavailable",
            active_factors=active_factors,
            unavailable_factors=unavailable_factors,
            reweighting_policy=POLICY_STRICT_UNAVAILABLE,
            formula_display=_format_formula_display({}),
            note=(
                "Risk score unavailable under strict mode because factor(s) could not be computed: "
                f"{', '.join(unavailable_factors)}."
            ),
        )

    if unavailable_factors:
        raw_sum = sum(configured_weights.get(k, 0.0) for k in active_factors)
        if raw_sum <= 0.0:
            active_weights = {k: 1.0 / len(active_factors) for k in active_factors}
        else:
            active_weights = {
                k: configured_weights.get(k, 0.0) / raw_sum for k in active_factors
            }
        policy = POLICY_REWEIGHTED
        note = (
            f"Valid-factor reweighting applied because {', '.join(unavailable_factors)} "
            f"was unavailable. Remaining {len(active_factors)} factor(s) reweighted proportionally "
            "to sum to 1.0 (no factor was replaced with zero)."
        )
    else:
        total_w = sum(configured_weights.get(k, 0.0) for k in FACTOR_ORDER)
        active_weights = {
            k: configured_weights.get(k, 1.0 / 3.0) / total_w for k in FACTOR_ORDER
        }
        policy = POLICY_EQUAL_FULL
        note = "All three risk factors available; computed with equal weights (α = β = γ = 1/3)."

    score = deterministic_risk_score(active_factors, active_weights)
    weighted_components = {
        k: float(100.0 * active_weights[k] * active_factors[k])
        for k in active_factors
    }
    category = classify_risk_category(score)

    return RiskScoreResult(
        risk_score=score,
        risk_category=category,
        raw_composite=score / 100.0,
        active_factors=active_factors,
        active_weights=active_weights,
        unavailable_factors=unavailable_factors,
        reweighting_policy=policy,
        formula_display=_format_formula_display(active_weights),
        weighted_components=weighted_components,
        note=note,
    )


def compute_assessment_fingerprint(
    allocation_weights: dict[str, float],
    latest_prices: dict[str, float],
    observation_window_end: str | None,
    observation_count: int,
    active_weights: dict[str, float],
    normalization_method: str = "minmax",
    calculation_version: str = CALCULATION_VERSION,
) -> str:
    """
    Create a deterministic SHA-256 fingerprint representing holdings, prices,
    normalization methodology, and historical observation state to detect unchanged
    risk assessments.
    """
    payload = {
        "weights": {k: round(float(v), 8) for k, v in sorted(allocation_weights.items())},
        "prices": {k: round(float(v), 4) for k, v in sorted(latest_prices.items())},
        "obs_end": observation_window_end or "",
        "obs_count": int(observation_count),
        "active_weights": {k: round(float(v), 8) for k, v in sorted(active_weights.items())},
        "norm_method": normalization_method,
        "version": calculation_version,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
