"""Data-driven risk insights and historical assessment comparison engine.

Generates objective risk observations derived strictly from computed portfolio
metrics — without offering specific investment, buy, or sell advice.
"""

from __future__ import annotations

import math
from typing import Any

from src.risk_scoring import FACTOR_LABELS, FACTOR_ORDER


def generate_risk_insights(assessment: dict[str, Any]) -> list[dict[str, str]]:
    """
    Generate descriptive, data-driven risk insights from actual computed metrics.

    Each insight dict has keys: ``severity`` ('high' | 'moderate' | 'low' | 'info'),
    ``title``, and ``message``. Never provides buy/sell investment advice.
    """
    insights: list[dict[str, str]] = []

    score = assessment.get("risk_score")
    category = assessment.get("risk_category", "Unavailable")
    norm_vol = assessment.get("normalized_volatility")
    norm_conc = assessment.get("normalized_concentration")
    norm_corr = assessment.get("normalized_correlation")
    raw_vol = assessment.get("portfolio_volatility")
    hhi = assessment.get("concentration_hhi")
    weighted_corr = assessment.get("weighted_correlation")
    allocation = assessment.get("allocation") or []
    notes = assessment.get("notes") or {}

    if score is None:
        insights.append(
            {
                "severity": "info",
                "title": "Composite Risk Score Unavailable",
                "message": (
                    "Insufficient valid data is currently available to produce a composite risk score. "
                    "Ensure holdings exist with live prices and synced historical daily price records."
                ),
            }
        )
        return insights

    # Overall score context
    if category == "Very High Risk":
        insights.append(
            {
                "severity": "high",
                "title": f"Elevated Overall Risk ({score:.1f}/100 — {category})",
                "message": (
                    "Multiple measured risk dimensions are near the upper end of the observed historical "
                    "or structural range. Review the SHAP breakdown below to see which factors drive this score."
                ),
            }
        )
    elif category == "High Risk":
        insights.append(
            {
                "severity": "high",
                "title": f"High Measured Portfolio Risk ({score:.1f}/100 — {category})",
                "message": (
                    "The composite score reflects substantial risk exposure relative to the project-defined "
                    "0–100 scale, driven primarily by the highest normalized factor values."
                ),
            }
        )
    elif category == "Medium Risk":
        insights.append(
            {
                "severity": "moderate",
                "title": f"Moderate Measured Portfolio Risk ({score:.1f}/100 — {category})",
                "message": (
                    "Overall portfolio risk sits in the middle band of the project-defined scale. "
                    "Individual factors may still be elevated and should be examined separately."
                ),
            }
        )
    else:
        insights.append(
            {
                "severity": "low",
                "title": f"Relatively Low Measured Risk ({score:.1f}/100 — {category})",
                "message": (
                    "Relative to recent historical volatility, allocation spread, and asset correlation, "
                    "the measured composite risk score is currently in the lower band. Cryptocurrency markets "
                    "can shift rapidly."
                ),
            }
        )

    # Concentration insight
    if norm_conc is not None:
        sorted_alloc = sorted(allocation, key=lambda a: float(a.get("weight", 0.0)), reverse=True)
        top_desc = ""
        if sorted_alloc:
            top = sorted_alloc[0]
            top_desc = f" The largest holding ({top.get('symbol', top.get('coin_id', ''))}) accounts for {top.get('allocation_pct', 0.0):.1f}% of total portfolio value."

        if len(allocation) == 1:
            insights.append(
                {
                    "severity": "high",
                    "title": "Single-Asset Portfolio Concentration (R_c = 1.000)",
                    "message": (
                        "All measured value is held in a single cryptocurrency, resulting in maximum "
                        "concentration (HHI = 1.000). Portfolio risk tracks that single asset directly "
                        "with no cross-asset diversification buffer."
                    ),
                }
            )
        elif norm_conc >= 0.65:
            insights.append(
                {
                    "severity": "high",
                    "title": f"High Concentration Risk (R_c = {norm_conc:.3f}, HHI = {hhi:.3f})",
                    "message": (
                        "The portfolio depends heavily on a small number of assets, so price swings "
                        f"in dominant positions strongly shape total portfolio behavior.{top_desc}"
                    ),
                }
            )
        elif norm_conc >= 0.35:
            insights.append(
                {
                    "severity": "moderate",
                    "title": f"Moderate Concentration (R_c = {norm_conc:.3f}, HHI = {hhi:.3f})",
                    "message": (
                        "Portfolio value is somewhat tilted toward larger holdings rather than evenly "
                        f"distributed across included assets.{top_desc}"
                    ),
                }
            )
        else:
            insights.append(
                {
                    "severity": "low",
                    "title": f"Balanced Allocation Across Included Assets (R_c = {norm_conc:.3f}, HHI = {hhi:.3f})",
                    "message": (
                        "Current holdings are relatively evenly distributed across the included assets."
                        f"{top_desc}"
                    ),
                }
            )

    # Volatility insight
    if norm_vol is not None and raw_vol is not None:
        raw_pct = raw_vol * 100.0
        if norm_vol >= 0.70:
            insights.append(
                {
                    "severity": "high",
                    "title": f"Elevated Recent Volatility (R_v = {norm_vol:.3f}, σ_p = {raw_pct:.2f}%/day)",
                    "message": (
                        f"Rolling 30-day portfolio daily return volatility ({raw_pct:.2f}%) is near the "
                        "high end of the stored historical reference window, indicating larger recent "
                        "daily price fluctuations."
                    ),
                }
            )
        elif norm_vol >= 0.35:
            insights.append(
                {
                    "severity": "moderate",
                    "title": f"Moderate Recent Volatility (R_v = {norm_vol:.3f}, σ_p = {raw_pct:.2f}%/day)",
                    "message": (
                        f"Rolling 30-day volatility ({raw_pct:.2f}%/day) lies near the middle of this "
                        "portfolio's historical reference distribution."
                    ),
                }
            )
        else:
            insights.append(
                {
                    "severity": "low",
                    "title": f"Subdued Volatility vs. Historical Range (R_v = {norm_vol:.3f}, σ_p = {raw_pct:.2f}%/day)",
                    "message": (
                        f"Recent 30-day daily volatility ({raw_pct:.2f}%/day) is low relative to this "
                        "portfolio's own historical range. Note that crypto volatility can still be high in "
                        "absolute terms compared to traditional assets."
                    ),
                }
            )
    elif notes.get("volatility_unavailable_reason"):
        insights.append(
            {
                "severity": "info",
                "title": "Volatility Factor Unavailable",
                "message": str(notes["volatility_unavailable_reason"]),
            }
        )

    # Correlation insight
    if norm_corr is not None and weighted_corr is not None:
        if notes.get("near_single_asset_warning"):
            insights.append(
                {
                    "severity": "moderate",
                    "title": "Correlation Interpretation Caveat (Near-Single-Asset Dominance)",
                    "message": str(notes["near_single_asset_warning"]),
                }
            )
        if weighted_corr >= 0.65:
            insights.append(
                {
                    "severity": "high",
                    "title": f"High Asset Correlation (R_corr = {norm_corr:.3f}, C_p = {weighted_corr:+.3f})",
                    "message": (
                        "Included portfolio assets have strongly moved together over the latest 30-day "
                        "window. High positive correlation reduces diversification benefits during broad "
                        "market drawdowns."
                    ),
                }
            )
        elif weighted_corr >= 0.25:
            insights.append(
                {
                    "severity": "moderate",
                    "title": f"Moderate Positive Correlation (R_corr = {norm_corr:.3f}, C_p = {weighted_corr:+.3f})",
                    "message": (
                        "Portfolio assets show moderate co-movement. Partial diversification is present, "
                        "though shared market shocks still affect multiple holdings simultaneously."
                    ),
                }
            )
        else:
            insights.append(
                {
                    "severity": "low",
                    "title": f"Low or Negative Correlation (R_corr = {norm_corr:.3f}, C_p = {weighted_corr:+.3f})",
                    "message": (
                        "Included assets exhibited relatively weak or offsetting daily return co-movement "
                        "over the observed window, supporting lower combined variance."
                    ),
                }
            )
    elif notes.get("correlation_unavailable_reason"):
        insights.append(
            {
                "severity": "info",
                "title": "Correlation Factor Unavailable",
                "message": str(notes["correlation_unavailable_reason"]),
            }
        )

    # Data freshness & gap insights
    hist_age = notes.get("history_age_days")
    if hist_age is not None and int(hist_age) > 2:
        insights.append(
            {
                "severity": "moderate",
                "title": f"Stale Historical Observations ({int(hist_age)} Days Behind)",
                "message": (
                    f"Latest aligned historical return date is `{assessment.get('observation_window_end')}`, "
                    f"which is {int(hist_age)} calendar days behind the assessment timestamp. "
                    "Sync historical price data from CoinGecko to reflect recent market conditions."
                ),
            }
        )

    window_gaps = notes.get("window_gaps") or []
    if window_gaps:
        gap_desc = ", ".join(
            f"{g['from_date']} → {g['to_date']} ({g['calendar_days']} days)"
            for g in window_gaps[:3]
        )
        insights.append(
            {
                "severity": "info",
                "title": "Multi-Day Calendar Gap Inside Return Window",
                "message": (
                    f"The {assessment.get('observation_count', 0)} aligned return observations span "
                    f"{notes.get('return_calendar_span_days', 0)} calendar days due to missing date(s): "
                    f"{gap_desc}. Returns spanning multiple days represent cumulative multi-day moves "
                    "rather than strict 1-day returns."
                ),
            }
        )

    # Reweighting transparency insight
    if assessment.get("reweighting_policy") == "equal_with_valid_factor_reweighting":
        insights.append(
            {
                "severity": "info",
                "title": "Active Valid-Factor Reweighting Policy",
                "message": (
                    "One or more risk factors could not be calculated from available data. "
                    "Rather than substituting zero, the score reweights only the valid factors "
                    "proportionally, and SHAP explains that exact reweighted formula."
                ),
            }
        )

    return insights


def _safe_delta(curr: float | None, prev: float | None) -> float | None:
    """Compute numeric delta curr - prev when both values are finite floats."""
    if curr is None or prev is None:
        return None
    c, p = float(curr), float(prev)
    if not (math.isfinite(c) and math.isfinite(p)):
        return None
    return c - p


def compare_assessments(
    current: dict[str, Any],
    previous: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare two immutable risk assessment snapshots and explain what changed.

    Returns deltas for score, category, portfolio value, raw/normalized factors,
    SHAP baseline & contributions, per-asset allocations, and human-readable reasons.
    """
    score_delta = _safe_delta(current.get("risk_score"), previous.get("risk_score"))
    value_delta = _safe_delta(current.get("portfolio_value_inr"), previous.get("portfolio_value_inr"))
    baseline_delta = _safe_delta(current.get("shap_baseline"), previous.get("shap_baseline"))

    prev_cat = str(previous.get("risk_category", "Unavailable"))
    curr_cat = str(current.get("risk_category", "Unavailable"))
    category_changed = prev_cat != curr_cat

    factor_deltas: dict[str, dict[str, float | None]] = {}
    raw_field_map = {
        "volatility": "portfolio_volatility",
        "concentration": "concentration_hhi",
        "correlation": "weighted_correlation",
    }
    norm_field_map = {
        "volatility": "normalized_volatility",
        "concentration": "normalized_concentration",
        "correlation": "normalized_correlation",
    }
    curr_shap = current.get("shap_values") or {}
    prev_shap = previous.get("shap_values") or {}

    for f in FACTOR_ORDER:
        rf = raw_field_map[f]
        nf = norm_field_map[f]
        factor_deltas[f] = {
            "raw_current": current.get(rf),
            "raw_previous": previous.get(rf),
            "raw_delta": _safe_delta(current.get(rf), previous.get(rf)),
            "norm_current": current.get(nf),
            "norm_previous": previous.get(nf),
            "norm_delta": _safe_delta(current.get(nf), previous.get(nf)),
            "shap_current": curr_shap.get(f),
            "shap_previous": prev_shap.get(f),
            "shap_delta": _safe_delta(curr_shap.get(f), prev_shap.get(f)),
        }

    # Allocation comparison across union of assets
    curr_alloc = {a["coin_id"]: a for a in (current.get("allocation") or []) if "coin_id" in a}
    prev_alloc = {a["coin_id"]: a for a in (previous.get("allocation") or []) if "coin_id" in a}
    all_coins = sorted(set(curr_alloc.keys()) | set(prev_alloc.keys()))

    allocation_changes: list[dict[str, Any]] = []
    for cid in all_coins:
        ca = curr_alloc.get(cid)
        pa = prev_alloc.get(cid)
        symbol = (ca or pa or {}).get("symbol", cid.upper())
        name = (ca or pa or {}).get("name", cid.capitalize())
        curr_pct = float(ca["allocation_pct"]) if ca else 0.0
        prev_pct = float(pa["allocation_pct"]) if pa else 0.0
        curr_qty = float(ca.get("quantity", 0.0)) if ca else 0.0
        prev_qty = float(pa.get("quantity", 0.0)) if pa else 0.0
        allocation_changes.append(
            {
                "coin_id": cid,
                "symbol": symbol,
                "name": name,
                "previous_pct": prev_pct,
                "current_pct": curr_pct,
                "pct_delta": curr_pct - prev_pct,
                "previous_qty": prev_qty,
                "current_qty": curr_qty,
                "status": (
                    "Added"
                    if pa is None
                    else ("Removed" if ca is None else ("Changed" if abs(curr_pct - prev_pct) > 0.01 else "Unchanged"))
                ),
            }
        )

    # Generate concise human-readable reasons for score changes
    reasons: list[str] = []
    if score_delta is None:
        reasons.append("Score delta unavailable because one or both assessments lack a composite score.")
    elif abs(score_delta) < 0.05:
        reasons.append("Overall risk score remained essentially unchanged.")
    else:
        direction = "increased" if score_delta > 0 else "decreased"
        reasons.append(
            f"Overall risk score {direction} by {abs(score_delta):.2f} points "
            f"({previous['risk_score']:.2f} → {current['risk_score']:.2f})."
        )

    if category_changed:
        reasons.append(f"Risk category shifted from **{prev_cat}** to **{curr_cat}**.")

    curr_weights = current.get("factor_weights") or {}
    for f in FACTOR_ORDER:
        nd = factor_deltas[f]["norm_delta"]
        if nd is not None and abs(nd) >= 0.01:
            w = float(curr_weights.get(f, 0.0))
            approx_pts = 100.0 * w * nd
            word = "rose" if nd > 0 else "fell"
            reasons.append(
                f"{FACTOR_LABELS[f]} {word} by {abs(nd):.3f} "
                f"(contributing roughly {approx_pts:+.2f} score pts)."
            )

    if baseline_delta is not None and abs(baseline_delta) >= 0.05:
        reasons.append(
            f"Dynamic SHAP baseline shifted by {baseline_delta:+.2f} pts "
            f"({previous['shap_baseline']:.2f} → {current['shap_baseline']:.2f}), "
            "reflecting an updated historical background window or weighting."
        )

    if current.get("shap_background_version") != previous.get("shap_background_version"):
        reasons.append(
            "SHAP background dataset version changed between assessments "
            f"(`{previous.get('shap_background_version')}` → `{current.get('shap_background_version')}`)."
        )

    changed_allocs = [a for a in allocation_changes if a["status"] in ("Added", "Removed") or abs(a["pct_delta"]) >= 1.0]
    for a in changed_allocs:
        if a["status"] == "Added":
            reasons.append(f"Asset **{a['symbol']}** was added ({a['current_pct']:.1f}% weight).")
        elif a["status"] == "Removed":
            reasons.append(f"Asset **{a['symbol']}** was removed (was {a['previous_pct']:.1f}% weight).")
        else:
            reasons.append(
                f"**{a['symbol']}** allocation shifted by {a['pct_delta']:+.1f}% "
                f"({a['previous_pct']:.1f}% → {a['current_pct']:.1f}%)."
            )

    return {
        "current_id": current.get("id"),
        "previous_id": previous.get("id"),
        "current_timestamp": current.get("assessment_timestamp"),
        "previous_timestamp": previous.get("assessment_timestamp"),
        "current_score": current.get("risk_score"),
        "previous_score": previous.get("risk_score"),
        "score_delta": score_delta,
        "current_value": current.get("portfolio_value_inr"),
        "previous_value": previous.get("portfolio_value_inr"),
        "portfolio_value_delta": value_delta,
        "current_baseline": current.get("shap_baseline"),
        "previous_baseline": previous.get("shap_baseline"),
        "baseline_delta": baseline_delta,
        "previous_category": prev_cat,
        "current_category": curr_cat,
        "category_changed": category_changed,
        "factor_deltas": factor_deltas,
        "allocation_changes": allocation_changes,
        "reasons": reasons,
    }
