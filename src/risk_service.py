"""Orchestration service for Dynamic Portfolio Risk Score & SHAP Explainability.

Integrates existing Module 1 (holdings & live CoinGecko prices) and Module 2
(stored daily historical prices in SQLite) with risk feature extraction,
normalization, scoring, dynamic SHAP explanations, insights, and immutable
risk assessment persistence.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import Any

from src.config import DATABASE_PATH
from src.database import (
    get_historical_prices,
    get_holdings,
    get_latest_risk_assessment,
    save_historical_prices,
    save_risk_assessment,
)
from src.market_data import CoinGeckoMarketService, market_service
from src.risk_features import (
    CALCULATION_VERSION,
    DEFAULT_REFERENCE_LOOKBACK_DAYS,
    DEFAULT_VOLATILITY_WINDOW,
    NORM_METHOD_MINMAX,
    NORMALIZATION_LABELS,
    NORMALIZATION_VERSIONS,
    build_aligned_prices_and_returns,
    build_historical_factor_dataset,
    calculate_concentration_risk,
    calculate_correlation_risk,
    calculate_portfolio_volatility,
    compute_portfolio_allocation,
)

STALE_HISTORY_DAYS_THRESHOLD = 2
from src.risk_insights import generate_risk_insights
from src.risk_scoring import (
    BASE_WEIGHTS,
    RISK_CATEGORY_DISCLAIMER,
    compute_assessment_fingerprint,
    compute_risk_score,
)
from src.risk_shap import compute_dynamic_shap_explanation

logger = logging.getLogger(__name__)


def sync_portfolio_historical_data(
    coin_ids: list[str],
    days: int = DEFAULT_REFERENCE_LOOKBACK_DAYS,
    db_path: Path | str = DATABASE_PATH,
    market_client: CoinGeckoMarketService = market_service,
) -> dict[str, Any]:
    """
    Sync historical daily prices (default 365 days) for portfolio assets using
    the existing CoinGecko client and SQLite storage functions.
    """
    results: dict[str, Any] = {"synced": {}, "errors": {}}
    unique_ids = sorted({cid.strip().lower() for cid in coin_ids if cid and cid.strip()})

    for cid in unique_ids:
        api_res = market_client.get_historical_market_chart(cid, days=days)
        if api_res.is_success and api_res.records:
            saved = save_historical_prices(cid, api_res.records, db_path=db_path)
            results["synced"][cid] = saved
        else:
            results["errors"][cid] = api_res.error_message or "Unknown historical data error."

    return results


def _compute_history_age_days(aligned_end_date: str | None, reference_ts_iso: str) -> int | None:
    """Compute calendar days elapsed between the latest aligned historical date and the assessment date."""
    if not aligned_end_date:
        return None
    try:
        end_dt = datetime.date.fromisoformat(str(aligned_end_date)[:10])
        ref_dt = datetime.date.fromisoformat(str(reference_ts_iso)[:10])
        return max(0, (ref_dt - end_dt).days)
    except ValueError:
        return None


def _build_freshness_components(
    is_live_prices: bool,
    is_cached_prices: bool,
    used_historical_fallback: bool,
    fallback_dates: dict[str, str],
    price_cache_ts: float | None,
    aligned_end_date: str | None,
    history_age_days: int | None,
    api_error: str | None,
) -> tuple[str, str, str]:
    """Return (price_freshness, history_freshness, combined_freshness)."""
    if is_live_prices:
        price_label = "Live CoinGecko Prices"
    elif is_cached_prices:
        if price_cache_ts:
            ts_str = datetime.datetime.fromtimestamp(price_cache_ts).strftime("%Y-%m-%d %H:%M:%S")
            price_label = f"Cached Prices ({ts_str})"
        else:
            price_label = "Cached Prices"
    elif used_historical_fallback:
        oldest_fb = min(fallback_dates.values()) if fallback_dates else "unknown"
        price_label = f"Stale: Stored Daily Close (oldest {oldest_fb})"
    elif api_error:
        price_label = "Unavailable (API Error)"
    else:
        price_label = "Local Data Only"

    if not aligned_end_date:
        hist_label = "No aligned historical data"
    elif history_age_days is None:
        hist_label = f"History through {aligned_end_date}"
    elif history_age_days <= STALE_HISTORY_DAYS_THRESHOLD:
        hist_label = f"Fresh — through {aligned_end_date} ({history_age_days}d old)"
    else:
        hist_label = f"Stale ({history_age_days}d behind) — through {aligned_end_date}"

    return price_label, hist_label, f"{price_label} | {hist_label}"


def run_portfolio_risk_assessment(
    force_refresh_prices: bool = False,
    auto_sync_stale_history: bool = False,
    allow_historical_price_fallback: bool = True,
    allow_reweighting: bool = True,
    normalization_method: str = NORM_METHOD_MINMAX,
    save_snapshot: bool = True,
    force_new_snapshot: bool = False,
    window: int = DEFAULT_VOLATILITY_WINDOW,
    lookback_days: int = DEFAULT_REFERENCE_LOOKBACK_DAYS,
    db_path: Path | str = DATABASE_PATH,
    market_client: CoinGeckoMarketService = market_service,
) -> dict[str, Any]:
    """
    Execute a full dynamic portfolio risk assessment and SHAP explanation.

    Returns a dictionary containing all persisted assessment fields plus rich
    runtime details (correlation matrix, pairwise list, volatility reference
    series, SHAP contributor lists, insights, warnings, and reuse status).
    """
    timestamp_iso = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
    warnings: list[str] = []

    try:
        holdings = get_holdings(db_path=db_path)
    except Exception as exc:
        logger.exception("Failed to read holdings from database.")
        return {
            "id": None,
            "assessment_timestamp": timestamp_iso,
            "portfolio_value_inr": 0.0,
            "allocation": [],
            "risk_score": None,
            "risk_category": "Unavailable",
            "data_freshness": "Database Error",
            "calculation_version": CALCULATION_VERSION,
            "reused_unchanged": False,
            "saved_new_snapshot": False,
            "warnings": [f"Database error reading holdings: {exc}"],
            "insights": [],
            "notes": {"error": str(exc)},
            "runtime": {},
        }

    if not holdings:
        return {
            "id": None,
            "assessment_timestamp": timestamp_iso,
            "portfolio_value_inr": 0.0,
            "allocation": [],
            "portfolio_volatility": None,
            "concentration_hhi": None,
            "weighted_correlation": None,
            "normalized_volatility": None,
            "normalized_concentration": None,
            "normalized_correlation": None,
            "risk_score": None,
            "risk_category": "Unavailable",
            "factor_weights": {},
            "reweighting_policy": "equal_with_valid_factor_reweighting" if allow_reweighting else "strict_all_factors_required",
            "shap_baseline": None,
            "shap_values": {},
            "shap_exact_values": {},
            "shap_background_version": None,
            "shap_background_size": 0,
            "shap_explainer_type": "unavailable",
            "observation_window_start": None,
            "observation_window_end": None,
            "observation_count": 0,
            "volatility_ref_min": None,
            "volatility_ref_max": None,
            "volatility_ref_window_days": lookback_days,
            "volatility_ref_count": 0,
            "data_freshness": "No Holdings",
            "calculation_version": CALCULATION_VERSION,
            "fingerprint": None,
            "reused_unchanged": False,
            "saved_new_snapshot": False,
            "warnings": ["Portfolio is empty. Add holdings in Module 1 (Portfolio Tracker) first."],
            "insights": [],
            "notes": {"empty_portfolio": True},
            "runtime": {},
        }

    coin_ids = [h["coin_id"] for h in holdings]

    # 1. Load historical daily price data from SQLite for all holding assets
    norm_method = normalization_method if normalization_method in NORMALIZATION_VERSIONS else NORM_METHOD_MINMAX
    norm_version = NORMALIZATION_VERSIONS[norm_method]

    historical_by_coin: dict[str, list[dict[str, Any]]] = {}
    for cid in coin_ids:
        try:
            historical_by_coin[cid] = get_historical_prices(cid, db_path=db_path)
        except Exception as exc:
            logger.exception("Failed to read historical prices for %s", cid)
            historical_by_coin[cid] = []
            warnings.append(f"Database error reading historical prices for {cid}: {exc}")

    # Optional rate-limit-aware sync for stale or missing coins on explicit refresh
    history_sync_report: dict[str, Any] = {"synced": {}, "errors": {}, "skipped_fresh": []}
    if auto_sync_stale_history:
        stale_coins: list[str] = []
        for cid in coin_ids:
            recs = historical_by_coin.get(cid) or []
            if not recs:
                stale_coins.append(cid)
            else:
                age = _compute_history_age_days(str(recs[-1]["date"]), timestamp_iso)
                if age is None or age > STALE_HISTORY_DAYS_THRESHOLD:
                    stale_coins.append(cid)
                else:
                    history_sync_report["skipped_fresh"].append(cid)
        if stale_coins:
            sync_res = sync_portfolio_historical_data(
                coin_ids=stale_coins,
                days=lookback_days,
                db_path=db_path,
                market_client=market_client,
            )
            history_sync_report["synced"] = sync_res["synced"]
            history_sync_report["errors"] = sync_res["errors"]
            for cid, err in sync_res["errors"].items():
                warnings.append(f"Historical sync failed for {cid}: {err}")
            for cid in sync_res["synced"]:
                try:
                    historical_by_coin[cid] = get_historical_prices(cid, db_path=db_path)
                except Exception as exc:
                    warnings.append(f"Database error reloading history for {cid}: {exc}")

    # 2. Fetch live/cached current prices via existing CoinGeckoMarketService
    if force_refresh_prices:
        for cid in coin_ids:
            market_client._price_cache.pop(cid.strip().lower(), None)

    price_res = market_client.get_prices(coin_ids)
    current_prices: dict[str, float] = dict(price_res.prices or {})
    is_live_prices = price_res.is_success and not price_res.is_cached and bool(current_prices)
    is_cached_prices = price_res.is_cached and bool(current_prices)
    used_historical_fallback = False
    fallback_dates: dict[str, str] = {}

    if price_res.error_message:
        warnings.append(price_res.error_message)

    # Explicit, non-silent fallback to latest stored SQLite daily close ONLY if live/cached price is absent
    if allow_historical_price_fallback:
        for cid in coin_ids:
            if cid not in current_prices:
                recs = historical_by_coin.get(cid, [])
                if recs:
                    latest_rec = recs[-1]
                    current_prices[cid] = float(latest_rec["price_inr"])
                    fallback_dates[cid] = str(latest_rec["date"])
                    used_historical_fallback = True
                    warnings.append(
                        f"Using latest stored daily close ({latest_rec['date']}) for {cid} "
                        "because live CoinGecko price was unavailable."
                    )

    # 3. Portfolio Allocation (reusing src.portfolio)
    allocation_res = compute_portfolio_allocation(holdings, current_prices)
    warnings.extend(allocation_res.warnings)

    active_coins = [cid for cid, w in allocation_res.weights.items() if w > 0.0]

    # 4. Aligned historical daily prices & returns (reusing src.historical_analysis)
    aligned_prices, aligned_returns, align_meta = build_aligned_prices_and_returns(
        historical_by_coin=historical_by_coin,
        coin_ids=active_coins,
    )

    if align_meta["missing_history_coins"]:
        warnings.append(
            "Missing local historical price records for: "
            f"{', '.join(align_meta['missing_history_coins'])}. "
            "Sync historical data from CoinGecko to enable volatility and correlation metrics."
        )

    # 5. Risk Factors
    vol_res = calculate_portfolio_volatility(
        aligned_returns=aligned_returns,
        weights=allocation_res.weights,
        window=window,
        lookback_days=lookback_days,
        normalization_method=norm_method,
    )
    conc_res = calculate_concentration_risk(allocation_res.weights)
    corr_res = calculate_correlation_risk(
        aligned_returns=aligned_returns,
        weights=allocation_res.weights,
        window=window,
    )
    if corr_res.near_single_asset_warning:
        warnings.append(corr_res.near_single_asset_warning)

    # 6. Composite Risk Score
    score_res = compute_risk_score(
        normalized_volatility=vol_res.normalized_volatility,
        normalized_concentration=conc_res.normalized_concentration,
        normalized_correlation=corr_res.normalized_correlation,
        base_weights=BASE_WEIGHTS,
        allow_reweighting=allow_reweighting,
    )

    # Check latest existing snapshot for background version continuity tracking
    latest_existing = None
    try:
        latest_existing = get_latest_risk_assessment(db_path=db_path)
    except Exception as exc:
        logger.exception("Failed to read latest stored risk assessment.")
        warnings.append(f"Database error checking previous risk assessments: {exc}")
    prev_bg_version = latest_existing.get("shap_background_version") if latest_existing else None

    # 7. Dynamic SHAP Explainability
    hist_factors_df = build_historical_factor_dataset(
        aligned_prices=aligned_prices,
        aligned_returns=aligned_returns,
        quantities=allocation_res.quantities,
        fixed_weights=allocation_res.weights,
        ref_min=vol_res.ref_min,
        ref_max=vol_res.ref_max,
        window=window,
        lookback_days=lookback_days,
    )
    shap_res = compute_dynamic_shap_explanation(
        active_factors=score_res.active_factors,
        active_weights=score_res.active_weights,
        historical_factors_df=hist_factors_df,
        current_score=score_res.risk_score,
        previous_background_version=prev_bg_version,
    )

    # 8. Observation window & freshness metadata
    obs_start = vol_res.window_start_date or corr_res.window_start_date or align_meta["aligned_start_date"]
    obs_end = vol_res.window_end_date or corr_res.window_end_date or align_meta["aligned_end_date"]
    obs_count = vol_res.observation_count or corr_res.observation_count or align_meta["aligned_return_count"]

    history_age_days = _compute_history_age_days(align_meta["aligned_end_date"], timestamp_iso)
    if history_age_days is not None and history_age_days > STALE_HISTORY_DAYS_THRESHOLD:
        warnings.append(
            f"Historical price observations are stale ({history_age_days} days behind assessment date; "
            f"latest aligned observation is {align_meta['aligned_end_date']})."
        )
    if vol_res.window_gaps:
        warnings.append(
            f"Detected {len(vol_res.window_gaps)} calendar gap(s) inside the {obs_count}-observation "
            f"return window (spanning {vol_res.calendar_span_days} calendar days)."
        )

    price_freshness, history_freshness, freshness = _build_freshness_components(
        is_live_prices=is_live_prices,
        is_cached_prices=is_cached_prices,
        used_historical_fallback=used_historical_fallback,
        fallback_dates=fallback_dates,
        price_cache_ts=price_res.cache_timestamp,
        aligned_end_date=align_meta["aligned_end_date"],
        history_age_days=history_age_days,
        api_error=price_res.error_message,
    )

    fingerprint = compute_assessment_fingerprint(
        allocation_weights=allocation_res.weights,
        latest_prices={cid: current_prices[cid] for cid in active_coins if cid in current_prices},
        observation_window_end=obs_end,
        observation_count=obs_count,
        active_weights=score_res.active_weights,
        normalization_method=norm_method,
        calculation_version=CALCULATION_VERSION,
    )

    notes = {
        "formula_display": score_res.formula_display,
        "score_note": score_res.note,
        "category_disclaimer": RISK_CATEGORY_DISCLAIMER,
        "normalization_method": norm_method,
        "normalization_label": NORMALIZATION_LABELS[norm_method],
        "normalization_version": norm_version,
        "raw_ref_min": vol_res.raw_ref_min,
        "raw_ref_max": vol_res.raw_ref_max,
        "ref_p5": vol_res.ref_p5,
        "ref_p95": vol_res.ref_p95,
        "ref_median": vol_res.ref_median,
        "weights_sum": allocation_res.weights_sum,
        "weights_valid": allocation_res.weights_valid,
        "assets_included_count": len(active_coins),
        "concentration_asset_count": conc_res.asset_count,
        "missing_price_assets": allocation_res.missing_price_assets,
        "missing_history_coins": align_meta["missing_history_coins"],
        "per_asset_ranges": align_meta["per_asset_ranges"],
        "price_window_start": align_meta["aligned_price_start_date"],
        "price_window_end": align_meta["aligned_price_end_date"],
        "aligned_price_count": align_meta["aligned_price_count"],
        "dropped_price_dates_count": align_meta["dropped_price_dates_count"],
        "return_calendar_span_days": vol_res.calendar_span_days or corr_res.calendar_span_days,
        "window_gaps": vol_res.window_gaps,
        "all_gap_events": align_meta["all_gap_events"],
        "price_freshness": price_freshness,
        "history_freshness": history_freshness,
        "history_age_days": history_age_days,
        "history_sync_report": history_sync_report,
        "near_single_asset_warning": corr_res.near_single_asset_warning,
        "total_pairwise_weight": corr_res.total_pairwise_weight,
        "dominant_asset_id": corr_res.dominant_asset_id,
        "dominant_asset_weight": corr_res.dominant_asset_weight,
        "volatility_unavailable_reason": vol_res.unavailable_reason,
        "concentration_unavailable_reason": conc_res.unavailable_reason,
        "correlation_unavailable_reason": corr_res.unavailable_reason,
        "shap_unavailable_reason": shap_res.unavailable_reason,
        "shap_reconciliation_error": shap_res.reconciliation_error,
        "shap_max_exact_diff": shap_res.max_exact_diff,
        "shap_per_feature_errors": shap_res.per_feature_errors,
        "shap_per_feature_valid": shap_res.per_feature_valid,
        "shap_is_reconciled": shap_res.is_reconciled,
        "shap_background_start": shap_res.background_start_date,
        "shap_background_end": shap_res.background_end_date,
        "shap_background_status": shap_res.background_status,
        "shap_background_means": shap_res.background_means,
        "exact_formula_components": score_res.weighted_components,
        "natural_language_explanation": shap_res.natural_language_explanation,
        "annualized_volatility": vol_res.annualized_volatility,
        "fallback_dates": fallback_dates,
    }

    assessment: dict[str, Any] = {
        "id": None,
        "assessment_timestamp": timestamp_iso,
        "portfolio_value_inr": allocation_res.total_value_inr,
        "allocation": allocation_res.assets,
        "portfolio_volatility": vol_res.portfolio_volatility,
        "concentration_hhi": conc_res.hhi,
        "weighted_correlation": corr_res.weighted_correlation,
        "normalized_volatility": vol_res.normalized_volatility,
        "normalized_concentration": conc_res.normalized_concentration,
        "normalized_correlation": corr_res.normalized_correlation,
        "risk_score": score_res.risk_score,
        "risk_category": score_res.risk_category,
        "factor_weights": score_res.active_weights,
        "reweighting_policy": score_res.reweighting_policy,
        "shap_baseline": shap_res.baseline_score,
        "shap_values": shap_res.shap_values,
        "shap_exact_values": shap_res.exact_values,
        "shap_background_version": shap_res.background_version,
        "shap_background_size": shap_res.background_size,
        "shap_explainer_type": shap_res.explainer_type,
        "observation_window_start": obs_start,
        "observation_window_end": obs_end,
        "observation_count": obs_count,
        "volatility_ref_min": vol_res.ref_min,
        "volatility_ref_max": vol_res.ref_max,
        "volatility_ref_window_days": vol_res.ref_window_days,
        "volatility_ref_count": vol_res.ref_count,
        "normalization_method": norm_method,
        "normalization_version": norm_version,
        "data_freshness": freshness,
        "calculation_version": CALCULATION_VERSION,
        "fingerprint": fingerprint,
        "notes": notes,
    }

    # 9. Insights
    insights = generate_risk_insights(assessment)
    assessment["insights"] = insights
    assessment["warnings"] = warnings

    # 10. Persist immutable snapshot (skip duplicate unchanged snapshot unless forced)
    reused_unchanged = False
    saved_new_snapshot = False

    if save_snapshot:
        if (
            not force_new_snapshot
            and latest_existing is not None
            and latest_existing.get("fingerprint") == fingerprint
        ):
            reused_unchanged = True
            assessment["id"] = latest_existing.get("id")
        else:
            try:
                new_id = save_risk_assessment(assessment, db_path=db_path)
                assessment["id"] = new_id
                saved_new_snapshot = True
            except Exception as exc:
                logger.exception("Failed to save risk assessment snapshot.")
                warnings.append(f"Database error saving risk assessment snapshot: {exc}")

    assessment["reused_unchanged"] = reused_unchanged
    assessment["saved_new_snapshot"] = saved_new_snapshot
    assessment["runtime"] = {
        "vol_result": vol_res,
        "conc_result": conc_res,
        "corr_result": corr_res,
        "score_result": score_res,
        "shap_result": shap_res,
        "allocation_result": allocation_res,
        "align_meta": align_meta,
        "historical_factors_df": hist_factors_df,
        "is_live_prices": is_live_prices,
        "is_cached_prices": is_cached_prices,
        "used_historical_fallback": used_historical_fallback,
    }

    return assessment
