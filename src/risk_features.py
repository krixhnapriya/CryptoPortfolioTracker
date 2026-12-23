"""Portfolio risk feature extraction and normalization engine.

Computes:
1. Portfolio allocation weights (reusing Module 1 portfolio calculations).
2. Aligned daily asset returns (reusing Module 2 historical return calculations).
3. Rolling covariance-based portfolio volatility (sigma_p) and 365-day historical reference normalization (R_v).
4. Herfindahl-Hirschman Index (HHI) and normalized concentration risk (R_c).
5. Allocation-weighted average pairwise Pearson correlation (C_p) and normalized correlation risk (R_corr).

All functions avoid fabricating missing data and report explicit unavailability reasons.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.historical_analysis import calculate_daily_returns
from src.portfolio import (
    calculate_allocation_percentages,
    calculate_holding_value,
    calculate_portfolio_weights,
    calculate_total_portfolio_value,
)

CALCULATION_VERSION = "1.1.0"
DEFAULT_VOLATILITY_WINDOW = 30
DEFAULT_REFERENCE_LOOKBACK_DAYS = 365
WEIGHT_SUM_TOLERANCE = 1e-5
ZERO_RANGE_TOLERANCE = 1e-12
NEAR_SINGLE_ASSET_THRESHOLD = 0.90

NORM_METHOD_MINMAX = "minmax"
NORM_METHOD_P5_P95 = "percentile_5_95"
NORMALIZATION_VERSIONS: dict[str, str] = {
    NORM_METHOD_MINMAX: "minmax-v1.0",
    NORM_METHOD_P5_P95: "p5p95-v1.0",
}
NORMALIZATION_LABELS: dict[str, str] = {
    NORM_METHOD_MINMAX: "Historical Min–Max",
    NORM_METHOD_P5_P95: "Robust Percentile (P5–P95)",
}


@dataclass
class AllocationResult:
    """Structured portfolio allocation snapshot for risk calculations."""

    assets: list[dict[str, Any]] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    values_inr: dict[str, float] = field(default_factory=dict)
    quantities: dict[str, float] = field(default_factory=dict)
    total_value_inr: float = 0.0
    weights_sum: float = 0.0
    weights_valid: bool = False
    missing_price_assets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class VolatilityResult:
    """Structured portfolio volatility and normalization result."""

    portfolio_volatility: float | None = None
    annualized_volatility: float | None = None
    normalized_volatility: float | None = None
    normalization_method: str = NORM_METHOD_MINMAX
    normalization_version: str = NORMALIZATION_VERSIONS[NORM_METHOD_MINMAX]
    ref_min: float | None = None
    ref_max: float | None = None
    raw_ref_min: float | None = None
    raw_ref_max: float | None = None
    ref_p5: float | None = None
    ref_p95: float | None = None
    ref_median: float | None = None
    ref_count: int = 0
    ref_window_days: int = DEFAULT_REFERENCE_LOOKBACK_DAYS
    ref_start_date: str | None = None
    ref_end_date: str | None = None
    asset_volatilities: dict[str, float] = field(default_factory=dict)
    window_start_date: str | None = None
    window_end_date: str | None = None
    calendar_span_days: int = 0
    window_gaps: list[dict[str, Any]] = field(default_factory=list)
    observation_count: int = 0
    reference_series: list[dict[str, Any]] = field(default_factory=list)
    unavailable_reason: str | None = None


@dataclass
class ConcentrationResult:
    """Structured portfolio concentration (HHI) risk result."""

    hhi: float | None = None
    normalized_concentration: float | None = None
    asset_count: int = 0
    largest_weight: float | None = None
    unavailable_reason: str | None = None


@dataclass
class CorrelationResult:
    """Structured portfolio correlation risk result."""

    weighted_correlation: float | None = None
    normalized_correlation: float | None = None
    correlation_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    pairwise_correlations: list[dict[str, Any]] = field(default_factory=list)
    total_pairwise_weight: float | None = None
    dominant_asset_id: str | None = None
    dominant_asset_weight: float | None = None
    near_single_asset_warning: str | None = None
    observation_count: int = 0
    window_start_date: str | None = None
    window_end_date: str | None = None
    calendar_span_days: int = 0
    unavailable_reason: str | None = None


def compute_portfolio_allocation(
    holdings: list[dict[str, Any]],
    current_prices: dict[str, float],
) -> AllocationResult:
    """
    Calculate asset market values, total portfolio value, and allocation weights.

    Reuses Module 1 portfolio math functions from ``src.portfolio``.

    Formulas:
        V_i = Quantity_i * Current Price_i
        V_p = sum(V_i)
        w_i = V_i / V_p

    Assets with missing or unavailable prices are flagged explicitly and excluded
    from weight-based calculations rather than assigned fabricated prices.
    """
    if not holdings:
        return AllocationResult(warnings=["Portfolio has no holdings."])

    valued_items: list[dict[str, Any]] = []
    missing_assets: list[str] = []
    warnings: list[str] = []

    for item in holdings:
        coin_id = str(item.get("coin_id", "")).strip().lower()
        if not coin_id:
            continue
        name = str(item.get("name", coin_id.capitalize()))
        symbol = str(item.get("symbol", coin_id)).upper()

        try:
            quantity = float(item.get("quantity", 0.0))
        except (TypeError, ValueError):
            warnings.append(f"Invalid quantity for {name} ({symbol}). Excluded.")
            continue

        if quantity <= 0:
            warnings.append(f"Non-positive quantity for {name} ({symbol}). Excluded.")
            continue

        price = current_prices.get(coin_id)
        if price is None or (isinstance(price, float) and (math.isnan(price) or not math.isfinite(price))):
            missing_assets.append(coin_id)
            warnings.append(
                f"Current price unavailable for {name} ({symbol}). Excluded from market-value allocation."
            )
            continue

        price_val = float(price)
        if price_val < 0:
            missing_assets.append(coin_id)
            warnings.append(f"Negative price received for {name} ({symbol}). Excluded.")
            continue

        holding_val = calculate_holding_value(quantity, price_val)
        valued_items.append(
            {
                "coin_id": coin_id,
                "name": name,
                "symbol": symbol,
                "quantity": quantity,
                "price_inr": price_val,
                "value_inr": holding_val,
            }
        )

    if not valued_items:
        return AllocationResult(
            missing_price_assets=missing_assets,
            warnings=warnings or ["No assets have valid market prices."],
        )

    holding_values = [item["value_inr"] for item in valued_items]
    total_value = calculate_total_portfolio_value(holding_values)
    weights_list = calculate_portfolio_weights(holding_values)
    percentages = calculate_allocation_percentages(weights_list)

    weights_sum = float(sum(weights_list))
    weights_valid = (
        total_value > 0.0
        and math.isclose(weights_sum, 1.0, rel_tol=WEIGHT_SUM_TOLERANCE, abs_tol=WEIGHT_SUM_TOLERANCE)
    )

    weights_map: dict[str, float] = {}
    values_map: dict[str, float] = {}
    quantities_map: dict[str, float] = {}
    assets_out: list[dict[str, Any]] = []

    for item, w, pct in zip(valued_items, weights_list, percentages):
        cid = item["coin_id"]
        weights_map[cid] = float(w)
        values_map[cid] = float(item["value_inr"])
        quantities_map[cid] = float(item["quantity"])
        assets_out.append(
            {
                "coin_id": cid,
                "name": item["name"],
                "symbol": item["symbol"],
                "quantity": float(item["quantity"]),
                "price_inr": float(item["price_inr"]),
                "value_inr": float(item["value_inr"]),
                "weight": float(w),
                "allocation_pct": float(pct),
            }
        )

    if total_value <= 0.0:
        warnings.append("Total portfolio value is zero. Risk metrics depending on weights are unavailable.")

    return AllocationResult(
        assets=assets_out,
        weights=weights_map,
        values_inr=values_map,
        quantities=quantities_map,
        total_value_inr=float(total_value),
        weights_sum=weights_sum,
        weights_valid=weights_valid,
        missing_price_assets=missing_assets,
        warnings=warnings,
    )


def build_aligned_prices_and_returns(
    historical_by_coin: dict[str, list[dict[str, Any]] | pd.DataFrame],
    coin_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Build strictly aligned daily price and decimal return matrices across assets.

    Reuses ``src.historical_analysis.calculate_daily_returns`` for each asset.
    Daily decimal return:
        r_{i,t} = (P_{i,t} - P_{i,t-1}) / P_{i,t-1}

    Uses an inner join on calendar date ('YYYY-MM-DD') so covariance and
    correlation matrices are computed strictly on aligned observations.

    Returns:
        (aligned_prices_df, aligned_returns_df, metadata)
        Both DataFrames are indexed by ascending 'date' string with columns = coin_ids present.
    """
    meta: dict[str, Any] = {
        "requested_coins": list(coin_ids),
        "included_coins": [],
        "missing_history_coins": [],
        "per_asset_ranges": {},
        "aligned_price_count": 0,
        "aligned_price_start_date": None,
        "aligned_price_end_date": None,
        "aligned_return_count": 0,
        "aligned_start_date": None,
        "aligned_end_date": None,
        "dropped_price_dates_count": 0,
        "all_gap_events": [],
    }

    if not coin_ids:
        return pd.DataFrame(), pd.DataFrame(), meta

    price_series_map: dict[str, pd.Series] = {}
    return_series_map: dict[str, pd.Series] = {}

    for raw_cid in coin_ids:
        cid = raw_cid.strip().lower()
        records = historical_by_coin.get(cid)
        if records is None or (isinstance(records, pd.DataFrame) and records.empty) or (isinstance(records, list) and len(records) == 0):
            meta["missing_history_coins"].append(cid)
            continue

        try:
            df_ret = calculate_daily_returns(records)
        except ValueError:
            meta["missing_history_coins"].append(cid)
            continue

        if df_ret.empty:
            meta["missing_history_coins"].append(cid)
            continue

        meta["per_asset_ranges"][cid] = {
            "start_date": str(df_ret["date"].iloc[0]),
            "end_date": str(df_ret["date"].iloc[-1]),
            "record_count": int(len(df_ret)),
        }

        price_s = df_ret.set_index("date")["price_inr"].astype(float)
        # Convert percentage return to decimal return r_{i,t}
        ret_s = (df_ret.set_index("date")["daily_return_pct"].astype(float)) / 100.0
        ret_s = ret_s.replace([np.inf, -np.inf], np.nan)

        price_series_map[cid] = price_s
        return_series_map[cid] = ret_s
        meta["included_coins"].append(cid)

    if not price_series_map:
        return pd.DataFrame(), pd.DataFrame(), meta

    aligned_prices_raw = pd.DataFrame(price_series_map).sort_index()
    aligned_prices = aligned_prices_raw.dropna(how="any")
    meta["dropped_price_dates_count"] = int(len(aligned_prices_raw) - len(aligned_prices))

    aligned_returns = pd.DataFrame(return_series_map).sort_index()
    aligned_returns = aligned_returns.dropna(how="any")

    # Keep only finite rows
    if not aligned_returns.empty:
        finite_mask = np.isfinite(aligned_returns.to_numpy(dtype=float)).all(axis=1)
        aligned_returns = aligned_returns.iloc[finite_mask]

    meta["aligned_price_count"] = int(len(aligned_prices))
    if not aligned_prices.empty:
        meta["aligned_price_start_date"] = str(aligned_prices.index[0])
        meta["aligned_price_end_date"] = str(aligned_prices.index[-1])

    meta["aligned_return_count"] = int(len(aligned_returns))
    if not aligned_returns.empty:
        meta["aligned_start_date"] = str(aligned_returns.index[0])
        meta["aligned_end_date"] = str(aligned_returns.index[-1])
        meta["all_gap_events"] = detect_date_gaps(list(aligned_returns.index))
    elif not aligned_prices.empty:
        meta["aligned_start_date"] = str(aligned_prices.index[0])
        meta["aligned_end_date"] = str(aligned_prices.index[-1])

    return aligned_prices, aligned_returns, meta


def detect_date_gaps(date_strings: list[str]) -> list[dict[str, Any]]:
    """Detect multi-day calendar gaps (Δdate > 1 day) in an ascending YYYY-MM-DD sequence."""
    gaps: list[dict[str, Any]] = []
    if len(date_strings) < 2:
        return gaps
    for i in range(1, len(date_strings)):
        try:
            prev_dt = datetime.date.fromisoformat(str(date_strings[i - 1]))
            curr_dt = datetime.date.fromisoformat(str(date_strings[i]))
            diff = (curr_dt - prev_dt).days
            if diff > 1:
                gaps.append(
                    {
                        "from_date": prev_dt.isoformat(),
                        "to_date": curr_dt.isoformat(),
                        "calendar_days": int(diff),
                        "missing_days": int(diff - 1),
                    }
                )
        except ValueError:
            continue
    return gaps


def _calendar_span_days(start_date: str | None, end_date: str | None) -> int:
    """Compute inclusive calendar-day span between two ISO dates."""
    if not start_date or not end_date:
        return 0
    try:
        s = datetime.date.fromisoformat(str(start_date))
        e = datetime.date.fromisoformat(str(end_date))
        return max(0, (e - s).days + 1)
    except ValueError:
        return 0


def _filter_lookback_dates(df: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """Slice a date-string indexed DataFrame to approximately the last ``lookback_days`` calendar days."""
    if df.empty:
        return df
    try:
        end_dt = datetime.date.fromisoformat(str(df.index[-1]))
        cutoff_dt = end_dt - datetime.timedelta(days=lookback_days)
        cutoff_str = cutoff_dt.isoformat()
        return df.loc[df.index >= cutoff_str]
    except ValueError:
        return df.tail(lookback_days)


def _portfolio_vol_from_window(window_returns: pd.DataFrame, w_vec: np.ndarray) -> float | None:
    """Compute sigma_p = sqrt(w^T * Sigma * w) from an aligned return window DataFrame."""
    if len(window_returns) < 2:
        return None
    values = window_returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None
    cov_matrix = np.cov(values, rowvar=False, ddof=1)
    cov_matrix = np.atleast_2d(cov_matrix)
    variance = float(w_vec @ cov_matrix @ w_vec)
    if not math.isfinite(variance):
        return None
    if variance < 0.0:
        if variance > -1e-15:
            variance = 0.0
        else:
            return None
    return math.sqrt(variance)


def normalize_volatility(
    sigma_p: float | None,
    ref_min: float | None,
    ref_max: float | None,
) -> tuple[float | None, str | None]:
    """
    Normalize portfolio volatility using historical rolling volatility reference range.

    Formula:
        R_v = clip((sigma_p - sigma_min) / (sigma_max - sigma_min), 0, 1)

    Returns:
        (normalized_value, unavailable_reason)
    """
    if sigma_p is None or not math.isfinite(sigma_p):
        return None, "Current portfolio volatility is unavailable."
    if ref_min is None or ref_max is None or not math.isfinite(ref_min) or not math.isfinite(ref_max):
        return None, "Insufficient historical rolling volatility observations to build normalization range."
    span = ref_max - ref_min
    if span <= ZERO_RANGE_TOLERANCE:
        return None, (
            "Historical portfolio volatility reference range has zero width "
            f"(sigma_min = sigma_max = {ref_min:.6f}). Cannot normalize without division by zero."
        )
    r_v = (sigma_p - ref_min) / span
    return float(max(0.0, min(1.0, r_v))), None


def calculate_portfolio_volatility(
    aligned_returns: pd.DataFrame,
    weights: dict[str, float],
    window: int = DEFAULT_VOLATILITY_WINDOW,
    lookback_days: int = DEFAULT_REFERENCE_LOOKBACK_DAYS,
    normalization_method: str = NORM_METHOD_MINMAX,
) -> VolatilityResult:
    """
    Calculate covariance-based rolling portfolio volatility and normalized volatility risk R_v.

    Formula:
        sigma_p = sqrt(w^T * Sigma * w)
        R_v = clip((sigma_p - ref_low) / (ref_high - ref_low), 0, 1)

    Normalization methods:
        - ``minmax`` (default): Historical minimum and maximum over lookback window.
        - ``percentile_5_95``: Robust 5th and 95th percentiles over lookback window,
          preventing isolated volatility spikes from compressing ordinary risk values.

    Annualized volatility is computed strictly from unrounded daily volatility using
    365 calendar days for cryptocurrency markets:
        sigma_annual = sigma_p * sqrt(365)
    """
    method = normalization_method if normalization_method in NORMALIZATION_VERSIONS else NORM_METHOD_MINMAX
    norm_ver = NORMALIZATION_VERSIONS[method]

    if not weights or sum(weights.values()) <= 0.0:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            unavailable_reason="Portfolio has zero value or no valid allocation weights.",
        )

    if aligned_returns.empty:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            unavailable_reason="No aligned historical daily return observations are available.",
        )

    # Filter strictly to assets with positive weight present in aligned_returns
    active_coins = [cid for cid, w in weights.items() if w > 0.0 and cid in aligned_returns.columns]
    missing_coins = [cid for cid, w in weights.items() if w > 0.0 and cid not in aligned_returns.columns]
    if missing_coins:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            unavailable_reason=(
                f"Historical price data is missing for weighted asset(s): {', '.join(missing_coins)}."
            ),
        )
    if not active_coins:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            unavailable_reason="No weighted assets have aligned historical return data.",
        )

    returns_sub = aligned_returns[active_coins].dropna(how="any")
    n_obs = len(returns_sub)
    if n_obs < window:
        w_start = str(returns_sub.index[0]) if n_obs > 0 else None
        w_end = str(returns_sub.index[-1]) if n_obs > 0 else None
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            observation_count=n_obs,
            window_start_date=w_start,
            window_end_date=w_end,
            calendar_span_days=_calendar_span_days(w_start, w_end),
            unavailable_reason=(
                f"Insufficient aligned daily return observations for a {window}-day rolling window "
                f"(available: {n_obs}, required: {window})."
            ),
        )

    w_raw = np.array([weights[cid] for cid in active_coins], dtype=float)
    w_sum = float(np.sum(w_raw))
    if w_sum <= 0.0:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            unavailable_reason="Allocation weights sum to zero.",
        )
    w_vec = w_raw / w_sum

    # Latest rolling window for current portfolio volatility
    latest_window = returns_sub.iloc[-window:]
    window_dates = [str(d) for d in latest_window.index]
    win_start = window_dates[0]
    win_end = window_dates[-1]
    win_span = _calendar_span_days(win_start, win_end)
    win_gaps = detect_date_gaps(window_dates)

    sigma_p = _portfolio_vol_from_window(latest_window, w_vec)
    if sigma_p is None:
        return VolatilityResult(
            normalization_method=method,
            normalization_version=norm_ver,
            ref_window_days=lookback_days,
            observation_count=len(latest_window),
            window_start_date=win_start,
            window_end_date=win_end,
            calendar_span_days=win_span,
            window_gaps=win_gaps,
            unavailable_reason="Unable to compute valid covariance-based portfolio volatility.",
        )

    # Individual asset rolling daily volatilities
    asset_vols: dict[str, float] = {}
    for cid in active_coins:
        asset_vols[cid] = float(latest_window[cid].std(ddof=1))

    # Build historical rolling portfolio volatility reference series (~365 calendar days)
    ref_end_date = str(returns_sub.index[-1])
    end_dt = datetime.date.fromisoformat(ref_end_date)
    cutoff_dt = end_dt - datetime.timedelta(days=lookback_days)
    cutoff_str = cutoff_dt.isoformat()

    ref_series: list[dict[str, Any]] = []
    for end_idx in range(window - 1, len(returns_sub)):
        obs_date = str(returns_sub.index[end_idx])
        if obs_date < cutoff_str:
            continue
        win_df = returns_sub.iloc[end_idx - window + 1 : end_idx + 1]
        vol_t = _portfolio_vol_from_window(win_df, w_vec)
        if vol_t is not None and math.isfinite(vol_t):
            ref_series.append({"date": obs_date, "volatility": float(vol_t)})

    ref_values = [row["volatility"] for row in ref_series]
    ref_count = len(ref_values)
    raw_ref_min: float | None = None
    raw_ref_max: float | None = None
    ref_p5: float | None = None
    ref_p95: float | None = None
    ref_median: float | None = None

    if ref_count >= 2:
        arr = np.asarray(ref_values, dtype=float)
        raw_ref_min = float(np.min(arr))
        raw_ref_max = float(np.max(arr))
        ref_p5 = float(np.percentile(arr, 5))
        ref_p95 = float(np.percentile(arr, 95))
        ref_median = float(np.median(arr))
        ref_start_date = ref_series[0]["date"]

        if method == NORM_METHOD_P5_P95:
            ref_low, ref_high = ref_p5, ref_p95
        else:
            ref_low, ref_high = raw_ref_min, raw_ref_max

        norm_vol, norm_reason = normalize_volatility(sigma_p, ref_low, ref_high)
    else:
        ref_low = float(ref_values[0]) if ref_values else None
        ref_high = float(ref_values[0]) if ref_values else None
        raw_ref_min, raw_ref_max = ref_low, ref_high
        ref_start_date = ref_series[0]["date"] if ref_series else None
        norm_vol = None
        norm_reason = (
            f"Insufficient historical rolling volatility windows to normalize "
            f"(available: {ref_count}, required: at least 2)."
        )

    return VolatilityResult(
        portfolio_volatility=float(sigma_p),
        annualized_volatility=float(sigma_p * math.sqrt(365.0)),
        normalized_volatility=norm_vol,
        normalization_method=method,
        normalization_version=norm_ver,
        ref_min=ref_low,
        ref_max=ref_high,
        raw_ref_min=raw_ref_min,
        raw_ref_max=raw_ref_max,
        ref_p5=ref_p5,
        ref_p95=ref_p95,
        ref_median=ref_median,
        ref_count=ref_count,
        ref_window_days=lookback_days,
        ref_start_date=ref_start_date,
        ref_end_date=ref_end_date,
        asset_volatilities=asset_vols,
        window_start_date=win_start,
        window_end_date=win_end,
        calendar_span_days=win_span,
        window_gaps=win_gaps,
        observation_count=len(latest_window),
        reference_series=ref_series,
        unavailable_reason=norm_reason,
    )


def calculate_concentration_risk(weights: list[float] | dict[str, float]) -> ConcentrationResult:
    """
    Calculate Herfindahl-Hirschman Index (HHI) and normalized concentration risk R_c.

    Formulas:
        HHI = sum(w_i^2)
        R_c = clip((HHI - 1/n) / (1 - 1/n), 0, 1)   for n >= 2
        R_c = 1.0                                     for n == 1 (complete concentration)
    """
    if isinstance(weights, dict):
        raw_vals = [float(v) for v in weights.values() if v is not None]
    else:
        raw_vals = [float(v) for v in weights if v is not None]

    # Filter out non-positive weights for concentration calculation
    pos_vals = [v for v in raw_vals if v > 0.0 and math.isfinite(v)]
    n = len(pos_vals)

    if n == 0:
        return ConcentrationResult(
            asset_count=0,
            unavailable_reason="Portfolio has no positive-value holdings.",
        )

    total_w = sum(pos_vals)
    if total_w <= 0.0:
        return ConcentrationResult(
            asset_count=0,
            unavailable_reason="Portfolio weights sum to zero.",
        )

    # Normalize weights defensively in case of tiny floating-point drift
    w_norm = [v / total_w for v in pos_vals]
    hhi = sum(w * w for w in w_norm)
    largest_w = float(max(w_norm))

    if n == 1:
        return ConcentrationResult(
            hhi=1.0,
            normalized_concentration=1.0,
            asset_count=1,
            largest_weight=1.0,
            unavailable_reason=None,
        )

    min_hhi = 1.0 / n
    r_c = (hhi - min_hhi) / (1.0 - min_hhi)
    r_c = float(max(0.0, min(1.0, r_c)))

    return ConcentrationResult(
        hhi=float(hhi),
        normalized_concentration=r_c,
        asset_count=n,
        largest_weight=largest_w,
        unavailable_reason=None,
    )


def calculate_correlation_risk(
    aligned_returns: pd.DataFrame,
    weights: dict[str, float],
    window: int = DEFAULT_VOLATILITY_WINDOW,
) -> CorrelationResult:
    """
    Calculate allocation-weighted average pairwise Pearson correlation C_p and R_corr.

    Formulas:
        C_p = sum_{i<j}(w_i * w_j * rho_ij) / sum_{i<j}(w_i * w_j)
        R_corr = clip((C_p + 1) / 2, 0, 1)

    Handles single-asset portfolios, insufficient observations, and constant-return
    series by reporting correlation as unavailable (never substituting zero).
    """
    active_coins = [cid for cid, w in weights.items() if w > 0.0]
    if len(active_coins) < 2:
        return CorrelationResult(
            unavailable_reason=(
                "Correlation risk requires at least two positive-value assets in the portfolio."
            )
        )

    missing_coins = [cid for cid in active_coins if cid not in aligned_returns.columns]
    if missing_coins or aligned_returns.empty:
        return CorrelationResult(
            unavailable_reason=(
                f"Historical return data missing for correlation calculation: "
                f"{', '.join(missing_coins) if missing_coins else 'no aligned observations'}."
            )
        )

    returns_sub = aligned_returns[active_coins].dropna(how="any")
    n_obs = len(returns_sub)
    if n_obs < window:
        return CorrelationResult(
            observation_count=n_obs,
            window_start_date=str(returns_sub.index[0]) if n_obs > 0 else None,
            window_end_date=str(returns_sub.index[-1]) if n_obs > 0 else None,
            unavailable_reason=(
                f"Insufficient aligned daily return observations for correlation window "
                f"(available: {n_obs}, required: {window})."
            ),
        )

    latest_window = returns_sub.iloc[-window:]

    # Check for constant-return series (zero variance makes Pearson correlation undefined)
    constant_assets = []
    for cid in active_coins:
        std_val = float(latest_window[cid].std(ddof=1))
        if not math.isfinite(std_val) or std_val <= ZERO_RANGE_TOLERANCE:
            constant_assets.append(cid)

    if constant_assets:
        return CorrelationResult(
            observation_count=len(latest_window),
            window_start_date=str(latest_window.index[0]),
            window_end_date=str(latest_window.index[-1]),
            unavailable_reason=(
                "Constant-return series detected for asset(s): "
                f"{', '.join(constant_assets)}. Pearson correlation is undefined."
            ),
        )

    corr_df = latest_window.corr(method="pearson")

    numerator = 0.0
    denominator = 0.0
    pairwise_list: list[dict[str, Any]] = []
    corr_matrix_dict: dict[str, dict[str, float]] = {}

    for cid in active_coins:
        corr_matrix_dict[cid] = {
            other: float(corr_df.loc[cid, other])
            for other in active_coins
        }

    for i in range(len(active_coins)):
        for j in range(i + 1, len(active_coins)):
            ci = active_coins[i]
            cj = active_coins[j]
            rho = float(corr_df.loc[ci, cj])
            if not math.isfinite(rho):
                return CorrelationResult(
                    observation_count=len(latest_window),
                    window_start_date=str(latest_window.index[0]),
                    window_end_date=str(latest_window.index[-1]),
                    unavailable_reason=f"Undefined Pearson correlation between {ci} and {cj}.",
                )
            pair_weight = float(weights[ci]) * float(weights[cj])
            numerator += pair_weight * rho
            denominator += pair_weight
            pairwise_list.append(
                {
                    "asset_a": ci,
                    "asset_b": cj,
                    "correlation": rho,
                    "pair_weight": pair_weight,
                }
            )

    if denominator <= 0.0:
        return CorrelationResult(
            observation_count=len(latest_window),
            window_start_date=str(latest_window.index[0]),
            window_end_date=str(latest_window.index[-1]),
            unavailable_reason="Pairwise allocation weights sum to zero.",
        )

    c_p = numerator / denominator
    c_p = float(max(-1.0, min(1.0, c_p)))
    r_corr = float(max(0.0, min(1.0, (c_p + 1.0) / 2.0)))

    win_start = str(latest_window.index[0])
    win_end = str(latest_window.index[-1])
    total_active_w = sum(float(weights[cid]) for cid in active_coins)
    norm_w_map = {cid: float(weights[cid]) / total_active_w for cid in active_coins}
    dominant_id = max(norm_w_map, key=norm_w_map.get)
    dominant_w = float(norm_w_map[dominant_id])

    near_single_warning: str | None = None
    if dominant_w >= NEAR_SINGLE_ASSET_THRESHOLD:
        near_single_warning = (
            f"Near-single-asset portfolio: '{dominant_id}' accounts for {dominant_w * 100:.2f}% of "
            f"value (total pairwise weight Σw_i·w_j = {denominator:.6f}). Because C_p divides out "
            "the pairwise weight denominator, correlation risk receives full formula weight even "
            "though secondary assets provide minimal practical diversification impact."
        )

    return CorrelationResult(
        weighted_correlation=c_p,
        normalized_correlation=r_corr,
        correlation_matrix=corr_matrix_dict,
        pairwise_correlations=pairwise_list,
        total_pairwise_weight=float(denominator),
        dominant_asset_id=dominant_id,
        dominant_asset_weight=dominant_w,
        near_single_asset_warning=near_single_warning,
        observation_count=len(latest_window),
        window_start_date=win_start,
        window_end_date=win_end,
        calendar_span_days=_calendar_span_days(win_start, win_end),
        unavailable_reason=None,
    )


def build_historical_factor_dataset(
    aligned_prices: pd.DataFrame,
    aligned_returns: pd.DataFrame,
    quantities: dict[str, float],
    fixed_weights: dict[str, float],
    ref_min: float | None,
    ref_max: float | None,
    window: int = DEFAULT_VOLATILITY_WINDOW,
    lookback_days: int = DEFAULT_REFERENCE_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Build a portfolio-specific historical background dataset of normalized risk factors
    for dynamic SHAP explainability.

    For each historical rolling window date ``t`` within ``lookback_days``:
      - ``volatility`` (x1_t): Rolling portfolio volatility normalized against ``[ref_min, ref_max]``.
      - ``concentration`` (x2_t): Drift-adjusted concentration risk using current quantities
        valued at historical prices ``P_i(t)``.
      - ``correlation`` (x3_t): Rolling allocation-weighted pairwise correlation normalized to [0, 1].

    Rows with undefined factors are dropped rather than imputed with fabricated zeros.
    """
    active_coins = [cid for cid, w in fixed_weights.items() if w > 0.0 and cid in aligned_returns.columns]
    if not active_coins or aligned_returns.empty or len(aligned_returns) < window:
        return pd.DataFrame()

    returns_sub = aligned_returns[active_coins].dropna(how="any")
    if len(returns_sub) < window:
        return pd.DataFrame()

    end_dt = datetime.date.fromisoformat(str(returns_sub.index[-1]))
    cutoff_str = (end_dt - datetime.timedelta(days=lookback_days)).isoformat()

    w_raw = np.array([fixed_weights[cid] for cid in active_coins], dtype=float)
    w_vec = w_raw / float(np.sum(w_raw))

    rows: list[dict[str, Any]] = []
    for end_idx in range(window - 1, len(returns_sub)):
        obs_date = str(returns_sub.index[end_idx])
        if obs_date < cutoff_str:
            continue
        win_df = returns_sub.iloc[end_idx - window + 1 : end_idx + 1]

        # Volatility feature x1_t
        sigma_t = _portfolio_vol_from_window(win_df, w_vec)
        rv_t, _ = normalize_volatility(sigma_t, ref_min, ref_max)

        # Drift-adjusted weights at date t using current quantities and historical prices
        hist_weights: dict[str, float] = {}
        if obs_date in aligned_prices.index:
            vals_t = {
                cid: float(quantities.get(cid, 0.0)) * float(aligned_prices.loc[obs_date, cid])
                for cid in active_coins
                if cid in aligned_prices.columns
            }
            tot_t = sum(vals_t.values())
            if tot_t > 0.0:
                hist_weights = {cid: v / tot_t for cid, v in vals_t.items()}
        if not hist_weights:
            hist_weights = {cid: float(fixed_weights[cid]) for cid in active_coins}

        # Concentration feature x2_t
        conc_t = calculate_concentration_risk(hist_weights)
        rc_t = conc_t.normalized_concentration

        # Correlation feature x3_t
        rcorr_t: float | None = None
        if len(active_coins) >= 2:
            # Fast Pearson calculation on window
            stds = win_df.std(ddof=1)
            if (stds > ZERO_RANGE_TOLERANCE).all() and np.isfinite(stds.to_numpy()).all():
                corr_mat = win_df.corr(method="pearson")
                num = 0.0
                den = 0.0
                valid_corr = True
                for i in range(len(active_coins)):
                    for j in range(i + 1, len(active_coins)):
                        ci, cj = active_coins[i], active_coins[j]
                        rho = float(corr_mat.loc[ci, cj])
                        if not math.isfinite(rho):
                            valid_corr = False
                            break
                        pw = hist_weights[ci] * hist_weights[cj]
                        num += pw * rho
                        den += pw
                    if not valid_corr:
                        break
                if valid_corr and den > 0.0:
                    cp_t = max(-1.0, min(1.0, num / den))
                    rcorr_t = float(max(0.0, min(1.0, (cp_t + 1.0) / 2.0)))

        row: dict[str, Any] = {
            "date": obs_date,
            "volatility": rv_t,
            "concentration": rc_t,
            "correlation": rcorr_t,
        }
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
