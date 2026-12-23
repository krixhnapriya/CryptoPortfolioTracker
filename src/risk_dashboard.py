"""Streamlit dashboard for Dynamic Portfolio Risk Score & SHAP Explainability.

Follows the existing application's visual conventions and uses ``width="stretch"``
for Streamlit component compatibility.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database import get_holdings, get_risk_assessments, get_stored_date_range
from src.risk_features import (
    DEFAULT_REFERENCE_LOOKBACK_DAYS,
    DEFAULT_VOLATILITY_WINDOW,
    NORM_METHOD_MINMAX,
    NORM_METHOD_P5_P95,
    NORMALIZATION_LABELS,
    NORMALIZATION_VERSIONS,
)
from src.risk_insights import compare_assessments
from src.risk_scoring import (
    FACTOR_LABELS,
    FACTOR_ORDER,
    RISK_CATEGORY_DISCLAIMER,
)
from src.risk_service import run_portfolio_risk_assessment, sync_portfolio_historical_data
from src.risk_shap import (
    BACKGROUND_REFRESH_POLICY,
    SCIENTIFIC_DISCLAIMER,
    compute_global_shap_metadata,
    compute_global_shap_summary,
)


def _format_inr(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"₹{value:,.2f}"


def _category_color(category: str) -> str:
    return {
        "Low Risk": "#2ca02c",
        "Medium Risk": "#ffbf00",
        "High Risk": "#ff7f0e",
        "Very High Risk": "#d62728",
        "Unavailable": "#7f7f7f",
    }.get(category, "#7f7f7f")


def _build_risk_gauge(score: float | None, category: str) -> go.Figure:
    """Create a 0–100 Plotly gauge chart with project-defined risk bands."""
    value = 0.0 if score is None else float(score)
    bar_color = _category_color(category)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={
                "suffix": " / 100" if score is not None else "",
                "valueformat": ".1f" if score is not None else "",
                "font": {"size": 34},
            },
            title={
                "text": f"<b>{category}</b>" if score is not None else "<b>Score Unavailable</b>",
                "font": {"size": 18, "color": bar_color},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickvals": [0, 30, 60, 80, 100]},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#d0d7de",
                "steps": [
                    {"range": [0, 30], "color": "rgba(44, 160, 44, 0.22)"},
                    {"range": [30, 60], "color": "rgba(255, 191, 0, 0.22)"},
                    {"range": [60, 80], "color": "rgba(255, 127, 14, 0.22)"},
                    {"range": [80, 100], "color": "rgba(214, 39, 40, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": value,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def _build_shap_waterfall(
    baseline: float,
    shap_values: dict[str, float],
    final_score: float,
) -> go.Figure:
    """Create a Plotly waterfall chart explaining baseline -> SHAP contributions -> final score."""
    ordered_keys = [f for f in FACTOR_ORDER if f in shap_values]
    x_labels = ["Historical Baseline"] + [FACTOR_LABELS.get(k, k) for k in ordered_keys] + ["Current Risk Score"]
    measures = ["absolute"] + ["relative"] * len(ordered_keys) + ["total"]
    y_vals = [float(baseline)] + [float(shap_values[k]) for k in ordered_keys] + [float(final_score)]
    text_vals = (
        [f"{baseline:.2f}"]
        + [f"{shap_values[k]:+.2f}" for k in ordered_keys]
        + [f"{final_score:.2f}"]
    )

    fig = go.Figure(
        go.Waterfall(
            name="SHAP Attribution",
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=text_vals,
            textposition="outside",
            connector={"line": {"color": "#8c959f", "width": 1.2, "dash": "dot"}},
            increasing={"marker": {"color": "#d62728"}},
            decreasing={"marker": {"color": "#2ca02c"}},
            totals={"marker": {"color": "#1f77b4"}},
            hovertemplate="<b>%{x}</b><br>Contribution / Value: %{y:.2f} pts<extra></extra>",
        )
    )
    upper_bound = max(105.0, max(y_vals) + 12.0, final_score + 12.0)
    lower_bound = min(0.0, min(y_vals) - 8.0)
    fig.update_layout(
        title="Dynamic SHAP Waterfall Explanation (Baseline → Current Score)",
        yaxis_title="Risk Score Points (0–100)",
        yaxis=dict(range=[lower_bound, upper_bound]),
        margin=dict(l=40, r=30, t=50, b=40),
        showlegend=False,
        height=370,
    )
    return fig


def _build_shap_bar_chart(shap_values: dict[str, float]) -> go.Figure:
    """Create a horizontal bar chart of positive and negative SHAP contributions."""
    rows = [
        {"Factor": FACTOR_LABELS.get(k, k), "SHAP Value": float(v)}
        for k, v in shap_values.items()
    ]
    df = pd.DataFrame(rows).sort_values(by="SHAP Value", key=abs, ascending=True)
    colors = ["#d62728" if v >= 0 else "#2ca02c" for v in df["SHAP Value"]]

    fig = go.Figure(
        go.Bar(
            x=df["SHAP Value"],
            y=df["Factor"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f} pts" for v in df["SHAP Value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.3f} pts<extra></extra>",
        )
    )
    max_abs = max(1.0, float(df["SHAP Value"].abs().max()) * 1.35)
    fig.add_vline(x=0, line_color="#4b5563", line_dash="dash")
    fig.update_layout(
        title="SHAP Feature Contributions (pts vs. Baseline)",
        xaxis_title="Impact on Risk Score (Red = Increases Risk, Green = Reduces Risk)",
        xaxis=dict(range=[-max_abs, max_abs]),
        margin=dict(l=20, r=30, t=50, b=40),
        height=320,
    )
    return fig


def _render_risk_sidebar() -> tuple[bool, bool, bool, str, bool]:
    """Render sidebar controls for the Risk Score & SHAP module."""
    st.sidebar.header("🛡️ Risk Analysis Controls")

    holdings = get_holdings()
    if holdings:
        st.sidebar.caption("**Local Historical Data Status:**")
        for h in holdings:
            min_d, max_d, cnt = get_stored_date_range(h["coin_id"])
            if cnt > 0:
                st.sidebar.caption(f"- **{h['symbol']}**: {cnt} days ({min_d} → {max_d})")
            else:
                st.sidebar.caption(f"- **{h['symbol']}**: No local data")

    norm_options = {
        NORMALIZATION_LABELS[NORM_METHOD_MINMAX]: NORM_METHOD_MINMAX,
        NORMALIZATION_LABELS[NORM_METHOD_P5_P95]: NORM_METHOD_P5_P95,
    }
    selected_norm_label = st.sidebar.selectbox(
        "Volatility Normalization",
        options=list(norm_options.keys()),
        index=0,
        help=(
            "Historical Min–Max normalizes σₚ against observed min/max. "
            "Robust Percentile (P5–P95) resists distortion from extreme historical spikes. "
            "Each snapshot stores the exact method and version used."
        ),
    )
    norm_method = norm_options[selected_norm_label]

    allow_reweighting = st.sidebar.checkbox(
        "Reweight Available Factors",
        value=True,
        help=(
            "When enabled, if a factor (e.g., correlation for a 1-asset portfolio) is unavailable, "
            "remaining valid factors are proportionally reweighted to sum to 1.0 (never replaced with zero). "
            "Disable for strict mode (score unavailable if any factor is missing)."
        ),
    )

    auto_sync_stale = st.sidebar.checkbox(
        "Auto-sync Stale History on Refresh",
        value=True,
        help=(
            "When clicking Refresh Risk Assessment, automatically fetch updated historical daily prices "
            "from CoinGecko only for assets whose local SQLite history is more than 2 days old."
        ),
    )

    refresh_clicked = st.sidebar.button(
        "🔄 Refresh Risk Assessment",
        type="primary",
        width="stretch",
        help="Re-fetch current market prices (and stale history if enabled), recalculate risk metrics & SHAP values, and update snapshot history.",
    )

    sync_clicked = st.sidebar.button(
        "📥 Sync 365-Day History for Holdings",
        width="stretch",
        help="Download up to 365 days of daily INR prices from CoinGecko for all held assets into SQLite.",
    )

    return refresh_clicked, sync_clicked, allow_reweighting, norm_method, auto_sync_stale


def render_risk_dashboard():
    """Main Streamlit dashboard for Dynamic Portfolio Risk Score & SHAP Explainability."""
    st.title("🛡️ Dynamic Portfolio Risk Score & SHAP Explainability")
    st.caption(
        "Volatility (30-Obs Covariance), Concentration (HHI), Correlation Risk, "
        "Dynamic Model-Agnostic SHAP Attribution & Immutable Risk History"
    )

    refresh_clicked, sync_clicked, allow_reweighting, norm_method, auto_sync_stale = _render_risk_sidebar()
    holdings = get_holdings()

    if sync_clicked:
        if not holdings:
            st.warning("Your portfolio has no holdings to sync. Add assets in Module 1 first.")
        else:
            coin_ids = [h["coin_id"] for h in holdings]
            with st.spinner(f"Syncing up to {DEFAULT_REFERENCE_LOOKBACK_DAYS} days of history from CoinGecko..."):
                sync_res = sync_portfolio_historical_data(
                    coin_ids=coin_ids,
                    days=DEFAULT_REFERENCE_LOOKBACK_DAYS,
                )
            for cid, count in sync_res["synced"].items():
                st.success(f"Synced **{count}** daily observations for `{cid}` into SQLite.")
            for cid, err in sync_res["errors"].items():
                st.error(f"Failed to sync `{cid}`: {err}")
            st.session_state["risk_last_assessment"] = run_portfolio_risk_assessment(
                force_refresh_prices=False,
                auto_sync_stale_history=False,
                allow_reweighting=allow_reweighting,
                normalization_method=norm_method,
                save_snapshot=True,
                force_new_snapshot=False,
            )

    if not holdings:
        st.info(
            "👋 Your portfolio is currently empty. Switch to **Module 1 (Portfolio Tracker)** "
            "to add cryptocurrency holdings, and sync historical price data via Module 2 "
            "or the sidebar button above."
        )
        return

    # Run assessment on first load, explicit refresh, policy change, or normalization change
    cached_state = st.session_state.get("risk_last_assessment")
    norm_changed = (
        cached_state is not None
        and cached_state.get("normalization_method", NORM_METHOD_MINMAX) != norm_method
    )
    policy_changed = (
        cached_state is not None
        and (
            (allow_reweighting and cached_state.get("reweighting_policy") == "strict_all_factors_required")
            or (
                not allow_reweighting
                and cached_state.get("reweighting_policy") != "strict_all_factors_required"
                and (
                    cached_state.get("normalized_volatility") is None
                    or cached_state.get("normalized_concentration") is None
                    or cached_state.get("normalized_correlation") is None
                )
            )
        )
    )

    if refresh_clicked or cached_state is None or policy_changed or norm_changed:
        with st.spinner("Computing portfolio risk metrics & dynamic SHAP explanation..."):
            assessment = run_portfolio_risk_assessment(
                force_refresh_prices=refresh_clicked,
                auto_sync_stale_history=(refresh_clicked and auto_sync_stale),
                allow_reweighting=allow_reweighting,
                normalization_method=norm_method,
                save_snapshot=True,
                force_new_snapshot=False,
            )
            st.session_state["risk_last_assessment"] = assessment
    else:
        assessment = cached_state

    # Status banners
    if assessment.get("saved_new_snapshot"):
        st.success(
            f"✅ Saved new immutable risk assessment snapshot **#{assessment.get('id')}** "
            "with freshly computed SHAP explanation."
        )
    elif assessment.get("reused_unchanged") and refresh_clicked:
        st.info(
            f"ℹ️ Holdings and relevant market observations have not changed since assessment "
            f"**#{assessment.get('id')}** — reusing existing snapshot record (no duplicate saved)."
        )

    for warn in assessment.get("warnings") or []:
        st.warning(f"⚠️ {warn}")

    runtime = assessment.get("runtime") or {}
    vol_res = runtime.get("vol_result")
    conc_res = runtime.get("conc_result")
    corr_res = runtime.get("corr_result")
    score_res = runtime.get("score_result")
    shap_res = runtime.get("shap_result")
    notes = assessment.get("notes") or {}

    # =========================================================================
    # A. OVERALL RISK OVERVIEW
    # =========================================================================
    st.subheader("A. Overall Portfolio Risk Overview")
    ov_gauge, ov_metrics = st.columns([1.15, 1.35])

    with ov_gauge:
        fig_gauge = _build_risk_gauge(
            score=assessment.get("risk_score"),
            category=assessment.get("risk_category", "Unavailable"),
        )
        st.plotly_chart(fig_gauge, width="stretch")

    with ov_metrics:
        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                label="Total Portfolio Value",
                value=_format_inr(assessment.get("portfolio_value_inr")),
            )
            st.metric(
                label="Risk Category",
                value=assessment.get("risk_category", "Unavailable"),
            )
        with m2:
            obs_count = assessment.get("observation_count", 0)
            obs_start = assessment.get("observation_window_start") or "N/A"
            obs_end = assessment.get("observation_window_end") or "N/A"
            span_days = notes.get("return_calendar_span_days", 0)
            gap_count = len(notes.get("window_gaps") or [])
            obs_help = (
                f"Aligned daily return observations used: {obs_start} to {obs_end} "
                f"({obs_count} return obs spanning {span_days} calendar days, {gap_count} gap(s))."
            )
            st.metric(
                label="Aligned Return Observations",
                value=f"{obs_count} obs",
                delta=(f"Span: {span_days} cal. days" if span_days and span_days != obs_count else None),
                delta_color="off",
                help=obs_help,
            )
            st.metric(
                label="Snapshot ID / Version",
                value=(
                    f"#{assessment.get('id')} (v{assessment.get('calculation_version')})"
                    if assessment.get("id") is not None
                    else f"Unsaved (v{assessment.get('calculation_version')})"
                ),
            )

        # Separate Freshness Indicators (Live Prices vs Historical Observations)
        price_fresh = notes.get("price_freshness") or assessment.get("data_freshness", "Unknown")
        hist_fresh = notes.get("history_freshness") or f"Through {obs_end}"
        fr1, fr2 = st.columns(2)
        with fr1:
            st.caption(f"**Live Price Freshness:** `{price_fresh}`")
        with fr2:
            st.caption(f"**Historical Data Freshness:** `{hist_fresh}`")

        active_norm_method = assessment.get("normalization_method", NORM_METHOD_MINMAX)
        active_norm_label = NORMALIZATION_LABELS.get(active_norm_method, active_norm_method)
        active_norm_ver = assessment.get("normalization_version", NORMALIZATION_VERSIONS.get(active_norm_method, "norm-v1.0"))
        price_win_s = notes.get("price_window_start") or "N/A"
        price_win_e = notes.get("price_window_end") or "N/A"
        assets_n = notes.get("assets_included_count", len(assessment.get("allocation") or []))
        dropped_n = notes.get("dropped_price_dates_count", 0)

        st.markdown(
            f"**Assessment Timestamp (UTC):** `{assessment.get('assessment_timestamp', 'N/A')}`  \n"
            f"**Price Window (Aligned):** `{price_win_s}` to `{price_win_e}` "
            f"({notes.get('aligned_price_count', 0)} dates across {assets_n} assets; {dropped_n} unaligned dates dropped)  \n"
            f"**Return Window Used:** `{obs_start}` to `{obs_end}` "
            f"({obs_count} return obs spanning {span_days} calendar days"
            f"{f', {gap_count} gap(s)' if gap_count else ''})  \n"
            f"**Normalization:** `{active_norm_label}` (`{active_norm_ver}`)  \n"
            f"**Active Formula:** `{notes.get('formula_display', 'Unavailable')}`"
        )
        st.caption(f"📌 {RISK_CATEGORY_DISCLAIMER}")

    st.markdown("---")

    # =========================================================================
    # B. RISK FACTOR CARDS
    # =========================================================================
    st.subheader("B. Risk Factor Breakdown")
    fc1, fc2, fc3 = st.columns(3)
    active_weights = assessment.get("factor_weights") or {}

    with fc1:
        norm_v = assessment.get("normalized_volatility")
        raw_v = assessment.get("portfolio_volatility")
        ann_v = notes.get("annualized_volatility")
        norm_lbl = NORMALIZATION_LABELS.get(assessment.get("normalization_method", NORM_METHOD_MINMAX), "Min–Max")
        st.markdown("#### 📉 Volatility Risk (`R_v`)")
        st.metric(
            label="Normalized Score (0–1)",
            value=f"{norm_v:.4f}" if norm_v is not None else "Unavailable",
            delta=f"Weight: {active_weights.get('volatility', 0.0) * 100:.1f}%" if "volatility" in active_weights else "Excluded",
            delta_color="off",
        )
        if raw_v is not None:
            st.caption(
                f"Daily σₚ: **{raw_v * 100:.3f}%/day** | Annualized (×√365): **{ann_v * 100:.2f}%/yr**"
                if ann_v is not None
                else f"Daily σₚ: **{raw_v * 100:.3f}%/day**"
            )
        if assessment.get("volatility_ref_min") is not None and assessment.get("volatility_ref_max") is not None:
            st.caption(
                f"{norm_lbl} ref ({assessment.get('volatility_ref_count', 0)} windows): "
                f"`{assessment['volatility_ref_min'] * 100:.3f}%` to `{assessment['volatility_ref_max'] * 100:.3f}%`/day"
            )
        if notes.get("raw_ref_min") is not None and notes.get("ref_p5") is not None:
            st.caption(
                f"Full dist — Min `{notes['raw_ref_min'] * 100:.2f}%`, P5 `{notes['ref_p5'] * 100:.2f}%`, "
                f"P95 `{notes['ref_p95'] * 100:.2f}%`, Max `{notes['raw_ref_max'] * 100:.2f}%`/day"
            )
        if notes.get("volatility_unavailable_reason"):
            st.warning(notes["volatility_unavailable_reason"])
        else:
            st.caption("Covariance matrix wᵀΣw on aligned daily returns; normalized strictly in daily-return units.")

    with fc2:
        norm_c = assessment.get("normalized_concentration")
        raw_hhi = assessment.get("concentration_hhi")
        conc_n = notes.get("concentration_asset_count", len(assessment.get("allocation") or []))
        st.markdown("#### 🎯 Concentration Risk (`R_c`)")
        st.metric(
            label="Normalized Score (0–1)",
            value=f"{norm_c:.4f}" if norm_c is not None else "Unavailable",
            delta=f"Weight: {active_weights.get('concentration', 0.0) * 100:.1f}%" if "concentration" in active_weights else "Excluded",
            delta_color="off",
        )
        if raw_hhi is not None:
            st.caption(f"HHI (∑wᵢ², n={conc_n}): **{raw_hhi:.4f}**")
        if notes.get("concentration_unavailable_reason"):
            st.warning(notes["concentration_unavailable_reason"])
        else:
            st.caption("0 = evenly split across n included assets; 1 = complete single-asset concentration.")

    with fc3:
        norm_corr = assessment.get("normalized_correlation")
        raw_corr = assessment.get("weighted_correlation")
        tot_pw = notes.get("total_pairwise_weight")
        st.markdown("#### 🔗 Correlation Risk (`R_corr`)")
        st.metric(
            label="Normalized Score (0–1)",
            value=f"{norm_corr:.4f}" if norm_corr is not None else "Unavailable",
            delta=f"Weight: {active_weights.get('correlation', 0.0) * 100:.1f}%" if "correlation" in active_weights else "Excluded",
            delta_color="off",
        )
        if raw_corr is not None:
            pw_str = f" | ∑wᵢwⱼ={tot_pw:.5f}" if tot_pw is not None else ""
            st.caption(f"Weighted pairwise ρ (Cₚ): **{raw_corr:+.4f}**{pw_str}")
        if notes.get("near_single_asset_warning"):
            st.warning(f"⚠️ {notes['near_single_asset_warning']}")
        if notes.get("correlation_unavailable_reason"):
            st.warning(notes["correlation_unavailable_reason"])
        else:
            st.caption("Measures asset co-movement; higher values mean lower diversification benefit.")

    if notes.get("score_note"):
        st.info(f"ℹ️ **Scoring Policy:** {notes['score_note']}")

    st.markdown("---")

    # =========================================================================
    # C. PORTFOLIO ALLOCATION & CORRELATION HEATMAP
    # =========================================================================
    st.subheader("C. Portfolio Allocation & Asset Co-Movement")
    alloc_col_left, alloc_col_right = st.columns([1.05, 1.05])
    allocation = assessment.get("allocation") or []

    with alloc_col_left:
        if allocation and assessment.get("portfolio_value_inr", 0.0) > 0:
            alloc_df = pd.DataFrame(allocation)
            fig_pie = px.pie(
                alloc_df,
                names="name",
                values="value_inr",
                hole=0.45,
                hover_data=["symbol", "allocation_pct"],
                color_discrete_sequence=px.colors.qualitative.Plotly,
            )
            fig_pie.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Value: ₹%{value:,.2f}<br>Weight: %{percent:.2%}<extra></extra>",
            )
            fig_pie.update_layout(
                margin=dict(t=20, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
                height=310,
            )
            st.plotly_chart(fig_pie, width="stretch")

            table_df = alloc_df[["name", "symbol", "quantity", "price_inr", "value_inr", "allocation_pct"]].copy()
            table_df.columns = ["Cryptocurrency", "Symbol", "Quantity", "Price (INR)", "Value (INR)", "Weight (%)"]
            table_df["Quantity"] = table_df["Quantity"].apply(lambda q: f"{q:g}")
            table_df["Price (INR)"] = table_df["Price (INR)"].apply(_format_inr)
            table_df["Value (INR)"] = table_df["Value (INR)"].apply(_format_inr)
            table_df["Weight (%)"] = table_df["Weight (%)"].apply(lambda w: f"{w:.2f}%")
            st.dataframe(table_df, width="stretch", hide_index=True)

            w_sum = notes.get("weights_sum", 0.0)
            valid_badge = "✅ Valid" if notes.get("weights_valid") else "⚠️ Check"
            st.caption(f"Weight sum validation: `∑w_i = {w_sum:.6f}` ({valid_badge})")
        else:
            st.info("No positive-value asset allocations available to chart.")

    with alloc_col_right:
        corr_matrix = corr_res.correlation_matrix if corr_res else {}
        if corr_matrix and len(corr_matrix) >= 2:
            symbol_lookup = {a["coin_id"]: a["symbol"] for a in allocation}
            corr_df = pd.DataFrame(corr_matrix)
            labels = [symbol_lookup.get(c, c.upper()) for c in corr_df.columns]
            fig_corr = px.imshow(
                corr_df.to_numpy(dtype=float),
                x=labels,
                y=labels,
                zmin=-1,
                zmax=1,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                title=f"Pairwise Daily Return Correlation ({DEFAULT_VOLATILITY_WINDOW}-Day Window)",
            )
            fig_corr.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_corr, width="stretch")
        else:
            st.info(
                "Pairwise correlation heatmap is unavailable. "
                f"{notes.get('correlation_unavailable_reason') or 'Requires at least 2 assets with sufficient aligned daily returns.'}"
            )

        if vol_res and vol_res.asset_volatilities:
            symbol_lookup = {a["coin_id"]: a["symbol"] for a in allocation}
            vol_rows = [
                {
                    "Asset": symbol_lookup.get(cid, cid.upper()),
                    "30-Day Daily Std Dev (%)": f"{v * 100:.2f}%",
                }
                for cid, v in vol_res.asset_volatilities.items()
            ]
            st.caption("**Individual Asset Rolling Volatility (30-Day)**")
            st.dataframe(pd.DataFrame(vol_rows), width="stretch", hide_index=True)

    st.markdown("---")

    # =========================================================================
    # D. EXPLAINABLE RISK ANALYSIS (DYNAMIC SHAP)
    # =========================================================================
    st.subheader("D. Explainable Risk Analysis (Dynamic SHAP)")

    if shap_res and shap_res.is_available:
        st.info(
            f"🔬 **Scientific Transparency:** {SCIENTIFIC_DISCLAIMER}\n\n"
            "- **Portfolio Risk Score:** Actual output of the weighted scoring formula `f(x)` (SHAP does *not* compute an independent score).\n"
            "- **Historical SHAP Baseline:** Expected score `E[f(X)]` across the selected historical background distribution.\n"
            "- **Difference from Baseline:** `Current Score − Historical Baseline`.\n"
            "- **SHAP Contributions (`φᵢ`):** Relative shifts from baseline summing to `Current Score − Baseline`.\n"
            "- **Exact Formula Contributions:** Absolute weighted terms `100 × wᵢ × xᵢ` summing directly to `Current Score`."
        )

        sm1, sm2, sm3, sm4 = st.columns(4)
        with sm1:
            st.metric("Historical SHAP Baseline", f"{shap_res.baseline_score:.2f} / 100")
        with sm2:
            delta_vs_base = shap_res.predicted_score - shap_res.baseline_score
            st.metric(
                "Portfolio Risk Score (f(x))",
                f"{shap_res.predicted_score:.2f} / 100",
                delta=f"{delta_vs_base:+.2f} vs baseline",
                delta_color="inverse",
            )
        with sm3:
            bg_status_map = {
                "initial": "Initial",
                "refreshed": "Refreshed",
                "reused_unchanged": "Reused (Fixed)",
            }
            bg_status_label = bg_status_map.get(shap_res.background_status, shap_res.background_status)
            st.metric(
                "Background Samples",
                f"{shap_res.background_size}",
                delta=f"Status: {bg_status_label}",
                delta_color="off",
                help=f"Date span: {shap_res.background_start_date} to {shap_res.background_end_date}. {BACKGROUND_REFRESH_POLICY}",
            )
        with sm4:
            rec_label = "All Valid" if shap_res.is_reconciled else "Check Drift"
            st.metric(
                "SHAP Validation",
                rec_label,
                delta=f"Max feat err: {shap_res.max_exact_diff:.2e}",
                delta_color="off",
            )

        st.caption(
            f"Explainer: `{shap_res.explainer_type}` | Background Version: `{shap_res.background_version}` "
            f"| Status: `{shap_res.background_status}` | Window: `{shap_res.background_start_date}` to `{shap_res.background_end_date}`"
        )

        # Waterfall & Bar charts
        ch1, ch2 = st.columns([1.2, 1.0])
        with ch1:
            fig_wf = _build_shap_waterfall(
                baseline=shap_res.baseline_score,
                shap_values=shap_res.shap_values,
                final_score=shap_res.predicted_score,
            )
            st.plotly_chart(fig_wf, width="stretch")
        with ch2:
            fig_bar = _build_shap_bar_chart(shap_res.shap_values)
            st.plotly_chart(fig_bar, width="stretch")

        # Natural-language explanation
        st.markdown("##### Dynamic Explanation Summary")
        st.write(shap_res.natural_language_explanation)

        # Positive & Negative contributors side-by-side
        pc_col, nc_col = st.columns(2)
        with pc_col:
            st.markdown("##### 🔺 Positive Contributors (Push Risk Up)")
            if shap_res.positive_contributors:
                for item in shap_res.positive_contributors:
                    st.error(
                        f"**{item['label']}**: `{item['shap_value']:+.2f} pts`  \n"
                        f"Current value `{item['feature_value']:.3f}` vs baseline mean `{item['background_mean']:.3f}`"
                    )
            else:
                st.caption("No factors are currently pushing risk above the historical baseline.")
        with nc_col:
            st.markdown("##### 🔻 Negative Contributors (Pull Risk Down)")
            if shap_res.negative_contributors:
                for item in shap_res.negative_contributors:
                    st.success(
                        f"**{item['label']}**: `{item['shap_value']:+.2f} pts`  \n"
                        f"Current value `{item['feature_value']:.3f}` vs baseline mean `{item['background_mean']:.3f}`"
                    )
            else:
                st.caption("No factors are currently pulling risk below the historical baseline.")

        # Per-feature SHAP vs exact reference validation table + absolute formula contributions
        with st.expander("🔍 Per-Feature SHAP Validation & Exact Formula Contributions", expanded=True):
            abs_components = score_res.weighted_components if score_res else {}
            rec_rows = []
            for f in shap_res.feature_names:
                s_val = shap_res.shap_values[f]
                e_val = shap_res.exact_values[f]
                f_err = shap_res.per_feature_errors.get(f, abs(s_val - e_val))
                f_ok = shap_res.per_feature_valid.get(f, f_err <= 1e-2)
                rec_rows.append(
                    {
                        "Feature Name": FACTOR_LABELS.get(f, f),
                        "Current Value (xᵢ)": f"{shap_res.feature_values[f]:.4f}",
                        "Background Mean (E[xᵢ])": f"{shap_res.background_means[f]:.4f}",
                        "Weight (wᵢ)": f"{score_res.active_weights.get(f, 0.0):.4f}" if score_res else "N/A",
                        "Exact Formula Contrib (pts)": f"{abs_components.get(f, 0.0):.2f}",
                        "SHAP Contribution (pts)": f"{s_val:+.4f}",
                        "Exact Ref. Attribution (pts)": f"{e_val:+.4f}",
                        "Per-Feature Error": f"{f_err:.2e}",
                        "Validation Status": "✅ Pass" if f_ok else "⚠️ Drift",
                    }
                )
            st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)
            st.caption(
                f"**Additive Reconciliation:** Baseline (`{shap_res.baseline_score:.4f}`) + "
                f"∑SHAP (`{sum(shap_res.shap_values.values()):+.4f}`) = "
                f"`{shap_res.baseline_score + sum(shap_res.shap_values.values()):.4f}` vs Actual Score "
                f"`{shap_res.predicted_score:.4f}` (error `{shap_res.reconciliation_error:.2e}`).  \n"
                f"**Absolute Formula Sum:** ∑(100·wᵢ·xᵢ) = `{sum(abs_components.values()):.4f}`."
            )
    else:
        reason = (shap_res.unavailable_reason if shap_res else None) or notes.get("shap_unavailable_reason")
        st.warning(
            f"⚠️ Dynamic SHAP explanation is currently unavailable: {reason or 'Insufficient historical risk-factor data.'}"
        )

    # Global SHAP Summary across stored historical assessments
    all_history = get_risk_assessments(ascending=True)
    global_summary_df = compute_global_shap_summary(all_history)
    global_meta = compute_global_shap_metadata(all_history)
    st.markdown("##### Global SHAP Feature Importance (Across Stored Assessments)")
    if not global_summary_df.empty and global_meta["assessment_count"] >= 2:
        bg_ver_str = ", ".join(f"`{v}`" for v in global_meta["background_versions"][:4])
        if len(global_meta["background_versions"]) > 4:
            bg_ver_str += f" (+{len(global_meta['background_versions']) - 4} more)"
        st.caption(
            f"Aggregated across **{global_meta['assessment_count']}** stored assessments "
            f"(`{global_meta['time_start'][:19].replace('T', ' ')}` → `{global_meta['time_end'][:19].replace('T', ' ')}` UTC). "
            f"Background versions ({global_meta['unique_background_count']}): {bg_ver_str}. "
            "*Global Mean |SHAP| measures historical feature sensitivity across assessments and is distinct from the individual SHAP explanation above.*"
        )
        g1, g2 = st.columns([1.0, 1.2])
        with g1:
            fig_global = px.bar(
                global_summary_df,
                x="Mean |SHAP| (pts)",
                y="Label",
                orientation="h",
                color="Mean Signed SHAP (pts)",
                color_continuous_scale="RdYlGn_r",
                title=f"Global Mean |SHAP| (n={global_meta['assessment_count']} Assessments)",
            )
            fig_global.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=30))
            st.plotly_chart(fig_global, width="stretch")
        with g2:
            disp_g = global_summary_df.copy()
            for col in ["Mean |SHAP| (pts)", "Mean Signed SHAP (pts)", "Min SHAP (pts)", "Max SHAP (pts)"]:
                disp_g[col] = disp_g[col].apply(lambda x: f"{x:.3f}")
            st.dataframe(
                disp_g[["Label", "Assessments", "Mean |SHAP| (pts)", "Mean Signed SHAP (pts)", "Min SHAP (pts)", "Max SHAP (pts)"]],
                width="stretch",
                hide_index=True,
            )
    else:
        st.info(
            "Global SHAP feature importance requires at least 2 stored assessments with SHAP values "
            f"(currently {global_meta['assessment_count']})."
        )

    st.markdown("---")

    # =========================================================================
    # E. RISK HISTORY & COMPARISON
    # =========================================================================
    st.subheader("E. Dynamic Risk History & Assessment Comparison")

    if not all_history:
        st.info("No historical risk assessments saved yet. Click **Refresh Risk Assessment** to store one.")
    else:
        hist_rows = []
        for rec in all_history:
            hist_rows.append(
                {
                    "ID": rec["id"],
                    "Label": f"#{rec['id']} — {rec['assessment_timestamp'][:19].replace('T', ' ')} UTC",
                    "Timestamp": rec["assessment_timestamp"],
                    "Risk Score": rec["risk_score"],
                    "Category": rec["risk_category"],
                    "Portfolio Value (INR)": rec["portfolio_value_inr"],
                    "R_v (Vol)": rec["normalized_volatility"],
                    "R_c (Conc)": rec["normalized_concentration"],
                    "R_corr (Corr)": rec["normalized_correlation"],
                    "SHAP Baseline": rec["shap_baseline"],
                    "Freshness": rec["data_freshness"],
                }
            )
        hist_df = pd.DataFrame(hist_rows)

        if len(hist_df) >= 2:
            hc1, hc2 = st.columns(2)
            with hc1:
                fig_trend = go.Figure()
                fig_trend.add_hrect(y0=0, y1=30, fillcolor="rgba(44,160,44,0.08)", line_width=0)
                fig_trend.add_hrect(y0=30, y1=60, fillcolor="rgba(255,191,0,0.08)", line_width=0)
                fig_trend.add_hrect(y0=60, y1=80, fillcolor="rgba(255,127,14,0.08)", line_width=0)
                fig_trend.add_hrect(y0=80, y1=100, fillcolor="rgba(214,39,40,0.08)", line_width=0)
                fig_trend.add_trace(
                    go.Scatter(
                        x=hist_df["Label"],
                        y=hist_df["Risk Score"],
                        mode="lines+markers",
                        name="Risk Score",
                        line=dict(color="#1f77b4", width=2.5),
                        marker=dict(size=7),
                    )
                )
                fig_trend.update_layout(
                    title="Portfolio Risk Score Trend Over Assessments",
                    yaxis=dict(range=[0, 100], title="Risk Score (0–100)"),
                    xaxis_title="Assessment Snapshot",
                    height=320,
                    margin=dict(l=40, r=20, t=50, b=50),
                )
                st.plotly_chart(fig_trend, width="stretch")

            with hc2:
                fig_factors = go.Figure()
                for col_name, color, label in [
                    ("R_v (Vol)", "#d62728", "Volatility (R_v)"),
                    ("R_c (Conc)", "#9467bd", "Concentration (R_c)"),
                    ("R_corr (Corr)", "#17becf", "Correlation (R_corr)"),
                ]:
                    fig_factors.add_trace(
                        go.Scatter(
                            x=hist_df["Label"],
                            y=hist_df[col_name],
                            mode="lines+markers",
                            name=label,
                            line=dict(color=color, width=2),
                        )
                    )
                fig_factors.update_layout(
                    title="Normalized Risk Factor Trends (0–1)",
                    yaxis=dict(range=[0, 1.05], title="Normalized Factor"),
                    xaxis_title="Assessment Snapshot",
                    height=320,
                    margin=dict(l=40, r=20, t=50, b=50),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_factors, width="stretch")

            # Compare current vs previous assessment
            st.markdown("##### Compare Current vs. Previous Assessment")
            prev_options = {
                f"#{r['id']} — {r['assessment_timestamp'][:19].replace('T', ' ')} UTC (Score: {r['risk_score']:.1f})"
                if r["risk_score"] is not None
                else f"#{r['id']} — {r['assessment_timestamp'][:19].replace('T', ' ')} UTC (Unavailable)": r
                for r in reversed(all_history[:-1])
            }
            if prev_options:
                selected_prev_label = st.selectbox(
                    "Select Previous Snapshot to Compare Against Latest",
                    options=list(prev_options.keys()),
                    index=0,
                )
                previous_rec = prev_options[selected_prev_label]
                current_rec = all_history[-1]
                comp = compare_assessments(current=current_rec, previous=previous_rec)

                cm1, cm2, cm3, cm4 = st.columns(4)
                with cm1:
                    prev_s = f"{previous_rec['risk_score']:.2f}" if previous_rec["risk_score"] is not None else "N/A"
                    curr_s = f"{current_rec['risk_score']:.2f}" if current_rec["risk_score"] is not None else "N/A"
                    st.metric(
                        "Risk Score (Prev → Curr)",
                        f"{prev_s} → {curr_s}",
                        delta=f"{comp['score_delta']:+.2f} pts" if comp["score_delta"] is not None else None,
                        delta_color="inverse",
                    )
                with cm2:
                    st.metric(
                        "Category Change",
                        comp["current_category"],
                        delta=f"From {comp['previous_category']}" if comp["category_changed"] else "Unchanged",
                        delta_color="off",
                    )
                with cm3:
                    st.metric(
                        "Portfolio Value (Current)",
                        _format_inr(current_rec["portfolio_value_inr"]),
                        delta=(
                            f"{comp['portfolio_value_delta']:+,.2f} INR (prev {_format_inr(previous_rec['portfolio_value_inr'])})"
                            if comp["portfolio_value_delta"] is not None
                            else None
                        ),
                    )
                with cm4:
                    prev_b = f"{previous_rec['shap_baseline']:.2f}" if previous_rec["shap_baseline"] is not None else "N/A"
                    curr_b = f"{current_rec['shap_baseline']:.2f}" if current_rec["shap_baseline"] is not None else "N/A"
                    st.metric(
                        "SHAP Baseline (Prev → Curr)",
                        f"{prev_b} → {curr_b}",
                        delta=f"{comp['baseline_delta']:+.2f} pts" if comp["baseline_delta"] is not None else None,
                        delta_color="off",
                    )

                st.markdown("**Key Reasons for Change:**")
                for reason in comp["reasons"]:
                    st.markdown(f"- {reason}")

                # Complete raw + normalized + SHAP delta table
                def _fmt_raw(factor: str, val: float | None) -> str:
                    if val is None:
                        return "N/A"
                    return f"{val * 100:.3f}%" if factor == "volatility" else f"{val:+.4f}" if factor == "correlation" else f"{val:.4f}"

                def _fmt_raw_delta(factor: str, val: float | None) -> str:
                    if val is None:
                        return "N/A"
                    return f"{val * 100:+.3f}%" if factor == "volatility" else f"{val:+.4f}"

                fd_rows = []
                for f in FACTOR_ORDER:
                    d = comp["factor_deltas"][f]
                    fd_rows.append(
                        {
                            "Risk Factor": FACTOR_LABELS[f],
                            "Prev Raw": _fmt_raw(f, d["raw_previous"]),
                            "Curr Raw": _fmt_raw(f, d["raw_current"]),
                            "Raw Δ": _fmt_raw_delta(f, d["raw_delta"]),
                            "Prev Norm": f"{d['norm_previous']:.4f}" if d["norm_previous"] is not None else "N/A",
                            "Curr Norm": f"{d['norm_current']:.4f}" if d["norm_current"] is not None else "N/A",
                            "Norm Δ": f"{d['norm_delta']:+.4f}" if d["norm_delta"] is not None else "N/A",
                            "Prev SHAP": f"{d['shap_previous']:+.2f}" if d["shap_previous"] is not None else "N/A",
                            "Curr SHAP": f"{d['shap_current']:+.2f}" if d["shap_current"] is not None else "N/A",
                            "SHAP Δ": f"{d['shap_delta']:+.2f}" if d["shap_delta"] is not None else "N/A",
                        }
                    )
                st.dataframe(pd.DataFrame(fd_rows), width="stretch", hide_index=True)

                if comp["allocation_changes"]:
                    st.caption("**Portfolio Allocation Changes**")
                    ac_df = pd.DataFrame(comp["allocation_changes"])
                    ac_disp = ac_df[["symbol", "previous_pct", "current_pct", "pct_delta", "status"]].copy()
                    ac_disp.columns = ["Symbol", "Previous (%)", "Current (%)", "Δ (%)", "Status"]
                    for c in ["Previous (%)", "Current (%)", "Δ (%)"]:
                        ac_disp[c] = ac_disp[c].apply(lambda x: f"{x:+.2f}%" if c == "Δ (%)" else f"{x:.2f}%")
                    st.dataframe(ac_disp, width="stretch", hide_index=True)
        else:
            st.info(
                "One risk assessment snapshot is stored so far. Once holdings or market data change "
                "and you refresh, trend charts and side-by-side comparisons will appear automatically."
            )

        with st.expander("🗂️ View All Immutable Risk Assessment Snapshots", expanded=False):
            disp_hist = hist_df[
                ["ID", "Timestamp", "Risk Score", "Category", "Portfolio Value (INR)", "R_v (Vol)", "R_c (Conc)", "R_corr (Corr)", "SHAP Baseline", "Freshness"]
            ].copy()
            disp_hist["Risk Score"] = disp_hist["Risk Score"].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
            disp_hist["Portfolio Value (INR)"] = disp_hist["Portfolio Value (INR)"].apply(_format_inr)
            for c in ["R_v (Vol)", "R_c (Conc)", "R_corr (Corr)"]:
                disp_hist[c] = disp_hist[c].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A")
            disp_hist["SHAP Baseline"] = disp_hist["SHAP Baseline"].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
            st.dataframe(disp_hist, width="stretch", hide_index=True)

    st.markdown("---")

    # =========================================================================
    # F. DATA-DRIVEN RISK INSIGHTS
    # =========================================================================
    st.subheader("F. Data-Driven Risk Insights")
    st.caption(
        "Objective observations derived from calculated portfolio metrics. "
        "Does not constitute financial, investment, buy, or sell advice."
    )
    insights = assessment.get("insights") or []
    for ins in insights:
        sev = ins.get("severity", "info")
        title = ins.get("title", "")
        msg = ins.get("message", "")
        text = f"**{title}:** {msg}"
        if sev == "high":
            st.error(text)
        elif sev == "moderate":
            st.warning(text)
        elif sev == "low":
            st.success(text)
        else:
            st.info(text)

    # =========================================================================
    # G. METHODOLOGY & LIMITATIONS
    # =========================================================================
    with st.expander("📘 G. Methodology, Formulas, Dynamic SHAP & Limitations", expanded=False):
        st.markdown(
            f"""
### 1. Portfolio Allocation Weights (Reused from Module 1)
- **Asset Value:** $V_i = \\text{{Quantity}}_i \\times \\text{{Current Price}}_i$
- **Total Portfolio Value:** $V_p = \\sum_i V_i$
- **Allocation Weight:** $w_i = V_i / V_p$, validated to satisfy $\\sum_i w_i \\approx 1$

### 2. Volatility Risk ($R_v$)
- **Daily Return:** $r_{{i,t}} = (P_{{i,t}} - P_{{i,t-1}}) / P_{{i,t-1}}$ (aligned inner join across assets)
- **Covariance Portfolio Volatility (rolling {DEFAULT_VOLATILITY_WINDOW}-day window):**
  $$\\sigma_p = \\sqrt{{w^T \\Sigma w}}$$
- **Historical Normalization (up to {DEFAULT_REFERENCE_LOOKBACK_DAYS} calendar days):**
  $$R_v = \\text{{clip}}\\left(\\frac{{\\sigma_p - \\sigma_{{\\min}}}}{{\\sigma_{{\\max}} - \\sigma_{{\\min}}}}, 0, 1\\right)$$
- Reference range $(\\sigma_{{\\min}}, \\sigma_{{\\max}})$ and window count are stored with every snapshot. Zero-width ranges or insufficient observations are reported as unavailable.

### 3. Concentration Risk ($R_c$)
- **Herfindahl-Hirschman Index:** $\\text{{HHI}} = \\sum_{{i=1}}^{{n}} w_i^2$
- **Normalized Concentration:** $R_c = \\text{{clip}}\\left(\\frac{{\\text{{HHI}} - 1/n}}{{1 - 1/n}}, 0, 1\\right)$ for $n \\ge 2$, and $R_c = 1.0$ for a single-asset portfolio ($n = 1$).

### 4. Correlation Risk ($R_{{corr}}$)
- **Allocation-Weighted Pairwise Pearson Correlation ($i < j$):**
  $$C_p = \\frac{{\\sum_{{i<j}} w_i w_j \\rho_{{ij}}}}{{\\sum_{{i<j}} w_i w_j}}, \\qquad R_{{corr}} = \\text{{clip}}\\left(\\frac{{C_p + 1}}{{2}}, 0, 1\\right)$$
- Single-asset portfolios, constant-return series, and insufficient aligned observations report correlation as unavailable rather than substituting zero.

### 5. Composite Risk Score & Reweighting Policy
- **Formula:** $\\text{{RiskScore}} = 100 \\times (\\alpha R_v + \\beta R_c + \\gamma R_{{corr}})$, with default $\\alpha = \\beta = \\gamma = 1/3$.
- **Missing-Factor Policy:** Unavailable factors are **never** silently replaced with zero. When reweighting is enabled, only available valid factors are proportionally reweighted to sum to 1.0; the exact active weights are displayed and passed into SHAP. Strict mode marks the score as Unavailable if any factor is missing.
- **Categories:** `0–30` Low Risk · `>30–60` Medium Risk · `>60–80` High Risk · `>80–100` Very High Risk.
- *{RISK_CATEGORY_DISCLAIMER}*

### 6. Dynamic SHAP Explainability
- *{SCIENTIFIC_DISCLAIMER}*
- Uses model-agnostic `shap.KernelExplainer` wrapped around the **exact active scoring formula** $f(x)$ with a dynamically refreshed portfolio-specific background dataset built from historical rolling windows.
- Stores the background dataset version hash, observation span, baseline score, and individual SHAP values on every assessment snapshot.
- Cross-validated against the exact mathematical contribution decomposition: $\\text{{exact}}_k = 100 \\cdot w_k \\cdot (x_k - E[X_k])$.

### 7. Limitations
- Relative volatility normalization compares current volatility to this portfolio's own historical range (up to 365 days), not to traditional asset classes.
- CoinGecko daily price snapshots may have missing or misaligned trailing dates across coins; inner-join alignment guarantees consistent covariance/correlation estimation at the cost of dropping unaligned dates.
- Historical snapshots are immutable and use the calculation version and reference window recorded at assessment time.
            """
        )
