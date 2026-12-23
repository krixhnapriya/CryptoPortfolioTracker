"""Comprehensive unit and integration tests for the Risk Score & SHAP module."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.database import (
    add_or_update_holding,
    get_risk_assessment_by_id,
    get_risk_assessments,
    init_db,
    save_historical_prices,
    save_risk_assessment,
)
from src.market_data import MarketPriceResponse
from src.risk_features import (
    build_aligned_prices_and_returns,
    build_historical_factor_dataset,
    calculate_concentration_risk,
    calculate_correlation_risk,
    calculate_portfolio_volatility,
    compute_portfolio_allocation,
    normalize_volatility,
)
from src.risk_insights import compare_assessments, generate_risk_insights
from src.risk_scoring import (
    POLICY_EQUAL_FULL,
    POLICY_REWEIGHTED,
    POLICY_STRICT_UNAVAILABLE,
    classify_risk_category,
    compute_risk_score,
    deterministic_risk_score,
)
from src.risk_service import run_portfolio_risk_assessment
from src.risk_shap import (
    SHAP_EXACT_DIFF_TOLERANCE,
    SHAP_RECONCILIATION_TOLERANCE,
    compute_dynamic_shap_explanation,
    compute_global_shap_summary,
)


def _generate_synthetic_history(
    coin_id: str,
    n_days: int = 90,
    start_date: str = "2026-01-01",
    start_price: float = 1000.0,
    daily_returns: list[float] | None = None,
    seed: int = 42,
    drift: float = 0.001,
    vol: float = 0.03,
) -> list[dict]:
    """Generate deterministic chronological price records for testing."""
    rng = np.random.default_rng(seed)
    base_dt = datetime.date.fromisoformat(start_date)
    price = float(start_price)
    records = []

    for i in range(n_days):
        dt = base_dt + datetime.timedelta(days=i)
        ts_ms = int(datetime.datetime.combine(dt, datetime.time.min, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        if i > 0:
            if daily_returns is not None:
                r = daily_returns[i - 1]
            else:
                r = float(rng.normal(drift, vol))
            price = max(0.01, price * (1.0 + r))
        records.append({"date": dt.isoformat(), "timestamp": ts_ms, "price_inr": price})
    return records


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "risk_test.db"
    init_db(db_path)
    return db_path


class TestPortfolioAllocation:
    def test_weights_sum_to_one(self):
        holdings = [
            {"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 1.0},
            {"coin_id": "ethereum", "symbol": "ETH", "name": "Ethereum", "quantity": 10.0},
            {"coin_id": "solana", "symbol": "SOL", "name": "Solana", "quantity": 50.0},
        ]
        prices = {"bitcoin": 5_000_000.0, "ethereum": 250_000.0, "solana": 15_000.0}
        res = compute_portfolio_allocation(holdings, prices)
        assert res.total_value_inr == pytest.approx(8_250_000.0)
        assert math.isclose(res.weights_sum, 1.0, abs_tol=1e-6)
        assert res.weights_valid is True
        assert res.weights["bitcoin"] == pytest.approx(5_000_000.0 / 8_250_000.0)

    def test_zero_portfolio_value(self):
        holdings = [{"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 1.0}]
        res = compute_portfolio_allocation(holdings, {"bitcoin": 0.0})
        assert res.total_value_inr == 0.0
        assert res.weights_valid is False
        assert res.weights["bitcoin"] == 0.0

    def test_missing_price_asset_excluded_without_fabrication(self):
        holdings = [
            {"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 1.0},
            {"coin_id": "solana", "symbol": "SOL", "name": "Solana", "quantity": 10.0},
        ]
        res = compute_portfolio_allocation(holdings, {"bitcoin": 5_000_000.0})
        assert res.missing_price_assets == ["solana"]
        assert "solana" not in res.weights
        assert res.weights["bitcoin"] == pytest.approx(1.0)
        assert any("unavailable" in w.lower() for w in res.warnings)


class TestVolatilityRisk:
    def test_covariance_based_portfolio_volatility_exact(self):
        # Construct known 2-asset return series over 10 days (custom window=10)
        r_a = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, 0.02, -0.02, 0.01])
        r_b = -r_a  # perfectly negatively correlated -> equal weight portfolio variance = 0!
        dates = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(10)]
        aligned = pd.DataFrame({"a": r_a, "b": r_b}, index=dates)

        vol_res = calculate_portfolio_volatility(aligned, {"a": 0.5, "b": 0.5}, window=10)
        assert vol_res.portfolio_volatility == pytest.approx(0.0, abs=1e-12)

        # Verify against manual numpy covariance formula for unequal weights
        w = np.array([0.7, 0.3])
        cov = np.cov(np.column_stack([r_a, r_b]), rowvar=False, ddof=1)
        expected_sigma = math.sqrt(float(w @ cov @ w))
        vol_res_unequal = calculate_portfolio_volatility(aligned, {"a": 0.7, "b": 0.3}, window=10)
        assert vol_res_unequal.portfolio_volatility == pytest.approx(expected_sigma, rel=1e-10)

    def test_volatility_normalization_and_edge_cases(self):
        rv, err = normalize_volatility(0.04, 0.02, 0.06)
        assert err is None
        assert rv == pytest.approx(0.5)

        # Clipping below 0 and above 1
        assert normalize_volatility(0.01, 0.02, 0.06)[0] == 0.0
        assert normalize_volatility(0.10, 0.02, 0.06)[0] == 1.0

        # Zero-width reference range returns None, never 0
        rv_zero, err_zero = normalize_volatility(0.03, 0.03, 0.03)
        assert rv_zero is None
        assert err_zero is not None and "zero width" in err_zero.lower()

        # Missing bounds
        assert normalize_volatility(0.03, None, 0.05)[0] is None

    def test_insufficient_observations_for_rolling_window(self):
        hist_a = _generate_synthetic_history("a", n_days=15, seed=1)
        _, aligned_ret, _ = build_aligned_prices_and_returns({"a": hist_a}, ["a"])
        vol_res = calculate_portfolio_volatility(aligned_ret, {"a": 1.0}, window=30)
        assert vol_res.portfolio_volatility is None
        assert vol_res.normalized_volatility is None
        assert vol_res.unavailable_reason is not None and "insufficient" in vol_res.unavailable_reason.lower()

    def test_single_asset_portfolio_volatility(self):
        hist_btc = _generate_synthetic_history("bitcoin", n_days=90, seed=7)
        _, aligned_ret, _ = build_aligned_prices_and_returns({"bitcoin": hist_btc}, ["bitcoin"])
        vol_res = calculate_portfolio_volatility(aligned_ret, {"bitcoin": 1.0}, window=30)
        assert vol_res.portfolio_volatility is not None
        assert vol_res.portfolio_volatility > 0.0
        expected_std = float(aligned_ret["bitcoin"].iloc[-30:].std(ddof=1))
        assert vol_res.portfolio_volatility == pytest.approx(expected_std, rel=1e-10)
        assert vol_res.normalized_volatility is not None
        assert 0.0 <= vol_res.normalized_volatility <= 1.0


class TestConcentrationRisk:
    def test_equal_weights_normalized_zero(self):
        res = calculate_concentration_risk([0.25, 0.25, 0.25, 0.25])
        assert res.hhi == pytest.approx(0.25)
        assert res.normalized_concentration == pytest.approx(0.0)

    def test_single_asset_normalized_one(self):
        res = calculate_concentration_risk({"bitcoin": 1.0})
        assert res.hhi == pytest.approx(1.0)
        assert res.normalized_concentration == pytest.approx(1.0)
        assert res.asset_count == 1

    def test_skewed_two_asset_portfolio(self):
        res = calculate_concentration_risk([0.8, 0.2])
        expected_hhi = 0.8**2 + 0.2**2  # 0.68
        expected_rc = (0.68 - 0.5) / (1.0 - 0.5)  # 0.36
        assert res.hhi == pytest.approx(expected_hhi)
        assert res.normalized_concentration == pytest.approx(expected_rc)

    def test_empty_or_zero_weights(self):
        assert calculate_concentration_risk([]).normalized_concentration is None
        assert calculate_concentration_risk([0.0, 0.0]).normalized_concentration is None


class TestCorrelationRisk:
    def test_perfect_positive_and_negative_correlation(self):
        r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.015, 0.025, -0.015, 0.005])
        dates = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(10)]

        pos_df = pd.DataFrame({"a": r, "b": r * 2.0}, index=dates)
        res_pos = calculate_correlation_risk(pos_df, {"a": 0.6, "b": 0.4}, window=10)
        assert res_pos.weighted_correlation == pytest.approx(1.0, abs=1e-10)
        assert res_pos.normalized_correlation == pytest.approx(1.0, abs=1e-10)

        neg_df = pd.DataFrame({"a": r, "b": -r}, index=dates)
        res_neg = calculate_correlation_risk(neg_df, {"a": 0.6, "b": 0.4}, window=10)
        assert res_neg.weighted_correlation == pytest.approx(-1.0, abs=1e-10)
        assert res_neg.normalized_correlation == pytest.approx(0.0, abs=1e-10)

    def test_single_asset_correlation_unavailable(self):
        hist = _generate_synthetic_history("bitcoin", n_days=40, seed=1)
        _, aligned_ret, _ = build_aligned_prices_and_returns({"bitcoin": hist}, ["bitcoin"])
        res = calculate_correlation_risk(aligned_ret, {"bitcoin": 1.0}, window=30)
        assert res.weighted_correlation is None
        assert res.normalized_correlation is None
        assert "two" in (res.unavailable_reason or "").lower()

    def test_constant_return_series_unavailable(self):
        dates = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(30)]
        df = pd.DataFrame(
            {
                "a": np.zeros(30),
                "b": np.linspace(-0.05, 0.05, 30),
            },
            index=dates,
        )
        res = calculate_correlation_risk(df, {"a": 0.5, "b": 0.5}, window=30)
        assert res.weighted_correlation is None
        assert res.normalized_correlation is None
        assert "constant" in (res.unavailable_reason or "").lower()

    def test_insufficient_observations_correlation_unavailable(self):
        dates = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(10)]
        df = pd.DataFrame({"a": np.arange(10) * 0.01, "b": np.arange(10) * -0.01}, index=dates)
        res = calculate_correlation_risk(df, {"a": 0.5, "b": 0.5}, window=30)
        assert res.normalized_correlation is None
        assert "insufficient" in (res.unavailable_reason or "").lower()


class TestRiskScoringAndCategories:
    @pytest.mark.parametrize(
        "score,expected",
        [
            (0.0, "Low Risk"),
            (30.0, "Low Risk"),
            (30.01, "Medium Risk"),
            (60.0, "Medium Risk"),
            (60.01, "High Risk"),
            (80.0, "High Risk"),
            (80.01, "Very High Risk"),
            (100.0, "Very High Risk"),
            (None, "Unavailable"),
        ],
    )
    def test_category_boundaries(self, score, expected):
        assert classify_risk_category(score) == expected

    def test_equal_weighted_score(self):
        res = compute_risk_score(0.3, 0.6, 0.9)
        assert res.reweighting_policy == POLICY_EQUAL_FULL
        assert res.risk_score == pytest.approx(60.0)
        assert res.risk_category == "Medium Risk"
        assert all(w == pytest.approx(1.0 / 3.0) for w in res.active_weights.values())

    def test_missing_factor_reweighting_vs_strict(self):
        res_rew = compute_risk_score(0.4, 1.0, None, allow_reweighting=True)
        assert res_rew.reweighting_policy == POLICY_REWEIGHTED
        assert "correlation" not in res_rew.active_weights
        assert res_rew.active_weights["volatility"] == pytest.approx(0.5)
        assert res_rew.active_weights["concentration"] == pytest.approx(0.5)
        assert res_rew.risk_score == pytest.approx(70.0)

        res_strict = compute_risk_score(0.4, 1.0, None, allow_reweighting=False)
        assert res_strict.reweighting_policy == POLICY_STRICT_UNAVAILABLE
        assert res_strict.risk_score is None
        assert res_strict.risk_category == "Unavailable"


class TestDynamicSHAPExplainability:
    def _sample_bg(self) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        n = 45
        dates = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(n)]
        return pd.DataFrame(
            {
                "date": dates,
                "volatility": rng.uniform(0.1, 0.9, n),
                "concentration": rng.uniform(0.1, 0.8, n),
                "correlation": rng.uniform(0.3, 0.95, n),
            }
        )

    def test_shap_reconciliation_and_exact_agreement(self):
        bg = self._sample_bg()
        factors = {"volatility": 0.85, "concentration": 0.65, "correlation": 0.72}
        weights = {"volatility": 1 / 3, "concentration": 1 / 3, "correlation": 1 / 3}
        score = deterministic_risk_score(factors, weights)

        exp = compute_dynamic_shap_explanation(factors, weights, bg, score)
        assert exp.is_available is True
        assert exp.explainer_type == "shap.KernelExplainer"
        assert exp.reconciliation_error is not None
        assert exp.reconciliation_error <= SHAP_RECONCILIATION_TOLERANCE
        assert exp.max_exact_diff is not None
        assert exp.max_exact_diff <= SHAP_EXACT_DIFF_TOLERANCE
        assert exp.is_reconciled is True

        # Check sum matches score - baseline
        total_shap = sum(exp.shap_values.values())
        assert (exp.baseline_score + total_shap) == pytest.approx(score, abs=SHAP_RECONCILIATION_TOLERANCE)

    def test_dynamic_explanation_updates_when_features_change(self):
        bg = self._sample_bg()
        weights = {"volatility": 1 / 3, "concentration": 1 / 3, "correlation": 1 / 3}

        f_low = {"volatility": 0.15, "concentration": 0.12, "correlation": 0.35}
        f_high = {"volatility": 0.92, "concentration": 0.88, "correlation": 0.95}

        exp_low = compute_dynamic_shap_explanation(f_low, weights, bg, deterministic_risk_score(f_low, weights))
        exp_high = compute_dynamic_shap_explanation(f_high, weights, bg, deterministic_risk_score(f_high, weights))

        assert exp_high.predicted_score > exp_low.predicted_score
        assert exp_high.shap_values["volatility"] > exp_low.shap_values["volatility"]
        assert exp_high.shap_values["concentration"] > exp_low.shap_values["concentration"]
        assert exp_low.natural_language_explanation != exp_high.natural_language_explanation

    def test_global_shap_summary_across_assessments(self):
        assessments = [
            {"shap_values": {"volatility": 5.0, "concentration": -2.0, "correlation": 1.0}},
            {"shap_values": {"volatility": -3.0, "concentration": 4.0, "correlation": 3.0}},
        ]
        summary = compute_global_shap_summary(assessments)
        assert len(summary) == 3
        vol_row = summary[summary["Factor"] == "volatility"].iloc[0]
        assert vol_row["Mean |SHAP| (pts)"] == pytest.approx(4.0)
        assert vol_row["Mean Signed SHAP (pts)"] == pytest.approx(1.0)


class TestHistoryPersistenceComparisonAndService:
    def test_immutable_history_and_comparison(self, tmp_db: Path):
        a1 = {
            "assessment_timestamp": "2026-10-01T10:00:00+00:00",
            "portfolio_value_inr": 100000.0,
            "allocation": [
                {"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 0.01, "allocation_pct": 50.0, "weight": 0.5},
                {"coin_id": "solana", "symbol": "SOL", "name": "Solana", "quantity": 5.0, "allocation_pct": 50.0, "weight": 0.5},
            ],
            "portfolio_volatility": 0.02,
            "concentration_hhi": 0.5,
            "weighted_correlation": 0.4,
            "normalized_volatility": 0.25,
            "normalized_concentration": 0.0,
            "normalized_correlation": 0.7,
            "risk_score": 31.67,
            "risk_category": "Medium Risk",
            "factor_weights": {"volatility": 1 / 3, "concentration": 1 / 3, "correlation": 1 / 3},
            "reweighting_policy": POLICY_EQUAL_FULL,
            "shap_baseline": 45.0,
            "shap_values": {"volatility": -6.0, "concentration": -5.0, "correlation": -2.33},
            "shap_background_version": "bg-v1",
            "data_freshness": "Live",
        }
        id1 = save_risk_assessment(a1, db_path=tmp_db)

        a2 = dict(a1)
        a2.update(
            {
                "assessment_timestamp": "2026-10-02T10:00:00+00:00",
                "portfolio_value_inr": 120000.0,
                "allocation": [
                    {"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 0.02, "allocation_pct": 80.0, "weight": 0.8},
                    {"coin_id": "solana", "symbol": "SOL", "name": "Solana", "quantity": 2.0, "allocation_pct": 20.0, "weight": 0.2},
                ],
                "normalized_volatility": 0.85,
                "normalized_concentration": 0.36,
                "normalized_correlation": 0.8,
                "risk_score": 67.0,
                "risk_category": "High Risk",
                "shap_baseline": 46.0,
                "shap_values": {"volatility": 12.0, "concentration": 5.0, "correlation": 4.0},
                "shap_background_version": "bg-v2",
            }
        )
        id2 = save_risk_assessment(a2, db_path=tmp_db)

        assert id2 > id1
        # Original snapshot remains completely untouched
        stored1 = get_risk_assessment_by_id(id1, db_path=tmp_db)
        stored2 = get_risk_assessment_by_id(id2, db_path=tmp_db)
        assert stored1["risk_score"] == pytest.approx(31.67)
        assert stored2["risk_score"] == pytest.approx(67.0)
        assert len(get_risk_assessments(db_path=tmp_db)) == 2

        comp = compare_assessments(stored2, stored1)
        assert comp["score_delta"] == pytest.approx(67.0 - 31.67, abs=1e-4)
        assert comp["category_changed"] is True
        assert comp["previous_category"] == "Medium Risk"
        assert comp["current_category"] == "High Risk"
        assert len(comp["reasons"]) > 0

        insights = generate_risk_insights(stored2)
        assert any("volatility" in i["title"].lower() for i in insights)

    def test_end_to_end_service_with_mocked_prices_and_reuse(self, tmp_db: Path):
        add_or_update_holding("bitcoin", "BTC", "Bitcoin", 1.0, db_path=tmp_db)
        add_or_update_holding("solana", "SOL", "Solana", 20.0, db_path=tmp_db)

        btc_hist = _generate_synthetic_history("bitcoin", n_days=120, start_price=5_000_000.0, seed=11)
        sol_hist = _generate_synthetic_history("solana", n_days=120, start_price=15_000.0, seed=22)
        save_historical_prices("bitcoin", btc_hist, db_path=tmp_db)
        save_historical_prices("solana", sol_hist, db_path=tmp_db)

        mock_client = MagicMock()
        mock_client._price_cache = {}
        mock_client.get_prices.return_value = MarketPriceResponse(
            prices={"bitcoin": 5_500_000.0, "solana": 16_000.0},
            is_cached=False,
            is_success=True,
        )

        # First run creates snapshot #1
        res1 = run_portfolio_risk_assessment(db_path=tmp_db, market_client=mock_client)
        assert res1["saved_new_snapshot"] is True
        assert res1["risk_score"] is not None
        assert 0.0 <= res1["risk_score"] <= 100.0
        assert res1["runtime"]["shap_result"].is_available is True
        assert res1["runtime"]["shap_result"].is_reconciled is True

        # Second identical run reuses unchanged snapshot instead of duplicating
        res2 = run_portfolio_risk_assessment(db_path=tmp_db, market_client=mock_client)
        assert res2["reused_unchanged"] is True
        assert res2["saved_new_snapshot"] is False
        assert res2["id"] == res1["id"]

        # Changing holdings creates a new immutable snapshot #2 with updated score
        add_or_update_holding("solana", "SOL", "Solana", 200.0, db_path=tmp_db)
        res3 = run_portfolio_risk_assessment(db_path=tmp_db, market_client=mock_client)
        assert res3["saved_new_snapshot"] is True
        assert res3["id"] != res1["id"]
        assert res3["normalized_concentration"] != res1["normalized_concentration"]

    def test_api_failure_handled_without_fabricating_prices(self, tmp_db: Path):
        add_or_update_holding("bitcoin", "BTC", "Bitcoin", 1.0, db_path=tmp_db)
        mock_client = MagicMock()
        mock_client._price_cache = {}
        mock_client.get_prices.return_value = MarketPriceResponse(
            prices={},
            is_cached=False,
            is_success=False,
            error_message="HTTP 429 Rate Limit",
        )
        res = run_portfolio_risk_assessment(
            allow_historical_price_fallback=False,
            save_snapshot=False,
            db_path=tmp_db,
            market_client=mock_client,
        )
        assert res["risk_score"] is None
        assert res["risk_category"] == "Unavailable"
        assert any("429" in w for w in res["warnings"])

    def test_database_failure_handled_gracefully(self, tmp_path: Path):
        # Pass a directory path as db_path to trigger SQLite OperationalError safely
        res = run_portfolio_risk_assessment(db_path=tmp_path, save_snapshot=False)
        assert res["risk_score"] is None
        assert res["data_freshness"] == "Database Error"
        assert len(res["warnings"]) > 0

    def test_real_project_database_integration_read_only(self):
        """Verify risk engine works end-to-end on real project data/portfolio.db without modifying it."""
        real_db = Path(__file__).resolve().parent.parent / "data" / "portfolio.db"
        if not real_db.exists():
            pytest.skip("Real portfolio.db not present.")

        mock_client = MagicMock()
        mock_client._price_cache = {}
        mock_client.get_prices.return_value = MarketPriceResponse(
            prices={},
            is_cached=False,
            is_success=False,
            error_message="Offline test check",
        )
        res = run_portfolio_risk_assessment(
            allow_historical_price_fallback=True,
            save_snapshot=False,
            db_path=real_db,
            market_client=mock_client,
        )
        assert res["portfolio_value_inr"] > 0.0
        assert res["risk_score"] is not None
        assert 0.0 <= res["risk_score"] <= 100.0
        assert 0.0 <= res["normalized_volatility"] <= 1.0
        assert 0.0 <= res["normalized_concentration"] <= 1.0
        assert 0.0 <= res["normalized_correlation"] <= 1.0
        assert res["runtime"]["shap_result"].is_available is True
        assert res["runtime"]["shap_result"].is_reconciled is True


def test_risk_dashboard_wiring_and_no_deprecated_width():
    import src.app as app

    assert hasattr(app, "render_risk_dashboard")
    assert callable(app.render_risk_dashboard)

    app_path = Path(__file__).resolve().parent.parent / "src" / "app.py"
    risk_ui_path = Path(__file__).resolve().parent.parent / "src" / "risk_dashboard.py"
    assert "Risk Score & SHAP (Module 4)" in app_path.read_text(encoding="utf-8")
    assert "use_container_width" not in risk_ui_path.read_text(encoding="utf-8")


class TestAuditRefinements:
    """Tests covering mathematical, statistical, data-integrity, and SHAP audit fixes."""

    def test_hhi_asset_count_and_allocation_consistency(self):
        # Match real-world skewed portfolio (~99.86% BTC, ~0.14% SOL)
        holdings = [
            {"coin_id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "quantity": 1.2},
            {"coin_id": "solana", "symbol": "SOL", "name": "Solana", "quantity": 1.4},
        ]
        prices = {"bitcoin": 7_745_423.03, "solana": 9_534.87}
        alloc = compute_portfolio_allocation(holdings, prices)
        conc = calculate_concentration_risk(alloc.weights)

        assert conc.asset_count == len(alloc.weights) == 2
        expected_hhi = sum(w * w for w in alloc.weights.values())
        expected_rc = (expected_hhi - 0.5) / 0.5
        assert conc.hhi == pytest.approx(expected_hhi, abs=1e-12)
        assert conc.normalized_concentration == pytest.approx(expected_rc, abs=1e-12)
        assert conc.largest_weight == pytest.approx(max(alloc.weights.values()), abs=1e-12)
        # HHI must always be >= largest_weight^2 and <= largest_weight
        assert conc.largest_weight**2 <= conc.hhi <= conc.largest_weight + 1e-12

    def test_robust_percentile_normalization_and_versioning(self):
        from src.risk_features import NORM_METHOD_MINMAX, NORM_METHOD_P5_P95, NORMALIZATION_VERSIONS

        # Inject a huge isolated spike to test P5-P95 resistance vs Min-Max compression
        hist = _generate_synthetic_history("bitcoin", n_days=120, start_price=1_000_000.0, vol=0.02, seed=5)
        hist[40]["price_inr"] *= 1.80  # extreme one-day outlier spike
        _, aligned_ret, _ = build_aligned_prices_and_returns({"bitcoin": hist}, ["bitcoin"])

        vol_mm = calculate_portfolio_volatility(aligned_ret, {"bitcoin": 1.0}, window=30, normalization_method=NORM_METHOD_MINMAX)
        vol_p = calculate_portfolio_volatility(aligned_ret, {"bitcoin": 1.0}, window=30, normalization_method=NORM_METHOD_P5_P95)

        assert vol_mm.normalization_version == NORMALIZATION_VERSIONS[NORM_METHOD_MINMAX]
        assert vol_p.normalization_version == NORMALIZATION_VERSIONS[NORM_METHOD_P5_P95]
        assert vol_mm.annualized_volatility == pytest.approx(vol_mm.portfolio_volatility * math.sqrt(365.0), rel=1e-12)
        assert 0.0 <= vol_mm.normalized_volatility <= 1.0
        assert 0.0 <= vol_p.normalized_volatility <= 1.0
        # P5-P95 should have strictly narrower reference span than Min-Max under outlier spike
        assert (vol_p.ref_max - vol_p.ref_min) < (vol_mm.ref_max - vol_mm.ref_min)

    def test_near_single_asset_correlation_warning(self):
        hist_a = _generate_synthetic_history("bitcoin", n_days=60, seed=10)
        hist_b = _generate_synthetic_history("solana", n_days=60, seed=20)
        _, aligned_ret, _ = build_aligned_prices_and_returns({"bitcoin": hist_a, "solana": hist_b}, ["bitcoin", "solana"])

        corr = calculate_correlation_risk(aligned_ret, {"bitcoin": 0.9986, "solana": 0.0014}, window=30)
        assert corr.near_single_asset_warning is not None
        assert "near-single-asset" in corr.near_single_asset_warning.lower()
        assert corr.total_pairwise_weight == pytest.approx(0.9986 * 0.0014, rel=1e-6)

    def test_observation_window_gap_detection(self):
        # Create 35 consecutive days, drop 6 days in the middle -> calendar span > obs count
        hist_a = _generate_synthetic_history("a", n_days=40, seed=1)
        hist_a_gapped = hist_a[:20] + hist_a[26:]  # 6 missing days
        _, aligned_ret, meta = build_aligned_prices_and_returns({"a": hist_a_gapped}, ["a"])

        assert len(meta["all_gap_events"]) == 1
        assert meta["all_gap_events"][0]["missing_days"] == 6

        vol = calculate_portfolio_volatility(aligned_ret, {"a": 1.0}, window=30)
        assert vol.observation_count == 30
        assert vol.calendar_span_days > 30
        assert len(vol.window_gaps) == 1

    def test_per_feature_shap_validation_and_background_status(self):
        from src.risk_shap import compute_global_shap_metadata

        rng = np.random.default_rng(77)
        n = 40
        dates_1 = [(datetime.date(2026, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(n)]
        bg1 = pd.DataFrame(
            {
                "date": dates_1,
                "volatility": rng.uniform(0.1, 0.8, n),
                "concentration": rng.uniform(0.2, 0.9, n),
                "correlation": rng.uniform(0.3, 0.9, n),
            }
        )
        factors = {"volatility": 0.7, "concentration": 0.6, "correlation": 0.8}
        weights = {"volatility": 1 / 3, "concentration": 1 / 3, "correlation": 1 / 3}
        score = deterministic_risk_score(factors, weights)

        exp1 = compute_dynamic_shap_explanation(factors, weights, bg1, score)
        assert exp1.background_status == "initial"
        assert all(exp1.per_feature_valid.values())
        assert all(err <= SHAP_EXACT_DIFF_TOLERANCE for err in exp1.per_feature_errors.values())

        # Same background -> reused_unchanged
        exp2 = compute_dynamic_shap_explanation(factors, weights, bg1, score, previous_background_version=exp1.background_version)
        assert exp2.background_status == "reused_unchanged"

        # Shifted background -> refreshed and baseline updated
        bg2 = bg1.copy()
        bg2["volatility"] = np.clip(bg2["volatility"] + 0.15, 0.0, 1.0)
        exp3 = compute_dynamic_shap_explanation(factors, weights, bg2, score, previous_background_version=exp1.background_version)
        assert exp3.background_status == "refreshed"
        assert exp3.background_version != exp1.background_version
        assert exp3.baseline_score != pytest.approx(exp1.baseline_score)

        # Global SHAP metadata
        meta = compute_global_shap_metadata(
            [
                {"assessment_timestamp": "2026-10-01T00:00:00+00:00", "shap_values": exp1.shap_values, "shap_background_version": exp1.background_version},
                {"assessment_timestamp": "2026-10-02T00:00:00+00:00", "shap_values": exp3.shap_values, "shap_background_version": exp3.background_version},
            ]
        )
        assert meta["assessment_count"] == 2
        assert meta["unique_background_count"] == 2
        assert meta["time_start"] == "2026-10-01T00:00:00+00:00"
        assert meta["time_end"] == "2026-10-02T00:00:00+00:00"

    def test_auto_sync_skips_fresh_assets_and_syncs_stale(self, tmp_db: Path):
        from src.market_data import HistoricalDataResponse

        today = datetime.date.today()
        fresh_start = (today - datetime.timedelta(days=59)).isoformat()
        stale_start = (today - datetime.timedelta(days=90)).isoformat()

        add_or_update_holding("bitcoin", "BTC", "Bitcoin", 1.0, db_path=tmp_db)
        add_or_update_holding("solana", "SOL", "Solana", 10.0, db_path=tmp_db)

        # BTC is fresh (ends today), SOL is stale (ends ~30 days ago)
        btc_hist = _generate_synthetic_history("bitcoin", n_days=60, start_date=fresh_start, seed=1)
        sol_hist = _generate_synthetic_history("solana", n_days=60, start_date=stale_start, seed=2)
        save_historical_prices("bitcoin", btc_hist, db_path=tmp_db)
        save_historical_prices("solana", sol_hist, db_path=tmp_db)

        mock_client = MagicMock()
        mock_client._price_cache = {}
        mock_client.get_prices.return_value = MarketPriceResponse(
            prices={"bitcoin": 5_000_000.0, "solana": 15_000.0}, is_cached=False, is_success=True
        )
        fresh_sol = _generate_synthetic_history("solana", n_days=60, start_date=fresh_start, seed=3)
        mock_client.get_historical_market_chart.return_value = HistoricalDataResponse(
            records=fresh_sol, is_cached=False, is_success=True
        )

        res = run_portfolio_risk_assessment(
            auto_sync_stale_history=True,
            save_snapshot=False,
            db_path=tmp_db,
            market_client=mock_client,
        )
        # Only stale 'solana' should trigger API sync; 'bitcoin' skipped
        mock_client.get_historical_market_chart.assert_called_once_with("solana", days=365)
        assert "bitcoin" in res["notes"]["history_sync_report"]["skipped_fresh"]
        assert "solana" in res["notes"]["history_sync_report"]["synced"]

    def test_existing_snapshot_immutability_across_normalization_switch(self, tmp_db: Path):
        from src.risk_features import NORM_METHOD_MINMAX, NORM_METHOD_P5_P95

        add_or_update_holding("bitcoin", "BTC", "Bitcoin", 1.0, db_path=tmp_db)
        btc_hist = _generate_synthetic_history("bitcoin", n_days=100, start_price=5_000_000.0, seed=9)
        save_historical_prices("bitcoin", btc_hist, db_path=tmp_db)

        mock_client = MagicMock()
        mock_client._price_cache = {}
        mock_client.get_prices.return_value = MarketPriceResponse(
            prices={"bitcoin": 5_200_000.0}, is_cached=False, is_success=True
        )

        r1 = run_portfolio_risk_assessment(normalization_method=NORM_METHOD_MINMAX, db_path=tmp_db, market_client=mock_client)
        r2 = run_portfolio_risk_assessment(normalization_method=NORM_METHOD_P5_P95, db_path=tmp_db, market_client=mock_client)

        assert r1["id"] != r2["id"]
        s1 = get_risk_assessment_by_id(r1["id"], db_path=tmp_db)
        s2 = get_risk_assessment_by_id(r2["id"], db_path=tmp_db)
        assert s1["normalization_method"] == NORM_METHOD_MINMAX
        assert s2["normalization_method"] == NORM_METHOD_P5_P95
        assert s1["risk_score"] == pytest.approx(r1["risk_score"])

