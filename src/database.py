"""SQLite database management for cryptocurrency portfolio holdings."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from src.config import DATABASE_PATH


def get_connection(db_path: Path | str = DATABASE_PATH) -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DATABASE_PATH) -> None:
    """Initialize the database schema (holdings and historical_prices) if not existing."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS holdings (
                coin_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                name TEXT NOT NULL,
                quantity REAL NOT NULL CHECK(quantity > 0),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS historical_prices (
                coin_id TEXT NOT NULL,
                date TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                price_inr REAL NOT NULL CHECK(price_inr >= 0),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (coin_id, date)
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS risk_assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assessment_timestamp TEXT NOT NULL,
                portfolio_value_inr REAL NOT NULL,
                allocation_json TEXT NOT NULL,
                portfolio_volatility REAL,
                concentration_hhi REAL,
                weighted_correlation REAL,
                normalized_volatility REAL,
                normalized_concentration REAL,
                normalized_correlation REAL,
                risk_score REAL,
                risk_category TEXT NOT NULL,
                factor_weights_json TEXT NOT NULL,
                reweighting_policy TEXT NOT NULL,
                shap_baseline REAL,
                shap_values_json TEXT,
                shap_exact_values_json TEXT,
                shap_background_version TEXT,
                shap_background_size INTEGER,
                shap_explainer_type TEXT,
                observation_window_start TEXT,
                observation_window_end TEXT,
                observation_count INTEGER NOT NULL DEFAULT 0,
                volatility_ref_min REAL,
                volatility_ref_max REAL,
                volatility_ref_window_days INTEGER,
                volatility_ref_count INTEGER,
                normalization_method TEXT DEFAULT 'minmax',
                normalization_version TEXT DEFAULT 'norm-v1.0',
                data_freshness TEXT NOT NULL,
                calculation_version TEXT NOT NULL,
                fingerprint TEXT,
                notes_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        _ensure_risk_assessment_columns(cursor)
        conn.commit()


def _ensure_risk_assessment_columns(cursor: sqlite3.Cursor) -> None:
    """Safely add new optional columns to existing risk_assessments tables without modifying rows."""
    cursor.execute("PRAGMA table_info(risk_assessments)")
    existing_cols = {row[1] for row in cursor.fetchall()}
    migrations = [
        ("normalization_method", "TEXT DEFAULT 'minmax'"),
        ("normalization_version", "TEXT DEFAULT 'norm-v1.0'"),
    ]
    for col_name, col_def in migrations:
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE risk_assessments ADD COLUMN {col_name} {col_def}")


def get_holdings(db_path: Path | str = DATABASE_PATH) -> list[dict[str, Any]]:
    """Retrieve all cryptocurrency holdings from the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT coin_id, symbol, name, quantity, updated_at FROM holdings ORDER BY coin_id ASC")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def add_or_update_holding(
    coin_id: str,
    symbol: str,
    name: str,
    quantity: float,
    db_path: Path | str = DATABASE_PATH,
) -> None:
    """
    Insert a new holding or update quantity if the coin already exists.

    Raises:
        ValueError: If coin_id is empty or quantity <= 0.
    """
    coin_id = coin_id.strip().lower()
    symbol = symbol.strip().upper()
    name = name.strip()

    if not coin_id:
        raise ValueError("Cryptocurrency ID cannot be empty.")
    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO holdings (coin_id, symbol, name, quantity, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(coin_id) DO UPDATE SET
                symbol = excluded.symbol,
                name = excluded.name,
                quantity = excluded.quantity,
                updated_at = CURRENT_TIMESTAMP
            """,
            (coin_id, symbol, name, float(quantity)),
        )
        conn.commit()


def delete_holding(coin_id: str, db_path: Path | str = DATABASE_PATH) -> bool:
    """
    Delete a holding by coin_id. Returns True if a record was removed, False otherwise.
    """
    coin_id = coin_id.strip().lower()
    if not coin_id:
        return False

    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM holdings WHERE coin_id = ?", (coin_id,))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_holdings(db_path: Path | str = DATABASE_PATH) -> None:
    """Delete all records from the holdings table."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM holdings")
        conn.commit()


# ============================================================================
# Historical Price Storage Functions (Module 2)
# ============================================================================


def save_historical_prices(
    coin_id: str,
    records: list[dict[str, Any]],
    db_path: Path | str = DATABASE_PATH,
) -> int:
    """
    Save historical price records into SQLite.

    Avoids duplicates using primary key (coin_id, date) with UPSERT.

    Args:
        coin_id: CoinGecko coin identifier.
        records: List of dicts, each with keys: 'date' (str YYYY-MM-DD),
                 'timestamp' (int), 'price_inr' (float).
        db_path: Database path.

    Returns:
        Number of records saved.
    """
    coin_id = coin_id.strip().lower()
    if not coin_id or not records:
        return 0

    init_db(db_path)
    inserted_count = 0

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        for rec in records:
            date_str = str(rec["date"]).strip()
            ts = int(rec["timestamp"])
            price = float(rec["price_inr"])

            if price < 0:
                continue

            cursor.execute(
                """
                INSERT INTO historical_prices (coin_id, date, timestamp, price_inr)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(coin_id, date) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    price_inr = excluded.price_inr
                """,
                (coin_id, date_str, ts, price),
            )
            inserted_count += 1
        conn.commit()

    return inserted_count


def get_historical_prices(
    coin_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | str = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """
    Retrieve stored historical price records for a cryptocurrency in ascending chronological order.

    Args:
        coin_id: CoinGecko coin ID.
        start_date: Optional filter 'YYYY-MM-DD' (inclusive).
        end_date: Optional filter 'YYYY-MM-DD' (inclusive).
        db_path: Database path.

    Returns:
        List of dicts: [{'date': str, 'timestamp': int, 'price_inr': float}, ...]
    """
    coin_id = coin_id.strip().lower()
    if not coin_id:
        return []

    init_db(db_path)
    query = "SELECT date, timestamp, price_inr FROM historical_prices WHERE coin_id = ?"
    params: list[Any] = [coin_id]

    if start_date:
        query += " AND date >= ?"
        params.append(start_date.strip())
    if end_date:
        query += " AND date <= ?"
        params.append(end_date.strip())

    query += " ORDER BY date ASC, timestamp ASC"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_stored_date_range(
    coin_id: str,
    db_path: Path | str = DATABASE_PATH,
) -> tuple[str | None, str | None, int]:
    """
    Get the date range and total record count available in local SQLite for a coin.

    Returns:
        (min_date, max_date, total_records)
    """
    coin_id = coin_id.strip().lower()
    if not coin_id:
        return None, None, 0

    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT MIN(date) as min_date, MAX(date) as max_date, COUNT(*) as cnt
            FROM historical_prices
            WHERE coin_id = ?
            """,
            (coin_id,),
        )
        row = cursor.fetchone()
        if row and row["cnt"] > 0:
            return row["min_date"], row["max_date"], row["cnt"]
        return None, None, 0


def delete_historical_prices(
    coin_id: str,
    db_path: Path | str = DATABASE_PATH,
) -> int:
    """Delete all stored historical prices for a coin. Returns rows deleted."""
    coin_id = coin_id.strip().lower()
    if not coin_id:
        return 0

    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM historical_prices WHERE coin_id = ?", (coin_id,))
        conn.commit()
        return cursor.rowcount


# ============================================================================
# Immutable Risk Assessment History Functions (Risk Score & SHAP Module)
# ============================================================================


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    """Safely deserialize JSON text from SQLite columns."""
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _row_to_risk_assessment(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite risk_assessments row into a structured Python dictionary."""
    data = dict(row)
    data["allocation"] = _safe_json_loads(data.pop("allocation_json", None), [])
    data["factor_weights"] = _safe_json_loads(data.pop("factor_weights_json", None), {})
    data["shap_values"] = _safe_json_loads(data.pop("shap_values_json", None), {})
    data["shap_exact_values"] = _safe_json_loads(data.pop("shap_exact_values_json", None), {})
    data["notes"] = _safe_json_loads(data.pop("notes_json", None), {})
    return data


def save_risk_assessment(
    assessment: dict[str, Any],
    db_path: Path | str = DATABASE_PATH,
) -> int:
    """
    Persist an immutable risk assessment snapshot into SQLite.

    Always performs INSERT (never overwrites historical assessments).

    Args:
        assessment: Dictionary containing risk metrics, SHAP outputs, and metadata.
        db_path: Database path.

    Returns:
        Newly assigned integer assessment ID.
    """
    init_db(db_path)

    allocation_json = json.dumps(assessment.get("allocation", []))
    factor_weights_json = json.dumps(assessment.get("factor_weights", {}))
    shap_values_json = json.dumps(assessment.get("shap_values", {}))
    shap_exact_values_json = json.dumps(assessment.get("shap_exact_values", {}))
    notes_json = json.dumps(assessment.get("notes", {}))

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO risk_assessments (
                assessment_timestamp,
                portfolio_value_inr,
                allocation_json,
                portfolio_volatility,
                concentration_hhi,
                weighted_correlation,
                normalized_volatility,
                normalized_concentration,
                normalized_correlation,
                risk_score,
                risk_category,
                factor_weights_json,
                reweighting_policy,
                shap_baseline,
                shap_values_json,
                shap_exact_values_json,
                shap_background_version,
                shap_background_size,
                shap_explainer_type,
                observation_window_start,
                observation_window_end,
                observation_count,
                volatility_ref_min,
                volatility_ref_max,
                volatility_ref_window_days,
                volatility_ref_count,
                normalization_method,
                normalization_version,
                data_freshness,
                calculation_version,
                fingerprint,
                notes_json
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                str(assessment["assessment_timestamp"]),
                float(assessment.get("portfolio_value_inr", 0.0)),
                allocation_json,
                assessment.get("portfolio_volatility"),
                assessment.get("concentration_hhi"),
                assessment.get("weighted_correlation"),
                assessment.get("normalized_volatility"),
                assessment.get("normalized_concentration"),
                assessment.get("normalized_correlation"),
                assessment.get("risk_score"),
                str(assessment.get("risk_category", "Unavailable")),
                factor_weights_json,
                str(assessment.get("reweighting_policy", "equal_with_valid_factor_reweighting")),
                assessment.get("shap_baseline"),
                shap_values_json,
                shap_exact_values_json,
                assessment.get("shap_background_version"),
                assessment.get("shap_background_size"),
                assessment.get("shap_explainer_type"),
                assessment.get("observation_window_start"),
                assessment.get("observation_window_end"),
                int(assessment.get("observation_count", 0)),
                assessment.get("volatility_ref_min"),
                assessment.get("volatility_ref_max"),
                assessment.get("volatility_ref_window_days"),
                assessment.get("volatility_ref_count"),
                str(assessment.get("normalization_method", "minmax")),
                str(assessment.get("normalization_version", "norm-v1.0")),
                str(assessment.get("data_freshness", "Unknown")),
                str(assessment.get("calculation_version", "1.0.0")),
                assessment.get("fingerprint"),
                notes_json,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_risk_assessments(
    limit: int | None = None,
    ascending: bool = True,
    db_path: Path | str = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """
    Retrieve stored immutable risk assessments from SQLite.

    Args:
        limit: Optional maximum number of records to return.
        ascending: If True, order oldest-to-newest (by id). Otherwise newest-to-oldest.
        db_path: Database path.

    Returns:
        List of deserialized assessment dictionaries.
    """
    init_db(db_path)
    order = "ASC" if ascending else "DESC"
    query = f"SELECT * FROM risk_assessments ORDER BY id {order}"
    params: list[Any] = []
    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params.append(int(limit))

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [_row_to_risk_assessment(row) for row in rows]


def get_latest_risk_assessment(
    db_path: Path | str = DATABASE_PATH,
) -> dict[str, Any] | None:
    """Retrieve the most recent stored risk assessment snapshot, or None if none exist."""
    records = get_risk_assessments(limit=1, ascending=False, db_path=db_path)
    return records[0] if records else None


def get_risk_assessment_by_id(
    assessment_id: int,
    db_path: Path | str = DATABASE_PATH,
) -> dict[str, Any] | None:
    """Retrieve a specific risk assessment snapshot by its integer ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM risk_assessments WHERE id = ?", (int(assessment_id),))
        row = cursor.fetchone()
        return _row_to_risk_assessment(row) if row else None


