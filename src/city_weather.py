"""ETL покупателей Olist и недельная витрина городского спроса с погодой.

Запуск из корня проекта: python -m src.city_weather
Зависимости: только стандартная библиотека, src.db и src.transform.
"""
from __future__ import annotations

import csv
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from src.db import (
    create_connection,
    generate_run_id,
    start_load,
    finish_load,
    save_dq_result,
)
from src.extract.olist import check_csv_schema
from src.transform import sync_category_dimension

CUSTOMER_COLUMNS = [
    "customer_id",
    "customer_unique_id",
    "customer_zip_code_prefix",
    "customer_city",
    "customer_state",
]


def normalize_city(value: str) -> str:
    text = unicodedata.normalize("NFKD", (value or "").strip().casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(text.split())


def find_customer_file() -> Path:
    candidates = [
        Path("data/source/olist/olist_customers_dataset.csv"),
        Path("data/olist_customers_dataset.csv"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Не найден olist_customers_dataset.csv. Поместите его в "
        "data/source/olist/ или data/"
    )


def ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript("""
    CREATE TABLE IF NOT EXISTS raw_customers (
        customer_id TEXT PRIMARY KEY,
        customer_unique_id TEXT,
        customer_zip_code_prefix TEXT,
        customer_city TEXT,
        customer_city_norm TEXT,
        customer_state TEXT,
        run_id TEXT NOT NULL,
        loaded_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_raw_customers_geo
      ON raw_customers(customer_state, customer_city_norm);

    CREATE TABLE IF NOT EXISTS mart_city_weekly_demand (
        city TEXT NOT NULL,
        week_start TEXT NOT NULL,
        category TEXT NOT NULL,
        order_quantity INTEGER NOT NULL,
        order_count INTEGER NOT NULL,
        sales_value REAL NOT NULL,
        temperature_mean REAL,
        precipitation_sum REAL,
        weather_days INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (city, week_start, category)
    );
    CREATE INDEX IF NOT EXISTS idx_city_weekly_demand_week
      ON mart_city_weekly_demand(week_start, city);
    """)


def load_customers(path=None) -> int:
    """Load new customer keys and record CSV schema changes per run."""
    path = Path(path) if path else find_customer_file()
    connection = create_connection()
    source = "olist_customers"
    run_id = generate_run_id(source)
    try:
        ensure_schema(connection)
        start_load(connection, run_id, source)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            check_csv_schema(connection, path, CUSTOMER_COLUMNS, reader.fieldnames or [], run_id)
            seen = set()
            records = []
            missing_geo = 0
            now = datetime.now(timezone.utc).isoformat()
            total = 0
            for row in reader:
                total += 1
                customer_id = (row["customer_id"] or "").strip()
                if not customer_id or customer_id in seen:
                    continue
                seen.add(customer_id)
                raw_city = (row["customer_city"] or "").strip()
                city = normalize_city(raw_city)
                state = (row["customer_state"] or "").strip().upper()
                missing_geo += int(not city or not state)
                records.append((
                    customer_id, row["customer_unique_id"], row["customer_zip_code_prefix"],
                    raw_city, city, state, run_id, now,
                ))
        rejected = total - len(records)
        save_dq_result(connection, run_id, source, "customer_id_unique_not_null",
                       "failed" if rejected else "passed", total, rejected, commit=False)
        save_dq_result(connection, run_id, source, "customer_geography_present",
                       "failed" if missing_geo else "passed", len(records), missing_geo, commit=False)
        inserted = connection.executemany("""
            INSERT OR IGNORE INTO raw_customers (
                customer_id, customer_unique_id, customer_zip_code_prefix,
                customer_city, customer_city_norm, customer_state, run_id, loaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, records).rowcount
        finish_load(connection, run_id, "success", inserted, rejected)
        return inserted
    except Exception as error:
        connection.rollback()
        finish_load(connection, run_id, "failed", error_message=str(error))
        raise
    finally:
        connection.close()


CITY_DEMAND_SQL = """
WITH city_demand AS (
    SELECT
        CASE
            WHEN c.customer_state = 'SP' AND c.customer_city_norm = 'sao paulo'
                 THEN 'sao_paulo'
            WHEN c.customer_state = 'RJ' AND c.customer_city_norm = 'rio de janeiro'
                 THEN 'rio_de_janeiro'
        END AS city,
        date(o.order_purchase_timestamp, 'weekday 0', '-6 days') AS week_start,
        COALESCE(dim.category_name, p.product_category_name, 'uncategorized') AS category,
        COUNT(*) AS order_quantity,
        COUNT(DISTINCT o.order_id) AS order_count,
        ROUND(SUM(COALESCE(i.price, 0)), 2) AS sales_value
    FROM raw_orders o
    JOIN raw_customers c ON c.customer_id = o.customer_id
    JOIN raw_order_items i ON i.order_id = o.order_id
    JOIN raw_products p ON p.product_id = i.product_id
    LEFT JOIN dim_product_category dim
           ON dim.source_category_name = p.product_category_name
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
      AND o.order_purchase_timestamp IS NOT NULL
      AND (
          (c.customer_state = 'SP' AND c.customer_city_norm = 'sao paulo')
          OR
          (c.customer_state = 'RJ' AND c.customer_city_norm = 'rio de janeiro')
      )
    GROUP BY city, week_start, category
), city_weather AS (
    SELECT
        city,
        date(weather_date, 'weekday 0', '-6 days') AS week_start,
        AVG(temperature_mean) AS temperature_mean,
        SUM(precipitation_sum) AS precipitation_sum,
        COUNT(DISTINCT weather_date) AS days_count,
        COUNT(temperature_mean) AS temp_days,
        COUNT(precipitation_sum) AS precip_days
    FROM raw_weather
    WHERE city IN ('sao_paulo', 'rio_de_janeiro')
    GROUP BY city, week_start
)
SELECT
    d.city, d.week_start, d.category,
    d.order_quantity, d.order_count, d.sales_value,
    CASE WHEN w.days_count = 7 AND w.temp_days = 7
         THEN ROUND(w.temperature_mean, 3) ELSE NULL END,
    CASE WHEN w.days_count = 7 AND w.precip_days = 7
         THEN ROUND(w.precipitation_sum, 3) ELSE NULL END,
    COALESCE(w.days_count, 0)
FROM city_demand d
LEFT JOIN city_weather w
  ON w.city = d.city AND w.week_start = d.week_start
"""


def build_city_mart() -> int:
    """Перестраивает городскую витрину атомарно, не затрагивая общую витрину."""
    connection = create_connection()
    try:
        ensure_schema(connection)
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT COUNT(*) FROM raw_customers").fetchone()[0] == 0:
            raise ValueError("raw_customers пуста: сначала запустите load_customers()")
        sync_category_dimension(connection)
        connection.execute("DELETE FROM mart_city_weekly_demand")
        connection.execute("""
            INSERT INTO mart_city_weekly_demand (
                city, week_start, category, order_quantity, order_count,
                sales_value, temperature_mean, precipitation_sum, weather_days
            )
        """ + CITY_DEMAND_SQL)

        city_rows = connection.execute("""
            SELECT city, COUNT(*), COUNT(DISTINCT week_start),
                   SUM(order_quantity), ROUND(SUM(sales_value),2),
                   COUNT(DISTINCT CASE WHEN weather_days = 7 THEN week_start END)
            FROM mart_city_weekly_demand
            GROUP BY city ORDER BY city
        """).fetchall()
        expected = connection.execute("""
            SELECT COUNT(*) FROM raw_order_items i
            JOIN raw_orders o ON o.order_id = i.order_id
            JOIN raw_customers c ON c.customer_id = o.customer_id
            JOIN raw_products p ON p.product_id = i.product_id
            WHERE o.order_status NOT IN ('canceled','unavailable')
              AND o.order_purchase_timestamp IS NOT NULL
              AND (
                (c.customer_state='SP' AND c.customer_city_norm='sao paulo') OR
                (c.customer_state='RJ' AND c.customer_city_norm='rio de janeiro')
              )
        """).fetchone()[0]
        actual = sum(int(row[3]) for row in city_rows)
        if actual != expected:
            raise AssertionError(
                f"Расхождение товарных позиций в JOIN: {actual} != {expected}"
            )
        connection.commit()
        for city, count, weeks, quantity, sales, weather_weeks in city_rows:
            print(f"{city}: {count} строк, {weeks} недель, "
                  f"{quantity} позиций, {sales} BRL, "
                  f"недель с полной погодой: {weather_weeks}")
        count = sum(int(row[1]) for row in city_rows)
        print(f"Городская витрина: {count} строк; контроль JOIN: {actual} = {expected}")
        return count
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    load_customers()
    build_city_mart()
