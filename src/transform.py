
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from src.db import create_connection


def get_season(month):
    if month in (12, 1, 2):
        return "summer"
    if month in (3, 4, 5):
        return "autumn"
    if month in (6, 7, 8):
        return "winter"
    return "spring"


def get_week_start(value):
    return value - timedelta(days=value.weekday())


def get_special_dates(year):
    november_first = date(year, 11, 1)
    # Black Friday follows the fourth Thursday of November.
    black_friday = november_first + timedelta(
        days=(3 - november_first.weekday()) % 7 + 22
    )

    may_first = date(year, 5, 1)
    mothers_day = may_first + timedelta(
        days=(6 - may_first.weekday()) % 7 + 7
    )

    august_first = date(year, 8, 1)
    fathers_day = august_first + timedelta(
        days=(6 - august_first.weekday()) % 7 + 7
    )

    return {
        "black_friday": black_friday,
        "mothers_day": mothers_day,
        "fathers_day": fathers_day,
    }


def commercial_flags(week_start):
    week_end = week_start + timedelta(days=6)
    events = [get_special_dates(year) for year in {week_start.year, week_end.year}]
    return {
        event: int(any(week_start <= dates[event] <= week_end for dates in events))
        for event in events[0]
    }


def days_to_next_holiday(week_start, holiday_dates):
    return min(((day - week_start).days for day in holiday_dates if day >= week_start),
               default=None)


def sync_category_dimension(connection):
    now = datetime.now(timezone.utc).isoformat()

    connection.execute("""
        INSERT OR IGNORE INTO dim_product_category (
            source_category_name,
            category_name,
            category_name_english,
            created_at
        )
        SELECT
            p.product_category_name,
            COALESCE(
                t.product_category_name_english,
                CASE p.product_category_name
                    WHEN 'pc_gamer' THEN 'gaming_pc'
                    WHEN 'portateis_cozinha_e_preparadores_de_alimentos'
                        THEN 'portable_kitchen_appliances'
                    ELSE p.product_category_name
                END
            ),
            COALESCE(
                t.product_category_name_english,
                CASE p.product_category_name
                    WHEN 'pc_gamer' THEN 'gaming_pc'
                    WHEN 'portateis_cozinha_e_preparadores_de_alimentos'
                        THEN 'portable_kitchen_appliances'
                    ELSE p.product_category_name
                END
            ),
            ?
        FROM (
            SELECT DISTINCT product_category_name
            FROM raw_products
            WHERE product_category_name IS NOT NULL
        ) p
        LEFT JOIN raw_product_category_translation t
          ON p.product_category_name = t.product_category_name
    """, (now,))

def build_mart():
    connection = create_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")
        orders = connection.execute("""
            SELECT order_id, order_status, order_purchase_timestamp
            FROM raw_orders
            WHERE order_status NOT IN ('canceled', 'unavailable')
              AND order_purchase_timestamp IS NOT NULL
        """).fetchall()

        items = connection.execute("""
            SELECT order_id, product_id, price
            FROM raw_order_items
        """).fetchall()

        products = dict(connection.execute("""
            SELECT product_id, product_category_name
            FROM raw_products
        """).fetchall())

        sync_category_dimension(connection)

        category_names = dict(connection.execute("""
            SELECT source_category_name, category_name
            FROM dim_product_category
        """).fetchall())

        order_dates = {}

        for order_id, status, timestamp in orders:
            try:
                order_dates[order_id] = datetime.fromisoformat(
                    timestamp[:19]
                ).date()
            except (ValueError, TypeError):
                continue

        demand = defaultdict(
            lambda: {
                "quantity": 0,
                "orders": set(),
                "sales": 0.0,
            }
        )

        for order_id, product_id, price in items:
            if order_id not in order_dates:
                continue

            if product_id not in products:
                continue

            raw_category = products[product_id]
            category = (
                category_names.get(raw_category)
                if raw_category
                else None
            )
            category = category or raw_category or "uncategorized"

            purchase_date = order_dates[order_id]
            week_start = get_week_start(purchase_date)
            key = (week_start.isoformat(), category)

            demand[key]["quantity"] += 1
            demand[key]["orders"].add(order_id)
            demand[key]["sales"] += float(price or 0)

        weather_rows = connection.execute("""
            SELECT weather_date, temperature_mean, precipitation_sum
            FROM raw_weather
        """).fetchall()

        daily_weather = defaultdict(
            lambda: {"temperatures": [], "precipitation": []}
        )

        for weather_date, temperature, precipitation in weather_rows:
            try:
                day = date.fromisoformat(weather_date)
            except (ValueError, TypeError):
                continue

            if temperature is not None:
                daily_weather[day]["temperatures"].append(temperature)

            if precipitation is not None:
                daily_weather[day]["precipitation"].append(precipitation)

        weekly_weather = defaultdict(
            lambda: {"temperatures": [], "precipitation": []}
        )

        for day, values in daily_weather.items():
            week = get_week_start(day).isoformat()

            if values["temperatures"]:
                weekly_weather[week]["temperatures"].append(
                    sum(values["temperatures"])
                    / len(values["temperatures"])
                )

            if values["precipitation"]:
                weekly_weather[week]["precipitation"].append(
                    sum(values["precipitation"])
                    / len(values["precipitation"])
                )

        holiday_rows = connection.execute("""
            SELECT holiday_date, holiday_name
            FROM raw_holidays
            WHERE country_code = 'BR'
        """).fetchall()

        holidays = []

        for holiday_date, name in holiday_rows:
            try:
                holidays.append(
                    (date.fromisoformat(holiday_date), name)
                )
            except (ValueError, TypeError):
                continue

        holiday_dates = {day for day, _ in holidays}
        calendars = {}

        rows = []

        for (week_text, category), values in sorted(demand.items()):
            week_start = date.fromisoformat(week_text)
            week_end = week_start + timedelta(days=6)
            weather = weekly_weather[week_text]

            if week_start not in calendars:
                calendars[week_start] = (
                    [name for day, name in holidays if week_start <= day <= week_end],
                    days_to_next_holiday(week_start, holiday_dates),
                    commercial_flags(week_start),
                )
            week_holidays, distance, special_flags = calendars[week_start]

            rows.append((
                week_text,
                category,
                values["quantity"],
                len(values["orders"]),
                round(values["sales"], 2),
                (
                    sum(weather["temperatures"])
                    / len(weather["temperatures"])
                    if weather["temperatures"] else None
                ),
                (
                    sum(weather["precipitation"])
                    if weather["precipitation"] else None
                ),
                int(bool(week_holidays)),
                ", ".join(sorted(set(week_holidays))) or None,
                distance,
                special_flags["black_friday"],
                special_flags["mothers_day"],
                special_flags["fathers_day"],
                week_start.isocalendar().week,
                week_start.month,
                (week_start.month - 1) // 3 + 1,
                get_season(week_start.month),
            ))

        connection.execute("DELETE FROM mart_weekly_demand")

        connection.executemany("""
            INSERT INTO mart_weekly_demand (
                week_start, category, order_quantity, order_count,
                sales_value, temperature_mean, precipitation_sum,
                is_holiday, holiday_name, days_to_holiday,
                is_black_friday, is_mothers_day, is_fathers_day,
                week_of_year, month, quarter, season
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)

        connection.commit()

        count = connection.execute("""
            SELECT COUNT(*) FROM mart_weekly_demand
        """).fetchone()[0]

        print(f"Mart rows: {count}")

        return count

    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    build_mart()
