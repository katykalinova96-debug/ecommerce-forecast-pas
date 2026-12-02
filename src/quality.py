"""Repeatable quality checks over persisted Raw and Mart tables."""
from datetime import date

from src.db import finish_load, generate_run_id, save_dq_result, start_load
from src.transform import commercial_flags, days_to_next_holiday

KEYS = {
    "raw_orders": "order_id",
    "raw_order_items": "order_id, order_item_id",
    "raw_products": "product_id",
    "raw_product_category_translation": "product_category_name",
    "raw_customers": "customer_id",
    "raw_weather": "city, weather_date",
    "raw_holidays": "country_code, holiday_date, holiday_name",
    "dim_product_category": "source_category_name",
    "mart_weekly_demand": "week_start, category",
    "mart_city_weekly_demand": "city, week_start, category",
}
ORDER_STATUSES = (
    "'approved','canceled','created','delivered','invoiced',"
    "'processing','shipped','unavailable'"
)
ACCEPTED_ITEMS = """
    FROM raw_order_items i
    JOIN raw_orders o USING(order_id)
    JOIN raw_products p USING(product_id)
    WHERE o.order_status NOT IN ('canceled','unavailable')
      AND datetime(o.order_purchase_timestamp) IS NOT NULL
"""


def run_quality(connection, cities, *, marts=True):
    source = "quality" if marts else "raw_quality"
    run_id = generate_run_id(source)
    start_load(connection, run_id, source)
    summary = {"passed": 0, "warning": 0, "failed": 0}

    def report(source, name, checked, violations, detail="", severity="failed"):
        status = severity if violations else "passed"
        summary[status] += 1
        save_dq_result(connection, run_id, source, name, status,
                       checked, violations, detail, commit=False)

    def predicate(table, name, condition, severity="failed"):
        checked, violations = connection.execute(
            f"SELECT COUNT(*), COUNT(CASE WHEN {condition} THEN 1 END) FROM {table}"
        ).fetchone()
        report(table, name, checked, violations, condition, severity)

    try:
        for table, keys in KEYS.items():
            if not marts and table.startswith(("mart_", "dim_")):
                continue
            predicate(table, "required_key",
                      " OR ".join(f"trim({key}) IS NULL OR trim({key})=''"
                                  for key in keys.split(", ")))
            checked = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            groups = connection.execute(
                f"SELECT COUNT(*) FROM (SELECT 1 FROM {table} GROUP BY {keys})"
            ).fetchone()[0]
            report(table, "unique_key", checked, checked - groups, keys)

        predicate("raw_orders", "purchase_date", "datetime(order_purchase_timestamp) IS NULL")
        predicate("raw_orders", "allowed_status",
                  f"order_status IS NULL OR order_status NOT IN ({ORDER_STATUSES})")
        for field in ("order_approved_at", "order_delivered_carrier_date",
                      "order_delivered_customer_date", "order_estimated_delivery_date"):
            predicate("raw_orders", f"{field}_valid",
                      f"{field} IS NOT NULL AND datetime({field}) IS NULL")
        predicate("raw_order_items", "valid_quantity_key", "order_item_id <= 0")
        predicate("raw_order_items", "shipping_date", "datetime(shipping_limit_date) IS NULL")
        predicate("raw_order_items", "valid_price", "price IS NULL OR price < 0")
        predicate("raw_order_items", "valid_freight", "freight_value IS NULL OR freight_value < 0")
        predicate("raw_products", "missing_category",
                  "product_category_name IS NULL OR trim(product_category_name)=''", "warning")
        predicate("raw_products", "untranslated_category", """product_category_name IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM raw_product_category_translation t
                  WHERE t.product_category_name=raw_products.product_category_name)""", "warning")
        predicate("raw_customers", "required_geography",
                  "customer_city_norm IS NULL OR customer_city_norm='' OR length(customer_state)!=2")
        for table, parent, key in (
            ("raw_order_items", "raw_orders", "order_id"),
            ("raw_order_items", "raw_products", "product_id"),
            ("raw_orders", "raw_customers", "customer_id"),
        ):
            predicate(table, f"reference_{parent}",
                      f"NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{key}={table}.{key})")
        for table, field in (("raw_holidays", "holiday_date"), ("raw_weather", "weather_date")):
            predicate(table, "valid_date", f"{field} IS NOT date({field}, '+0 days')")
        predicate("raw_weather", "valid_measurements",
                  "temperature_mean IS NULL OR precipitation_sum IS NULL OR precipitation_sum<0")

        registered = set(cities)
        observed = {row[0] for row in connection.execute("SELECT DISTINCT city FROM raw_weather")}
        report("raw_weather", "configured_cities", len(registered | observed),
               len(registered ^ observed), str(sorted(registered ^ observed)), "warning")
        for city in sorted(registered):
            low, high, days = connection.execute(
                """SELECT MIN(weather_date), MAX(weather_date), COUNT(*) FROM raw_weather
                   WHERE city=? AND weather_date=date(weather_date, '+0 days')""",
                (city,),
            ).fetchone()
            span = (date.fromisoformat(high) - date.fromisoformat(low)).days + 1 if low else 0
            report("raw_weather", f"daily_coverage_{city}", span, span - days, "Within observed span",
                   "warning")

        if marts:
            check_marts(connection, report, predicate)
        finish_load(connection, run_id, "warning" if summary["failed"] else "success")
    except Exception as error:
        connection.rollback()
        finish_load(connection, run_id, "failed", error_message=str(error))
        raise
    return summary


def check_marts(connection, report, predicate):
    expected = connection.execute("SELECT COUNT(*) " + ACCEPTED_ITEMS).fetchone()[0]
    city_expected = connection.execute("SELECT COUNT(*) " + ACCEPTED_ITEMS + """
        AND EXISTS (SELECT 1 FROM raw_customers c WHERE c.customer_id=o.customer_id AND
        ((c.customer_state='SP' AND c.customer_city_norm='sao paulo') OR
         (c.customer_state='RJ' AND c.customer_city_norm='rio de janeiro')))
    """).fetchone()[0]
    for table, target in (("mart_weekly_demand", expected),
                          ("mart_city_weekly_demand", city_expected)):
        actual = connection.execute(f"SELECT COALESCE(SUM(order_quantity),0) FROM {table}").fetchone()[0]
        report(table, "item_reconciliation", target, abs(actual - target), f"Mart={actual}")
        predicate(table, "valid_week_and_measures", """strftime('%w',week_start) IS NOT '1'
                  OR order_quantity<1 OR order_count<1 OR order_count>order_quantity OR sales_value<0""")
    predicate("mart_city_weekly_demand", "weather_coverage",
              "weather_days!=7 OR temperature_mean IS NULL OR precipitation_sum IS NULL",
              "warning")
    checked, violations = connection.execute("""
        WITH weather AS (
            SELECT city, date(weather_date,'weekday 0','-6 days') AS week_start,
                   COUNT(*) AS days,
                   CASE WHEN COUNT(temperature_mean)=7 THEN ROUND(AVG(temperature_mean),3) END AS temp,
                   CASE WHEN COUNT(precipitation_sum)=7 THEN ROUND(SUM(precipitation_sum),3) END AS rain
            FROM raw_weather GROUP BY city, week_start
        )
        SELECT COUNT(*), COUNT(CASE WHEN m.weather_days!=COALESCE(w.days,0)
                    OR m.temperature_mean IS NOT w.temp OR m.precipitation_sum IS NOT w.rain THEN 1 END)
        FROM mart_city_weekly_demand m LEFT JOIN weather w USING(city,week_start)
    """).fetchone()
    report("mart_city_weekly_demand", "weather_join_consistency", checked, violations,
           "Join on exact city and Monday. Temperature and rain verified")
    weekly = list(connection.execute("""
        SELECT week_start, SUM(order_quantity), MIN(days_to_holiday),
               MIN(is_black_friday), MIN(is_mothers_day), MIN(is_fathers_day)
        FROM mart_weekly_demand GROUP BY week_start ORDER BY week_start
    """))
    if not weekly:
        report("mart_weekly_demand", "series_present", 1, 1)
        return
    dates = [date.fromisoformat(row[0]) for row in weekly]
    span = (dates[-1] - dates[0]).days // 7 + 1
    report("mart_weekly_demand", "global_week_coverage", span, span - len(dates),
           "Weeks without any category observations", "warning")
    holidays = [date.fromisoformat(row[0]) for row in connection.execute(
        "SELECT DISTINCT holiday_date FROM raw_holidays WHERE country_code='BR' AND date(holiday_date) IS NOT NULL"
    )]
    calendar_errors = 0
    anomalies = []
    for index, (week, quantity, distance, black, mother, father) in enumerate(weekly):
        day = dates[index]
        flags = commercial_flags(day)
        calendar_errors += int(
            distance != days_to_next_holiday(day, holidays)
            or (black, mother, father) != tuple(flags[name] for name in
                ("black_friday", "mothers_day", "fathers_day"))
        )
        if index and (day - dates[index - 1]).days == 7:
            previous = weekly[index - 1][1]
            if previous >= 100 and (quantity <= previous / 2 or quantity >= 2 * previous):
                anomalies.append(week)
    report("mart_weekly_demand", "calendar_rules", len(weekly), calendar_errors)
    report("mart_weekly_demand", "abrupt_weekly_change", len(weekly) - 1, len(anomalies),
           ", ".join(anomalies), "warning")
