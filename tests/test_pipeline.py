import os
from contextlib import closing
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.city_weather import ensure_schema, normalize_city
from src.config import settings
from src.db import create_connection, init_db
from src.extract.olist import process_orders
from src.forecast import MODELS, ensure_forecast_schema, evaluate, load_series, predict, score
from src.metadata import LINEAGE, refresh_catalog
from src.quality import run_quality
from src.transform import commercial_flags, days_to_next_holiday, get_special_dates


class CalendarTests(unittest.TestCase):
    def test_commercial_dates(self):
        self.assertEqual(get_special_dates(2019)["black_friday"], date(2019, 11, 29))
        self.assertEqual(get_special_dates(2017)["black_friday"], date(2017, 11, 24))
        self.assertEqual(get_special_dates(2018)["mothers_day"], date(2018, 5, 13))
        self.assertEqual(get_special_dates(2018)["fathers_day"], date(2018, 8, 12))
        self.assertEqual(commercial_flags(date(2017, 11, 20))["black_friday"], 1)
        self.assertEqual(commercial_flags(date(2017, 11, 27))["black_friday"], 0)

    def test_next_holiday_ignores_past_dates(self):
        holidays = [date(2017, 12, 8), date(2017, 12, 25)]
        self.assertEqual(days_to_next_holiday(date(2017, 12, 11), holidays), 14)
        self.assertEqual(days_to_next_holiday(date(2017, 12, 25), holidays), 0)
        self.assertIsNone(days_to_next_holiday(date(2017, 12, 26), holidays))

    def test_city_fold(self):
        self.assertEqual(normalize_city("  SÃO   Paulo "), "sao paulo")


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.config = settings()["forecast"]
        self.series = pd.Series([index % 13 + index for index in range(55)],
                                index=pd.date_range("2017-01-02", periods=55, freq="W-MON"))

    def test_horizons_and_comparable_origins(self):
        for horizon in range(1, 5):
            config = {**self.config, "horizon": horizon}
            values, backtest, metrics, note = evaluate(self.series, config)
            self.assertIsNone(note)
            self.assertEqual(len(values), horizon * len(MODELS))
            self.assertEqual(len(metrics), horizon * len(MODELS))
            origins = [{row[1] for row in backtest if row[0] == name} for name in MODELS]
            self.assertEqual(set.intersection(*origins), origins[0])
            self.assertEqual(len(origins[0]), 12)
            for _, origin, step, week, _, _ in backtest:
                self.assertEqual(pd.Timestamp(week) - pd.Timestamp(origin), pd.Timedelta(weeks=step))
                self.assertLessEqual(pd.Timestamp(week), self.series.index[-1])

    def test_held_out_values_are_not_inputs(self):
        changed = self.series.copy()
        changed.iloc[-4:] *= 100
        expected = evaluate(self.series, self.config)[1]
        comparison = evaluate(changed, self.config)[1]
        origin = str(self.series.index[-5].date())
        for model in MODELS:
            baseline = [row for row in expected if row[0] == model and row[1] == origin]
            revised = [row for row in comparison if row[0] == model and row[1] == origin]
            self.assertEqual(len(baseline), 4)
            self.assertEqual([row[-1] for row in baseline], [row[-1] for row in revised])
            self.assertNotEqual(baseline[0][4], revised[0][4])

    def test_multiple_steps_reuse_predictions(self):
        train = self.series.iloc[:-4]
        dates = self.series.index[-4:]
        from src.forecast import advance

        class AddOne:
            def predict(self, rows):
                return [rows[0][0] + 1]

        self.assertEqual(advance(train.tolist(), dates, AddOne(), [1], {}),
                         [train.iloc[-1] + i for i in range(1, 5)])
        self.assertEqual(predict(train, dates, MODELS[0], self.config, {}),
                         [train.iloc[-1]] * 4)

    def test_fallback_and_zero_wape_denominator(self):
        future, backtest, metrics, note = evaluate(self.series.iloc[:2], self.config)
        self.assertEqual({row[0] for row in future}, {"Naive"})
        self.assertFalse(backtest or metrics)
        self.assertIn("Naive", note)
        self.assertEqual(score([(0, 9.0)]), (1, 9.0, 9.0, None))


class WarehouseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        env = patch.dict(os.environ, {"OLIST_DB": str(self.directory / "fixture.db")})
        env.start()
        self.addCleanup(env.stop)
        init_db()
        connection = create_connection()
        self.addCleanup(connection.close)
        self.connection = connection
        ensure_schema(connection)
        ensure_forecast_schema(connection)

    def test_csv_addition_rejection_late_arrival_and_replay(self):
        from src.extract.olist import ORDERS_COLUMNS

        header = ",".join(ORDERS_COLUMNS)
        row = lambda key, day: f"{key},buyer,delivered,{day} 12:00:00,,,,"
        filename = self.directory / "olist_orders_dataset.csv"
        filename.write_text(f"{header}\n{row('first', '2018-03-05')}\n")
        self.assertEqual(process_orders(self.connection, filename), 1)
        self.assertEqual(process_orders(self.connection, filename), 0)
        filename.write_text(f"{header},extra\n{row('late', '2018-02-05')},x\n")
        self.assertEqual(process_orders(self.connection, filename), 1)
        filename.write_text("order_id\nrejected\n")
        with self.assertRaises(ValueError):
            process_orders(self.connection, filename)
        log = self.connection.execute("""
            SELECT change_type, validation_status, load_log.status
            FROM schema_change_log JOIN load_log USING(run_id)
        """).fetchall()
        self.assertIn(("column_added", "accepted", "success"), log)
        self.assertIn(("required_column_missing", "blocked", "failed"), log)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0], 2)
        self.assertEqual(self.connection.execute("SELECT watermark FROM load_state").fetchone()[0],
                         "2018-03-05 12:00:00")

    def test_missing_global_week_cannot_be_zero_filled(self):
        self.connection.execute("""
            INSERT INTO mart_weekly_demand(week_start,category,order_quantity,order_count,sales_value)
            VALUES ('2018-08-06','a',1,1,1)
        """)
        with self.assertRaisesRegex(ValueError, "непокрытые"):
            load_series(self.connection, {"start": "2018-08-06", "cutoff": "2018-08-13"})

    def test_catalog_and_quality_registry(self):
        datasets, edges, _ = refresh_catalog(self.connection)
        self.assertGreater(datasets, 12)
        self.assertEqual(edges, len(LINEAGE))
        self.assertIn(("raw_customers", "mart_city_weekly_demand"), LINEAGE)
        self.assertIn(("mart_weekly_demand", "forecast_history"), LINEAGE)
        code = Path("src/city_weather.py").read_text(encoding="utf-8-sig")
        for source in ("raw_customers", "raw_orders", "raw_order_items", "raw_products",
                       "dim_product_category", "raw_weather"):
            self.assertIn(source, code)
            self.assertIn((source, "mart_city_weekly_demand"), LINEAGE)
        results = run_quality(self.connection, ["sao_paulo"], marts=False)
        self.assertEqual(results["warning"], 1)
        self.assertEqual(self.connection.execute(
            "SELECT failed_rows FROM dq_results WHERE check_name='configured_cities'"
        ).fetchone(), (1,))
