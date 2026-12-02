import json
from contextlib import closing
import sqlite3
import unittest

from streamlit.testing.v1 import AppTest

from src.db import database_path, ROOT


class DashboardTests(unittest.TestCase):
    def test_category_horizon_and_model_filter(self):
        path = database_path()
        if not path.is_file():
            self.skipTest("Подготовьте рабочую базу командой pipeline.py run")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='forecast_runs'").fetchone():
                self.skipTest("Для проверки интерфейса нужен сохранённый прогноз")
            row = db.execute("""
                SELECT run_id FROM forecast_runs WHERE horizon=4 ORDER BY created_at DESC LIMIT 1
            """).fetchone()
            if not row:
                self.skipTest("Для проверки интерфейса нужен эксперимент на четыре недели")
            run_id = row[0]
            category = db.execute("""
                SELECT category FROM forecast_values WHERE run_id=? AND model='Ridge'
                  AND category!='bed_bath_table' ORDER BY category LIMIT 1
            """, (run_id,)).fetchone()[0]
            expected = db.execute("""
                SELECT week_start, forecast FROM forecast_values
                WHERE run_id=? AND category=? AND model='Naive' ORDER BY step LIMIT 2
            """, (run_id, category)).fetchall()

        app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 5)
        app.tabs[1].selectbox[0].select(run_id).run()
        app.tabs[1].selectbox[1].select(category)
        app.tabs[1].selectbox[2].select(2).run()
        app.tabs[1].multiselect[0].set_value(["Naive"]).run()
        self.assertFalse(app.exception)
        forecast_tab = app.tabs[1]
        frame = forecast_tab.dataframe[0].value
        self.assertEqual(frame["model"].tolist(), ["Naive", "Naive"])
        self.assertEqual(list(zip(frame["week_start"], frame["forecast"])), expected)
        metrics = forecast_tab.dataframe[1].value
        self.assertEqual(metrics["step"].tolist(), [1, 2])
        chart = forecast_tab.get("plotly_chart")[0]
        traces = json.loads(chart.proto.spec)["data"]
        self.assertEqual([trace["name"] for trace in traces], ["История", "Naive"])
        self.assertEqual(traces[1]["x"], [row[0] for row in expected])
