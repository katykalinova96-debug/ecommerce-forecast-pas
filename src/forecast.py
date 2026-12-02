"""Category demand forecasts with rolling-origin, multi-step evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.db import utc_now
from src.transform import commercial_flags

MODELS = ("Naive", "Ridge", "Ridge + календарь")
METHOD_VERSION = 1


def ensure_forecast_schema(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS forecast_runs(
            run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, start TEXT NOT NULL,
            cutoff TEXT NOT NULL, horizon INTEGER NOT NULL, settings TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS forecast_series(
            run_id TEXT REFERENCES forecast_runs, category TEXT, weeks INTEGER NOT NULL,
            positive_weeks INTEGER NOT NULL, limitation TEXT,
            PRIMARY KEY(run_id,category)
        );
        CREATE TABLE IF NOT EXISTS forecast_history(
            run_id TEXT REFERENCES forecast_runs, category TEXT, week_start TEXT,
            quantity INTEGER NOT NULL, PRIMARY KEY(run_id,category,week_start)
        );
        CREATE TABLE IF NOT EXISTS forecast_values(
            run_id TEXT REFERENCES forecast_runs, category TEXT, model TEXT, step INTEGER,
            week_start TEXT NOT NULL, forecast REAL NOT NULL, PRIMARY KEY(run_id,category,model,step)
        );
        CREATE TABLE IF NOT EXISTS forecast_backtest(
            run_id TEXT REFERENCES forecast_runs, category TEXT, model TEXT, origin TEXT,
            step INTEGER, week_start TEXT NOT NULL, actual INTEGER NOT NULL, forecast REAL NOT NULL,
            PRIMARY KEY(run_id,category,model,origin,step)
        );
        CREATE TABLE IF NOT EXISTS forecast_metrics(
            run_id TEXT REFERENCES forecast_runs, category TEXT, model TEXT, step INTEGER,
            origins INTEGER NOT NULL, mae REAL NOT NULL, rmse REAL NOT NULL, wape REAL,
            PRIMARY KEY(run_id,category,model,step)
        );
    """)


def load_series(connection, config):
    mart = pd.read_sql_query("""
        SELECT week_start, category, order_quantity FROM mart_weekly_demand
        WHERE week_start BETWEEN ? AND ? ORDER BY week_start, category
    """, connection, params=(config["start"], config["cutoff"]))
    if mart.empty:
        raise ValueError("Нет наблюдений витрины в выбранном диапазоне")
    observed = pd.DatetimeIndex(pd.to_datetime(mart["week_start"].unique())).sort_values()
    grid = pd.date_range(config["start"], config["cutoff"], freq="W-MON")
    if len(grid) == 0 or grid[0] != pd.Timestamp(config["start"]) or grid[-1] != pd.Timestamp(config["cutoff"]):
        raise ValueError("Границы прогноза должны быть понедельниками")
    if not observed.equals(grid):
        missing = grid.difference(observed).strftime("%Y-%m-%d").tolist()
        raise ValueError(f"В общей витрине есть непокрытые недели: {missing}")
    if mart["order_quantity"].isna().any() or (mart["order_quantity"] < 0).any():
        raise ValueError("В витрине встретились отсутствующие или отрицательные объёмы")
    series = {}
    for category, rows in mart.groupby("category", sort=True):
        quantities = rows.set_index(pd.to_datetime(rows["week_start"]))["order_quantity"]
        series[category] = quantities.reindex(grid[grid >= quantities.index.min()], fill_value=0)
    return series


def calendar_rows(index):
    rows = {}
    for stamp in index:
        angle = 2 * np.pi * (stamp.isocalendar().week - 1) / 52.18
        flags = commercial_flags(stamp.date())
        rows[stamp] = (np.sin(angle), np.cos(angle), *flags.values())
    return rows


def features(history, lags, calendar=()):
    return [history[-lag] for lag in lags] + [np.mean(history[-max(lags):]), *calendar]


def advance(history, dates, model, lags, calendar):
    values = list(history)
    forecasts = []
    for day in dates:
        estimate = max(0.0, float(model.predict([features(values, lags, calendar.get(day, ()))])[0]))
        values.append(estimate)
        forecasts.append(estimate)
    return forecasts


def predict(train, future_dates, model_name, config, calendar):
    if model_name == MODELS[0]:
        return [float(train.iloc[-1])] * len(future_dates)
    lags = config["lags"]
    lookback = max(lags)
    active_calendar = calendar if model_name == MODELS[2] else {}
    values = train.to_numpy(dtype=float)
    matrix = [
        features(values[:index], lags, active_calendar.get(day, ()))
        for index, day in enumerate(train.index) if index >= lookback
    ]
    model = make_pipeline(StandardScaler(), Ridge(alpha=config["alpha"]))
    model.fit(matrix, values[lookback:])
    return advance(values, future_dates, model, lags, active_calendar)


def score(pairs):
    actual, forecast = np.asarray(pairs, dtype=float).T
    error = actual - forecast
    total = np.abs(actual).sum()
    return len(actual), float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error**2))), (
        float(100 * np.abs(error).sum() / total) if total else None
    )


def evaluate(series, config):
    horizon = config["horizon"]
    future = pd.date_range(series.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    calendar = calendar_rows(series.index.append(future))
    last_origin = len(series) - horizon
    possible = range(max(1, last_origin - config["test_origins"] + 1), last_origin + 1)
    min_train = max(config["min_train_weeks"], max(config["lags"]) + 2)

    def supports_ridge(train):
        return len(train) >= min_train and (train > 0).sum() >= config["min_positive_weeks"]

    common = [origin for origin in possible if supports_ridge(series.iloc[:origin])]
    candidates = MODELS if supports_ridge(series) else MODELS[:1]
    origins = common if common else list(possible)
    validation_models = candidates if common else MODELS[:1]
    limitation = None
    if len(candidates) == 1:
        limitation = "Недостаточно недель или ненулевых наблюдений для Ridge. Использован Naive."
    elif not common:
        limitation = "Данных хватает для обучения Ridge, но нет сопоставимых точек проверки."
    if not origins:
        limitation = (limitation or "") + " Недостаточно истории для временной проверки."

    predictions = []
    backtest = []
    metrics = []
    for model in validation_models:
        by_step = [[] for _ in range(horizon)]
        for origin in origins:
            train = series.iloc[:origin]
            actual = series.iloc[origin:origin + horizon]
            values = predict(train, actual.index, model, config, calendar)
            for step, (day, target, estimate) in enumerate(zip(actual.index, actual, values), 1):
                backtest.append((model, str(train.index[-1].date()), step, str(day.date()), int(target), estimate))
                by_step[step - 1].append((target, estimate))
        metrics.extend((model, step, *score(pairs)) for step, pairs in enumerate(by_step, 1) if pairs)
    for model in candidates:
        values = predict(series, future, model, config, calendar)
        predictions.extend((model, step, str(day.date()), estimate)
                           for step, (day, estimate) in enumerate(zip(future, values), 1))
    return predictions, backtest, metrics, limitation


def forecast(connection, config, output):
    ensure_forecast_schema(connection)
    config = {name: config[name] for name in ("start", "cutoff", "horizon",
              "test_origins", "min_train_weeks", "min_positive_weeks", "alpha", "lags")}
    if not (1 <= config["horizon"] <= 4 and config["test_origins"] >= 1
            and config["lags"] and min(config["lags"]) >= 1 and config["alpha"] > 0
            and config["min_positive_weeks"] >= 1 and config["min_train_weeks"] >= 2):
        raise ValueError("Некорректны горизонт, лаги, параметры Ridge или размер проверки")
    series = load_series(connection, config)
    setup = json.dumps({**config, "method_version": METHOD_VERSION}, sort_keys=True)
    digest = hashlib.sha256(setup.encode())
    for category, values in series.items():
        digest.update(values.to_csv(header=False).encode())
        digest.update(category.encode())
    run_id = digest.hexdigest()[:20]
    tables = ("forecast_series", "forecast_history", "forecast_values", "forecast_backtest", "forecast_metrics")
    if not connection.execute("SELECT 1 FROM forecast_runs WHERE run_id=?", (run_id,)).fetchone():
        records = {table: [] for table in tables}
        for category, values in series.items():
            forecasts, backtest, metrics, limitation = evaluate(values, config)
            prefix = (run_id, category)
            records["forecast_series"].append((*prefix, len(values), int((values > 0).sum()), limitation))
            records["forecast_history"].extend((*prefix, str(day.date()), int(value)) for day, value in values.items())
            records["forecast_values"].extend((*prefix, *row) for row in forecasts)
            records["forecast_backtest"].extend((*prefix, *row) for row in backtest)
            records["forecast_metrics"].extend((*prefix, *row) for row in metrics)
        with connection:
            connection.execute("INSERT OR IGNORE INTO forecast_runs VALUES (?,?,?,?,?,?)",
                               (run_id, utc_now(), config["start"], config["cutoff"], config["horizon"], setup))
            for table, rows in records.items():
                if rows:
                    placeholders = ",".join("?" for _ in rows[0])
                    connection.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({placeholders})", rows)
    directory = Path(output) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    for table in ("forecast_runs", *tables):
        frame = pd.read_sql_query(f"SELECT * FROM {table} WHERE run_id=?", connection, params=(run_id,))
        frame.to_csv(directory / f"{table}.csv", index=False, encoding="utf-8-sig")
    return run_id, len(series)
