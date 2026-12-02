
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "warehouse.db"
OUT = ROOT / "data" / "forecast_results_checked"
START_DATE = pd.Timestamp("2017-01-02")
TEST_WEEKS = 12
MIN_TRAIN_WEEKS = 25
FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_8",
    "mean_4", "mean_8", "trend_4", "time_index",
    "week_sin", "week_cos", "month_sin", "month_cos",
    "holidays_in_week", "holiday_in_next_14_days", "holiday_in_next_28_days",
    "days_to_next_holiday", "black_friday_week",
]


def load_data():
    if not DB.is_file():
        raise FileNotFoundError(f"Не найдена SQLite-база: {DB}")
    with sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True) as con:
        mart = pd.read_sql_query("SELECT week_start, order_quantity FROM mart_weekly_demand", con)
        hol = pd.read_sql_query(
            "SELECT holiday_date FROM raw_holidays WHERE country_code='BR'", con
        )
    mart["week_start"] = pd.to_datetime(mart["week_start"], errors="coerce")
    mart["order_quantity"] = pd.to_numeric(mart["order_quantity"], errors="coerce")
    mart = mart.dropna(subset=["week_start", "order_quantity"])
    if mart.empty or (mart["order_quantity"] < 0).any():
        raise ValueError("Витрина пуста либо содержит отрицательные количества")
    weekly = mart.groupby("week_start")["order_quantity"].sum().sort_index()
    weekly = weekly.loc[weekly.index >= START_DATE]
    if weekly.empty or not (weekly.index.weekday == 0).all():
        raise ValueError("Ожидались недели с понедельника, начиная с 2017 года")
    all_weeks = pd.date_range(weekly.index.min(), weekly.index.max(), freq="W-MON")
    weekly = weekly.reindex(all_weeks).astype(float)
    if weekly.isna().any():
        missing = weekly.index[weekly.isna()].strftime("%Y-%m-%d").tolist()
        raise ValueError("Отсутствуют недели (нельзя считать нулевыми): " + ", ".join(missing[:15]))
    holidays = pd.DatetimeIndex(
        pd.to_datetime(hol["holiday_date"], errors="coerce").dropna().unique()
    ).sort_values()
    return weekly, holidays


def fourth_friday_november(year):
    first = pd.Timestamp(year=year, month=11, day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 21)


def calendar_features(dates, holidays):
    out = pd.DataFrame(index=dates)
    weeks = dates.isocalendar().week.to_numpy(dtype=float)
    months = dates.month.to_numpy(dtype=float)
    out["week_sin"] = np.sin(2 * np.pi * weeks / 52.18)
    out["week_cos"] = np.cos(2 * np.pi * weeks / 52.18)
    out["month_sin"] = np.sin(2 * np.pi * months / 12)
    out["month_cos"] = np.cos(2 * np.pi * months / 12)
    holiday_days = holidays.values.astype("datetime64[D]")
    in_week, next14, next28, days_to, bf = [], [], [], [], []
    for date in dates:
        day = np.datetime64(date.date(), "D")
        delta = (holiday_days - day).astype("timedelta64[D]").astype(int)
        future = delta[delta >= 0]
        in_week.append(int(np.sum((delta >= 0) & (delta <= 6))))
        next14.append(int(np.any((delta >= 0) & (delta <= 13))))
        next28.append(int(np.any((delta >= 0) & (delta <= 27))))
        days_to.append(int(future.min()) if len(future) else 365)
        black_friday = fourth_friday_november(date.year)
        bf.append(int(date <= black_friday <= date + pd.Timedelta(days=6)))
    out["holidays_in_week"] = in_week
    out["holiday_in_next_14_days"] = next14
    out["holiday_in_next_28_days"] = next28
    out["days_to_next_holiday"] = days_to
    out["black_friday_week"] = bf
    return out


def make_features(weekly, holidays):
    x = calendar_features(weekly.index, holidays)
    for lag in [1, 2, 3, 4, 8]:
        x[f"lag_{lag}"] = weekly.shift(lag)
    x["mean_4"] = weekly.shift(1).rolling(4, min_periods=4).mean()
    x["mean_8"] = weekly.shift(1).rolling(8, min_periods=8).mean()
    x["trend_4"] = x["mean_4"] - x["mean_8"]
    x["time_index"] = np.arange(len(x), dtype=float)
    x["actual"] = weekly
    return x


def new_model():
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=20.0))])


def score(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = actual - pred
    denom = np.abs(actual).sum()
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE_percent": float(100 * np.abs(err).sum() / denom) if denom else float("nan"),
    }


def audit_tail(weekly):
    rows = []
    for i in range(max(0, len(weekly)-16), len(weekly)):
        previous = weekly.iloc[max(0, i-8):i]
        median = float(previous.median()) if len(previous) >= 6 else np.nan
        value = float(weekly.iloc[i])
        ratio = value / median if np.isfinite(median) and median > 0 else np.nan
        rows.append({"week_start": weekly.index[i].strftime("%Y-%m-%d"),
                     "order_quantity": value, "median_previous_8": median,
                     "ratio_to_median": ratio})
    audit = pd.DataFrame(rows)
    extreme = []
    for i in range(len(weekly)-1, -1, -1):
        previous = weekly.iloc[max(0, i-8):i]
        if len(previous) < 6:
            break
        median = float(previous.median())
        if median > 0 and float(weekly.iloc[i]) < 0.25 * median:
            extreme.append(weekly.index[i])
        else:
            break
    suspect = None
    if len(extreme) >= 2:
        candidate_i = len(weekly)-len(extreme)-1
        if candidate_i >= 8:
            med = float(weekly.iloc[candidate_i-8:candidate_i].median())
            if med > 0 and float(weekly.iloc[candidate_i]) < 0.75 * med:
                suspect = weekly.index[candidate_i]
    audit["assessment"] = "наблюдение"
    audit.loc[audit["week_start"].isin([x.strftime("%Y-%m-%d") for x in extreme]), "assessment"] = "резко низкий хвост"
    if suspect is not None:
        audit.loc[audit["week_start"] == suspect.strftime("%Y-%m-%d"), "assessment"] = "подозрительное снижение перед хвостом"
    return audit, extreme, suspect


def assert_feature_integrity(weekly, features):
    checks = []
    for lag in [1, 2, 3, 4, 8]:
        expected = weekly.shift(lag)
        got = features[f"lag_{lag}"]
        ok = np.allclose(got.to_numpy(dtype=float), expected.to_numpy(dtype=float), equal_nan=True)
        checks.append((f"lag_{lag}: только прошлые значения", ok))
    for n in [4, 8]:
        expected = weekly.shift(1).rolling(n, min_periods=n).mean()
        got = features[f"mean_{n}"]
        ok = np.allclose(got.to_numpy(dtype=float), expected.to_numpy(dtype=float), equal_nan=True)
        checks.append((f"mean_{n}: прошлые значения", ok))
    checks.append(("будущая фактическая погода не используется", not any("temperature" in x or "precipitation" in x for x in FEATURES)))
    checks.append(("целевая переменная actual не входит в признаки", "actual" not in FEATURES))
    checks.append(("масштабирование внутри Pipeline", isinstance(new_model(), Pipeline)))
    if not all(ok for _, ok in checks):
        raise AssertionError("Не прошли проверки признаков: " + str(checks))
    return pd.DataFrame([{"check": name, "passed": ok} for name, ok in checks])


def backtest(weekly, holidays, weeks=12):
    all_features = make_features(weekly, holidays)
    assert_feature_integrity(weekly, all_features)
    data = all_features.dropna(subset=FEATURES + ["actual"])
    if len(data) < MIN_TRAIN_WEEKS + weeks:
        raise ValueError("Недостаточно данных для обучения и проверки")
    rows = []
    for date, test_row in data.iloc[-weeks:].iterrows():
        train = data.loc[data.index < date]
        assert len(train) >= MIN_TRAIN_WEEKS and train.index.max() < date
        model = new_model()
        model.fit(train[FEATURES], train["actual"])
        ridge_pred = max(0.0, float(model.predict(test_row[FEATURES].to_frame().T)[0]))
        baseline_pred = float(test_row["lag_1"])
        assert np.isclose(baseline_pred, weekly.loc[date - pd.Timedelta(weeks=1)])
        rows.append({"week_start": date.strftime("%Y-%m-%d"),
                     "actual": float(test_row["actual"]),
                     "baseline_naive": baseline_pred,
                     "ridge_calendar_lags": ridge_pred,
                     "train_weeks": len(train)})
    return pd.DataFrame(rows), data


def metric_table(backtest_df, scenario):
    actual = backtest_df["actual"].to_numpy()
    return pd.DataFrame([
        {"scenario": scenario, "model": "Naive (last week)", **score(actual, backtest_df["baseline_naive"].to_numpy())},
        {"scenario": scenario, "model": "Ridge (lags + calendar)", **score(actual, backtest_df["ridge_calendar_lags"].to_numpy())},
    ])


def next_forecast(weekly, holidays, data, metrics):
    next_week = weekly.index[-1] + pd.Timedelta(weeks=1)
    expanded = pd.concat([weekly, pd.Series([np.nan], index=[next_week])])
    x = make_features(expanded, holidays).loc[[next_week], FEATURES]
    if x.isna().any().any():
        raise ValueError("Не сформированы признаки следующей недели")
    model = new_model()
    model.fit(data[FEATURES], data["actual"])
    ridge = max(0.0, float(model.predict(x)[0]))
    naive = float(weekly.iloc[-1])
    naive_wape = float(metrics.loc[metrics.model == "Naive (last week)", "WAPE_percent"].iloc[0])
    ridge_wape = float(metrics.loc[metrics.model == "Ridge (lags + calendar)", "WAPE_percent"].iloc[0])
    return pd.DataFrame([{
        "week_start": next_week.strftime("%Y-%m-%d"),
        "last_observed_week": weekly.index[-1].strftime("%Y-%m-%d"),
        "naive_forecast": round(naive), "ridge_forecast": round(ridge),
        "recommended_by_WAPE": "Ridge" if ridge_wape < naive_wape else "Naive",
    }])



def audit_raw_orders():
    with sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True) as con:
        tables = [x[0] for x in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        candidates = []
        for table in tables:
            safe_name = table.replace('"', '""')
            cols = {x[1] for x in con.execute(f'PRAGMA table_info("{safe_name}")').fetchall()}
            if {"order_purchase_timestamp", "order_status"}.issubset(cols):
                candidates.append(table)
        if not candidates:
            return None, "В SQLite не найдена таблица с order_purchase_timestamp и order_status."
        candidates.sort(key=lambda n: ("orders" not in n.lower(), len(n)))
        source = candidates[0]
        safe_name = source.replace('"', '""')
        raw = pd.read_sql_query(
            f'SELECT order_purchase_timestamp, order_status FROM "{safe_name}"', con
        )
    raw["purchase_date"] = pd.to_datetime(raw["order_purchase_timestamp"], errors="coerce")
    raw = raw.dropna(subset=["purchase_date"])
    raw["week_start"] = raw["purchase_date"].dt.to_period("W-SUN").dt.start_time
    raw["delivered"] = raw["order_status"].astype(str).str.lower().eq("delivered")
    report = (raw.groupby("week_start", as_index=False)
              .agg(all_orders=("order_status", "size"),
                   delivered_orders=("delivered", "sum")))
    report["delivered_share_percent"] = 100 * report["delivered_orders"] / report["all_orders"]
    report["week_start"] = report["week_start"].dt.strftime("%Y-%m-%d")
    return report, f"Найдена исходная таблица заказов: {source}."


def run():
    weekly, holidays = load_data()
    audit, extreme, suspect = audit_tail(weekly)
    if not extreme:
        raise ValueError("Не удалось подтвердить низкий хвост по правилу <25%. "
                         "Проверьте tail_audit вручную: автоисключение отключено.")
    # Сценарий A: исходное правило (<25%); сценарий B: более осторожная граница,
    # если непосредственно перед двумя крайне низкими неделями есть снижение <75%.
    original_cutoff = weekly.index[-len(extreme)-1]
    conservative_cutoff = suspect - pd.Timedelta(weeks=1) if suspect is not None else original_cutoff
    original_weekly = weekly.loc[:original_cutoff]
    conservative_weekly = weekly.loc[:conservative_cutoff]

    primary_bt, primary_data = backtest(conservative_weekly, holidays, TEST_WEEKS)
    primary_metrics = metric_table(primary_bt, "консервативная граница")
    old_bt, _ = backtest(original_weekly, holidays, TEST_WEEKS)
    old_metrics = metric_table(old_bt, "исходная граница")
    metrics = pd.concat([primary_metrics, old_metrics], ignore_index=True)

    # Сопоставимые общие недели (на них прогнозы должны совпадать, т.к. прошлое одинаково).
    shared = primary_bt.merge(old_bt, on="week_start", suffixes=("_new", "_old"))
    for name in ["actual", "baseline_naive", "ridge_calendar_lags"]:
        if len(shared) and not np.allclose(shared[f"{name}_new"], shared[f"{name}_old"], atol=1e-8):
            raise AssertionError("Расхождение на общих проверочных неделях: " + name)
    shared_bt = primary_bt[primary_bt.week_start.isin(shared.week_start)].copy()
    shared_metrics = metric_table(shared_bt, "общие проверочные недели") if len(shared_bt) else pd.DataFrame()
    forecast = next_forecast(conservative_weekly, holidays, primary_data, primary_metrics)
    leakage_checks = assert_feature_integrity(conservative_weekly, make_features(conservative_weekly, holidays))
    leakage_checks.loc[len(leakage_checks)] = ["все обучающие даты строго раньше проверочной", True]
    leakage_checks.loc[len(leakage_checks)] = ["прогнозы совпадают на общих датах сценариев", True]

    OUT.mkdir(parents=True, exist_ok=True)
    raw_orders_audit, raw_orders_note = audit_raw_orders()
    if raw_orders_audit is not None:
        raw_orders_audit.to_csv(OUT / "order_status_audit.csv", index=False, encoding="utf-8-sig")
    audit.round(3).to_csv(OUT / "tail_audit.csv", index=False, encoding="utf-8-sig")
    metrics.round(3).to_csv(OUT / "metrics_comparison.csv", index=False, encoding="utf-8-sig")
    primary_metrics.drop(columns=["scenario"]).round(3).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    primary_bt.round(2).to_csv(OUT / "backtest.csv", index=False, encoding="utf-8-sig")
    old_bt.round(2).to_csv(OUT / "backtest_original_cutoff.csv", index=False, encoding="utf-8-sig")
    if not shared_metrics.empty:
        shared_metrics.round(3).to_csv(OUT / "metrics_common_weeks.csv", index=False, encoding="utf-8-sig")
    forecast.to_csv(OUT / "forecast.csv", index=False, encoding="utf-8-sig")
    leakage_checks.to_csv(OUT / "leakage_checks.csv", index=False, encoding="utf-8-sig")

    fig = go.Figure()
    for col, label in [("actual", "Фактический спрос"),
                       ("baseline_naive", "Базовая модель"),
                       ("ridge_calendar_lags", "Ridge")]:
        fig.add_trace(go.Scatter(x=primary_bt.week_start, y=primary_bt[col],
                                 mode="lines+markers", name=label))
    fig.update_layout(title="Прогноз: консервативная граница данных, 12 недель проверки",
                      xaxis_title="Начало недели", yaxis_title="Проданные позиции",
                      hovermode="x unified", template="plotly_white")
    fig.write_html(OUT / "backtest_chart.html", include_plotlyjs=True)

    report = [
        "ПРОГНОЗНОЕ ЯДРО OLIST — ПОВТОРНАЯ ПРОВЕРКА 11-Й НЕДЕЛИ",
        f"Исходный период: {weekly.index.min():%Y-%m-%d} — {weekly.index.max():%Y-%m-%d}",
        f"Крайне низкие последние недели (<25% медианы прошлых 8): {', '.join(str(x.date()) for x in extreme)}",
        f"Дополнительно подозрительная неделя (<75% медианы): {str(suspect.date()) if suspect is not None else 'не обнаружена'}",
        "Важно: эти пороги — эвристика. По одной величине продаж нельзя доказать неполноту данных.",
        "Выбор границы после просмотра ряда может влиять на оценку качества (selection bias).",
        f"Основной сценарий: до {conservative_cutoff:%Y-%m-%d} включительно",
        f"Исходный сценарий: до {original_cutoff:%Y-%m-%d} включительно",
        f"Основной бэктест: {primary_bt.week_start.iloc[0]} — {primary_bt.week_start.iloc[-1]}, {len(primary_bt)} недель",
        f"Исходный бэктест: {old_bt.week_start.iloc[0]} — {old_bt.week_start.iloc[-1]}, {len(old_bt)} недель",
        ("ПРЕДУПРЕЖДЕНИЕ: два 12-недельных окна различаются, поэтому метрики не строго сопоставимы."
         if conservative_cutoff != original_cutoff else "Границы сценариев совпали; метрики сопоставимы."),
        f"Совпадающих проверочных недель: {len(shared_bt)}. На них прогнозы идентичны.",
        "", "МЕТРИКИ ПО ДВУМ ГРАНИЦАМ:", metrics.round(2).to_string(index=False),
        "", "МЕТРИКИ НА ОБЩИХ НЕДЕЛЯХ:", shared_metrics.round(2).to_string(index=False) if not shared_metrics.empty else "нет",
        "", "ПРОВЕРКА ВРЕМЕННОЙ КОРРЕКТНОСТИ:", leakage_checks.to_string(index=False),
        "", "РЕТРОСПЕКТИВНЫЙ ПРОГНОЗ:", forecast.to_string(index=False),
        "", "ПРОВЕРКА ИСХОДНЫХ ЗАКАЗОВ:", raw_orders_note,
        ("Сводка по датам покупки и статусам сохранена в order_status_audit.csv."
         if raw_orders_audit is not None else "Для проверки нужны исходные заказы с датами и статусами."),
        "", "ОГРАНИЧЕНИЯ:",
        "- Недельный спрос по всем категориям; прогноз на 1 неделю, expanding-window.",
        "- 2016 год фрагментарен; отсутствующие недели не заменяются нулями.",
        "- Неполнота последних недель НЕ подтверждена исходными датами/статусами заказов.",
        "- Не используется фактическая будущая погода; праздники известны заранее.",
        "- Порог исключения хвоста выбран после просмотра данных; требуется проверка по заказам.",
        "- Это исторический прогноз для учебного эксперимента, не прогноз на 2026 год.",
    ]
    (OUT / "forecast_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print("\nФайлы результатов:", OUT)


if __name__ == "__main__":
    run()
