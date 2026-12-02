"""Прогнозное ядро Olist.

Цель: прогноз общего количества проданных позиций на ОДНУ следующую неделю.
Базовая модель: naive (прогноз = продажи прошлой недели).
Дополнительная модель: Ridge с лагами, трендом и календарными признаками.
Валидация: расширяющееся окно, 12 последовательных одношаговых прогнозов.

 Результаты сохраняются в data/forecast_results/.
"""

from __future__ import annotations

import calendar
import math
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
OUT = ROOT / "data" / "forecast_results"

# 2016 год содержит большие пробелы; не используем его для обучения.
START_DATE = pd.Timestamp("2017-01-02")
TEST_WEEKS = 12
MIN_TRAIN_WEEKS = 25
MIN_LAST_WEEK_RATIO = 0.25
FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_8",
    "mean_4", "mean_8", "trend_4", "time_index",
    "week_sin", "week_cos", "month_sin", "month_cos",
    "holidays_in_week", "holiday_in_next_14_days", "holiday_in_next_28_days",
    "days_to_next_holiday", "black_friday_week",
]


def load_data() -> tuple[pd.Series, pd.DatetimeIndex]:
    if not DB.exists():
        raise FileNotFoundError(f"Не найдена база данных: {DB}")
    with sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True) as con:
        mart = pd.read_sql_query(
            "SELECT week_start, order_quantity FROM mart_weekly_demand", con
        )
        holidays = pd.read_sql_query(
            "SELECT holiday_date FROM raw_holidays WHERE country_code='BR'", con
        )
    if mart.empty:
        raise ValueError("Витрина mart_weekly_demand пуста")
    mart["week_start"] = pd.to_datetime(mart["week_start"], errors="coerce")
    mart["order_quantity"] = pd.to_numeric(mart["order_quantity"], errors="coerce")
    mart = mart.dropna(subset=["week_start", "order_quantity"])
    if (mart["order_quantity"] < 0).any():
        raise ValueError("В витрине есть отрицательные значения order_quantity")
    weekly = mart.groupby("week_start")["order_quantity"].sum().sort_index()
    if not (weekly.index.weekday == 0).all():
        raise ValueError("Ожидались даты начала недели по понедельникам")
    weekly = weekly.loc[weekly.index >= START_DATE]
    if weekly.empty:
        raise ValueError("Нет наблюдений с 2017 года")
    # Пропуски не превращаем в нулевые продажи: отсутствие недели != нулевой спрос.
    full_weeks = pd.date_range(weekly.index.min(), weekly.index.max(), freq="W-MON")
    weekly = weekly.reindex(full_weeks).astype(float)
    holiday_dates = pd.DatetimeIndex(
        pd.to_datetime(holidays["holiday_date"], errors="coerce").dropna().unique()
    ).sort_values()
    return weekly, holiday_dates


def remove_suspicious_tail(weekly: pd.Series) -> tuple[pd.Series, list[str]]:
    """Только последовательные низкие последние недели; правило эвристическое."""
    trimmed = weekly.copy()
    removed = []
    while len(trimmed) >= 30:
        previous = trimmed.iloc[-9:-1].dropna()
        if len(previous) < 6:
            break
        median = float(previous.median())
        last = trimmed.iloc[-1]
        if pd.notna(last) and median > 0 and float(last) < MIN_LAST_WEEK_RATIO * median:
            removed.append(trimmed.index[-1].strftime("%Y-%m-%d"))
            trimmed = trimmed.iloc[:-1]
        else:
            break
    return trimmed, removed


def fourth_friday_november(year: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=11, day=1)
    offset = (4 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 21)


def calendar_features(dates: pd.DatetimeIndex, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=dates)
    # Известные заранее признаки. Погоду не используем: её будущее значение неизвестно.
    weeks = dates.isocalendar().week.to_numpy(dtype=float)
    months = dates.month.to_numpy(dtype=float)
    out["week_sin"] = np.sin(2 * np.pi * weeks / 52.18)
    out["week_cos"] = np.cos(2 * np.pi * weeks / 52.18)
    out["month_sin"] = np.sin(2 * np.pi * months / 12)
    out["month_cos"] = np.cos(2 * np.pi * months / 12)
    hol = holidays.values.astype("datetime64[D]")
    in_week, next14, next28, days_to, bf = [], [], [], [], []
    for date in dates:
        day = np.datetime64(date.date(), "D")
        delta = (hol - day).astype("timedelta64[D]").astype(int)
        future = delta[delta >= 0]
        in_week.append(int(np.sum((delta >= 0) & (delta <= 6))))
        next14.append(int(np.any((delta >= 0) & (delta <= 13))))
        next28.append(int(np.any((delta >= 0) & (delta <= 27))))
        days_to.append(int(min(future)) if len(future) else 365)
        black_friday = fourth_friday_november(date.year)
        bf.append(int(date <= black_friday <= date + pd.Timedelta(days=6)))
    out["holidays_in_week"] = in_week
    out["holiday_in_next_14_days"] = next14
    out["holiday_in_next_28_days"] = next28
    out["days_to_next_holiday"] = days_to
    out["black_friday_week"] = bf
    return out


def make_features(weekly: pd.Series, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    x = calendar_features(weekly.index, holidays)
    for lag in [1, 2, 3, 4, 8]:
        x[f"lag_{lag}"] = weekly.shift(lag)
    x["mean_4"] = weekly.shift(1).rolling(4, min_periods=4).mean()
    x["mean_8"] = weekly.shift(1).rolling(8, min_periods=8).mean()
    x["trend_4"] = x["mean_4"] - x["mean_8"]
    x["time_index"] = np.arange(len(x), dtype=float)
    x["actual"] = weekly
    return x


def new_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=20.0)),
    ])


def score(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    errors = np.asarray(actual, dtype=float) - np.asarray(pred, dtype=float)
    denominator = np.abs(actual).sum()
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "WAPE_percent": float(100 * np.abs(errors).sum() / denominator) if denominator else float("nan"),
    }


def run() -> None:
    weekly, holidays = load_data()
    original_count = len(weekly)
    weekly, excluded = remove_suspicious_tail(weekly)
    if weekly.isna().any():
        missing = weekly.index[weekly.isna()].strftime("%Y-%m-%d").tolist()
        raise ValueError(
            "Есть отсутствующие недели (не нулевые продажи). "
            "Перед обучением проверьте источник: " + ", ".join(missing[:12])
        )
    dataset = make_features(weekly, holidays).dropna(subset=FEATURES + ["actual"])
    if len(dataset) < MIN_TRAIN_WEEKS + TEST_WEEKS:
        raise ValueError(f"Недостаточно недель для обучения: {len(dataset)}")

    # Скользящая ретроспективная проверка: каждая тестовая неделя позже обучающих.
    # Для каждого шага известна фактическая предыдущая неделя: горизонт ровно 1 неделя.
    test = dataset.iloc[-TEST_WEEKS:]
    rows = []
    for date, test_row in test.iterrows():
        train = dataset.loc[dataset.index < date]
        if len(train) < MIN_TRAIN_WEEKS:
            raise ValueError("Слишком мало обучающих недель")
        model = new_model()
        model.fit(train[FEATURES], train["actual"])
        ridge_pred = max(0.0, float(model.predict(test_row[FEATURES].to_frame().T)[0]))
        baseline_pred = float(test_row["lag_1"])
        rows.append({
            "week_start": date.strftime("%Y-%m-%d"),
            "actual": float(test_row["actual"]),
            "baseline_naive": baseline_pred,
            "ridge_calendar_lags": ridge_pred,
            "train_weeks": len(train),
        })
    backtest = pd.DataFrame(rows)
    actual = backtest["actual"].to_numpy()
    baseline = score(actual, backtest["baseline_naive"].to_numpy())
    ridge = score(actual, backtest["ridge_calendar_lags"].to_numpy())
    metrics = pd.DataFrame([
        {"model": "Naive (last week)", **baseline},
        {"model": "Ridge (lags + calendar)", **ridge},
    ])

    # Обучаем на всей очищенной истории и делаем один шаг вперёд.
    next_week = weekly.index[-1] + pd.Timedelta(weeks=1)
    expanded = pd.concat([weekly, pd.Series([np.nan], index=[next_week])])
    forecast_features = make_features(expanded, holidays).loc[[next_week], FEATURES]
    if forecast_features.isna().any().any():
        raise ValueError("Не удалось сформировать признаки следующей недели")
    final_model = new_model()
    final_model.fit(dataset[FEATURES], dataset["actual"])
    ridge_future = max(0.0, float(final_model.predict(forecast_features)[0]))
    naive_future = float(weekly.iloc[-1])
    forecast = pd.DataFrame([{
        "week_start": next_week.strftime("%Y-%m-%d"),
        "last_observed_week": weekly.index[-1].strftime("%Y-%m-%d"),
        "naive_forecast": round(naive_future),
        "ridge_forecast": round(ridge_future),
        "recommended_by_WAPE": "Ridge" if ridge["WAPE_percent"] < baseline["WAPE_percent"] else "Naive",
    }])

    OUT.mkdir(parents=True, exist_ok=True)
    metrics.round(3).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    backtest.round(2).to_csv(OUT / "backtest.csv", index=False, encoding="utf-8-sig")
    forecast.to_csv(OUT / "forecast.csv", index=False, encoding="utf-8-sig")
    fig = go.Figure()
    for column, title in [
        ("actual", "Фактический спрос"),
        ("baseline_naive", "Базовая модель"),
        ("ridge_calendar_lags", "Дополнительная модель Ridge"),
    ]:
        fig.add_trace(go.Scatter(
            x=backtest["week_start"], y=backtest[column],
            mode="lines+markers", name=title,
        ))
    fig.update_layout(
        title="Одношаговый прогноз спроса: проверка на последних 12 неделях",
        xaxis_title="Начало недели", yaxis_title="Проданные позиции",
        hovermode="x unified", template="plotly_white",
    )
    fig.write_html(OUT / "backtest_chart.html", include_plotlyjs=True)
    summary = [
        "ПРОГНОЗНОЕ ЯДРО OLIST — 11-Я НЕДЕЛЯ",
        "Цель: недельное количество проданных товарных позиций по всем категориям",
        f"Период анализа: {weekly.index.min():%Y-%m-%d} — {weekly.index.max():%Y-%m-%d}",
        f"Исходных недель с 2017-01-02: {original_count}",
        f"Эвристически исключённые последние недели: {', '.join(excluded) or 'нет'}",
        f"Недель с полными признаками: {len(dataset)}",
        f"Проверочных недель: {TEST_WEEKS} (последние недели, expanding-window)",
        "Горизонт: 1 неделя; для каждой проверки известны только прошлые продажи",
        "Признаки: лаги 1/2/3/4/8, средние 4/8, тренд, календарь, праздники, Black Friday",
        "Будущая фактическая погода не используется (недоступна на момент прогноза)",
        "Масштабирование StandardScaler обучается только на обучающей части каждого шага",
        "",
        metrics.round(2).to_string(index=False),
        "",
        f"Ретроспективный прогноз на неделю {next_week:%Y-%m-%d}:",
        f"  Naive: {naive_future:.0f} позиций",
        f"  Ridge: {ridge_future:.0f} позиций",
        "Это исторический учебный прогноз (данные Olist заканчиваются в 2018 году),",
        "а не актуальный прогноз продаж на 2026 год.",
        "",
        "ОГРАНИЧЕНИЯ:",
        "- Данные за 2016 год фрагментарны и исключены из обучения.",
        "- Конец 2018 года исключается эвристически при резком падении объёмов.",
        "- Отсутствующие недели нельзя автоматически считать нулевым спросом.",
        "- Валидация одношаговая; качество на горизонте 4 недели не проверялось.",
        "- Праздничные эффекты не доказывают причинную связь с продажами.",
        "- Проверяем общий спрос; качество прогнозов отдельных категорий пока не оценено.",
    ]
    (OUT / "forecast_report.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print("\nРезультаты сохранены в:", OUT)
    print("  metrics.csv, backtest.csv, forecast.csv, forecast_report.txt, backtest_chart.html")


if __name__ == "__main__":
    run()
