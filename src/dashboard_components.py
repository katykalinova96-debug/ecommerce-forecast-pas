"""Read-only dashboard views for the newer forecast and operations components."""
from contextlib import closing
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.db import database_path


def query(sql, params=()):
    with closing(sqlite3.connect(database_path().as_uri() + "?mode=ro", uri=True)) as connection:
        return pd.read_sql_query(sql, connection, params=params)


def optional_table(name):
    if query("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).empty:
        return pd.DataFrame()
    return query(f'SELECT * FROM "{name}"')


def category_forecast_view():
    st.subheader("Прогноз спроса по категориям")
    runs = optional_table("forecast_runs")
    if runs.empty:
        st.info("Чтобы рассчитать прогноз, выполните `python pipeline.py forecast`.")
        return
    runs = runs.sort_values("created_at", ascending=False).set_index("run_id")
    run_id = st.selectbox("Эксперимент", runs.index.tolist(), format_func=lambda key:
                          f"{key} · до {runs.at[key, 'cutoff']} · {runs.at[key, 'horizon']} нед.")
    run = runs.loc[run_id]
    summary = query("SELECT * FROM forecast_series WHERE run_id=? ORDER BY category", (run_id,))
    if summary.empty:
        st.info("Эксперимент пока не содержит рядов.")
        return
    summary = summary.set_index("category")
    c1, c2 = st.columns(2)
    category = c1.selectbox("Товарная категория", summary.index.tolist(),
                            index=summary.index.tolist().index("bed_bath_table")
                            if "bed_bath_table" in summary.index else 0)
    horizon = c2.selectbox("Горизонт, недель", range(1, int(run["horizon"]) + 1),
                           index=int(run["horizon"]) - 1)
    series = summary.loc[category]
    st.caption(f"Срез {run['cutoff']}. Недель в ряду: {series['weeks']}. "
               f"Недель с продажами: {series['positive_weeks']}.")
    if series["limitation"]:
        st.warning(series["limitation"])
    params = (run_id, category)
    values = query("""SELECT model, step, week_start, forecast FROM forecast_values
                   WHERE run_id=? AND category=? AND step<=? ORDER BY model,step""",
                   (*params, horizon))
    history = query("""SELECT week_start, quantity FROM forecast_history
                       WHERE run_id=? AND category=? ORDER BY week_start""", params)
    options = values["model"].unique().tolist()
    models = st.multiselect("Модели", options, default=options,
                            key=f"models_{run_id}_{category}")
    if not models:
        st.info("Выберите хотя бы одну модель для сравнения.")
        return
    values = values[values["model"].isin(models)]
    chart = go.Figure()
    chart.add_scatter(x=history["week_start"], y=history["quantity"],
                      name="История", mode="lines", line={"color": "#64748b"})
    for model, records in values.groupby("model", sort=False):
        chart.add_scatter(x=records["week_start"], y=records["forecast"], mode="lines+markers",
                          name=model, line={"dash": "dash"})
    chart.update_layout(xaxis_title="Неделя с понедельника", yaxis_title="Товарные позиции",
                        legend_title="Ряд")
    st.plotly_chart(chart, key="category_forecast_chart", width="stretch")
    st.dataframe(values, hide_index=True, column_config={
        "forecast": st.column_config.NumberColumn("Прогноз, позиции", format="%.1f"),
        "model": "Модель", "step": "Шаг", "week_start": "Понедельник",
    })
    metrics = query("""SELECT model, step, origins, mae, rmse, wape FROM forecast_metrics
                       WHERE run_id=? AND category=? AND step<=? ORDER BY step,model""",
                    (*params, horizon))
    metrics = metrics[metrics["model"].isin(models)]
    st.markdown("#### Ошибки по шагам")
    st.caption("Точки проверки требуют полного горизонта выбранного эксперимента. "
               "MAE и RMSE измеряются в позициях. WAPE приводится в процентах "
               "и отсутствует при нулевой сумме факта.")
    if metrics.empty:
        st.info("Для выбранных моделей нет оценок на проверочном периоде.")
    else:
        st.dataframe(metrics.round(3), hide_index=True)
    st.caption("Это ретроспективный эксперимент на исторических данных Olist.")


def quality_summary(dq):
    checks = dq[dq["run_id"].str.startswith("quality_", na=False)]
    if checks.empty:
        return
    last = checks.sort_values("checked_at").iloc[-1]["run_id"]
    latest = checks[checks["run_id"].eq(last)]
    st.markdown("#### Последний полный запуск контроля")
    for column, (key, label) in zip(st.columns(3), (
        ("passed", "Пройдено"), ("warning", "Предупреждения"), ("failed", "Ошибки"),
    )):
        column.metric(label, int(latest["status"].eq(key).sum()))
    st.dataframe(latest.drop(columns=["id", "run_id"]), hide_index=True)
    st.caption("Одна запись может участвовать в нескольких проверках. Резкие изменения спроса "
               "помечаются как предупреждения для анализа.")
    changes = optional_table("schema_change_log")
    with st.expander("История изменения схем"):
        if changes.empty:
            st.info("В рабочей базе пока нет зарегистрированных изменений схемы.")
        else:
            st.dataframe(changes.sort_values("detected_at", ascending=False), hide_index=True)


def metadata_view():
    st.subheader("Метаданные и происхождение данных")
    datasets = optional_table("dataset_catalog")
    if datasets.empty:
        st.info("Заполните каталог командой `python pipeline.py metadata`.")
        return
    target = st.selectbox("Набор данных", sorted(datasets["dataset"]))
    record = datasets.set_index("dataset").loc[target]
    st.write(record["rules"])
    st.table(record.drop("rules").rename("Описание").to_frame())
    edges = optional_table("data_lineage")
    st.markdown("#### Входы и потребители")
    st.dataframe(edges[edges["upstream"].eq(target) | edges["downstream"].eq(target)],
                 hide_index=True)
    metrics = optional_table("metric_catalog")
    selected = metrics[metrics["dataset"].eq(target)]
    if not selected.empty:
        st.markdown("#### Определения показателей")
        st.dataframe(selected.drop(columns="dataset"), hide_index=True)
