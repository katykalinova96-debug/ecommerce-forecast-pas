"""Отдельный анализ спроса и погоды по городам покупателей Olist."""
import sqlite3
from contextlib import closing

from src.db import database_path

import pandas as pd
import plotly.express as px
import streamlit as st

CITY_NAMES = {"sao_paulo": "Сан-Паулу", "rio_de_janeiro": "Рио-де-Жанейро"}


def city_weather_view():
    st.subheader("Погода и спрос по городам покупателей")
    st.caption(
        "Продажи сопоставляются с погодой соответствующего города. "
        "Учитываются оформленные заказы, кроме canceled/unavailable; "
        "покупатель может находиться не в городе доставки в момент покупки."
    )
    try:
        with closing(sqlite3.connect(database_path().as_uri() + '?mode=ro', uri=True)) as con:
            df = pd.read_sql_query(
                "SELECT * FROM mart_city_weekly_demand", con
            )
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        st.info("Городская витрина ещё не создана. Запустите `python pipeline.py transform`.")
        st.caption(f"Детали: {exc}")
        return
    if df.empty:
        st.info("Нет данных в городской витрине.")
        return

    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.dropna(subset=["week_start"])
    for col in ["order_quantity", "sales_value", "temperature_mean", "precipitation_sum", "weather_days"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    cities = sorted(df["city"].dropna().unique())
    if not cities:
        st.info("Не найдены города в витрине.")
        return

    a, b = st.columns(2)
    with a:
        city = st.selectbox("Город покупателей", cities,
                            format_func=lambda x: CITY_NAMES.get(x, x), key="city_weather_city")
    with b:
        categories = sorted(df.loc[df["city"].eq(city), "category"].dropna().unique())
        category = st.selectbox("Категория", ["Все категории"] + categories,
                                key="city_weather_category")

    city_df = df.loc[df["city"].eq(city)].copy()
    # Календарь всех недель города строим ДО фильтра категории: при отсутствии
    # продаж выбранной категории в наблюдаемую неделю её спрос равен нулю.
    calendar = city_df.groupby("week_start", as_index=False).agg(
        temperature_mean=("temperature_mean", "first"),
        precipitation_sum=("precipitation_sum", "first"),
        weather_days=("weather_days", "max"),
    )
    if category != "Все категории":
        city_df = city_df[city_df["category"].eq(category)]
    demand = city_df.groupby("week_start", as_index=False).agg(
        order_quantity=("order_quantity", "sum"),
        sales_value=("sales_value", "sum"),
    )
    frame = calendar.merge(demand, how="left", on="week_start")
    frame["order_quantity"] = frame["order_quantity"].fillna(0)
    frame["sales_value"] = frame["sales_value"].fillna(0)
    frame = frame.sort_values("week_start")

    low = frame["week_start"].min().date()
    high = frame["week_start"].max().date()
    chosen = st.date_input(
        "Период (по началу недели)", (low, high), min_value=low, max_value=high,
        key="city_weather_period",
    )
    if isinstance(chosen, (tuple, list)) and len(chosen) == 2:
        frame = frame.loc[frame["week_start"].dt.date.between(chosen[0], chosen[1])]
    if frame.empty:
        st.info("Нет данных за выбранный период.")
        return
    good = frame[(frame["weather_days"] == 7)
                 & frame["temperature_mean"].notna()
                 & frame["precipitation_sum"].notna()].copy()

    n1, n2, n3 = st.columns(3)
    n1.metric("Проданные товарные позиции", f"{int(frame['order_quantity'].sum()):,}".replace(",", " "))
    n2.metric("Недель наблюдений", len(frame))
    n3.metric("Недель с полной погодой", len(good))
    st.caption(
        "Погодные показатели усредняются/суммируются за 7 дней отдельно для "
        "выбранного города. Погода не суммируется по категориям."
    )

    chart = px.line(frame, x="week_start", y="order_quantity", markers=True,
                    title=f"Недельный спрос: {CITY_NAMES.get(city, city)}",
                    labels={"week_start": "Неделя", "order_quantity": "Проданные позиции"})
    st.plotly_chart(chart, width="stretch")
    if len(good) < 5:
        st.info("Для анализа связи погоды со спросом недостаточно полных недель.")
        return

    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(good, x="temperature_mean", y="order_quantity",
                         hover_data=["week_start"],
                         title="Температура и недельный спрос",
                         labels={"temperature_mean": "Температура, °C",
                                 "order_quantity": "Проданные позиции"})
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.scatter(good, x="precipitation_sum", y="order_quantity",
                         hover_data=["week_start"],
                         title="Осадки и недельный спрос",
                         labels={"precipitation_sum": "Осадки за неделю, мм",
                                 "order_quantity": "Проданные позиции"})
        st.plotly_chart(fig, width="stretch")

    corr_t = good["temperature_mean"].corr(good["order_quantity"])
    corr_p = good["precipitation_sum"].corr(good["order_quantity"])
    t = f"{corr_t:.3f}" if pd.notna(corr_t) else "н/д"
    p = f"{corr_p:.3f}" if pd.notna(corr_p) else "н/д"
    st.markdown(f"**Корреляция Пирсона:** температура — **{t}**, осадки — **{p}**.")
    st.caption(
        "Это описательные корреляции без исключения тренда, сезонности и праздников. "
        "Они не доказывают причинного влияния погоды. Неполные недели продаж "
        "могут искажать оценки; их требуется проверять отдельно."
    )
    with st.expander("Данные недельной городской витрины"):
        st.dataframe(frame.sort_values("week_start", ascending=False),
                     width="stretch", hide_index=True)
