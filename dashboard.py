"""Предметный и операционный дашборды проекта Olist (9-я неделя)."""
from pathlib import Path
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st
from src.city_dashboard import city_weather_view
from src.config import project_path, settings
from src.dashboard_components import category_forecast_view, metadata_view, quality_summary, query
from src.db import database_path

import os

os.environ.setdefault("OLIST_DB", str(project_path(settings()["database"]["path"])))
DB = database_path()
st.set_page_config(page_title='Olist — аналитика и ETL', layout='wide')
st.title('Аналитическая система электронной коммерции')
st.caption('Источник данных: SQLite · Автоматическое обновление каждые 60 секунд при открытой странице')


def table(name):
    # Имя таблицы задано разработчиком, пользователь его не вводит.
    return query(f'SELECT * FROM "{name}"')


def number(value):
    return f'{int(value):,}'.replace(',', ' ')


def add_gaps_to_weekly(weekly):
    """Разрывает линии между несоседними неделями после фильтрации."""
    weekly = weekly.sort_values('week_start').copy()
    gap_rows = []
    dates = weekly['week_start'].tolist()
    for previous, current in zip(dates, dates[1:]):
        if current - previous > pd.Timedelta(days=7):
            gap_rows.append({
                'week_start': previous + pd.Timedelta(days=7),
                'order_quantity': float('nan'),
                'sales_value': float('nan'),
            })
    if gap_rows:
        weekly = pd.concat([weekly, pd.DataFrame(gap_rows)], ignore_index=True)
        weekly = weekly.sort_values('week_start').reset_index(drop=True)
    return weekly


def demand_view(df):
    st.subheader('Предметный дашборд — анализ спроса')
    if df.empty:
        st.warning('Витрина mart_weekly_demand пока пуста.')
        return
    df = df.copy()
    df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')
    df = df.dropna(subset=['week_start'])
    if df.empty:
        st.warning('В витрине отсутствуют корректные даты.')
        return

    for column in ['order_quantity', 'sales_value', 'temperature_mean', 'is_holiday']:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    global_calendar = df.copy()  # Вся история для проверки хвоста

    min_date = df['week_start'].min().date()
    max_date = df['week_start'].max().date()
    st.caption(f'Период доступных данных: {min_date:%d.%m.%Y} — {max_date:%d.%m.%Y}')

    f1, f2 = st.columns(2)
    with f1:
        dates = st.date_input('Период (по началу недели)', (min_date, max_date),
                              min_value=min_date, max_value=max_date, key='demand_dates')
        categories = st.multiselect('Категории', sorted(df['category'].dropna().unique()),
                                    placeholder='Все категории')
    with f2:
        seasons = st.multiselect('Сезон', sorted(df['season'].dropna().unique()),
                                 placeholder='Все сезоны',
                                 format_func=lambda s: {'summer': 'Лето (дек–фев)',
                                                        'autumn': 'Осень (мар–май)',
                                                        'winter': 'Зима (июн–авг)',
                                                        'spring': 'Весна (сен–ноя)'}.get(s, s))
        st.caption('Сезоны указаны для Бразилии (Южное полушарие), по месяцу начала недели.')
        holidays = st.selectbox('Праздничные недели',
                                ['Все', 'С праздником', 'Без праздника'])

    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        df = df[df['week_start'].dt.date.between(dates[0], dates[1])]
    calendar_scope = df.copy()  # Все категории, после фильтра дат
    if categories:
        df = df[df['category'].isin(categories)]
    holiday_scope = df.copy()  # Период и категории; до фильтров сезона/праздников
    if seasons:
        df = df[df['season'].isin(seasons)]
    if holidays == 'С праздником':
        df = df[df['is_holiday'] == 1]
    elif holidays == 'Без праздника':
        df = df[df['is_holiday'] == 0]

    if df.empty:
        st.info('По выбранным фильтрам данных нет.')
        return

    a, b, c, d = st.columns(4)
    a.metric('Продано товарных позиций', number(df['order_quantity'].sum()))
    b.metric('Выручка, BRL', f'{df["sales_value"].sum():,.2f}')
    c.metric('Категорий', number(df['category'].nunique()))
    d.metric('Недель', number(df['week_start'].nunique()))
    st.caption('Количество заказов по категориям нельзя просто суммировать как число уникальных заказов: один заказ может включать несколько категорий.')

    weekly = (df.groupby('week_start', as_index=False)
              .agg(order_quantity=('order_quantity', 'sum'),
                   sales_value=('sales_value', 'sum'))
              .sort_values('week_start'))
    weekly_for_plot = add_gaps_to_weekly(weekly)
    if seasons or holidays != 'Все':
        st.caption('Разрывы линий означают недели, исключённые фильтрами; значения между ними не интерполируются.')
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.line(weekly_for_plot, x='week_start', y='order_quantity', markers=True,
                                title='Как меняется недельный спрос?',
                                labels={'week_start': 'Неделя', 'order_quantity': 'Проданные позиции'}),
                        width="stretch")
    with right:
        top = (df.groupby('category', as_index=False)['order_quantity'].sum()
               .nlargest(10, 'order_quantity').sort_values('order_quantity'))
        st.plotly_chart(px.bar(top, x='order_quantity', y='category', orientation='h',
                               title='Какие категории лидируют по спросу?',
                               labels={'category': 'Категория', 'order_quantity': 'Проданные позиции'}),
                        width="stretch")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.line(weekly_for_plot, x='week_start', y='sales_value', markers=True,
                                title='Как меняется выручка?',
                                labels={'week_start': 'Неделя', 'sales_value': 'Выручка, BRL'}),
                        width="stretch")
    with right:
        # В погодных полях значения могут повторяться для разных категорий.
        # Для сравнения берём одно значение на неделю, а спрос суммируем.
        weather = (df.groupby('week_start', as_index=False)
                   .agg(temperature_mean=('temperature_mean', 'mean'),
                        order_quantity=('order_quantity', 'sum'))
                   .dropna(subset=['temperature_mean']))
        if not weather.empty:
            st.plotly_chart(px.scatter(weather, x='temperature_mean', y='order_quantity',
                                       hover_data=['week_start'],
                                       title='Есть ли связь температуры со спросом?',
                                       labels={'temperature_mean': 'Температура, °C',
                                               'order_quantity': 'Проданные позиции'}),
                            width="stretch")
        else:
            st.info('Данных о температуре для сравнения нет.')
    st.caption('Связь на диаграмме рассеяния не доказывает причинное влияние погоды.')
    seasonality_analysis(holiday_scope, calendar_scope, global_calendar)
    holiday_analysis(holiday_scope)
    with st.expander('Данные аналитической витрины'):
        st.dataframe(df.sort_values('week_start', ascending=False), width="stretch")


def seasonality_analysis(scope, calendar_scope, global_scope):
    """Описательная сезонность по полным месяцам и сопоставимым периодам.

    scope — выбранные даты и категории; calendar_scope — те же даты, все
    категории; global_scope — вся витрина для проверки неполного хвоста.
    Отсутствующие в витрине недели не заменяются нулями. Для выбранной
    категории 0 допустим лишь в неделе, присутствующей в общей витрине.
    """
    st.divider()
    st.subheader('Анализ сезонности спроса')
    st.caption('Учитываются выбранные даты и категории. Фильтры сезона и '
               'праздничных недель не применяются, чтобы сохранить базу сравнения.')
    if scope.empty or calendar_scope.empty:
        st.info('Нет данных за выбранный период.')
        return

    def normalize(frame):
        frame = frame.copy()
        frame['week_start'] = pd.to_datetime(frame['week_start'], errors='coerce').dt.normalize()
        frame['order_quantity'] = pd.to_numeric(frame['order_quantity'], errors='coerce').fillna(0)
        return frame.dropna(subset=['week_start'])

    data = normalize(scope)
    calendar = normalize(calendar_scope)
    global_data = normalize(global_scope)
    if data.empty or calendar.empty or global_data.empty:
        st.info('Не найдены корректные даты недель.')
        return

    # Аномалии хвоста определяем по ВСЕМ категориям и ВСЕМ датам, а не по
    # текущему фильтру: иначе случайно исключим последнюю неделю выбранного года.
    all_weeks = (global_data.groupby('week_start')['order_quantity']
                 .sum().sort_index())
    tail = all_weeks.copy()
    excluded = []
    for _ in range(3):
        if len(tail) < 9:
            break
        baseline = float(tail.iloc[-9:-1].median())
        if baseline > 0 and float(tail.iloc[-1]) < 0.25 * baseline:
            excluded.append(tail.index[-1])
            tail = tail.iloc[:-1]
        else:
            break
    if excluded:
        st.warning(
            'Вероятно неполные недели в конце всей истории исключены из сезонных '
            'расчётов: ' + ', '.join(x.strftime('%d.%m.%Y') for x in sorted(excluded))
            + '. Критерий — менее 25% медианы восьми предыдущих недель. '
            'Это эвристика, а не подтверждённая ошибка данных.'
        )

    calendar = calendar[~calendar['week_start'].isin(excluded)]
    data = data[~data['week_start'].isin(excluded)]
    observed = (calendar.groupby('week_start')['order_quantity']
                .sum().sort_index())
    selected = data.groupby('week_start')['order_quantity'].sum()
    # Если категория не продавалась в наблюдаемую неделю, это 0, но не пропуск.
    weekly = pd.DataFrame({'week_start': observed.index})
    weekly['order_quantity'] = weekly['week_start'].map(selected).fillna(0.0)
    weekly['year'] = weekly['week_start'].dt.year
    weekly['month'] = weekly['week_start'].dt.month
    if weekly.empty:
        st.info('Нет недель после проверки полноты.')
        return

    month_names = ['Янв', 'Фев', 'Мар', 'Апр', 'Май', 'Июн',
                   'Июл', 'Авг', 'Сен', 'Окт', 'Ноя', 'Дек']
    # Полный календарный месяц содержит ВСЕ понедельники, приходящиеся на него.
    # Не подменяем пропущенные недели нулевыми продажами.
    rows = []
    for (year, month), part in weekly.groupby(['year', 'month']):
        first = pd.Timestamp(year=int(year), month=int(month), day=1)
        last = first + pd.offsets.MonthEnd(0)
        expected = pd.date_range(first, last, freq='W-MON')
        actual = set(part['week_start'])
        complete = set(expected).issubset(actual)
        rows.append({
            'year': int(year), 'month': int(month),
            'week_count': len(actual), 'expected': len(expected),
            'complete': complete,
            'mean_demand': float(part['order_quantity'].mean()),
        })
    coverage = pd.DataFrame(rows)
    year_counts = weekly.groupby('year')['week_start'].nunique()
    valid_years = set(year_counts[year_counts >= 20].index)
    coverage['year_ok'] = coverage['year'].isin(valid_years)
    coverage['usable'] = coverage['complete'] & coverage['year_ok']
    monthly = coverage[coverage['usable']].copy()

    if not monthly.empty:
        monthly['Месяц'] = monthly['month'].map(lambda x: month_names[x - 1])
        monthly['Год'] = monthly['year'].astype(str)
    excluded_months = coverage[~coverage['usable']]
    if not excluded_months.empty:
        st.caption('В расчёты не входят неполные календарные месяцы и годы '
                   'с менее чем 20 наблюдаемыми неделями. '
                   'Подробности — в таблице полноты ниже.')
    if monthly.empty:
        st.info('Нет полных месяцев для анализа за выбранный период.')
        with st.expander('Полнота календарных месяцев'):
            st.dataframe(coverage, width="stretch", hide_index=True)
        return

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            monthly, x='Месяц', y='mean_demand', color='Год',
            barmode='group', title='Средний недельный спрос по месяцам и годам',
            labels={'mean_demand': 'Проданные позиции за неделю'},
            category_orders={'Месяц': month_names},
            hover_data={'week_count': True, 'expected': True},
        )
        st.plotly_chart(fig, width="stretch")
        st.caption('Каждый столбец относится к конкретному году. Месяц '
                   'показан только при наличии всех его календарных недель. '
                   'Ноябрь 2017 года не усредняется с отсутствующим ноябрём 2018-го.')

    with right:
        st.markdown('#### Сравнение одинаковых месяцев 2017 и 2018 годов')
        pair = monthly[monthly['year'].isin([2017, 2018])].copy()
        matched = sorted(set(pair[pair['year'] == 2017]['month'])
                         & set(pair[pair['year'] == 2018]['month']))
        if len(matched) >= 3:
            pair = pair[pair['month'].isin(matched)].copy()
            # Одинаковый набор месяцев для обеих годовых баз сравнения.
            # Учитываем число недель, а не усредняем месяцы разной длины.
            baselines = {}
            for year in (2017, 2018):
                part = weekly[(weekly['year'] == year)
                              & (weekly['month'].isin(matched))]
                baselines[year] = float(part['order_quantity'].mean())
            pair['Индекс, %'] = pair.apply(
                lambda r: (100 * r['mean_demand'] / baselines[r['year']]
                           if baselines[r['year']] > 0 else float('nan')), axis=1)
            fig = px.line(
                pair, x='Месяц', y='Индекс, %', color='Год', markers=True,
                title='Спрос относительно одинакового набора месяцев',
                category_orders={'Месяц': month_names},
            )
            fig.add_hline(y=100, line_dash='dash', line_color='gray')
            fig.update_traces(connectgaps=False)
            st.plotly_chart(fig, width="stretch")
            st.caption('Сопоставимые месяцы: '
                       + ', '.join(month_names[m - 1] for m in matched)
                       + '. 100% — средний спрос за эти месяцы внутри '
                       'соответствующего года. Это устраняет различие в '
                       'наборе месяцев, но не устраняет тренд роста продаж.')
        else:
            st.info('Для сравнения 2017 и 2018 годов нужно минимум три '
                    'полных месяца, присутствующих в обоих годах.')

    st.markdown('#### Спрос по временам года Бразилии')
    st.caption('Сезон показывается только при наличии всех трёх полных '
               'календарных месяцев. Лето охватывает декабрь–февраль.')
    by_key = {(int(r.year), int(r.month)): r
              for r in monthly.itertuples(index=False)}
    definitions = [
        ('Лето (дек–фев)', [(y - 1, 12), (y, 1), (y, 2)])
        for y in sorted(valid_years)
    ]
    for y in sorted(valid_years):
        definitions.extend([
            ('Осень (мар–май)', [(y, 3), (y, 4), (y, 5)]),
            ('Зима (июн–авг)', [(y, 6), (y, 7), (y, 8)]),
            ('Весна (сен–ноя)', [(y, 9), (y, 10), (y, 11)]),
        ])
    seasons = []
    for name, months in definitions:
        if not all(k in by_key for k in months):
            continue
        weeks = sum(int(by_key[k].week_count) for k in months)
        demand = sum(float(by_key[k].mean_demand) * int(by_key[k].week_count)
                     for k in months) / weeks
        period = (f'{months[0][0]}/{months[-1][0]}'
                  if months[0][0] != months[-1][0]
                  else str(months[0][0]))
        seasons.append({'Сезон': name, 'Период': period,
                        'Средний спрос за неделю': demand,
                        'Недель': weeks})
    if seasons:
        season_df = pd.DataFrame(seasons)
        fig = px.bar(
            season_df, x='Сезон', y='Средний спрос за неделю', color='Период',
            barmode='group', text_auto='.0f',
            title='Наблюдаемый спрос в полные сезоны',
            category_orders={'Сезон': ['Лето (дек–фев)', 'Осень (мар–май)',
                                       'Зима (июн–авг)', 'Весна (сен–ноя)']},
            hover_data={'Недель': True},
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(season_df.round(1), width="stretch", hide_index=True)
        repeat = season_df.groupby('Сезон')['Период'].nunique()
        one_year = repeat[repeat < 2].index.tolist()
        if one_year:
            st.warning('Для сезонов ' + ', '.join(one_year)
                       + ' есть менее двух полных наблюдений. '
                       'Нельзя делать вывод об устойчивой сезонности.')
    else:
        st.info('За выбранный период нет ни одного полностью наблюдаемого сезона.')

    st.markdown('#### Динамика по категориям')
    categories = (data.groupby('category')['order_quantity'].sum()
                  .sort_values(ascending=False))
    options = ['Все выбранные категории'] + categories.index.astype(str).tolist()
    chosen = st.selectbox('Категория для анализа', options,
                          key='seasonality_category')
    if chosen == 'Все выбранные категории':
        category_monthly = monthly.copy()
    else:
        category_sales = (data[data['category'].astype(str).eq(chosen)]
                          .groupby('week_start')['order_quantity'].sum())
        temp = weekly[['week_start', 'year', 'month']].copy()
        temp['order_quantity'] = temp['week_start'].map(category_sales).fillna(0)
        category_monthly = (temp.groupby(['year', 'month'], as_index=False)
                            .agg(mean_demand=('order_quantity', 'mean')))
        category_monthly = category_monthly.merge(
            monthly[['year', 'month']], on=['year', 'month'], how='inner')
    if not category_monthly.empty:
        category_monthly = category_monthly.copy()
        category_monthly['Месяц'] = category_monthly['month'].map(
            lambda m: month_names[m - 1])
        category_monthly['Год'] = category_monthly['year'].astype(str)
        fig = px.line(
            category_monthly, x='Месяц', y='mean_demand', color='Год',
            markers=True, title=f'Категория: {chosen}',
            category_orders={'Месяц': month_names},
            labels={'mean_demand': 'Проданные позиции за неделю'},
        )
        fig.update_traces(connectgaps=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info('Нет полных месяцев для выбранной категории.')

    with st.expander('Black Friday: отдельная проверка ноябрьского пика'):
        if 'is_black_friday' not in calendar.columns:
            st.info('В витрине нет поля is_black_friday.')
        else:
            flags = calendar.copy()
            flags['is_black_friday'] = pd.to_numeric(
                flags['is_black_friday'], errors='coerce').fillna(0)
            flagged = (flags.groupby('week_start')['is_black_friday'].max() > 0)
            bf_rows = []
            for week in flagged[flagged].index:
                if week not in set(weekly['week_start']):
                    continue
                year = week.year
                nov = weekly[(weekly['year'] == year) & (weekly['month'] == 11)]
                usual = nov[~nov['week_start'].isin(flagged[flagged].index)]
                value = float(weekly.loc[weekly['week_start'].eq(week),
                                         'order_quantity'].iloc[0])
                bf_rows.append({
                    'Год': year, 'Неделя Black Friday': week.strftime('%d.%m.%Y'),
                    'Проданные позиции': round(value),
                    'Среднее за остальные недели ноября':
                        round(float(usual['order_quantity'].mean()), 1)
                        if len(usual) >= 2 else None,
                    'Обычных недель': len(usual),
                })
            if bf_rows:
                st.dataframe(pd.DataFrame(bf_rows), width="stretch",
                             hide_index=True)
                st.caption('Это сравнение внутри ноября того же года. '
                           'Одна неделя Black Friday не доказывает причинного '
                           'влияния акции на спрос.')
            else:
                st.info('В выбранном периоде нет недель, отмеченных '
                        'признаком is_black_friday.')

    with st.expander('Полнота календарных месяцев и исходные расчёты'):
        coverage_view = coverage.copy()
        coverage_view['Месяц'] = coverage_view['month'].map(
            lambda m: month_names[m - 1])
        coverage_view['Статус'] = coverage_view.apply(
            lambda r: ('Год: менее 20 недель' if not r['year_ok']
                       else 'Полный месяц' if r['complete']
                       else 'Неполный месяц'), axis=1)
        st.dataframe(
            coverage_view[['year', 'Месяц', 'week_count', 'expected',
                           'mean_demand', 'Статус']].rename(columns={
                               'year': 'Год', 'week_count': 'Недель с данными',
                               'expected': 'Ожидаемых недель',
                               'mean_demand': 'Средний недельный спрос'}).round(1),
            width="stretch", hide_index=True)
    st.info('Результаты описательные: в Olist наблюдается рост продаж, '
            'история короткая, а ноябрьский пик может быть связан с Black Friday. '
            'Даже полные месяцы и нормализация не доказывают устойчивую сезонность.')


def holiday_analysis(scope):
    """Сравнение недель праздников с ближайшими обычными неделями.

    scope: строки mart_weekly_demand после фильтров периода и категорий,
    но ДО фильтров сезона и праздничности.
    """
    st.divider()
    st.subheader('Анализ спроса в праздничные периоды')
    st.caption(
        'Для сравнения используются выбранные период и категории. '
        'Фильтры сезона и типа недели здесь не применяются: '
        'иначе обычные недели могут исчезнуть из базы сравнения.'
    )
    if scope.empty:
        st.info('Для анализа праздников нет данных за выбранный период.')
        return

    try:
        holidays = table('raw_holidays')
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        st.warning(f'Не удалось прочитать календарь raw_holidays: {exc}')
        return
    if holidays.empty or not {'holiday_date', 'holiday_name'}.issubset(holidays.columns):
        st.info('В таблице raw_holidays нет дат или названий праздников.')
        return

    holidays = holidays.copy()
    if 'country_code' in holidays.columns:
        holidays = holidays[holidays['country_code'] == 'BR']
    holidays['holiday_date'] = pd.to_datetime(holidays['holiday_date'], errors='coerce')
    holidays = holidays.dropna(subset=['holiday_date', 'holiday_name'])
    holidays['holiday_name'] = holidays['holiday_name'].astype(str).str.strip()
    holidays = holidays[holidays['holiday_name'].ne('')]
    holidays['week_start'] = (
        holidays['holiday_date'] - pd.to_timedelta(holidays['holiday_date'].dt.weekday, unit='D')
    ).dt.normalize()
    holidays = holidays.drop_duplicates(subset=['holiday_name', 'week_start'])

    # Одна строка на неделю. Для выбранных категорий считаем их суммарные продажи.
    weekly = (scope.groupby('week_start', as_index=False)
              .agg(order_quantity=('order_quantity', 'sum'),
                   sales_value=('sales_value', 'sum')))
    weekly['week_start'] = pd.to_datetime(weekly['week_start']).dt.normalize()
    weekly = weekly.set_index('week_start').sort_index()
    holiday_weeks = set(holidays['week_start'])
    eligible = holidays[holidays['week_start'].isin(weekly.index)]
    names = sorted(eligible['holiday_name'].unique())
    if not names:
        st.info('За выбранный период нет праздничных недель с данными о продажах.')
        return

    translations = {
        "All Souls' Day": 'День поминовения усопших',
        'Carnival': 'Карнавал',
        'Christmas Day': 'Рождество',
        'Constitutionalist Revolution of 1932': 'Конституционалистская революция 1932 года',
        'Corpus Christi': 'Праздник Тела Христова',
        'Easter Sunday': 'Пасха',
        'Good Friday': 'Страстная пятница',
        'Independence Day': 'День независимости Бразилии',
        'Labour Day': 'День труда',
        "New Year's Day": 'Новый год',
        'Our Lady of Aparecida': 'День Богоматери Апаресидской',
        'Republic Proclamation Day': 'День провозглашения республики',
        'Tiradentes': 'День Тирадентиса',
    }
    selected = st.selectbox(
        'Какой праздник анализируем?', names,
        format_func=lambda name: f'{translations.get(name, name)} ({name})',
        key='holiday_analysis_name',
    )
    event_weeks = sorted(eligible.loc[eligible['holiday_name'].eq(selected), 'week_start'].unique())
    event_weeks = [pd.Timestamp(w) for w in event_weeks]
    st.caption('Праздничные недели: ' + ', '.join(w.strftime('%d.%m.%Y') for w in event_weeks))

    # Для каждого года сравниваем праздничную неделю со средним за 1–2 недели
    # до и после, исключая недели с ЛЮБЫМИ праздниками.
    records = []
    timeline = []
    for event in event_weeks:
        if event not in weekly.index:
            continue
        neighbors = []
        for offset in (-2, -1, 1, 2):
            neighbor = event + pd.Timedelta(weeks=offset)
            if neighbor in weekly.index and neighbor not in holiday_weeks:
                neighbors.append(neighbor)
        quantity = float(weekly.loc[event, 'order_quantity'])
        revenue = float(weekly.loc[event, 'sales_value'])
        baseline = (float(weekly.loc[neighbors, 'order_quantity'].mean())
                    if len(neighbors) >= 2 else None)
        baseline_revenue = (float(weekly.loc[neighbors, 'sales_value'].mean())
                            if len(neighbors) >= 2 else None)
        records.append({
            'Неделя': event.strftime('%d.%m.%Y'),
            'Год': event.year,
            'Проданные позиции': int(quantity),
            'Выручка, BRL': round(revenue, 2),
            'Средний спрос рядом': round(baseline, 1) if baseline is not None else None,
            'Обычных недель для сравнения': len(neighbors),
            '_event': event, '_neighbors': neighbors,
            '_quantity': quantity, '_baseline': baseline,
            '_baseline_revenue': baseline_revenue,
        })
        for offset in (-2, -1, 0, 1, 2):
            week = event + pd.Timedelta(weeks=offset)
            timeline.append({
                'Год и дата праздника': event.strftime('%Y — %d.%m'),
                'Неделя относительно праздника': offset,
                'Проданные позиции': (float(weekly.loc[week, 'order_quantity'])
                                      if week in weekly.index else None),
            })

    comparable = [r for r in records if r['_baseline'] is not None]
    a, b, c, d = st.columns(4)
    a.metric('Праздничных недель', len(records))
    if comparable:
        festive_avg = sum(r['_quantity'] for r in comparable) / len(comparable)
        usual_avg = sum(r['_baseline'] for r in comparable) / len(comparable)
        change = ((festive_avg / usual_avg - 1) * 100) if usual_avg > 0 else None
        b.metric('Спрос в праздник, средний', number(round(festive_avg)))
        c.metric('В соседние недели, средний', number(round(usual_avg)))
        d.metric('Разница спроса', f'{change:+.1f}%' if change is not None else '—')
    else:
        b.metric('Спрос в праздник, средний', '—')
        c.metric('В соседние недели, средний', '—')
        d.metric('Разница спроса', '—')
        st.info('Недостаточно соседних обычных недель для корректного сравнения.')

    left, right = st.columns(2)
    with left:
        if comparable:
            compare = pd.DataFrame({
                'Период': ['Праздничная неделя', 'Соседние обычные недели'],
                'Среднее число проданных позиций': [festive_avg, usual_avg],
            })
            st.plotly_chart(px.bar(
                compare, x='Период', y='Среднее число проданных позиций',
                title='Средний недельный спрос: сравнение', text_auto='.0f',
            ), width="stretch")
    with right:
        plot = pd.DataFrame(timeline)
        if not plot.empty:
            fig = px.line(
                plot, x='Неделя относительно праздника', y='Проданные позиции',
                color='Год и дата праздника', markers=True,
                title='Спрос за 2 недели до и после праздника',
            )
            fig.update_traces(connectgaps=False)
            fig.update_xaxes(tickmode='array', tickvals=[-2, -1, 0, 1, 2],
                             ticktext=['−2', '−1', 'Праздник', '+1', '+2'])
            st.plotly_chart(fig, width="stretch")

    # Категории: для каждого праздничного года сопоставляем категорию с её
    # средним в тех же соседних неделях. Отсутствие категории в доступной
    # неделе означает 0 проданных позиций, но не отсутствие всей недели.
    if comparable:
        categories = (scope.groupby(['week_start', 'category'])['order_quantity']
                      .sum().unstack(fill_value=0))
        categories.index = pd.to_datetime(categories.index).normalize()
        category_rows = []
        for category in categories.columns:
            holiday_values = []
            usual_values = []
            for r in comparable:
                event = r['_event']
                neighbors = r['_neighbors']
                holiday_values.append(float(categories.at[event, category])
                                      if event in categories.index else 0.0)
                usual_values.append(float(categories.loc[neighbors, category].mean()))
            holiday_mean = sum(holiday_values) / len(holiday_values)
            usual_mean = sum(usual_values) / len(usual_values)
            category_rows.append({
                'Категория': category,
                'Праздничная неделя (среднее)': round(holiday_mean, 1),
                'Соседние недели (среднее)': round(usual_mean, 1),
                'Разница, позиций': round(holiday_mean - usual_mean, 1),
                'Разница, %': (round((holiday_mean / usual_mean - 1) * 100, 1)
                               if usual_mean > 0 else None),
            })
        by_category = pd.DataFrame(category_rows).sort_values('Разница, позиций', ascending=False)
        st.markdown('#### Категории с наибольшим изменением спроса')
        st.dataframe(by_category.head(10), width="stretch", hide_index=True)

    st.markdown('#### Продажи по годам')
    visible = [{k: v for k, v in r.items() if not k.startswith('_')} for r in records]
    st.dataframe(pd.DataFrame(visible), width="stretch", hide_index=True)
    st.caption(
        'Метод: праздничная неделя сравнивается со средним за ближайшие '
        '1–2 недели до и после, исключая другие праздничные недели. '
        'В расчёт разницы входят только годы минимум с двумя обычными неделями. '
        'Наблюдений мало; результат описывает различия, но не доказывает влияние '
        'праздника. Конец периода Olist может содержать неполные продажи.'
    )


def operations_view(log, dq, state):
    st.subheader('Операционный дашборд — мониторинг ETL')
    if log.empty:
        st.warning('Журнал загрузок пока пуст.')
        return
    log = log.copy()
    log['started_at'] = pd.to_datetime(log['started_at'], errors='coerce', utc=True)
    for column in ['rows_loaded', 'rows_rejected']:
        log[column] = pd.to_numeric(log[column], errors='coerce').fillna(0)

    quality_summary(dq)
    f1, f2 = st.columns(2)
    with f1:
        sources = st.multiselect('Источник', sorted(log['source'].dropna().unique()),
                                 placeholder='Все источники')
    with f2:
        statuses = st.multiselect('Статус', sorted(log['status'].dropna().unique()),
                                  placeholder='Все статусы')
    if sources:
        log = log[log['source'].isin(sources)]
    if statuses:
        log = log[log['status'].isin(statuses)]

    available_dates = log['started_at'].dt.date.dropna()
    if not available_dates.empty:
        dates = st.date_input('Период запусков',
                              (available_dates.min(), available_dates.max()),
                              min_value=available_dates.min(), max_value=available_dates.max(),
                              key='etl_dates')
        if isinstance(dates, (tuple, list)) and len(dates) == 2:
            log = log[log['started_at'].dt.date.between(dates[0], dates[1])]

    status_lower = log['status'].fillna('').astype(str).str.lower()
    a, b, c, d = st.columns(4)
    a.metric('Всего запусков', number(len(log)))
    b.metric('Успешных', number(status_lower.isin(['success', 'successful', 'completed']).sum()))
    c.metric('С ошибками', number(status_lower.isin(['failed', 'error', 'failure']).sum()))
    d.metric('Отклонено строк', number(log['rows_rejected'].sum()))

    if not log.empty:
        left, right = st.columns(2)
        with left:
            counts = log.groupby(['source', 'status'], as_index=False).size()
            st.plotly_chart(px.bar(counts, x='source', y='size', color='status', barmode='group',
                                   title='Какие источники загружаются успешно?',
                                   labels={'source': 'Источник', 'size': 'Запуски', 'status': 'Статус'}),
                            width="stretch")
        with right:
            by_day = (log.assign(day=log['started_at'].dt.date)
                      .dropna(subset=['day'])
                      .groupby('day', as_index=False)['rows_loaded'].sum())
            st.plotly_chart(px.bar(by_day, x='day', y='rows_loaded',
                                   title='Сколько строк загружено по дням?',
                                   labels={'day': 'Дата', 'rows_loaded': 'Загруженные строки'}),
                            width="stretch")

    st.markdown('#### Журнал загрузок и сообщения об ошибках')
    st.dataframe(log.sort_values('started_at', ascending=False), width="stretch")

    st.markdown('#### Результаты проверок качества')
    if sources and not dq.empty:
        dq = dq[dq['source'].isin(sources)]
    if not dq.empty:
        dq = dq.copy()
        dq['failed_rows'] = pd.to_numeric(dq['failed_rows'], errors='coerce').fillna(0)
        st.metric('Сумма нарушений по проверкам', number(dq['failed_rows'].sum()))
        st.dataframe(dq.sort_values('checked_at', ascending=False), width="stretch")
    else:
        st.info('Результаты проверок качества отсутствуют для выбранных источников.')

    st.markdown('#### Состояние инкрементальной загрузки')
    # Структура load_state может отличаться — показываем таблицу без предположений о её полях.
    st.dataframe(state, width="stretch")



def historical_forecast_view():
    """Показывает результаты отдельного воспроизводимого эксперимента 11-й недели."""
    st.subheader('Прогнозирование спроса — проверка моделей')
    st.caption('Одношаговый ретроспективный прогноз количества товарных позиций за неделю. '
               'Результаты читаются из CSV; модели обучаются отдельным скриптом.')
    results = Path(__file__).resolve().parent / 'data' / 'forecast_results_checked'
    required = ['metrics_comparison.csv', 'backtest.csv', 'forecast.csv',
                'leakage_checks.csv', 'backtest_original_cutoff.csv']
    missing = [name for name in required if not (results / name).is_file()]
    if missing:
        st.warning('Результаты прогнозирования ещё не найдены: ' + ', '.join(missing))
        st.code('python forecast_week11_checked.py', language='powershell')
        return

    try:
        metrics = pd.read_csv(results / 'metrics_comparison.csv', encoding='utf-8-sig')
        primary = pd.read_csv(results / 'backtest.csv', encoding='utf-8-sig')
        original = pd.read_csv(results / 'backtest_original_cutoff.csv', encoding='utf-8-sig')
        forecast = pd.read_csv(results / 'forecast.csv', encoding='utf-8-sig')
        checks = pd.read_csv(results / 'leakage_checks.csv', encoding='utf-8-sig')
        for name, frame, columns in [
            ('metrics_comparison.csv', metrics, {'scenario', 'model', 'MAE', 'RMSE', 'WAPE_percent'}),
            ('backtest.csv', primary, {'week_start', 'actual', 'baseline_naive', 'ridge_calendar_lags'}),
            ('backtest_original_cutoff.csv', original, {'week_start', 'actual', 'baseline_naive', 'ridge_calendar_lags'}),
            ('forecast.csv', forecast, {'week_start', 'naive_forecast', 'ridge_forecast', 'recommended_by_WAPE'}),
            ('leakage_checks.csv', checks, {'check', 'passed'}),
        ]:
            if not columns.issubset(frame.columns):
                raise ValueError(f'{name}: отсутствуют колонки {sorted(columns - set(frame.columns))}')
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f'Не удалось прочитать результаты прогнозирования: {exc}')
        return

    scenario = st.radio('Проверочный сценарий',
                        ['Консервативная граница', 'Исходная граница'],
                        horizontal=True, key='forecast_scenario')
    selected = primary if scenario == 'Консервативная граница' else original
    key = 'консервативная граница' if scenario == 'Консервативная граница' else 'исходная граница'
    subset = metrics[metrics['scenario'] == key]
    if len(subset) != 2 or selected.empty:
        st.warning('Нет полных результатов для выбранного сценария.')
        return

    naive = subset[subset['model'].str.contains('Naive', case=False, na=False)]
    ridge = subset[subset['model'].str.contains('Ridge', case=False, na=False)]
    if len(naive) != 1 or len(ridge) != 1:
        st.error('Не найдены обе модели в metrics_comparison.csv.')
        return
    n, r = naive.iloc[0], ridge.iloc[0]
    first = pd.to_datetime(selected['week_start']).min().strftime('%d.%m.%Y')
    last = pd.to_datetime(selected['week_start']).max().strftime('%d.%m.%Y')
    st.caption(f'Проверочные недели: {first} — {last}; {len(selected)} наблюдений. '
               'На каждом шаге обучение только на более ранних неделях.')
    a, b, c, d = st.columns(4)
    a.metric('WAPE — Naive', f"{float(n['WAPE_percent']):.2f}%")
    b.metric('WAPE — Ridge', f"{float(r['WAPE_percent']):.2f}%")
    c.metric('MAE — Ridge', f"{float(r['MAE']):.1f} поз.")
    d.metric('RMSE — Ridge', f"{float(r['RMSE']):.1f} поз.")

    chart = selected.copy()
    chart['week_start'] = pd.to_datetime(chart['week_start'])
    chart = chart.melt(id_vars=['week_start'],
                       value_vars=['actual', 'baseline_naive', 'ridge_calendar_lags'],
                       var_name='series', value_name='order_quantity')
    names = {'actual': 'Фактический спрос',
             'baseline_naive': 'Базовая модель (Naive)',
             'ridge_calendar_lags': 'Дополнительная модель (Ridge)'}
    chart['series'] = chart['series'].map(names)
    fig = px.line(chart, x='week_start', y='order_quantity', color='series', markers=True,
                  title='Фактические продажи и одношаговые прогнозы',
                  labels={'week_start': 'Начало недели', 'order_quantity': 'Проданные позиции',
                          'series': 'Ряд'})
    st.plotly_chart(fig, width="stretch")

    st.markdown('#### Метрики на проверочных неделях')
    st.dataframe(subset[['model', 'MAE', 'RMSE', 'WAPE_percent']].rename(columns={
        'model': 'Модель', 'WAPE_percent': 'WAPE, %'}),
        width="stretch", hide_index=True)
    st.caption('Меньше — лучше. При консервативной границе WAPE моделей очень близки; '
               'преимущество Ridge не следует преувеличивать.')

    st.markdown('#### Ретроспективный прогноз на следующую неделю')
    st.dataframe(forecast, width="stretch", hide_index=True)
    st.caption('Этот прогноз построен по консервативному сценарию и относится к 2018 году. '
               'При выборе исходного сценария таблица прогноза не пересчитывается.')

    with st.expander('Сравнение границ данных и общих проверочных недель'):
        st.dataframe(metrics, width="stretch", hide_index=True)
        common_path = results / 'metrics_common_weeks.csv'
        if common_path.is_file():
            st.markdown('**Метрики на одинаковых проверочных неделях**')
            st.dataframe(pd.read_csv(common_path, encoding='utf-8-sig'),
                         width="stretch", hide_index=True)
        st.caption('Два 12-недельных окна различаются. Выбор границы после просмотра '
                   'данных может смещать оценку качества. Неполнота 20.08.2018 не доказана.')

    with st.expander('Проверки временной корректности и полноты данных'):
        st.dataframe(checks, width="stretch", hide_index=True)
        tail = results / 'tail_audit.csv'
        if tail.is_file():
            st.markdown('**Диагностика последних недель**')
            st.dataframe(pd.read_csv(tail, encoding='utf-8-sig'),
                         width="stretch", hide_index=True)
        st.caption('Автоматические проверки подтверждают заявленные свойства признаков '
                   'и порядка обучения, но не исключают все возможные методологические ошибки.')
    st.caption('Для обновления результатов запустите в корне проекта: '
               '`python forecast_week11_checked.py`. SQLite не изменяется.')


@st.fragment(run_every='60s')
def dashboard():
    if not DB.is_file():
        st.error(f'Не найдена база данных: {DB}. Выполните python pipeline.py run.')
        return
    try:
        mart = table('mart_weekly_demand')
        log = table('load_log')
        dq = table('dq_results')
        state = table('load_state')
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        st.error(f'Ошибка чтения SQLite: {exc}')
        return
    subject, prediction, city_tab, operational, catalog = st.tabs([
        'Аналитика спроса', 'Прогнозирование спроса', 'Погода по городам',
        'Мониторинг ETL', 'Метаданные и lineage',
    ])
    with subject:
        demand_view(mart)
    with operational:
        operations_view(log, dq, state)
    with prediction:
        category_forecast_view()
        with st.expander("Исторический одношаговый эксперимент"):
            historical_forecast_view()
    with city_tab:
        city_weather_view()
    with catalog:
        metadata_view()


dashboard()
