"""Dataset and metric catalog persisted in the warehouse."""
import json

from src.db import utc_now
from src.quality import KEYS

# Source name, grain, logical links, and transformation; technical fields are read from SQLite.
DATASETS = {
    "raw_orders": ("Olist orders CSV", "Заказ", {"customer_id": "raw_customers.customer_id"},
                   "Валидация даты покупки и сохранение по order_id"),
    "raw_order_items": ("Olist order items CSV", "Товарная позиция",
                        {"order_id": "raw_orders.order_id", "product_id": "raw_products.product_id"},
                        "Проверка ключа, цены и доставки. Загрузка новых ключей"),
    "raw_products": ("Olist products CSV", "Товар", {},
                     "Загрузка новых ключей. Категория может отсутствовать"),
    "raw_product_category_translation": ("Olist translation CSV", "Название категории", {},
                                         "Справочные переводы из исходного CSV"),
    "raw_customers": ("Olist customers CSV", "Покупатель в заказе", {},
                      "Нормализация регистра, пробелов и диакритики в городе"),
    "raw_weather": ("Open-Meteo / API snapshot", "Город × день", {},
                    "Температура как полусумма максимума и минимума. Осадки в мм"),
    "raw_holidays": ("Nager.Date / API snapshot", "Страна × дата × название", {},
                     "Проверка даты и дедупликация по составному ключу"),
    "dim_product_category": ("SQLite", "Исходное название категории", {},
                             "Перевод по справочнику, ручное соответствие или исходное имя"),
    "mart_weekly_demand": ("SQLite", "Понедельник × категория", {},
                           "Исключение canceled и unavailable. Группировка позиций. Праздники BR "
                           "и коммерческие даты. Погода усредняется по доступным городам"),
    "mart_city_weekly_demand": ("SQLite", "Город × понедельник × категория", {},
                                "По городу доставки и штату. Погода присоединяется после агрегации "
                                "по городу и неделе, показатели доступны при покрытии 7 дней"),
    "forecast_runs": ("SQLite", "Эксперимент", {},
                      "Параметры, диапазон истории и идентификатор набора входных данных"),
    "forecast_values": ("SQLite", "Эксперимент × категория × модель × шаг",
                        {"run_id": "forecast_runs.run_id"},
                        "Фиксация прогнозов 1–4 после последнего понедельника обучения"),
    "forecast_metrics": ("SQLite", "Эксперимент × категория × модель × шаг",
                         {"run_id": "forecast_runs.run_id"},
                         "Агрегация ошибок по одинаковым rolling origins"),
    "forecast_backtest": ("SQLite", "Эксперимент × категория × модель × origin × шаг",
                          {"run_id": "forecast_runs.run_id"},
                          "Итерационный прогноз из каждой точки происхождения"),
    "forecast_history": ("SQLite", "Эксперимент × категория × неделя",
                         {"run_id": "forecast_runs.run_id"},
                         "Снимок входного ряда. Ноль для категории на покрытой неделе без продаж"),
    "forecast_series": ("SQLite", "Эксперимент × категория", {"run_id": "forecast_runs.run_id"},
                        "Длина ряда, число ненулевых недель и причина выбора fallback"),
}
EXTERNAL = {
    "raw_orders": "Olist orders CSV",
    "raw_order_items": "Olist order items CSV",
    "raw_products": "Olist products CSV",
    "raw_product_category_translation": "Olist translation CSV",
    "raw_customers": "Olist customers CSV",
    "raw_weather": "Open-Meteo / API snapshot",
    "raw_holidays": "Nager.Date / API snapshot",
}
MART_INPUTS = ("raw_orders", "raw_order_items", "raw_products", "dim_product_category", "raw_weather")
LINEAGE = {(source, target): "Загрузка и контроль ключа" for target, source in EXTERNAL.items()}
LINEAGE.update({
    ("raw_product_category_translation", "dim_product_category"): "Перевод по имени категории",
    ("raw_products", "dim_product_category"): "Уникальные исходные имена",
    **{(source, "mart_weekly_demand"): "Правила агрегации общей витрины"
       for source in (*MART_INPUTS, "raw_holidays")},
    **{(source, "mart_city_weekly_demand"): "Правила агрегации городской витрины"
       for source in (*MART_INPUTS, "raw_customers")},
    ("mart_weekly_demand", "Аналитика спроса и сезонности"): "Категория, период и календарные фильтры",
    ("raw_holidays", "Аналитика спроса и сезонности"): "Календарные окна до и после событий",
    ("mart_city_weekly_demand", "Погода по городам"): "Недельные наблюдения по городу",
    ("mart_weekly_demand", "forecast_history"): "Сумма позиций и восстановление недельной сетки",
    ("forecast_history", "forecast_backtest"): "Naive и рекурсивный Ridge с лагами",
    ("forecast_history", "forecast_values"): "Обучение до фиксированного среза",
    ("forecast_history", "forecast_series"): "Проверка достаточности наблюдений",
    ("forecast_backtest", "forecast_metrics"): "MAE, RMSE и WAPE по шагу",
    **{("forecast_runs", table): "Связь по идентификатору эксперимента"
       for table in ("forecast_history", "forecast_backtest", "forecast_metrics",
                     "forecast_values", "forecast_series")},
    **{(table, "Прогнозирование"): "Чтение сохранённого эксперимента"
       for table in ("forecast_runs", "forecast_history", "forecast_metrics",
                     "forecast_values", "forecast_series")},
})
METRICS = (
    ("mart_weekly_demand", "order_quantity", "Число исходных товарных позиций. Суммируется по категориям"),
    ("mart_weekly_demand", "order_count", "Число заказов в данной категории и неделе. По категориям возможен повтор"),
    ("mart_weekly_demand", "sales_value", "Сумма цены позиций в BRL без доставки"),
    ("mart_weekly_demand", "days_to_holiday", "Дни от понедельника до ближайшего праздника BR в тот же день или позже"),
    ("mart_city_weekly_demand", "precipitation_sum", "Сумма осадков за семь дней. NULL при неполном покрытии"),
    ("forecast_metrics", "wape", "100 × сумма абсолютных ошибок / сумма факта. NULL при нулевом знаменателе"),
    ("forecast_metrics", "mae", "Средняя абсолютная ошибка в товарных позициях"),
    ("forecast_metrics", "rmse", "Корень из средней квадратичной ошибки в товарных позициях"),
)


def refresh_catalog(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS dataset_catalog(
            dataset TEXT PRIMARY KEY, source TEXT, destination TEXT, grain TEXT,
            primary_key TEXT, foreign_keys TEXT, fields TEXT, rules TEXT, last_updated TEXT
        );
        CREATE TABLE IF NOT EXISTS data_lineage(
            upstream TEXT, downstream TEXT, rule TEXT, PRIMARY KEY(upstream,downstream)
        );
        CREATE TABLE IF NOT EXISTS metric_catalog(
            dataset TEXT, metric TEXT, definition TEXT, PRIMARY KEY(dataset,metric)
        );
    """)
    records = []
    fields = {}
    for table, (source, grain, foreign_keys, rules) in DATASETS.items():
        columns = list(connection.execute(f"PRAGMA table_info({table})"))
        if not columns:
            raise ValueError(f"Dataset not found: {table}")
        fields[table] = {row[1] for row in columns}
        key = [row[1] for row in sorted(columns, key=lambda row: row[5]) if row[5]]
        if table in KEYS and not set(KEYS[table].split(", ")) <= fields[table]:
            raise ValueError(f"Missing logical key for {table}")
        last_updated = None
        if "loaded_at" in fields[table]:
            last_updated = connection.execute(f"SELECT MAX(loaded_at) FROM {table}").fetchone()[0]
        elif table.startswith("forecast_"):
            last_updated = connection.execute("SELECT MAX(created_at) FROM forecast_runs").fetchone()[0]
        else:
            last_updated = connection.execute("""
                SELECT MAX(finished_at) FROM load_log WHERE source=? AND status='success'
            """, (table,)).fetchone()[0]
        records.append((table, source, table, grain, ", ".join(key),
                        json.dumps(foreign_keys, ensure_ascii=False),
                        ", ".join(f"{row[1]} {row[2]}" for row in columns), rules, last_updated))
    for table, (_, _, keys, _) in DATASETS.items():
        for key, target in keys.items():
            parent, column = target.split(".")
            if key not in fields[table] or column not in fields[parent]:
                raise ValueError(f"Broken relation: {table}.{key} → {target}")
    for table, metric, _ in METRICS:
        if metric not in fields[table]:
            raise ValueError(f"Unknown metric: {table}.{metric}")
    allowed = set(DATASETS) | set(EXTERNAL.values()) | {
        "Аналитика спроса и сезонности", "Погода по городам", "Прогнозирование",
    }
    if any(source not in allowed or target not in allowed for source, target in LINEAGE):
        raise ValueError("The lineage registry has an unknown endpoint")
    with connection:
        for table in ("dataset_catalog", "metric_catalog", "data_lineage"):
            connection.execute(f"DELETE FROM {table}")
        connection.executemany("INSERT INTO dataset_catalog VALUES (?,?,?,?,?,?,?,?,?)", records)
        connection.executemany("INSERT INTO metric_catalog VALUES (?,?,?)", METRICS)
        connection.executemany("INSERT INTO data_lineage VALUES (?,?,?)",
                               [(source, target, rule) for (source, target), rule in LINEAGE.items()])
    return len(records), len(LINEAGE), utc_now()
