"""Run individual stages of the Olist warehouse or rebuild the full prototype."""
import argparse
from contextlib import closing
import logging
import os
import subprocess
import sys

from src.config import project_path, settings
from src.db import create_connection, finish_load, generate_run_id, init_db, ROOT, start_load


def load(config, online):
    from src.city_weather import load_customers
    from src.extract.olist import load_olist

    sources = config["sources"]
    olist = sources["olist"]
    directory = project_path(olist["source_dir"])
    customers = directory / "olist_customers_dataset.csv"
    if not customers.is_file():
        customers = project_path(olist["customers_file"])
    if not customers.is_file():
        raise FileNotFoundError(f"Файл покупателей не найден: {customers}")
    results = load_olist(directory)
    results["customers"] = load_customers(customers)
    if online:
        from src.extract.holidays import load_holidays
        from src.extract.weather import load_weather

        pipeline = config["pipeline"]
        http = {"retries": pipeline["retry_attempts"], "backoff": pipeline["backoff_factor"],
                "timeout": pipeline["timeout_seconds"]}
        results.update(load_weather(sources["weather"], http))
        results.update(load_holidays(sources["holidays"], http))
    else:
        from src.extract.snapshot import load_api_snapshot

        results.update(load_api_snapshot(project_path(sources["api_snapshot_dir"])))
    logging.info("Новые строки по источникам: %s", results)


def transform(connection):
    from src.city_weather import build_city_mart
    from src.transform import build_mart

    for source, build in (("mart_weekly_demand", build_mart),
                          ("mart_city_weekly_demand", build_city_mart)):
        run_id = generate_run_id(source)
        start_load(connection, run_id, source)
        try:
            rows = build()
            finish_load(connection, run_id, "success", rows)
            if source == "mart_weekly_demand":
                dim_id = generate_run_id("dim_product_category")
                start_load(connection, dim_id, "dim_product_category")
                count = connection.execute("SELECT COUNT(*) FROM dim_product_category").fetchone()[0]
                finish_load(connection, dim_id, "success", count)
        except Exception as error:
            finish_load(connection, run_id, "failed", error_message=str(error))
            raise


def execute(args):
    config = settings(args.config)
    os.environ["OLIST_DB"] = str(project_path(args.db or config["database"]["path"]))
    if args.config:
        os.environ["OLIST_CONFIG"] = str(project_path(args.config))
    if args.command == "test":
        return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT)
    if args.command == "dashboard":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py"),
                                "--server.address", "127.0.0.1", "--server.port", str(args.port)], cwd=ROOT)

    from src.city_weather import ensure_schema
    from src.forecast import ensure_forecast_schema, forecast
    from src.metadata import refresh_catalog
    from src.quality import run_quality

    init_db()
    with closing(create_connection()) as connection:
        ensure_schema(connection)
        ensure_forecast_schema(connection)
        cities = [city["name"] for city in config["sources"]["weather"]["cities"]]
        if args.command in ("load", "run"):
            load(config, args.online)
        if args.command == "run":
            logging.info("Контроль Raw: %s", run_quality(connection, cities, marts=False))
        if args.command in ("transform", "run"):
            transform(connection)
        if args.command in ("quality", "run"):
            logging.info("Контроль Raw и Mart: %s", run_quality(connection, cities))
        if args.command in ("forecast", "run"):
            options = config["forecast"].copy()
            for field in ("horizon", "cutoff", "start"):
                value = getattr(args, field)
                if value is not None:
                    options[field] = value
            run_id, categories = forecast(connection, options, project_path(options["results_dir"]))
            logging.info("Прогноз %s: %s категорий", run_id, categories)
        if args.command in ("init", "metadata", "transform", "forecast", "run"):
            datasets, links, _ = refresh_catalog(connection)
            logging.info("Каталог: %s наборов, %s связей", datasets, links)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML-конфигурация")
    parser.add_argument("--db", help="Переопределить путь SQLite")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "load", "transform", "quality", "metadata", "forecast", "run", "dashboard", "test"):
        command = commands.add_parser(name)
        if name in ("load", "run"):
            command.add_argument("--online", action="store_true", help="Запросить внешние API вместо снимка")
        if name in ("forecast", "run"):
            command.add_argument("--horizon", type=int, choices=range(1, 5))
            command.add_argument("--start", help="Первый понедельник YYYY-MM-DD")
            command.add_argument("--cutoff", help="Последний понедельник YYYY-MM-DD")
        if name == "dashboard":
            command.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return execute(args)
    except Exception as error:
        logging.error("%s: %s", type(error).__name__, error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
