"""Import the recorded Open-Meteo and Nager.Date extracts without HTTP."""
import csv
from contextlib import closing

from src.db import (
    create_connection, finish_load, generate_run_id, get_watermark, insert_rows,
    set_watermark, start_load, utc_now,
)


def load_api_snapshot(directory):
    specs = (
        ("raw_weather", "open_meteo", ("city", "weather_date",
          "temperature_mean", "precipitation_sum", "run_id", "loaded_at")),
        ("raw_holidays", "holidays", ("country_code", "holiday_date",
          "holiday_name", "run_id", "loaded_at")),
    )
    results = {}
    with closing(create_connection()) as connection:
        for table, source, columns in specs:
            path = directory / f"{table}.csv"
            run_id = generate_run_id(source)
            start_load(connection, run_id, source)
            try:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if reader.fieldnames != list(columns):
                        raise ValueError(f"{path}: unexpected snapshot header")
                    now = utc_now()
                    rows = [tuple(row[key] or None for key in columns[:-2]) + (run_id, now)
                            for row in reader]
                inserted = insert_rows(connection, table, columns, rows)
                if rows:
                    watermark = max(row[1] for row in rows)
                    if table == "raw_holidays":
                        watermark = watermark[:4]
                    set_watermark(connection, source, max(get_watermark(connection, source) or "",
                                                          watermark))
                finish_load(connection, run_id, "success", inserted)
                results[table] = inserted
            except Exception as error:
                connection.rollback()
                finish_load(connection, run_id, "failed", error_message=str(error))
                raise
    return results
