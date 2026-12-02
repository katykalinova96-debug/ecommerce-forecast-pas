from datetime import date
import pandas as pd

from src.db import (
    create_connection,
    generate_run_id,
    start_load,
    finish_load,
    get_watermark,
    set_watermark,
    save_dq_result,
    insert_rows,
)
from src.net import get_json


def load_holidays(config=None, http=None):
    config = config or {}
    http = http or {}
    country = config.get("country_code", "BR")
    url = config.get("base_url", "https://date.nager.at/api/v3/PublicHolidays")
    source = "holidays"
    run_id = generate_run_id(source)
    connection = create_connection()
    start_load(connection, run_id, source)

    try:
        last = date.today().year
        start = int(get_watermark(connection, source) or config.get("start_year", 2016))
        years = range(min(start, last), last + 1)
        rows = []

        for year in years:
            data = get_json(
                f"{url}/{year}/{country}", **http,
            )
            for h in data:
                rows.append((
                    h.get("countryCode", country),
                    h["date"],
                    h["name"],
                    run_id,
                    pd.Timestamp.utcnow().isoformat(),
                ))

        df = pd.DataFrame(
            rows,
            columns=["country_code", "holiday_date", "holiday_name", "run_id", "loaded_at"],
        )

        invalid = pd.to_datetime(df["holiday_date"], errors="coerce").isna()
        save_dq_result(
            connection,
            run_id,
            source,
            "holiday_date_valid",
            "passed" if not invalid.any() else "failed",
            len(df),
            int(invalid.sum()),
            "Проверка дат праздников",
        )

        df = df[~invalid].drop_duplicates(subset=["country_code", "holiday_date", "holiday_name"])

        inserted = insert_rows(
            connection,
            "raw_holidays",
            ["country_code", "holiday_date", "holiday_name", "run_id", "loaded_at"],
            [tuple(row) for row in df.itertuples(index=False, name=None)],
        )

        set_watermark(connection, source, str(max(years)))
        finish_load(connection, run_id, "success", inserted, int(invalid.sum()))
        connection.close()
        return {"holidays": inserted}

    except Exception as error:
        connection.rollback()
        finish_load(connection, run_id, "failed", error_message=str(error))
        connection.close()
        raise


if __name__ == "__main__":
    print(load_holidays())
