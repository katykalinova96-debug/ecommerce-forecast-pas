
from pathlib import Path
import json
import pandas as pd

from src.db import (
    create_connection,
    generate_run_id,
    start_load,
    finish_load,
    get_watermark,
    set_watermark,
    save_dq_result,
    save_rejected_row,
    utc_now,
    insert_rows,
)


ORDERS_COLUMNS = [
    "order_id",
    "customer_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

ORDER_ITEMS_COLUMNS = [
    "order_id",
    "order_item_id",
    "product_id",
    "seller_id",
    "shipping_limit_date",
    "price",
    "freight_value",
]

PRODUCTS_COLUMNS = [
    "product_id",
    "product_category_name",
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

TRANSLATION_COLUMNS = [
    "product_category_name",
    "product_category_name_english",
]


def check_csv_schema(connection, path, required_columns, current_columns, run_id):
    """Compare with the last accepted header, keeping rejected changes in the log."""
    source = path.stem
    current = set(current_columns)
    expected = set(required_columns)
    previous = connection.execute(
        "SELECT columns_json FROM schema_snapshot WHERE source = ?", (source,)
    ).fetchone()
    previous_columns = set(json.loads(previous[0])) if previous else expected
    missing = expected - current
    duplicate = {column for column in current if current_columns.count(column) > 1}
    status = "blocked" if missing or duplicate else "accepted"
    changes = [
        ("column_added", current - previous_columns),
        ("column_removed", previous_columns - current),
        ("required_column_missing", missing),
        ("duplicate_column", duplicate),
    ]
    now = utc_now()
    details = json.dumps({"expected": required_columns, "observed": current_columns})
    connection.executemany(
        """INSERT INTO schema_change_log
           (source, file_name, change_type, column_name, detected_at, details,
            run_id, validation_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [(source, path.name, kind, column, now, details, run_id, status)
         for kind, columns in changes for column in sorted(columns)],
    )
    if status == "accepted":
        connection.execute(
            """INSERT INTO schema_snapshot(source, file_name, columns_json, checked_at)
               VALUES (?, ?, ?, ?) ON CONFLICT(source) DO UPDATE SET
               file_name=excluded.file_name, columns_json=excluded.columns_json,
               checked_at=excluded.checked_at""",
            (source, path.name, json.dumps(current_columns), now),
        )
    connection.commit()
    if status == "blocked":
        raise ValueError(f"{path}: missing={sorted(missing)}, duplicate={sorted(duplicate)}")


def load_csv(connection, path, required_columns, run_id, key):
    import csv

    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    check_csv_schema(connection, path, required_columns, header, run_id)
    frame = pd.read_csv(path, usecols=required_columns)[required_columns]
    for name, duplicates in (
        ("csv_duplicate_rows", frame.duplicated()),
        ("csv_duplicate_keys", frame.duplicated(subset=key)),
    ):
        count = int(duplicates.sum())
        save_dq_result(connection, run_id, path.stem, name,
                       "failed" if count else "passed", len(frame), count)
    return frame


def save_rejected_dataframe(
    connection,
    run_id,
    source,
    dataframe,
    reason
):
    for _, row in dataframe.iterrows():
        save_rejected_row(
            connection,
            run_id,
            source,
            reason,
            json.dumps(
                row.to_dict(),
                ensure_ascii=False,
                default=str
            )
        )


def process_orders(connection, path):
    source = "olist_orders"
    run_id = generate_run_id(source)
    start_load(connection, run_id, source)

    try:
        df = load_csv(connection, path, ORDERS_COLUMNS, run_id, ["order_id"])

        total_rows = len(df)

        invalid_key = df["order_id"].isna()
        invalid_date = pd.to_datetime(
            df["order_purchase_timestamp"],
            errors="coerce"
        ).isna()

        rejected = invalid_key | invalid_date

        save_dq_result(
            connection,
            run_id,
            source,
            "order_id_not_null",
            "passed" if not invalid_key.any() else "failed",
            total_rows,
            int(invalid_key.sum()),
            "Проверка обязательного ключа order_id"
        )

        save_dq_result(
            connection,
            run_id,
            source,
            "purchase_timestamp_valid",
            "passed" if not invalid_date.any() else "failed",
            total_rows,
            int(invalid_date.sum()),
            "Проверка даты покупки"
        )

        if rejected.any():
            save_rejected_dataframe(
                connection,
                run_id,
                source,
                df[rejected],
                "Некорректный order_id или order_purchase_timestamp"
            )

        df = df[~rejected].copy()

        df["order_purchase_timestamp"] = pd.to_datetime(
            df["order_purchase_timestamp"]
        ).dt.strftime("%Y-%m-%d %H:%M:%S")

        # Insert by natural key so late arrivals before the high-water mark are retained.
        rows = [
            tuple(row)
            for row in df.itertuples(index=False, name=None)
        ]

        inserted = insert_rows(
            connection,
            "raw_orders",
            ORDERS_COLUMNS + ["run_id", "loaded_at"],
            [
                row + (run_id, pd.Timestamp.utcnow().isoformat())
                for row in rows
            ]
        )

        if not df.empty:
            new_watermark = max(get_watermark(connection, source) or "",
                                df["order_purchase_timestamp"].max())
            set_watermark(
                connection,
                source,
                new_watermark
            )

        finish_load(
            connection,
            run_id,
            "success",
            inserted,
            int(rejected.sum())
        )

        return inserted

    except Exception as error:
        connection.rollback()
        finish_load(
            connection,
            run_id,
            "failed",
            error_message=str(error)
        )
        raise


def process_order_items(connection, path):
    source = "olist_order_items"
    run_id = generate_run_id(source)
    start_load(connection, run_id, source)

    try:
        df = load_csv(connection, path, ORDER_ITEMS_COLUMNS, run_id, ["order_id", "order_item_id"])

        total_rows = len(df)

        item_number = pd.to_numeric(df["order_item_id"], errors="coerce")
        invalid_key = (
            df["order_id"].isna()
            | item_number.isna()
            | (item_number <= 0)
            | (item_number % 1 != 0)
        )

        invalid_price = (
            pd.to_numeric(df["price"], errors="coerce").isna()
            | (pd.to_numeric(df["price"], errors="coerce") < 0)
        )

        invalid_freight = (
            pd.to_numeric(
                df["freight_value"],
                errors="coerce"
            ).isna()
            | (pd.to_numeric(
                df["freight_value"],
                errors="coerce"
            ) < 0)
        )

        rejected = invalid_key | invalid_price | invalid_freight

        save_dq_result(
            connection,
            run_id,
            source,
            "order_item_key_valid",
            "passed" if not invalid_key.any() else "failed",
            total_rows,
            int(invalid_key.sum()),
            "Проверка order_id и order_item_id"
        )

        save_dq_result(
            connection,
            run_id,
            source,
            "price_non_negative",
            "passed" if not invalid_price.any() else "failed",
            total_rows,
            int(invalid_price.sum()),
            "Цена должна быть неотрицательной"
        )

        save_dq_result(
            connection,
            run_id,
            source,
            "freight_non_negative",
            "passed" if not invalid_freight.any() else "failed",
            total_rows,
            int(invalid_freight.sum()),
            "Стоимость доставки должна быть неотрицательной"
        )

        if rejected.any():
            save_rejected_dataframe(
                connection,
                run_id,
                source,
                df[rejected],
                "Некорректные ключи, цена или стоимость доставки"
            )

        df = df[~rejected].copy()

        df["order_item_id"] = pd.to_numeric(
            df["order_item_id"]
        ).astype(int)

        df["price"] = pd.to_numeric(df["price"])
        df["freight_value"] = pd.to_numeric(
            df["freight_value"]
        )

        df["shipping_limit_date"] = pd.to_datetime(
            df["shipping_limit_date"],
            errors="coerce"
        ).dt.strftime("%Y-%m-%d %H:%M:%S")

        rows = [
            tuple(row)
            for row in df.itertuples(index=False, name=None)
        ]

        inserted = insert_rows(
            connection,
            "raw_order_items",
            ORDER_ITEMS_COLUMNS + ["run_id", "loaded_at"],
            [
                row + (run_id, pd.Timestamp.utcnow().isoformat())
                for row in rows
            ]
        )

        finish_load(
            connection,
            run_id,
            "success",
            inserted,
            int(rejected.sum())
        )

        return inserted

    except Exception as error:
        connection.rollback()
        finish_load(
            connection,
            run_id,
            "failed",
            error_message=str(error)
        )
        raise


def process_products(connection, path):
    source = "olist_products"
    run_id = generate_run_id(source)
    start_load(connection, run_id, source)

    try:
        df = load_csv(connection, path, PRODUCTS_COLUMNS, run_id, ["product_id"])

        total_rows = len(df)

        invalid_key = df["product_id"].isna()

        save_dq_result(
            connection,
            run_id,
            source,
            "product_id_not_null",
            "passed" if not invalid_key.any() else "failed",
            total_rows,
            int(invalid_key.sum()),
            "Проверка product_id"
        )

        if invalid_key.any():
            save_rejected_dataframe(
                connection,
                run_id,
                source,
                df[invalid_key],
                "Пустой product_id"
            )

        df = df[~invalid_key].copy()

        rows = [
            tuple(row)
            for row in df.itertuples(index=False, name=None)
        ]

        inserted = insert_rows(
            connection,
            "raw_products",
            PRODUCTS_COLUMNS + ["run_id", "loaded_at"],
            [
                row + (run_id, pd.Timestamp.utcnow().isoformat())
                for row in rows
            ]
        )

        finish_load(
            connection,
            run_id,
            "success",
            inserted,
            int(invalid_key.sum())
        )

        return inserted

    except Exception as error:
        connection.rollback()
        finish_load(
            connection,
            run_id,
            "failed",
            error_message=str(error)
        )
        raise


def process_translation(connection, path):
    source = "olist_category_translation"
    run_id = generate_run_id(source)
    start_load(connection, run_id, source)

    try:
        df = load_csv(connection, path, TRANSLATION_COLUMNS, run_id, ["product_category_name"])

        total_rows = len(df)

        invalid_key = df["product_category_name"].isna()

        save_dq_result(
            connection,
            run_id,
            source,
            "category_name_not_null",
            "passed" if not invalid_key.any() else "failed",
            total_rows,
            int(invalid_key.sum()),
            "Проверка названия категории"
        )

        if invalid_key.any():
            save_rejected_dataframe(
                connection,
                run_id,
                source,
                df[invalid_key],
                "Пустое название категории"
            )

        df = df[~invalid_key].copy()

        rows = [
            tuple(row)
            for row in df.itertuples(index=False, name=None)
        ]

        inserted = insert_rows(
            connection,
            "raw_product_category_translation",
            TRANSLATION_COLUMNS + ["run_id", "loaded_at"],
            [
                row + (run_id, pd.Timestamp.utcnow().isoformat())
                for row in rows
            ]
        )

        finish_load(
            connection,
            run_id,
            "success",
            inserted,
            int(invalid_key.sum())
        )

        return inserted

    except Exception as error:
        connection.rollback()
        finish_load(
            connection,
            run_id,
            "failed",
            error_message=str(error)
        )
        raise


def load_olist(source_dir="data/source/olist"):
    source_dir = Path(source_dir)

    files = {
        "orders": source_dir / "olist_orders_dataset.csv",
        "order_items": source_dir / "olist_order_items_dataset.csv",
        "products": source_dir / "olist_products_dataset.csv",
        "translation": source_dir / "product_category_name_translation.csv",
    }

    missing_files = [
        str(path)
        for path in files.values()
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Не найдены файлы Olist:\n"
            + "\n".join(missing_files)
        )

    connection = create_connection()

    try:
        results = {
            "orders": process_orders(
                connection,
                files["orders"]
            ),
            "order_items": process_order_items(
                connection,
                files["order_items"]
            ),
            "products": process_products(
                connection,
                files["products"]
            ),
            "translation": process_translation(
                connection,
                files["translation"]
            ),
        }

        return results

    finally:
        connection.close()


if __name__ == "__main__":
    print(load_olist())
