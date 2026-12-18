import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_START_DATE = pd.Timestamp("1995-01-01")


def build_long_range_features(database_path, output_path):
    database_path = Path(database_path).resolve()
    output_path = Path(output_path)

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    uri = f"file:{database_path.as_posix()}?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:
        data = pd.read_sql_query(
            """
            SELECT
                site_id,
                name,
                latitude,
                longitude,
                obs_date,
                daily_rain
            FROM daily_rainfall
            """,
            connection,
            parse_dates=["obs_date"],
        )

    data["daily_rain"] = pd.to_numeric(
        data["daily_rain"],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "site_id",
            "name",
            "latitude",
            "longitude",
            "obs_date",
            "daily_rain",
        ]
    )

    #Use only the modern modeling period.
    data = data[
        data["obs_date"] >= MODEL_START_DATE
    ].copy()

    data = data.sort_values(
        ["site_id", "obs_date"]
    ).reset_index(drop=True)

    #Target variable
    data["target_rainy_day"] = (
        data["daily_rain"] >= 0.01
    ).astype("int8")

    #Calendar features
    data["month"] = data["obs_date"].dt.month
    data["day_of_year"] = (
        data["obs_date"].dt.day_of_year
    )
    data["month_day"] = (
        data["obs_date"].dt.strftime("%m-%d")
    )

    data["day_of_year_sin"] = np.sin(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    data["day_of_year_cos"] = np.cos(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    #Historical same-calendar-date features
    #Example: previous January 1 observations
    same_day_group = data.groupby(
        ["site_id", "month_day"],
        sort=False,
    )

    data["historical_same_day_rain_probability"] = (
        same_day_group["target_rainy_day"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    data["historical_same_day_rain_mean"] = (
        same_day_group["daily_rain"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    data["historical_same_day_count"] = (
        same_day_group.cumcount()
    )

    #Historical same-month features
    #These provide more observations than the exact calendar date
    same_month_group = data.groupby(
        ["site_id", "month"],
        sort=False,
    )

    data["historical_month_rain_probability"] = (
        same_month_group["target_rainy_day"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    data["historical_month_rain_mean"] = (
        same_month_group["daily_rain"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    data["historical_month_count"] = (
        same_month_group.cumcount()
    )

    feature_columns = [
        "latitude",
        "longitude",
        "month",
        "day_of_year",
        "day_of_year_sin",
        "day_of_year_cos",
        "historical_same_day_rain_probability",
        "historical_same_day_rain_mean",
        "historical_same_day_count",
        "historical_month_rain_probability",
        "historical_month_rain_mean",
        "historical_month_count",
    ]

    output_columns = [
        "site_id",
        "name",
        "obs_date",
        *feature_columns,
        "target_rainy_day",
    ]

    modeling_data = (
        data[output_columns]
        .dropna()
        .reset_index(drop=True)
    )

    modeling_data.to_parquet(
        output_path,
        index=False,
    )

    print(f"Rows read after 1995: {len(data):,}")
    print(f"Rows written: {len(modeling_data):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Output: {output_path}")
    print(
        "Rainy-day percentage: "
        f"{modeling_data['target_rainy_day'].mean() * 100:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Build features valid for arbitrary future dates."
        )
    )

    parser.add_argument(
        "database_path",
        help="Path to the SQLite database.",
    )

    parser.add_argument(
        "output_path",
        help="Path for the long-range Parquet file.",
    )

    args = parser.parse_args()

    build_long_range_features(
        database_path=args.database_path,
        output_path=args.output_path,
    )