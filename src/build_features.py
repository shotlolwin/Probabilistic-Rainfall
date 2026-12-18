import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def build_features(database_path: str, output_path: str) -> None:
    database_path = Path(database_path).resolve()
    output_path = Path(output_path)

    if not database_path.exists():
        raise FileNotFoundError(f"Database not found: {database_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Open the SQLite database in read-only mode.
    uri = f"file:{database_path.as_posix()}?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:
        query = """
            SELECT
                site_id,
                name,
                latitude,
                longitude,
                obs_date,
                daily_rain
            FROM daily_rainfall
        """

        data = pd.read_sql_query(
            query,
            connection,
            parse_dates=["obs_date"],
        )

    if data.empty:
        raise ValueError("The daily_rainfall table is empty.")

    data["daily_rain"] = pd.to_numeric(
        data["daily_rain"],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "site_id",
            "latitude",
            "longitude",
            "obs_date",
            "daily_rain",
        ]
    )
    # Use only the modern modeling period.
    model_start_date = pd.Timestamp("1995-01-01")

    data = data[
        data["obs_date"] >= model_start_date
    ].copy()
    
    data = data.sort_values(
        ["site_id", "obs_date"]
    ).reset_index(drop=True)

    # The value we want to predict. Modify it if desired above 0.01 estimate prediction.
    data["target_rainy_day"] = (
        data["daily_rain"] >= 0.01
    ).astype("int8")

    #treat each gauge differently to prevent features from being used by others sites
    grouped_rain = data.groupby("site_id")["daily_rain"]

    # Previous rainfall values.
    for lag in [1, 2, 3, 7, 14, 30]:
        data[f"rain_lag_{lag}d"] = grouped_rain.shift(lag)

    # Rolling rainfall totals using only previous days.
    for window in [3, 7, 14, 30]:
        data[f"rain_sum_previous_{window}d"] = (
            data.groupby("site_id")["daily_rain"]
            .transform(
                lambda values: values.shift(1).rolling(
                    window=window,
                    min_periods=window,
                ).sum()
            )
        )

    # Rolling number of rainy days using only previous days. shift(1) so doesnt learn target day result
    for window in [7, 30]:
        data[f"rainy_days_previous_{window}d"] = (
            data.groupby("site_id")["target_rainy_day"]
            .transform(
                lambda values: values.shift(1).rolling(
                    window=window,
                    min_periods=window,
                ).sum()
            )
        )

    # Calendar features so model can learn seasonal patterns
    data["month"] = data["obs_date"].dt.month
    data["day_of_year"] = data["obs_date"].dt.day_of_year

    # Month-day identifier, such as "01-01" or "07-04".
    # This lets us compare January 1 with previous January 1 observations.
    data["month_day"] = data["obs_date"].dt.strftime("%m-%d")

    same_day_group = data.groupby(
        ["site_id", "month_day"],
        sort=False,
    )

    # Historical probability of rain on this site and calendar date.
    # shift(1) is essential:
    # it prevents the current day's target from being included.
    data["historical_same_day_rain_probability"] = (
        same_day_group["target_rainy_day"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    # Historical average rainfall for this site and calendar date.
    data["historical_same_day_rain_mean"] = (
        same_day_group["daily_rain"]
        .transform(
            lambda values: values.shift(1)
            .expanding(min_periods=1)
            .mean()
        )
    )

    # Number of previous observations available for this calendar date.
    data["historical_same_day_count"] = (
        same_day_group.cumcount()
    )
    
    # Cyclical representation of the annual calendar that way DEC 31 and JAN 1 are not far apart
    data["day_of_year_sin"] = np.sin(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    data["day_of_year_cos"] = np.cos(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    feature_columns = [
        "latitude",
        "longitude",
        "rain_lag_1d",
        "rain_lag_2d",
        "rain_lag_3d",
        "rain_lag_7d",
        "rain_lag_14d",
        "rain_lag_30d",
        "rain_sum_previous_3d",
        "rain_sum_previous_7d",
        "rain_sum_previous_14d",
        "rain_sum_previous_30d",
        "rainy_days_previous_7d",
        "rainy_days_previous_30d",
        "historical_same_day_rain_probability",
        "historical_same_day_rain_mean",
        "historical_same_day_count",
        "month",
        "day_of_year",
        "day_of_year_sin",
        "day_of_year_cos",
    ]

    output_columns = [
        "site_id",
        "name",
        "obs_date",
        *feature_columns,
        "target_rainy_day",
    ]

    # Remove early rows that do not have enough historical information.
    modeling_data = data[output_columns].dropna().reset_index(drop=True)

    modeling_data.to_parquet(
        output_path,
        index=False,
    )

    print(f"Rows read: {len(data):,}")
    print(f"Rows written: {len(modeling_data):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Output: {output_path}")
    print(
        "Rainy-day percentage: "
        f"{modeling_data['target_rainy_day'].mean() * 100:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build a leakage-safe rainfall modeling dataset."
    )

    parser.add_argument(
        "database_path",
        help="Path to the SQLite database.",
    )

    parser.add_argument(
        "output_path",
        help="Path for the output Parquet file.",
    )

    args = parser.parse_args()

    build_features(
        database_path=args.database_path,
        output_path=args.output_path,
    )