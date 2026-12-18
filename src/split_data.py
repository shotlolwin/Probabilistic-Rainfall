import argparse
from pathlib import Path

import pandas as pd


#Fixed modeling period and chronological split boundaries
MODEL_START_DATE = pd.Timestamp("1995-01-01")
TRAIN_END_DATE = pd.Timestamp("2018-12-31")
VALIDATION_END_DATE = pd.Timestamp("2022-12-31")
TEST_END_DATE = pd.Timestamp("2026-12-31")


#Function made for verification
def report_split(name, data):
    rainy_percentage = data["target_rainy_day"].mean() * 100

    print(f"\n{name}")
    print(f"Rows: {len(data):,}")
    print(
        f"Date range: "
        f"{data['obs_date'].min()} through {data['obs_date'].max()}"
    )
    print(f"Sites: {data['site_id'].nunique():,}")
    print(f"Rainy-day percentage: {rainy_percentage:.2f}%")


def split_data(input_path, output_directory):
    input_path = Path(input_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_parquet(input_path)
    data["obs_date"] = pd.to_datetime(data["obs_date"])

    #Keep only the selected modern modeling period
    data = data[
        (data["obs_date"] >= MODEL_START_DATE)
        & (data["obs_date"] <= TEST_END_DATE)
    ].copy()

    data = data.sort_values(
        ["obs_date", "site_id"]
    ).reset_index(drop=True)

    #Training set: 1995 through 2018
    train_data = data[
        data["obs_date"] <= TRAIN_END_DATE
    ].copy()

    #Validation set: 2019 through 2022
    validation_data = data[
        (data["obs_date"] > TRAIN_END_DATE)
        & (data["obs_date"] <= VALIDATION_END_DATE)
    ].copy()

    #Test set: 2023 through 2026
    test_data = data[
        (data["obs_date"] > VALIDATION_END_DATE)
        & (data["obs_date"] <= TEST_END_DATE)
    ].copy()

    #File naming
    train_output = output_directory / "train.parquet"
    validation_output = output_directory / "validation.parquet"
    test_output = output_directory / "test.parquet"

    #Save files and drop pandas indexing
    train_data.to_parquet(train_output, index=False)
    validation_data.to_parquet(validation_output, index=False)
    test_data.to_parquet(test_output, index=False)

    #Console printing for verification
    print(
        f"Modeling period: "
        f"{MODEL_START_DATE.date()} through {TEST_END_DATE.date()}"
    )
    print(f"Training ends: {TRAIN_END_DATE.date()}")
    print(f"Validation ends: {VALIDATION_END_DATE.date()}")

    #Verify everything went well
    report_split("Training set", train_data)
    report_split("Validation set", validation_data)
    report_split("Test set", test_data)

    #Saved files location
    print("\nSaved files:")
    print(train_output)
    print(validation_output)
    print(test_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create chronological train, validation, and test datasets."
    )

    parser.add_argument(
        "input_path",
        help="Path to modeling_dataset.parquet",
    )

    parser.add_argument(
        "output_directory",
        help="Directory for train, validation, and test files.",
    )

    args = parser.parse_args()

    split_data(
        input_path=args.input_path,
        output_directory=args.output_directory,
    )