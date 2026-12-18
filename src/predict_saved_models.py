import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_DIRECTORY = Path("models/spatial")


def convert_to_logit(probabilities):
    probabilities = np.clip(
        probabilities,
        1e-6,
        1 - 1e-6,
    )

    return np.log(
        probabilities / (1 - probabilities)
    )


def calibrate_probability(calibrator, probability):
    logit_value = convert_to_logit(
        np.array([probability])
    )

    return calibrator.predict_proba(
        logit_value.reshape(-1, 1)
    )[0, 1]


def main(test_path, site_id, date):
    data = pd.read_parquet(test_path)
    data["obs_date"] = pd.to_datetime(
        data["obs_date"]
    )

    requested_date = pd.Timestamp(date)

    matching_rows = data[
        (data["site_id"] == site_id)
        & (data["obs_date"] == requested_date)
    ]

    if matching_rows.empty:
        raise ValueError(
            "No matching site/date row was found."
        )

    row = matching_rows.iloc[[0]]

    print("Requested location:")
    print(f"Site ID: {row.iloc[0]['site_id']}")
    print(f"Date: {row.iloc[0]['obs_date'].date()}")
    print(f"Latitude: {row.iloc[0]['latitude']}")
    print(f"Longitude: {row.iloc[0]['longitude']}")
    print(
        f"Actual target: "
        f"{row.iloc[0]['target_rainy_day']}"
    )

    model_names = [
        "random_forest",
        "lightgbm",
        "xgboost",
    ]

    print("\nPredictions:")

    for model_name in model_names:
        model_path = (
            MODEL_DIRECTORY
            / f"{model_name}_calibrated.joblib"
        )

        saved_model = joblib.load(model_path)

        model = saved_model["model"]
        calibrator = saved_model["calibrator"]
        feature_columns = saved_model[
            "feature_columns"
        ]
        threshold = saved_model["threshold"]

        features = row[feature_columns]

        raw_probability = model.predict_proba(
            features
        )[0, 1]

        calibrated_probability = (
            calibrate_probability(
                calibrator,
                raw_probability,
            )
        )

        prediction = int(
            calibrated_probability >= threshold
        )

        result = (
            "RAIN" if prediction == 1
            else "NO RAIN"
        )

        print(f"\n{model_name}")
        print(
            f"Raw probability: "
            f"{raw_probability:.4f}"
        )
        print(
            f"Calibrated probability: "
            f"{calibrated_probability:.4f}"
        )
        print(f"Threshold: {threshold:.2f}")
        print(f"Prediction: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test saved calibrated rainfall models."
    )

    parser.add_argument(
        "test_path",
        help="Path to spatial test Parquet file.",
    )

    parser.add_argument(
        "site_id",
        type=int,
        help="Site ID to evaluate.",
    )

    parser.add_argument(
        "date",
        help="Date in YYYY-MM-DD format.",
    )

    args = parser.parse_args()

    main(
        test_path=args.test_path,
        site_id=args.site_id,
        date=args.date,
    )