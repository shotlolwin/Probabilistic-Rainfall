import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_threshold(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": threshold,
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            predictions,
        ),
    }


def main(validation_path):
    validation_path = Path(validation_path)

    validation_data = pd.read_parquet(validation_path)
    y_validation = validation_data["target_rainy_day"].astype(int)

    model_paths = {
        "random_forest": Path("models/long_range_spatial/random_forest.joblib"),
        "lightgbm": Path("models/long_range_spatial/lightgbm.joblib"),
        "xgboost": Path("models/long_range_spatial/xgboost.joblib"),
    }

    all_results = []

    for model_name, model_path in model_paths.items():
        print(f"\nEvaluating {model_name}...")

        saved_model = joblib.load(model_path)

        model = saved_model["model"]
        feature_columns = saved_model["feature_columns"]

        X_validation = validation_data[feature_columns]

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        thresholds = np.arange(
            0.05,
            1.00,
            0.01,
        )

        for threshold in thresholds:
            result = evaluate_threshold(
                y_true=y_validation,
                probabilities=probabilities,
                threshold=threshold,
            )

            result["model"] = model_name
            all_results.append(result)

    results = pd.DataFrame(all_results)

    output_path = Path(
        "data/processed/long_range_spatial_validation_threshold_results.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nBest validation thresholds based on F1:\n")

    best_results = (
        results
        .sort_values(
            ["model", "f1"],
            ascending=[True, False],
        )
        .groupby("model")
        .head(1)
        .sort_values("f1", ascending=False)
    )

    print(
        best_results[
            [
                "model",
                "threshold",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved threshold results: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tune rainfall classification thresholds using validation data."
    )

    parser.add_argument(
        "validation_path",
        help="Path to validation.parquet",
    )

    args = parser.parse_args()

    main(
        validation_path=args.validation_path,
    )