from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


MODEL_DIRECTORY = Path("models/long_range_spatial")
VALIDATION_PATH = Path(
    "data/processed/long_range_spatial/validation.parquet"
)
TEST_PATH = Path(
    "data/processed/long_range_spatial/test.parquet"
)
OUTPUT_DIRECTORY = Path("models/long_range_spatial")
METRICS_OUTPUT = Path(
    "data/processed/long_range_spatial_calibrated_test_metrics.csv"
)


def convert_to_logit(probabilities):
    probabilities = np.clip(
        probabilities,
        1e-6,
        1 - 1e-6,
    )

    return np.log(
        probabilities / (1 - probabilities)
    )


def calibrate_probabilities(calibrator, probabilities):
    logits = convert_to_logit(probabilities)

    return calibrator.predict_proba(
        logits.reshape(-1, 1)
    )[:, 1]


def find_best_threshold(y_true, probabilities):
    best_result = None

    for threshold in np.arange(0.05, 1.00, 0.01):
        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = {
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

        if (
            best_result is None
            or result["f1"] > best_result["f1"]
        ):
            best_result = result

    return best_result


def evaluate_test_set(
    model_name,
    y_true,
    probabilities,
    threshold,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),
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
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),
        "brier_score": brier_score_loss(
            y_true,
            probabilities,
        ),
    }


def main():
    validation_data = pd.read_parquet(
        VALIDATION_PATH
    )
    test_data = pd.read_parquet(
        TEST_PATH
    )

    validation_data["obs_date"] = pd.to_datetime(
        validation_data["obs_date"]
    )
    test_data["obs_date"] = pd.to_datetime(
        test_data["obs_date"]
    )

    #Use 2019–2020 for probability calibration
    calibration_data = validation_data[
        validation_data["obs_date"]
        < "2021-01-01"
    ]

    #Use 2021–2022 to select the classification threshold
    threshold_data = validation_data[
        validation_data["obs_date"]
        >= "2021-01-01"
    ]

    y_test = test_data[
        "target_rainy_day"
    ].astype(int)

    model_names = [
        "random_forest",
        "lightgbm",
        "xgboost",
    ]

    results = []

    for model_name in model_names:
        print(f"\nCalibrating {model_name}...")

        model_path = (
            MODEL_DIRECTORY
            / f"{model_name}.joblib"
        )

        saved_model = joblib.load(model_path)

        base_model = saved_model["model"]
        feature_columns = saved_model[
            "feature_columns"
        ]

        X_calibration = calibration_data[
            feature_columns
        ]
        y_calibration = calibration_data[
            "target_rainy_day"
        ].astype(int)

        X_threshold = threshold_data[
            feature_columns
        ]
        y_threshold = threshold_data[
            "target_rainy_day"
        ].astype(int)

        X_test = test_data[
            feature_columns
        ]

        raw_calibration_probabilities = (
            base_model.predict_proba(
                X_calibration
            )[:, 1]
        )

        raw_threshold_probabilities = (
            base_model.predict_proba(
                X_threshold
            )[:, 1]
        )

        raw_test_probabilities = (
            base_model.predict_proba(
                X_test
            )[:, 1]
        )

        # Fit probability calibration using 2019–2020.
        calibrator = LogisticRegression()
        calibration_logits = convert_to_logit(
            raw_calibration_probabilities
        )

        calibrator.fit(
            calibration_logits.reshape(-1, 1),
            y_calibration,
        )

        calibrated_threshold_probabilities = (
            calibrate_probabilities(
                calibrator,
                raw_threshold_probabilities,
            )
        )

        calibrated_test_probabilities = (
            calibrate_probabilities(
                calibrator,
                raw_test_probabilities,
            )
        )

        best_threshold = find_best_threshold(
            y_true=y_threshold,
            probabilities=calibrated_threshold_probabilities,
        )

        test_result = evaluate_test_set(
            model_name=model_name,
            y_true=y_test,
            probabilities=calibrated_test_probabilities,
            threshold=best_threshold["threshold"],
        )

        results.append(test_result)

        calibrated_model_path = (
            OUTPUT_DIRECTORY
            / f"{model_name}_calibrated.joblib"
        )

        joblib.dump(
            {
                "model": base_model,
                "calibrator": calibrator,
                "feature_columns": feature_columns,
                "threshold": best_threshold[
                    "threshold"
                ],
            },
            calibrated_model_path,
        )

        print(
            f"Selected threshold: "
            f"{best_threshold['threshold']:.2f}"
        )
        print(
            f"Validation F1: "
            f"{best_threshold['f1']:.4f}"
        )
        print(
            f"Saved: {calibrated_model_path}"
        )

    results_data = pd.DataFrame(results)

    results_data.to_csv(
        METRICS_OUTPUT,
        index=False,
    )

    print("\nCalibrated test-set results:")
    print(
        results_data.to_string(index=False)
    )
    print(
        f"\nSaved metrics: {METRICS_OUTPUT}"
    )


if __name__ == "__main__":
    main()