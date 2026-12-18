from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main():
    test_data = pd.read_parquet(
        "data/processed/long_range_spatial/test.parquet"
    )

    threshold_data = pd.read_csv(
        "data/processed/long_range_spatial_validation_threshold_results.csv"
    )

    best_rows = (
        threshold_data
        .loc[
            threshold_data.groupby("model")["f1"].idxmax()
        ]
    )

    thresholds = dict(
        zip(
            best_rows["model"],
            best_rows["threshold"],
        )
    )

    model_paths = {
        "random_forest": Path("models/long_range_spatial/random_forest.joblib"),
        "lightgbm": Path("models/long_range_spatial/lightgbm.joblib"),
        "xgboost": Path("models/long_range_spatial/xgboost.joblib"),
    }

    results = []

    y_test = test_data["target_rainy_day"].astype(int)

    for model_name, model_path in model_paths.items():
        saved_model = joblib.load(model_path)

        model = saved_model["model"]
        feature_columns = saved_model["feature_columns"]
        threshold = thresholds[model_name]

        X_test = test_data[feature_columns]

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        true_negative, false_positive, false_negative, true_positive = (
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            ).ravel()
        )

        results.append(
            {
                "model": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(
                    y_test,
                    predictions,
                ),
                "precision": precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "f1": f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    y_test,
                    predictions,
                ),
                "roc_auc": roc_auc_score(
                    y_test,
                    probabilities,
                ),
                "pr_auc": average_precision_score(
                    y_test,
                    probabilities,
                ),
                "brier_score": brier_score_loss(
                    y_test,
                    probabilities,
                ),
                "true_negative": true_negative,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_positive": true_positive,
            }
        )

    results_data = pd.DataFrame(results)

    output_path = Path(
        "data/processed/long_range_spatial_tuned_test_metrics.csv"
    )

    results_data.to_csv(
        output_path,
        index=False,
    )

    print("Tuned test-set results:")
    print(results_data.to_string(index=False))
    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()