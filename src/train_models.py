import argparse
from pathlib import Path

import joblib
import lightgbm as lgb

import pandas as pd
import xgboost as xgb

from sklearn.ensemble import RandomForestClassifier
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

#Constants
RANDOM_STATE = 44
PREDICTION_THRESHOLD = 0.50


def evaluate_predictions(model_name, split_name, y_true, probabilities):
    predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).astype(int)

    true_negative, false_positive, false_negative, true_positive = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()
    )
    #return evaluation metrics
    return {
        "model": model_name,
        "split": split_name,
        "rows": len(y_true),
        "rainy_days": int(y_true.sum()),
        "rainy_day_percentage": float(y_true.mean() * 100),
        "accuracy": accuracy_score(y_true, predictions),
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
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }

#Evaluates the model across all splits (train set, test set, eval set)
def evaluate_model(model_name, model, datasets):
    results = []

    for split_name, (features, target) in datasets.items():
        probabilities = model.predict_proba(features)[:, 1]

        result = evaluate_predictions(
            model_name=model_name,
            split_name=split_name,
            y_true=target,
            probabilities=probabilities,
        )

        results.append(result)

    return results


def main(train_path, validation_path, test_path):
    train_path = Path(train_path)
    validation_path = Path(validation_path)
    test_path = Path(test_path)

    models_directory = Path("models/long_range_spatial")
    output_directory = Path("data/processed")

    models_directory.mkdir(parents=True, exist_ok=True)
    output_directory.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")

    #load datasets into pandas tables
    train_data = pd.read_parquet(train_path)
    validation_data = pd.read_parquet(validation_path)
    test_data = pd.read_parquet(test_path)

    metadata_columns = [
        "site_id",
        "name",
        "obs_date",
        "target_rainy_day",
    ]

    feature_columns = [
        column
        for column in train_data.columns
        if column not in metadata_columns
    ]

    print(f"Features used: {len(feature_columns)}")
    print(feature_columns)

    X_train = train_data[feature_columns]
    y_train = train_data["target_rainy_day"].astype(int)

    X_validation = validation_data[feature_columns]
    y_validation = validation_data["target_rainy_day"].astype(int)

    X_test = test_data[feature_columns]
    y_test = test_data["target_rainy_day"].astype(int)

    datasets = {
        "train": (X_train, y_train),
        "validation": (X_validation, y_validation),
        "test": (X_test, y_test),
    }

    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)
    #dry days / rainy days
    scale_positive_weight = negative_count / positive_count

    print(f"\nTraining rows: {len(y_train):,}")
    print(f"Training rainy days: {positive_count:,}")
    print(f"Training dry days: {negative_count:,}")
    print(f"XGBoost positive-class weight: {scale_positive_weight:.2f}")

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_positive_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    all_results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        #Only trains models using train data
        model.fit(X_train, y_train)

        model_results = evaluate_model(
            model_name=model_name,
            model=model,
            datasets=datasets,
        )

        #Save the metrics from the evaluations of all models
        all_results.extend(model_results)

        model_output = models_directory / f"{model_name}.joblib"
        #save trained models
        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "threshold": PREDICTION_THRESHOLD,
            },
            model_output,
        )

        print(f"Saved model: {model_output}")

    #Metrics table
    results_data = pd.DataFrame(all_results)

    #Save metrics to csv
    metrics_output = output_directory / "long_range_spatial_model_metrics.csv"
    results_data.to_csv(metrics_output, index=False)

    #Show important metrics on console log
    print("\nBaseline results:")
    print(
        results_data[
            [
                "model",
                "split",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
                "brier_score",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved metrics: {metrics_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline rainfall models."
    )

    parser.add_argument(
        "train_path",
        help="Path to train.parquet",
    )

    parser.add_argument(
        "validation_path",
        help="Path to validation.parquet",
    )

    parser.add_argument(
        "test_path",
        help="Path to test.parquet",
    )

    args = parser.parse_args()

    main(
        train_path=args.train_path,
        validation_path=args.validation_path,
        test_path=args.test_path,
    )