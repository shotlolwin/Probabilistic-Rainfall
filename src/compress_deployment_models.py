from pathlib import Path

import joblib


source_directory = Path(
    "models/long_range_spatial"
)

deployment_directory = Path(
    "models/deployment"
)

deployment_directory.mkdir(
    parents=True,
    exist_ok=True,
)

model_names = [
    "random_forest",
    "lightgbm",
    "xgboost",
]

for model_name in model_names:
    source_path = (
        source_directory
        / f"{model_name}_calibrated.joblib"
    )

    output_path = (
        deployment_directory
        / f"{model_name}_calibrated.joblib"
    )

    print(f"Loading {source_path}...")

    saved_model = joblib.load(source_path)

    print(f"Saving compressed model to {output_path}...")

    joblib.dump(
        saved_model,
        output_path,
        compress=3,
    )

print("Finished compressing deployment models.")