import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from app.config import (
    DATABASE_PATH,
    MODEL_DIRECTORY,
    NEAREST_GAUGES,
)


EARTH_RADIUS_KM = 6371.0


class RainfallPredictor:
    def __init__(self):
        self.data = self._load_database()
        self.site_information = self._build_site_information()
        self.neighbor_model = self._build_neighbor_model()
        self.models = self._load_models()

    def _load_database(self):
        uri = (
            f"file:{DATABASE_PATH.as_posix()}"
            "?mode=ro"
        )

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
                "latitude",
                "longitude",
                "obs_date",
                "daily_rain",
            ]
        )

        data = data[
            data["obs_date"]
            >= pd.Timestamp("1995-01-01")
        ].copy()

        data["rainy_day"] = (
            data["daily_rain"] >= 0.01
        ).astype(int)

        data["month"] = data["obs_date"].dt.month
        data["month_day"] = (
            data["obs_date"].dt.strftime("%m-%d")
        )

        return data

    def _build_site_information(self):
        return (
            self.data[
                [
                    "site_id",
                    "name",
                    "latitude",
                    "longitude",
                ]
            ]
            .drop_duplicates("site_id")
            .sort_values("site_id")
            .reset_index(drop=True)
        )

    def _build_neighbor_model(self):
        coordinates = np.radians(
            self.site_information[
                [
                    "latitude",
                    "longitude",
                ]
            ].to_numpy()
        )

        model = NearestNeighbors(
            n_neighbors=min(
                NEAREST_GAUGES + 1,
                len(self.site_information),
            ),
            metric="haversine",
        )

        model.fit(coordinates)

        return model

    def _load_models(self):
        models = {}

        for model_name in [
            "random_forest",
            "lightgbm",
            "xgboost",
        ]:
            model_path = (
                MODEL_DIRECTORY
                / f"{model_name}_calibrated.joblib"
            )

            models[model_name] = joblib.load(
                model_path
            )

        return models

    def _historical_statistics(
        self,
        site_id,
        target_date,
    ):
        site_history = self.data[
            (self.data["site_id"] == site_id)
            & (self.data["obs_date"] < target_date)
        ]

        if site_history.empty:
            raise ValueError(
                f"No historical data exists for site {site_id} "
                f"before {target_date.date()}."
            )

        same_day = site_history[
            site_history["month_day"]
            == target_date.strftime("%m-%d")
        ]

        same_month = site_history[
            site_history["month"]
            == target_date.month
        ]

        # If exact calendar-date history is unavailable,
        # use the site's historical monthly statistics.
        if same_day.empty:
            same_day_probability = (
                same_month["rainy_day"].mean()
            )
            same_day_mean = (
                same_month["daily_rain"].mean()
            )
            same_day_count = 0
        else:
            same_day_probability = (
                same_day["rainy_day"].mean()
            )
            same_day_mean = (
                same_day["daily_rain"].mean()
            )
            same_day_count = len(same_day)

        return {
            "historical_same_day_rain_probability":
                same_day_probability,
            "historical_same_day_rain_mean":
                same_day_mean,
            "historical_same_day_count":
                same_day_count,
            "historical_month_rain_probability":
                same_month["rainy_day"].mean(),
            "historical_month_rain_mean":
                same_month["daily_rain"].mean(),
            "historical_month_count":
                len(same_month),
        }

    def _build_features(
        self,
        latitude,
        longitude,
        target_date,
    ):
        target_coordinates = np.radians(
            [[latitude, longitude]]
        )

        distances, indices = (
            self.neighbor_model.kneighbors(
                target_coordinates
            )
        )

        nearest_index = indices[0][0]
        nearest_site_id = self.site_information.iloc[
            nearest_index
        ]["site_id"]

        local_statistics = (
            self._historical_statistics(
                nearest_site_id,
                target_date,
            )
        )

        neighbor_statistics = []

        for position in range(
            1,
            len(indices[0]),
        ):
            neighbor_index = indices[0][position]
            neighbor_site_id = (
                self.site_information.iloc[
                    neighbor_index
                ]["site_id"]
            )

            distance_km = (
                distances[0][position]
                * EARTH_RADIUS_KM
            )

            weight = 1 / (distance_km + 0.1)

            statistics = (
                self._historical_statistics(
                    neighbor_site_id,
                    target_date,
                )
            )

            neighbor_statistics.append(
                {
                    "distance_km": distance_km,
                    "weight": weight,
                    "statistics": statistics,
                }
            )

        total_weight = sum(
            item["weight"]
            for item in neighbor_statistics
        )

        def weighted_average(feature_name):
            return sum(
                item["weight"]
                * item["statistics"][feature_name]
                for item in neighbor_statistics
            ) / total_weight

        target_date_day = target_date.day_of_year

        features = {
            "latitude": latitude,
            "longitude": longitude,
            "month": target_date.month,
            "day_of_year": target_date_day,
            "day_of_year_sin": np.sin(
                2 * np.pi * target_date_day / 365.25
            ),
            "day_of_year_cos": np.cos(
                2 * np.pi * target_date_day / 365.25
            ),
            **local_statistics,
            "neighbor_weight_sum": total_weight,
            "available_neighbor_count": len(
                neighbor_statistics
            ),
            "nearby_historical_same_day_rain_probability":
                weighted_average(
                    "historical_same_day_rain_probability"
                ),
            "nearby_historical_same_day_rain_mean":
                weighted_average(
                    "historical_same_day_rain_mean"
                ),
            "nearby_historical_month_rain_probability":
                weighted_average(
                    "historical_month_rain_probability"
                ),
            "nearby_historical_month_rain_mean":
                weighted_average(
                    "historical_month_rain_mean"
                ),
            "closest_gauge_distance_km":
                distances[0][0] * EARTH_RADIUS_KM,
        }

        return pd.DataFrame([features]), nearest_site_id

    @staticmethod
    def _calibrate_probability(
        calibrator,
        raw_probability,
    ):
        probability = np.clip(
            raw_probability,
            1e-6,
            1 - 1e-6,
        )

        logit = np.log(
            probability / (1 - probability)
        )

        return calibrator.predict_proba(
            [[logit]]
        )[0, 1]

    def predict(
        self,
        latitude,
        longitude,
        target_date,
    ):
        target_date = pd.Timestamp(target_date)

        features, nearest_site_id = (
            self._build_features(
                latitude=latitude,
                longitude=longitude,
                target_date=target_date,
            )
        )

        predictions = {}

        for model_name, saved_model in (
            self.models.items()
        ):
            model = saved_model["model"]
            calibrator = saved_model["calibrator"]
            feature_columns = saved_model[
                "feature_columns"
            ]
            threshold = saved_model["threshold"]

            model_features = features[
                feature_columns
            ]

            raw_probability = model.predict_proba(
                model_features
            )[0, 1]

            calibrated_probability = (
                self._calibrate_probability(
                    calibrator,
                    raw_probability,
                )
            )

            predictions[model_name] = {
                "rain_probability": float(
                    calibrated_probability
                ),
                "threshold": float(threshold),
                "will_rain": bool(
                    calibrated_probability
                    >= threshold
                ),
            }

        return {
            "latitude": latitude,
            "longitude": longitude,
            "date": target_date.date().isoformat(),
            "nearest_site_id": int(
                nearest_site_id
            ),
            "nearest_gauge_distance_km": float(
                features[
                    "closest_gauge_distance_km"
                ].iloc[0]
            ),
            "models": predictions,
        }