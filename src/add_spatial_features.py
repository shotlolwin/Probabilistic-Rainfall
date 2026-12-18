import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


EARTH_RADIUS_KM = 6371.0
NUMBER_OF_NEIGHBORS = 5

NEIGHBOR_FEATURES = [
    "historical_same_day_rain_probability",
    "historical_same_day_rain_mean",
    "historical_month_rain_probability",
    "historical_month_rain_mean",
]


def create_neighbor_map(data, number_of_neighbors):
    site_information = (
        data[
            [
                "site_id",
                "latitude",
                "longitude",
            ]
        ]
        .drop_duplicates("site_id")
        .sort_values("site_id")
        .reset_index(drop=True)
    )

    if len(site_information) <= number_of_neighbors:
        raise ValueError(
            "There are not enough sites to create the requested "
            "number of neighbors."
        )

    coordinates_radians = np.radians(
        site_information[
            [
                "latitude",
                "longitude",
            ]
        ].to_numpy()
    )

    #Include each site itself, then remove it below
    nearest_neighbors = NearestNeighbors(
        n_neighbors=number_of_neighbors + 1,
        metric="haversine",
    )

    nearest_neighbors.fit(coordinates_radians)

    distances, indices = nearest_neighbors.kneighbors(
        coordinates_radians
    )

    neighbor_rows = []

    for site_position, target_site_id in enumerate(
        site_information["site_id"]
    ):
        #Position zero is the site itself
        for neighbor_position in range(1, number_of_neighbors + 1):
            neighbor_index = indices[
                site_position,
                neighbor_position,
            ]

            distance_km = (
                distances[
                    site_position,
                    neighbor_position,
                ]
                * EARTH_RADIUS_KM
            )

            neighbor_site_id = site_information.iloc[
                neighbor_index
            ]["site_id"]

            #Nearby sites receive larger weights
            weight = 1 / (distance_km + 0.1)

            neighbor_rows.append(
                {
                    "target_site_id": target_site_id,
                    "neighbor_site_id": neighbor_site_id,
                    "distance_km": distance_km,
                    "weight": weight,
                }
            )

    return pd.DataFrame(neighbor_rows)


def add_spatial_features(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = pd.read_parquet(input_path)

    neighbor_map = create_neighbor_map(
        data=data,
        number_of_neighbors=NUMBER_OF_NEIGHBORS,
    )

    #Match each neighbor's historical features to every target site
    neighbor_data = data.merge(
        neighbor_map,
        left_on="site_id",
        right_on="neighbor_site_id",
        how="inner",
    )

    group_columns = [
        "target_site_id",
        "obs_date",
    ]

    #Total weight of neighbors available on each date
    spatial_data = (
        neighbor_data
        .groupby(group_columns)["weight"]
        .sum()
        .rename("neighbor_weight_sum")
        .reset_index()
    )

    #Number of neighboring gauges available on each date
    neighbor_counts = (
        neighbor_data
        .groupby(group_columns)["neighbor_site_id"]
        .nunique()
        .rename("available_neighbor_count")
        .reset_index()
    )

    spatial_data = spatial_data.merge(
        neighbor_counts,
        on=group_columns,
        how="left",
    )

    #Calculate distance-weighted averages for each historical feature
    for feature in NEIGHBOR_FEATURES:
        weighted_values = (
            neighbor_data[feature]
            * neighbor_data["weight"]
        )

        weighted_sums = (
            neighbor_data
            .assign(weighted_value=weighted_values)
            .groupby(group_columns)["weighted_value"]
            .sum()
            .reset_index()
        )

        weighted_sums = weighted_sums.rename(
            columns={
                "weighted_value": f"{feature}_nearby_weighted_sum"
            }
        )

        spatial_data = spatial_data.merge(
            weighted_sums,
            on=group_columns,
            how="left",
        )

        spatial_data[
            f"nearby_{feature}"
        ] = (
            spatial_data[
                f"{feature}_nearby_weighted_sum"
            ]
            / spatial_data["neighbor_weight_sum"]
        )

        spatial_data = spatial_data.drop(
            columns=[
                f"{feature}_nearby_weighted_sum"
            ]
        )

    #Static distance from each site to its closest other gauge
    closest_distances = (
        neighbor_map
        .groupby("target_site_id")["distance_km"]
        .min()
        .rename("closest_gauge_distance_km")
        .reset_index()
    )

    spatial_data = spatial_data.merge(
        closest_distances,
        on="target_site_id",
        how="left",
    )

    spatial_data = spatial_data.rename(
        columns={
            "target_site_id": "site_id"
        }
    )

    data = data.merge(
        spatial_data,
        on=["site_id", "obs_date"],
        how="left",
    )

    spatial_feature_columns = [
        "neighbor_weight_sum",
        "available_neighbor_count",
        "closest_gauge_distance_km",
        "nearby_historical_same_day_rain_probability",
        "nearby_historical_same_day_rain_mean",
        "nearby_historical_month_rain_probability",
        "nearby_historical_month_rain_mean",
    ]

    data = data.dropna(
        subset=spatial_feature_columns
    ).reset_index(drop=True)

    data.to_parquet(
        output_path,
        index=False,
    )

    neighbor_map.to_csv(
        "data/processed/site_neighbor_map.csv",
        index=False,
    )

    print(f"Rows written: {len(data):,}")
    print(f"Columns written: {len(data.columns):,}")
    print(f"Nearby gauges used per site: {NUMBER_OF_NEIGHBORS}")
    print(f"Output: {output_path}")
    print("Saved neighbor map:")
    print("data/processed/site_neighbor_map.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Add leakage-safe nearby-gauge features."
    )

    parser.add_argument(
        "input_path",
        help="Path to modeling_dataset.parquet",
    )

    parser.add_argument(
        "output_path",
        help="Path for the spatial modeling dataset.",
    )

    args = parser.parse_args()

    add_spatial_features(
        input_path=args.input_path,
        output_path=args.output_path,
    )