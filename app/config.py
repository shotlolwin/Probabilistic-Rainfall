import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

database_path = os.getenv(
    "RAINFALL_DATABASE_PATH"
)

if not database_path:
    raise RuntimeError(
        "RAINFALL_DATABASE_PATH is not configured."
    )

DATABASE_PATH = Path(database_path)

MODEL_DIRECTORY = Path(
    os.getenv(
        "MODEL_DIRECTORY",
        "models/long_range_spatial",
    )
)

NEAREST_GAUGES = 5