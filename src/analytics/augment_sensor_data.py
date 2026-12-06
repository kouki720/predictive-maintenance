
import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42
NOISE_LEVEL = 0.05

INPUT_FILE = get_path("paths.datasets.sensor_selected")
OUTPUT_FILE = get_path(
    "paths.quality.augmented_sensor_dataset"
)

EXCLUDED_COLUMNS = [
    "timestamp",
    "machine_status"
]


# ============================================================
# DATA AUGMENTATION
# ============================================================

def main():

    print("\n========== SENSOR DATA AUGMENTATION ==========\n")

    # 1. Load original dataset
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Original rows: {len(df)}")
    print(f"Original columns: {len(df.columns)}")

    # 2. Copy original dataset
    augmented_df = df.copy(deep=True)

    # 3. Identify numeric sensor columns
    sensor_columns = [
        column
        for column in df.select_dtypes(
            include=np.number
        ).columns
        if column not in EXCLUDED_COLUMNS
    ]

    if not sensor_columns:
        raise ValueError("No numeric sensor columns found.")

    # 4. Generate reproducible Gaussian noise
    rng = np.random.default_rng(RANDOM_SEED)

    for column in sensor_columns:

        original_values = df[column]

        valid_mask = original_values.notna()

        sensor_std = original_values.std()

        if pd.isna(sensor_std) or sensor_std == 0:
            continue

        noise = rng.normal(
            loc=0,
            scale=NOISE_LEVEL * sensor_std,
            size=valid_mask.sum()
        )

        augmented_df.loc[valid_mask, column] = (
            original_values.loc[valid_mask].to_numpy()
            + noise
        )

    # 5. Save augmented dataset
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    augmented_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nSensors augmented: {len(sensor_columns)}")
    print(f"Noise level: {NOISE_LEVEL * 100:.1f}%")
    print(f"Output: {OUTPUT_FILE}")
    print("\n========== AUGMENTATION COMPLETED ==========\n")


if __name__ == "__main__":
    main()
