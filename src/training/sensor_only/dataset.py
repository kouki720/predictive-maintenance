
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 64
RANDOM_SEED = 42

DATASET_FILENAME = "sensor_dataset.npz"

# Chronological boundaries based on target timestamps.
TRAIN_START = "2026-04-01"
VALIDATION_START = "2026-07-01"
TEST_START = "2026-08-01"
TEST_END = "2026-10-01"


# ============================================================
# PYTORCH DATASET
# ============================================================

class SensorDataset(Dataset):
    """
    Sensor-only dataset for predictive maintenance.

    Returns:
        X: normalized sensor features
        missing_mask: original missing-value mask
        y: binary target
    """

    def __init__(self, X, missing_mask, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.missing_mask = torch.tensor(
            missing_mask,
            dtype=torch.bool
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):

        return (
            self.X[index],
            self.missing_mask[index],
            self.y[index]
        )


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    dataset_dir = Path(
        get_path("paths.training.sensor_only")
    )

    dataset_path = dataset_dir / DATASET_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    print(f"Loading dataset: {dataset_path}")

    with np.load(
        dataset_path,
        allow_pickle=False
    ) as data:

        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        missing_mask = data["missing_mask"].astype(bool)

        timestamps = data["timestamps"].astype(str)
        target_timestamps = data["target_timestamps"].astype(str)

    # --------------------------------------------------------
    # Structural validation
    # --------------------------------------------------------

    if X.ndim != 3:
        raise ValueError(
            f"Expected X with 3 dimensions, got {X.shape}"
        )

    if X.shape != missing_mask.shape:
        raise ValueError(
            "X and missing_mask must have identical shapes."
        )

    sample_count = len(X)

    if not (
        sample_count
        == len(y)
        == len(timestamps)
        == len(target_timestamps)
    ):
        raise ValueError(
            "Inconsistent dataset dimensions."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Targets must contain only 0 and 1."
        )

    if not np.array_equal(
        missing_mask,
        np.isnan(X)
    ):
        raise ValueError(
            "Missing mask does not match NaN positions."
        )

    if np.isinf(X).any():
        raise ValueError(
            "Infinite values detected in input features."
        )

    target_dates = pd.to_datetime(
        target_timestamps,
        errors="raise"
    )

    if not target_dates.is_monotonic_increasing:
        raise ValueError(
            "Target timestamps are not chronologically ordered."
        )

    print(f"Samples: {sample_count:,}")
    print(f"Input shape: {X.shape}")
    print(f"Target classes: {np.unique(y)}")

    return (
        X,
        y,
        missing_mask,
        timestamps,
        target_timestamps,
        target_dates,
        dataset_dir
    )


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(target_dates):

    train_start = pd.Timestamp(TRAIN_START)
    validation_start = pd.Timestamp(VALIDATION_START)
    test_start = pd.Timestamp(TEST_START)
    test_end = pd.Timestamp(TEST_END)

    train_mask = (
        (target_dates >= train_start)
        & (target_dates < validation_start)
    )

    validation_mask = (
        (target_dates >= validation_start)
        & (target_dates < test_start)
    )

    test_mask = (
        (target_dates >= test_start)
        & (target_dates < test_end)
    )

    excluded_mask = (
        target_dates >= test_end
    )

    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)
    excluded_indices = np.flatnonzero(excluded_mask)

    # --------------------------------------------------------
    # Validate partitions
    # --------------------------------------------------------

    partitions = {
        "TRAIN": train_indices,
        "VALIDATION": validation_indices,
        "TEST": test_indices
    }

    for name, indices in partitions.items():

        if len(indices) == 0:
            raise ValueError(
                f"{name} partition is empty."
            )

    # Ensure no index is duplicated between partitions.
    all_indices = np.concatenate([
        train_indices,
        validation_indices,
        test_indices,
        excluded_indices
    ])

    if len(np.unique(all_indices)) != len(target_dates):
        raise ValueError(
            "Some samples are missing or duplicated across partitions."
        )

    # Ensure all evaluated partitions contain both classes.
    for name, indices in partitions.items():

        classes = np.unique(
            y_placeholder[indices]
        )

        if len(classes) < 2:
            raise ValueError(
                f"{name} does not contain both target classes."
            )

    return (
        train_indices,
        validation_indices,
        test_indices,
        excluded_indices
    )


# ============================================================
# TRAIN-ONLY PREPROCESSING
# ============================================================

def fit_preprocessor(X_train):

    feature_count = X_train.shape[-1]

    flattened = X_train.reshape(
        -1,
        feature_count
    )

    medians = np.zeros(
        feature_count,
        dtype=np.float32
    )

    for feature_index in range(feature_count):

        values = flattened[:, feature_index]

        valid_values = values[
            np.isfinite(values)
        ]

        if len(valid_values) == 0:

            medians[feature_index] = 0.0

        else:

            medians[feature_index] = np.median(
                valid_values
            )

    # Imputation using training medians only.
    imputed_train = np.where(
        np.isfinite(flattened),
        flattened,
        medians
    )

    means = imputed_train.mean(
        axis=0
    ).astype(np.float32)

    scales = imputed_train.std(
        axis=0
    ).astype(np.float32)

    # Avoid division by zero for constant features.
    scales[scales < 1e-8] = 1.0

    return {
        "medians": medians,
        "means": means,
        "scales": scales
    }


def transform_features(X, preprocessing):

    X = X.copy()

    medians = preprocessing["medians"]
    means = preprocessing["means"]
    scales = preprocessing["scales"]

    # Imputation.
    X = np.where(
        np.isfinite(X),
        X,
        medians.reshape(1, 1, -1)
    )

    # Standardization.
    X = (
        X - means.reshape(1, 1, -1)
    ) / scales.reshape(1, 1, -1)

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite values remain after preprocessing."
        )

    return X.astype(np.float32)


# ============================================================
# SAVE SPLITS AND PREPROCESSING
# ============================================================

def save_artifacts(
    dataset_dir,
    train_indices,
    validation_indices,
    test_indices,
    excluded_indices,
    preprocessing,
    target_timestamps,
    y
):

    # --------------------------------------------------------
    # Save indices
    # --------------------------------------------------------

    split_path = dataset_dir / "sensor_splits.npz"

    np.savez_compressed(
        split_path,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        excluded_indices=excluded_indices
    )

    # --------------------------------------------------------
    # Save preprocessing parameters
    # --------------------------------------------------------

    preprocessing_path = (
        dataset_dir / "sensor_preprocessing.npz"
    )

    np.savez_compressed(
        preprocessing_path,
        medians=preprocessing["medians"],
        means=preprocessing["means"],
        scales=preprocessing["scales"]
    )

    # --------------------------------------------------------
    # Build manifest
    # --------------------------------------------------------

    def describe_partition(indices):

        labels = y[indices]

        return {
            "samples": int(len(indices)),
            "NORMAL": int((labels == 0).sum()),
            "NON_NORMAL": int((labels == 1).sum()),
            "first_target": str(
                target_timestamps[indices[0]]
            ),
            "last_target": str(
                target_timestamps[indices[-1]]
            )
        }

    manifest = {

        "split_strategy": "chronological",

        "split_reference": "target_timestamp",

        "boundaries": {
            "train": {
                "start": TRAIN_START,
                "end_exclusive": VALIDATION_START
            },
            "validation": {
                "start": VALIDATION_START,
                "end_exclusive": TEST_START
            },
            "test": {
                "start": TEST_START,
                "end_exclusive": TEST_END
            },
            "excluded": {
                "start": TEST_END,
                "reason": "Outside primary evaluation period"
            }
        },

        "partitions": {
            "train": describe_partition(train_indices),
            "validation": describe_partition(validation_indices),
            "test": describe_partition(test_indices),
            "excluded": describe_partition(excluded_indices)
            if len(excluded_indices) > 0
            else {
                "samples": 0,
                "reason": "No excluded samples"
            }
        },

        "preprocessing": {
            "imputation": "training_median",
            "scaling": "standardization",
            "fitted_on": "train_only"
        },

        "machine_status_used_as_input": False,

        "target_definition": {
            "NORMAL": 0,
            "RECOVERING": 1,
            "BROKEN": 1
        }
    }

    manifest_path = (
        dataset_dir / "sensor_training_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSaved splits: {split_path}")
    print(f"Saved preprocessing: {preprocessing_path}")
    print(f"Saved manifest: {manifest_path}")


# ============================================================
# BUILD DATALOADERS
# ============================================================

def create_dataloaders():

    global y_placeholder

    print(
        "\n========== SENSOR-ONLY DATASET ==========\n"
    )

    (
        X,
        y,
        missing_mask,
        timestamps,
        target_timestamps,
        target_dates,
        dataset_dir
    ) = load_dataset()

    # Used by the split validation.
    y_placeholder = y

    print("\nCreating chronological partitions...")

    (
        train_indices,
        validation_indices,
        test_indices,
        excluded_indices
    ) = chronological_split(target_dates)

    # --------------------------------------------------------
    # Fit preprocessing on TRAIN ONLY
    # --------------------------------------------------------

    print(
        "\nFitting preprocessing on training data only..."
    )

    preprocessing = fit_preprocessor(
        X[train_indices]
    )

    print("Transforming features...")

    X = transform_features(
        X,
        preprocessing
    )

    # --------------------------------------------------------
    # Create PyTorch datasets
    # --------------------------------------------------------

    train_dataset = SensorDataset(
        X[train_indices],
        missing_mask[train_indices],
        y[train_indices]
    )

    validation_dataset = SensorDataset(
        X[validation_indices],
        missing_mask[validation_indices],
        y[validation_indices]
    )

    test_dataset = SensorDataset(
        X[test_indices],
        missing_mask[test_indices],
        y[test_indices]
    )

    # --------------------------------------------------------
    # Create DataLoaders
    # --------------------------------------------------------

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # --------------------------------------------------------
    # Save artifacts
    # --------------------------------------------------------

    save_artifacts(
        dataset_dir,
        train_indices,
        validation_indices,
        test_indices,
        excluded_indices,
        preprocessing,
        target_timestamps,
        y
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n========== SPLIT RESULTS ==========")

    partitions = [
        ("TRAIN", train_indices),
        ("VALIDATION", validation_indices),
        ("TEST", test_indices),
        ("EXCLUDED", excluded_indices)
    ]

    for name, indices in partitions:

        print(f"\n{name}")

        if len(indices) == 0:
            print("Samples: 0")
            continue

        labels = y[indices]

        print(f"Samples: {len(indices):,}")
        print(f"NORMAL: {(labels == 0).sum():,}")
        print(f"NON_NORMAL: {(labels == 1).sum():,}")

        print(
            f"First target: {target_timestamps[indices[0]]}"
        )

        print(
            f"Last target: {target_timestamps[indices[-1]]}"
        )

    print("\n========== DATALOADERS ==========")

    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print("\nDataLoaders created successfully.")

    return (
        train_loader,
        validation_loader,
        test_loader,
        preprocessing
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    create_dataloaders()
