
from pathlib import Path
import copy
import json
import pickle

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "augmented"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

WINDOW_SIZE = 24
N_SENSOR_FEATURES = 20

NOISE_STD = 0.05
AUGMENTATION_FACTOR = 2

TARGET_COLUMN = "target"
SENSOR_COLUMN = "sensor_values"
MASK_COLUMN = "feature_mask"


# ============================================================
# PICKLE UTILITIES
# ============================================================

def load_pickle(path):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "rb") as file:
        return pickle.load(file)


def save_pickle(data, path):

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as file:
        pickle.dump(
            data,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_dataset(dataset, name):

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            f"{name} dataset is empty or invalid."
        )

    required_keys = {
        SENSOR_COLUMN,
        MASK_COLUMN,
        TARGET_COLUMN
    }

    for index, sample in enumerate(dataset):

        missing_keys = required_keys - sample.keys()

        if missing_keys:
            raise ValueError(
                f"{name}: sample {index} missing keys: "
                f"{missing_keys}"
            )

        values = np.asarray(
            sample[SENSOR_COLUMN],
            dtype=np.float64
        )

        mask = np.asarray(
            sample[MASK_COLUMN],
            dtype=bool
        )

        expected_shape = (
            WINDOW_SIZE,
            N_SENSOR_FEATURES
        )

        if values.shape != expected_shape:
            raise ValueError(
                f"{name}: invalid sensor shape at sample "
                f"{index}: {values.shape}"
            )

        if mask.shape != values.shape:
            raise ValueError(
                f"{name}: feature mask mismatch at sample {index}"
            )

        if not np.array_equal(
            mask,
            np.isfinite(values)
        ):
            raise ValueError(
                f"{name}: feature mask inconsistent at sample {index}"
            )

        if int(sample[TARGET_COLUMN]) not in (0, 1):
            raise ValueError(
                f"{name}: invalid target at sample {index}"
            )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def print_distribution(dataset, name):

    targets = np.array([
        int(sample[TARGET_COLUMN])
        for sample in dataset
    ])

    normal_count = int(np.sum(targets == 0))
    abnormal_count = int(np.sum(targets == 1))

    total = len(dataset)

    print(f"\n{name}")
    print("-" * 55)
    print(f"Total: {total}")

    print(
        f"NORMAL: {normal_count} "
        f"({normal_count / total * 100:.2f}%)"
    )

    print(
        f"ABNORMAL: {abnormal_count} "
        f"({abnormal_count / total * 100:.2f}%)"
    )


# ============================================================
# STANDARD SCALER
# ============================================================

def fit_and_transform_scaler(
    train_dataset,
    validation_dataset,
    test_dataset
):

    print("\n========== NORMALIZATION ==========\n")

    # Extract original TRAIN observations.
    training_values = np.stack([
        np.asarray(
            sample[SENSOR_COLUMN],
            dtype=np.float64
        )
        for sample in train_dataset
    ])

    n_samples, window_size, n_features = (
        training_values.shape
    )

    # Fit only on original TRAIN.
    scaler = StandardScaler()

    flattened_train = training_values.reshape(
        -1,
        n_features
    )

    scaler.fit(flattened_train)

    print("Scaler: StandardScaler")
    print("Fit dataset: ORIGINAL TRAIN ONLY")
    print("Training windows:", n_samples)
    print("Window size:", window_size)
    print("Features:", n_features)

    # Transform without changing other sample metadata.
    def transform_dataset(dataset):

        transformed_dataset = copy.deepcopy(dataset)

        for sample in transformed_dataset:

            original_values = np.asarray(
                sample[SENSOR_COLUMN],
                dtype=np.float64
            )

            transformed_values = scaler.transform(
                original_values
            ).astype(np.float32)

            sample[SENSOR_COLUMN] = transformed_values

            # Preserve the original availability mask.
            sample[MASK_COLUMN] = np.asarray(
                sample[MASK_COLUMN],
                dtype=bool
            ).copy()

        return transformed_dataset

    scaled_train = transform_dataset(train_dataset)

    scaled_validation = transform_dataset(
        validation_dataset
    )

    scaled_test = transform_dataset(test_dataset)

    print("\nNormalization completed.")

    return (
        scaled_train,
        scaled_validation,
        scaled_test,
        scaler
    )


# ============================================================
# GAUSSIAN NOISE AUGMENTATION
# ============================================================

def gaussian_noise_augmentation(train_dataset):

    print("\n========== GAUSSIAN AUGMENTATION ==========\n")

    rng = np.random.default_rng(RANDOM_STATE)

    original_dataset = copy.deepcopy(train_dataset)

    abnormal_samples = [
        sample
        for sample in original_dataset
        if int(sample[TARGET_COLUMN]) == 1
    ]

    if not abnormal_samples:
        raise ValueError(
            "No abnormal training samples found."
        )

    augmented_samples = []

    for sample_index, original_sample in enumerate(
        abnormal_samples
    ):

        original_values = np.asarray(
            original_sample[SENSOR_COLUMN],
            dtype=np.float32
        )

        feature_mask = np.asarray(
            original_sample[MASK_COLUMN],
            dtype=bool
        )

        for augmentation_index in range(
            AUGMENTATION_FACTOR
        ):

            new_sample = copy.deepcopy(
                original_sample
            )

            noise = rng.normal(
                loc=0.0,
                scale=NOISE_STD,
                size=original_values.shape
            ).astype(np.float32)

            augmented_values = original_values.copy()

            augmented_values[feature_mask] += (
                noise[feature_mask]
            )

            new_sample[SENSOR_COLUMN] = augmented_values

            new_sample[MASK_COLUMN] = (
                feature_mask.copy()
            )

            new_sample["is_augmented"] = True

            new_sample["augmentation_method"] = (
                "gaussian_noise"
            )

            new_sample["augmentation_id"] = (
                f"{sample_index}_{augmentation_index}"
            )

            augmented_samples.append(new_sample)

    # Mark original samples.
    for sample in original_dataset:

        sample["is_augmented"] = False

    final_train = (
        original_dataset + augmented_samples
    )

    print("Original abnormal:", len(abnormal_samples))
    print("Variants per sample:", AUGMENTATION_FACTOR)
    print("Noise standard deviation:", NOISE_STD)
    print("Synthetic samples:", len(augmented_samples))
    print("Final training samples:", len(final_train))

    return final_train


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n========== FUSION V2 TRAIN AUGMENTATION ==========\n")

    # 1. Load chronological splits.
    train_dataset = load_pickle(
        SPLIT_DIR / "train.pkl"
    )

    validation_dataset = load_pickle(
        SPLIT_DIR / "validation.pkl"
    )

    test_dataset = load_pickle(
        SPLIT_DIR / "test.pkl"
    )

    # 2. Validate original data.
    validate_dataset(train_dataset, "ORIGINAL TRAIN")

    validate_dataset(
        validation_dataset,
        "ORIGINAL VALIDATION"
    )

    validate_dataset(
        test_dataset,
        "ORIGINAL TEST"
    )

    print_distribution(
        train_dataset,
        "ORIGINAL TRAIN"
    )

    print_distribution(
        validation_dataset,
        "ORIGINAL VALIDATION"
    )

    print_distribution(
        test_dataset,
        "ORIGINAL TEST"
    )

    # 3. Normalize BEFORE augmentation.
    (
        scaled_train,
        scaled_validation,
        scaled_test,
        scaler
    ) = fit_and_transform_scaler(
        train_dataset,
        validation_dataset,
        test_dataset
    )

    # 4. Augment only normalized abnormal TRAIN samples.
    augmented_train = gaussian_noise_augmentation(
        scaled_train
    )

    # 5. Validate all outputs.
    validate_dataset(
        augmented_train,
        "AUGMENTED TRAIN"
    )

    validate_dataset(
        scaled_validation,
        "SCALED VALIDATION"
    )

    validate_dataset(
        scaled_test,
        "SCALED TEST"
    )

    # 6. Save datasets.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_pickle(
        augmented_train,
        OUTPUT_DIR / "train_augmented.pkl"
    )

    save_pickle(
        scaled_validation,
        OUTPUT_DIR / "validation_scaled.pkl"
    )

    save_pickle(
        scaled_test,
        OUTPUT_DIR / "test_scaled.pkl"
    )

    # 7. Save scaler.
    joblib.dump(
        scaler,
        OUTPUT_DIR / "standard_scaler.joblib"
    )

    # 8. Save metadata.
    metadata = {
        "scaler": "StandardScaler",
        "scaler_fit_on": "original_train_only",
        "normalization_before_augmentation": True,
        "augmentation": "GaussianNoise",
        "noise_std": NOISE_STD,
        "augmentation_factor": AUGMENTATION_FACTOR,
        "augmented_class": 1,
        "random_state": RANDOM_STATE,
        "window_size": WINDOW_SIZE,
        "sensor_features": N_SENSOR_FEATURES,
        "original_train_samples": len(train_dataset),
        "augmented_train_samples": len(augmented_train),
        "validation_samples": len(scaled_validation),
        "test_samples": len(scaled_test),
        "original_abnormal_samples": sum(
            int(sample[TARGET_COLUMN]) == 1
            for sample in train_dataset
        ),
        "synthetic_samples": (
            len(augmented_train) - len(train_dataset)
        )
    }

    with open(
        OUTPUT_DIR / "augmentation_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    # 9. Final distributions.
    print_distribution(
        augmented_train,
        "FINAL AUGMENTED TRAIN"
    )

    print_distribution(
        scaled_validation,
        "FINAL VALIDATION"
    )

    print_distribution(
        scaled_test,
        "FINAL TEST"
    )

    print("\n========== SAVED FILES ==========")

    for path in OUTPUT_DIR.iterdir():

        if path.is_file():
            print(path.name)

    print("\nAugmentation completed successfully.")


if __name__ == "__main__":
    main()
