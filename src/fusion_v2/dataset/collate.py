
import pickle
from pathlib import Path

import numpy as np
import torch


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 24
EXPECTED_SENSOR_FEATURES = 20


# ============================================================
# MULTIMODAL COLLATE FUNCTION
# ============================================================

def multimodal_collate_fn(batch):
    """
    Build a multimodal batch from individual samples.

    Sensor values:
        Shape: (B, 24, 20)
        NaN values are preserved.

    Feature mask:
        True  = measurement available
        False = measurement missing

    Reports:
        Variable-length texts remain as a list of strings.
        Missing reports are represented by empty strings.

    Targets:
        Binary labels: 0 or 1.
    """

    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    sensor_values_list = []
    feature_masks_list = []
    report_texts = []
    report_masks = []
    targets = []

    timestamps = []
    target_timestamps = []
    report_ids = []

    for index, sample in enumerate(batch):

        # ----------------------------------------------------
        # 1. SENSOR VALUES
        # ----------------------------------------------------

        sensor_values = np.asarray(
            sample["sensor_values"],
            dtype=np.float32
        )

        expected_shape = (
            WINDOW_SIZE,
            EXPECTED_SENSOR_FEATURES
        )

        if sensor_values.shape != expected_shape:
            raise ValueError(
                f"Sample {index}: expected sensor shape "
                f"{expected_shape}, got {sensor_values.shape}."
            )

        # ----------------------------------------------------
        # 2. FEATURE MASK
        # ----------------------------------------------------

        feature_mask = np.asarray(
            sample["feature_mask"],
            dtype=np.bool_
        )

        if feature_mask.shape != sensor_values.shape:
            raise ValueError(
                f"Sample {index}: feature mask shape mismatch."
            )

        expected_mask = np.isfinite(sensor_values)

        if not np.array_equal(feature_mask, expected_mask):
            raise ValueError(
                f"Sample {index}: feature_mask is inconsistent "
                "with sensor_values."
            )

        # Preserve NaN values.
        sensor_values_list.append(sensor_values)
        feature_masks_list.append(feature_mask)

        # ----------------------------------------------------
        # 3. REPORT TEXT AND MASK
        # ----------------------------------------------------

        report_mask = int(sample["report_mask"])

        if report_mask not in (0, 1):
            raise ValueError(
                f"Sample {index}: invalid report_mask."
            )

        report_text = sample["report_text"]
        report_id = sample["report_id"]

        if report_mask == 0:

            if report_id is not None:
                raise ValueError(
                    f"Sample {index}: report_id must be None "
                    "when report_mask is 0."
                )

            report_text = ""

        else:

            if not isinstance(report_text, str):
                raise ValueError(
                    f"Sample {index}: report_text must be a string."
                )

            if not report_text.strip():
                raise ValueError(
                    f"Sample {index}: available report has empty text."
                )

            if report_id is None:
                raise ValueError(
                    f"Sample {index}: report_id is missing."
                )

        report_texts.append(report_text)
        report_masks.append(bool(report_mask))

        # ----------------------------------------------------
        # 4. TARGET
        # ----------------------------------------------------

        target = int(sample["target"])

        if target not in (0, 1):
            raise ValueError(
                f"Sample {index}: invalid target {target}."
            )

        targets.append(target)

        # ----------------------------------------------------
        # 5. METADATA
        # ----------------------------------------------------

        timestamps.append(sample["timestamp"])
        target_timestamps.append(sample["target_timestamp"])
        report_ids.append(report_id)

    # ========================================================
    # BUILD PYTORCH TENSORS
    # ========================================================

    sensor_values_tensor = torch.from_numpy(
        np.stack(sensor_values_list)
    )

    feature_mask_tensor = torch.from_numpy(
        np.stack(feature_masks_list)
    )

    report_mask_tensor = torch.tensor(
        report_masks,
        dtype=torch.bool
    )

    targets_tensor = torch.tensor(
        targets,
        dtype=torch.long
    )

    # ========================================================
    # RETURN MULTIMODAL BATCH
    # ========================================================

    return {
        "sensor_values": sensor_values_tensor,
        "feature_mask": feature_mask_tensor,
        "report_text": report_texts,
        "report_mask": report_mask_tensor,
        "target": targets_tensor,
        "timestamp": timestamps,
        "target_timestamp": target_timestamps,
        "report_id": report_ids,
    }


# ============================================================
# AUTOMATIC TESTS
# ============================================================

def run_collate_tests(dataset):

    print("\n========== COLLATE FUNCTION TESTS ==========\n")

    # --------------------------------------------------------
    # TEST 1: FIRST BATCH
    # --------------------------------------------------------

    batch = multimodal_collate_fn(dataset[:32])

    print("TEST 1 - First batch")
    print("Sensor shape:", tuple(batch["sensor_values"].shape))
    print("Feature mask shape:", tuple(batch["feature_mask"].shape))
    print("Report mask shape:", tuple(batch["report_mask"].shape))
    print("Target shape:", tuple(batch["target"].shape))
    print("Available reports:", int(batch["report_mask"].sum()))
    print("Missing reports:", int((~batch["report_mask"]).sum()))

    assert batch["sensor_values"].shape == (32, 24, 20)
    assert batch["feature_mask"].shape == (32, 24, 20)
    assert batch["report_mask"].shape == (32,)
    assert batch["target"].shape == (32,)

    # --------------------------------------------------------
    # TEST 2: BATCH WITH AVAILABLE REPORTS
    # --------------------------------------------------------

    report_indices = [
        i for i, sample in enumerate(dataset)
        if sample["report_mask"] == 1
    ]

    if report_indices:

        selected_indices = report_indices[:32]

        report_batch = multimodal_collate_fn([
            dataset[i] for i in selected_indices
        ])

        print("\nTEST 2 - Batch with reports")
        print(
            "Available reports:",
            int(report_batch["report_mask"].sum())
        )

        assert report_batch["report_mask"].all()

    else:
        print("\nTEST 2 - No available reports found.")

    # --------------------------------------------------------
    # TEST 3: BATCH WITH MISSING SENSOR VALUES
    # --------------------------------------------------------

    nan_indices = [
        i for i, sample in enumerate(dataset)
        if np.isnan(sample["sensor_values"]).any()
    ]

    if nan_indices:

        selected_indices = nan_indices[:32]

        nan_batch = multimodal_collate_fn([
            dataset[i] for i in selected_indices
        ])

        nan_count = torch.isnan(
            nan_batch["sensor_values"]
        ).sum().item()

        print("\nTEST 3 - NaN preservation")
        print("Samples containing NaN:", len(nan_indices))
        print("NaN values preserved:", nan_count)

        assert nan_count > 0

        assert torch.equal(
            nan_batch["feature_mask"],
            torch.isfinite(nan_batch["sensor_values"])
        )

    else:
        print("\nTEST 3 - No missing sensor values found.")

    print("\nAll applicable collate tests completed successfully.")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[3]

    DATASET_FILE = (
        PROJECT_ROOT
        / "datasets"
        / "processed"
        / "fusion_v2"
        / "multimodal_dataset.pkl"
    )

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    with open(DATASET_FILE, "rb") as file:
        dataset = pickle.load(file)

    run_collate_tests(dataset)
