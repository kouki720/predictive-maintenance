
import json
import pickle
from pathlib import Path
from datetime import datetime
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "multimodal_dataset.pkl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "splits"
)

DATASET_USAGE_RATIO = 0.85

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

GAP_SIZE = 24

# ============================================================
# UTILITIES
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, "rb") as file:
        dataset = pickle.load(file)

    if not isinstance(dataset, list):
        raise TypeError("Expected multimodal_dataset.pkl to contain a list.")

    if not dataset:
        raise ValueError("Dataset is empty.")

    return dataset


def get_timestamp(sample):
    value = sample["target_timestamp"]

    if isinstance(value, str):
        return datetime.fromisoformat(value)

    return value


def get_distribution(dataset):
    counts = Counter(int(sample["target"]) for sample in dataset)

    total = len(dataset)

    return {
        "NORMAL (0)": {
            "count": counts.get(0, 0),
            "percentage": round(counts.get(0, 0) / total * 100, 2)
        },
        "ABNORMAL (1)": {
            "count": counts.get(1, 0),
            "percentage": round(counts.get(1, 0) / total * 100, 2)
        }
    }


def save_pickle(data, path):
    with open(path, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)


def describe_split(name, dataset):
    print(f"\n{name}")
    print("-" * 55)
    print(f"Samples: {len(dataset)}")

    if not dataset:
        print("Empty split")
        return

    print(f"Start: {get_timestamp(dataset[0])}")
    print(f"End:   {get_timestamp(dataset[-1])}")

    for label, values in get_distribution(dataset).items():
        print(
            f"{label}: "
            f"{values['count']} "
            f"({values['percentage']}%)"
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n========== CHRONOLOGICAL DATASET SPLIT ==========\n")

    # 1. Load dataset
    dataset = load_dataset(INPUT_PATH)

    print(f"Original samples: {len(dataset)}")

    # 2. Sort chronologically
    dataset.sort(key=get_timestamp)

    # 3. Keep only the first 70% chronologically
    selected_count = int(len(dataset) * DATASET_USAGE_RATIO)

    selected_dataset = dataset[:selected_count]

    unused_dataset = dataset[selected_count:]

    print(f"\nDataset usage: {DATASET_USAGE_RATIO * 100:.0f}%")
    print(f"Selected samples: {len(selected_dataset)}")
    print(f"Unused samples: {len(unused_dataset)}")

    # 4. Calculate available samples after temporal gaps
    total_gap = GAP_SIZE * 2

    usable_count = len(selected_dataset) - total_gap

    if usable_count <= 0:
        raise ValueError("Not enough samples for the requested splits.")

    if not (
        abs(TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO - 1.0)
        < 1e-9
    ):
        raise ValueError("Split ratios must sum to 1.0.")

    # 5. Calculate split sizes
    train_count = int(usable_count * TRAIN_RATIO)
    validation_count = int(usable_count * VALIDATION_RATIO)
    test_count = usable_count - train_count - validation_count

    # 6. Build chronological splits with temporal gaps
    train_end = train_count

    validation_start = train_end + GAP_SIZE
    validation_end = validation_start + validation_count

    test_start = validation_end + GAP_SIZE

    train_dataset = selected_dataset[:train_end]

    validation_dataset = selected_dataset[
        validation_start:validation_end
    ]

    test_dataset = selected_dataset[test_start:]

    excluded_gap_dataset = (
        selected_dataset[train_end:validation_start]
        + selected_dataset[validation_end:test_start]
    )

    # 7. Validate results
    assert len(train_dataset) == train_count
    assert len(validation_dataset) == validation_count
    assert len(test_dataset) == test_count
    assert len(excluded_gap_dataset) == total_gap

    assert (
        len(train_dataset)
        + len(validation_dataset)
        + len(test_dataset)
        + len(excluded_gap_dataset)
        == len(selected_dataset)
    )

    assert (
        get_timestamp(train_dataset[-1])
        < get_timestamp(validation_dataset[0])
    )

    assert (
        get_timestamp(validation_dataset[-1])
        < get_timestamp(test_dataset[0])
    )

    # 8. Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 9. Save datasets
    save_pickle(train_dataset, OUTPUT_DIR / "train.pkl")

    save_pickle(
        validation_dataset,
        OUTPUT_DIR / "validation.pkl"
    )

    save_pickle(test_dataset, OUTPUT_DIR / "test.pkl")

    # 10. Save metadata
    metadata = {
        "original_samples": len(dataset),
        "dataset_usage_ratio": DATASET_USAGE_RATIO,
        "selected_samples": len(selected_dataset),
        "unused_samples": len(unused_dataset),
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "gap_size_per_boundary": GAP_SIZE,
        "excluded_gap_samples": len(excluded_gap_dataset),
        "splits": {
            "train": {
                "samples": len(train_dataset),
                "start": str(get_timestamp(train_dataset[0])),
                "end": str(get_timestamp(train_dataset[-1])),
                "distribution": get_distribution(train_dataset)
            },
            "validation": {
                "samples": len(validation_dataset),
                "start": str(get_timestamp(validation_dataset[0])),
                "end": str(get_timestamp(validation_dataset[-1])),
                "distribution": get_distribution(validation_dataset)
            },
            "test": {
                "samples": len(test_dataset),
                "start": str(get_timestamp(test_dataset[0])),
                "end": str(get_timestamp(test_dataset[-1])),
                "distribution": get_distribution(test_dataset)
            }
        }
    }

    with open(OUTPUT_DIR / "split_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    # 11. Display results
    print("\n========== SPLIT RESULTS ==========")

    describe_split("TRAIN", train_dataset)
    describe_split("VALIDATION", validation_dataset)
    describe_split("TEST", test_dataset)

    print("\n========== DATASET ACCOUNTING ==========")
    print(f"Original samples:       {len(dataset)}")
    print(f"Selected samples:       {len(selected_dataset)}")
    print(f"Train:                  {len(train_dataset)}")
    print(f"Validation:             {len(validation_dataset)}")
    print(f"Test:                   {len(test_dataset)}")
    print(f"Excluded gaps:          {len(excluded_gap_dataset)}")
    print(f"Unused final 30%:       {len(unused_dataset)}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nChronological split completed successfully.")


if __name__ == "__main__":
    main()
