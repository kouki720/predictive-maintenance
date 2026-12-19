
import pickle
from pathlib import Path
from collections import Counter

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FILES = {
    "TRAIN": PROJECT_ROOT / "datasets/processed/fusion_v2/augmented/train_augmented.pkl",
    "VALIDATION": PROJECT_ROOT / "datasets/processed/fusion_v2/augmented/validation_scaled.pkl",
    "TEST": PROJECT_ROOT / "datasets/processed/fusion_v2/augmented/test_scaled.pkl",
}


def inspect_value(value):
    if isinstance(value, np.ndarray):
        return {
            "type": type(value).__name__,
            "shape": value.shape,
            "dtype": str(value.dtype),
            "nan": int(np.isnan(value).sum())
            if np.issubdtype(value.dtype, np.number)
            else "N/A",
        }

    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "length": len(value),
        }

    return {
        "type": type(value).__name__,
        "value": repr(value)[:150],
    }


def inspect_dataset(name, path):

    print("\n" + "=" * 75)
    print(f"{name} DATASET")
    print("=" * 75)

    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return None

    with open(path, "rb") as f:
        data = pickle.load(f)

    print(f"Path: {path}")
    print(f"Container type: {type(data).__name__}")
    print(f"Number of samples: {len(data)}")

    if not isinstance(data, (list, tuple)) or len(data) == 0:
        print("[ERROR] Expected a non-empty list or tuple.")
        return None

    print("\nFIRST SAMPLE SCHEMA")
    print("-" * 75)

    first = data[0]

    if not isinstance(first, dict):
        print(f"[ERROR] Sample type is {type(first).__name__}, not dict.")
        return None

    for key, value in first.items():
        print(f"\n{key}:")
        print(inspect_value(value))

    # --------------------------------------------------------
    # GLOBAL SCHEMA CONSISTENCY
    # --------------------------------------------------------

    print("\n\nSCHEMA CONSISTENCY")
    print("-" * 75)

    reference_keys = set(first.keys())
    inconsistent_samples = []

    for i, sample in enumerate(data):
        if not isinstance(sample, dict):
            inconsistent_samples.append((i, "Not a dictionary"))
            continue

        current_keys = set(sample.keys())

        if current_keys != reference_keys:
            inconsistent_samples.append({
                "index": i,
                "missing": sorted(reference_keys - current_keys),
                "extra": sorted(current_keys - reference_keys),
            })

    print(f"Reference keys: {sorted(reference_keys)}")
    print(f"Inconsistent samples: {len(inconsistent_samples)}")

    for item in inconsistent_samples[:10]:
        print(item)

    # --------------------------------------------------------
    # FIELD STATISTICS
    # --------------------------------------------------------

    print("\n\nFIELD PRESENCE")
    print("-" * 75)

    for key in sorted(reference_keys):
        values = [s.get(key) for s in data if isinstance(s, dict)]
        none_count = sum(v is None for v in values)

        types = Counter(type(v).__name__ for v in values)

        print(
            f"{key}: None={none_count}/{len(values)}, "
            f"types={dict(types)}"
        )

    # --------------------------------------------------------
    # SENSOR DATA
    # --------------------------------------------------------

    print("\n\nSENSOR VALIDATION")
    print("-" * 75)

    if "sensor_values" in reference_keys:

        shapes = Counter()
        non_finite = 0
        finite_values = []

        for sample in data:
            values = np.asarray(sample["sensor_values"])

            shapes[str(values.shape)] += 1
            non_finite += int((~np.isfinite(values)).sum())
            finite_values.extend(values[np.isfinite(values)].tolist())

        print(f"Shapes: {dict(shapes)}")
        print(f"Total NaN/Inf: {non_finite}")

        if finite_values:
            print(f"Minimum: {np.min(finite_values):.6f}")
            print(f"Maximum: {np.max(finite_values):.6f}")
            print(f"Mean: {np.mean(finite_values):.6f}")
            print(f"Std: {np.std(finite_values):.6f}")

    if "feature_mask" in reference_keys:

        mask_shapes = Counter()
        mask_values = Counter()
        mismatches = 0

        for sample in data:
            mask = np.asarray(sample["feature_mask"])
            mask_shapes[str(mask.shape)] += 1
            mask_values.update(np.unique(mask).tolist())

            if "sensor_values" in sample:
                values = np.asarray(sample["sensor_values"])

                if mask.shape != values.shape:
                    mismatches += 1

        print(f"Mask shapes: {dict(mask_shapes)}")
        print(f"Mask values: {dict(mask_values)}")
        print(f"Value/mask shape mismatches: {mismatches}")

    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    print("\n\nTARGET VALIDATION")
    print("-" * 75)

    if "target" in reference_keys:

        targets = [
            sample["target"]
            for sample in data
        ]

        print(f"Target types: {dict(Counter(type(x).__name__ for x in targets))}")
        print(f"Target distribution: {dict(Counter(map(str, targets)))}")

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n\nREPORT VALIDATION")
    print("-" * 75)

    if "report_text" in reference_keys:

        lengths = []
        empty = 0

        for sample in data:
            text = sample["report_text"]

            if text is None or not str(text).strip():
                empty += 1
            else:
                lengths.append(len(str(text)))

        print(f"Empty texts: {empty}")
        print(f"Non-empty texts: {len(lengths)}")

        if lengths:
            print(f"Mean length: {np.mean(lengths):.2f}")
            print(f"Median length: {np.median(lengths):.2f}")
            print(f"Maximum length: {max(lengths)}")

    if "report_mask" in reference_keys:
        print(
            "Report mask distribution:",
            dict(Counter(str(s["report_mask"]) for s in data))
        )

    if "report_id" in reference_keys:
        ids = [
            s["report_id"]
            for s in data
            if s["report_id"] is not None
        ]
        print(f"Unique report IDs: {len(set(ids))}")
        print(f"Report IDs: {sorted(map(str, set(ids)))}")

    return data


def main():

    print("\n========== FUSION V2 DATASET SCHEMA AUDIT ==========")

    datasets = {}

    for name, path in FILES.items():
        datasets[name] = inspect_dataset(name, path)

    # --------------------------------------------------------
    # SPLIT COMPARISON
    # --------------------------------------------------------

    print("\n\n" + "=" * 75)
    print("SPLIT COMPARISON")
    print("=" * 75)

    for name, data in datasets.items():
        if data is not None:
            print(f"{name}: {len(data)} samples")

    valid = {
        name: data
        for name, data in datasets.items()
        if data is not None
    }

    if len(valid) == 3:
        print("\nReport ID overlap:")

        id_sets = {}

        for name, data in valid.items():
            id_sets[name] = {
                sample.get("report_id")
                for sample in data
                if sample.get("report_id") is not None
            }

        for a, b in [
            ("TRAIN", "VALIDATION"),
            ("TRAIN", "TEST"),
            ("VALIDATION", "TEST"),
        ]:
            overlap = id_sets[a] & id_sets[b]

            print(
                f"{a} / {b}: "
                f"{len(overlap)} shared IDs -> "
                f"{sorted(map(str, overlap))}"
            )

    print("\n========== AUDIT FINISHED ==========")


if __name__ == "__main__":
    main()
