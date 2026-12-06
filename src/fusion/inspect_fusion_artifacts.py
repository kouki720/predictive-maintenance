
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]

with open(ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

fusion_root = ROOT / config["paths"]["fusion"]["root"]
report_text_path = ROOT / config["paths"]["fusion"]["report_text"]
embedding_path = ROOT / config["paths"]["fusion"]["report_embeddings"]


def inspect_npz(path):
    print(f"\n{'=' * 65}")
    print(f"NPZ: {path.name}")
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        return

    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            array = data[key]
            print(
                f"{key:25s} "
                f"shape={str(array.shape):20s} "
                f"dtype={array.dtype}"
            )

            if key in {"report_ids", "lengths", "feature_names"}:
                print("  Sample:", array[:5])


def inspect_json(path, report_mode=False):
    print(f"\n{'=' * 65}")
    print(f"JSON: {path.name}")
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        return

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print("Root type:", type(data).__name__)

    if isinstance(data, list):
        print("Number of records:", len(data))

        if data and isinstance(data[0], dict):
            print("Record keys:", list(data[0].keys()))

            if report_mode:
                for index, report in enumerate(data[:3], start=1):
                    print(f"\nREPORT {index}")

                    for key, value in report.items():
                        if isinstance(value, str):
                            value = value[:250].replace("\n", " ")
                        print(f"{key}: {value}")

    elif isinstance(data, dict):
        print("Keys:", list(data.keys()))
        print(json.dumps(data, indent=2, ensure_ascii=False)[:4000])


print("\n========== FUSION ARTIFACT INSPECTION ==========")

if fusion_root.exists():
    print("\nFusion directory files:")
    for path in sorted(fusion_root.iterdir()):
        print(f"- {path.name}")
else:
    print("Fusion directory not found:", fusion_root)

for name in [
    "sensor_sequences.npz",
    "preprocessed_sequences.npz",
    "report_embeddings.npz"
]:
    inspect_npz(fusion_root / name)

inspect_json(report_text_path, report_mode=True)
inspect_json(embedding_path.with_name("report_embeddings_manifest.json"))
inspect_json(
    fusion_root / "preprocessing_manifest.json"
)
inspect_json(
    fusion_root / "fusion_manifest.json"
)

print("\n========== INSPECTION COMPLETED ==========\n")
