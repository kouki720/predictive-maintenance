
import pickle
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "fusion_v2"
    / "multimodal_dataset.pkl"
)

with open(DATASET_FILE, "rb") as f:
    dataset = pickle.load(f)

monthly = Counter()
abnormal_dates = []

for sample in dataset:

    timestamp = str(sample["target_timestamp"])
    target = int(sample["target"])

    month = timestamp[:7]

    if target == 1:
        monthly[month] += 1
        abnormal_dates.append(timestamp)

print("\n========== ANOMALY TIMELINE ==========\n")

for month in sorted(set(
    str(s["target_timestamp"])[:7]
    for s in dataset
)):
    print(
        month,
        "| Abnormal:",
        monthly.get(month, 0)
    )

print("\nTotal abnormal:", len(abnormal_dates))

if abnormal_dates:
    print("First abnormal:", abnormal_dates[0])
    print("Last abnormal:", abnormal_dates[-1])
