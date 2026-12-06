
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.common.config_loader import get_path


ORIGINAL_FILE = get_path("paths.datasets.sensor_selected")
AUGMENTED_FILE = get_path("paths.quality.augmented_sensor_dataset")

REPORT_FILE = get_path("paths.quality.distribution_report")
PLOTS_DIR = get_path("paths.quality.distribution_plots")

EXCLUDED_COLUMNS = ["timestamp", "machine_status"]


def calculate_statistics(series):
    values = series.dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    return {
        "count": len(values),
        "missing": series.isna().sum(),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "min": values.min(),
        "max": values.max(),
        "q25": q1,
        "q75": q3,
        "skewness": values.skew(),
        "outliers_iqr": (
            (values < lower_bound) | (values > upper_bound)
        ).sum()
    }


def main():
    print("\n========== AUGMENTATION DISTRIBUTION ANALYSIS ==========\n")

    original = pd.read_csv(ORIGINAL_FILE)
    augmented = pd.read_csv(AUGMENTED_FILE)

    if list(original.columns) != list(augmented.columns):
        raise ValueError("Original and augmented columns differ.")

    sensor_columns = [
        col for col in original.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_COLUMNS
    ]

    if len(sensor_columns) != 20:
        raise ValueError(
            f"Expected 20 sensors, found {len(sensor_columns)}."
        )

    report = []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for column in sensor_columns:
        original_stats = calculate_statistics(original[column])
        augmented_stats = calculate_statistics(augmented[column])

        row = {"sensor": column}

        for key, value in original_stats.items():
            row[f"original_{key}"] = value

        for key, value in augmented_stats.items():
            row[f"augmented_{key}"] = value

        original_mean = original_stats["mean"]
        augmented_mean = augmented_stats["mean"]

        original_std = original_stats["std"]
        augmented_std = augmented_stats["std"]

        row["mean_change_pct"] = (
            (augmented_mean - original_mean) / abs(original_mean) * 100
            if original_mean != 0 else np.nan
        )

        row["std_change_pct"] = (
            (augmented_std - original_std) / original_std * 100
            if original_std != 0 else np.nan
        )

        report.append(row)

        # Distribution comparison
        plt.figure(figsize=(9, 5))

        plt.hist(
            original[column].dropna(),
            bins=40,
            alpha=0.5,
            density=True,
            label="Original"
        )

        plt.hist(
            augmented[column].dropna(),
            bins=40,
            alpha=0.5,
            density=True,
            label="Augmented 5%"
        )

        plt.title(f"Distribution comparison: {column}")
        plt.xlabel(column)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()

        plt.savefig(PLOTS_DIR / f"{column}.png", dpi=150)
        plt.close()

        print(
            f"{column}: "
            f"mean change={row['mean_change_pct']:.4f}% | "
            f"std change={row['std_change_pct']:.4f}%"
        )

    report_df = pd.DataFrame(report)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(REPORT_FILE, index=False)

    print("\n========== ANALYSIS COMPLETED ==========")
    print(f"Sensors analyzed: {len(sensor_columns)}")
    print(f"Report: {REPORT_FILE}")
    print(f"Plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
