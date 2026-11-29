
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

DATASETS = {
    "sensor": "paths.datasets.sensor",
    "sensor_selected": "paths.datasets.sensor_selected",
    "sensor_simulation": "paths.datasets.sensor_simulation",
    "sensor_temporal": "paths.datasets.sensor_temporal",
    "sensor_quality": "paths.quality.sensor_dataset",
}

REPORT_DIRECTORIES = {
    "valid": "paths.reports.valid",
    "invalid": "paths.reports.invalid",
    "duplicates": "paths.reports.duplicates",
}

TIMESTAMP_COLUMN = "timestamp"
STATUS_COLUMN = "machine_status"

OUTLIER_IQR_FACTOR = 1.5
PREVIEW_ROWS = 5


# ============================================================
# HELPERS
# ============================================================

def resolve_path(config_key):
    """Resolve a project path using the central configuration."""
    path = get_path(config_key)
    return Path(path)


def json_safe(value):
    """Convert NumPy/Pandas values into JSON-compatible values."""

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if pd.isna(value):
        return None

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    return value


def load_dataset(dataset_name, config_key):
    """Load a CSV dataset if it exists."""

    path = resolve_path(config_key)

    if not path.exists():
        print(f"[WARNING] Dataset not found: {path}")
        return None, path

    print(f"[LOAD] {dataset_name}: {path}")

    df = pd.read_csv(path)

    return df, path


def get_numeric_columns(df):
    """Return numeric columns, excluding boolean columns."""

    return [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[column])
    ]


# ============================================================
# COLUMN STATISTICS
# ============================================================

def calculate_column_statistics(df):
    results = {}

    for column in df.columns:
        series = df[column]

        missing_count = int(series.isna().sum())
        non_missing_count = int(series.notna().sum())

        column_stats = {
            "dtype": str(series.dtype),
            "total_values": int(len(series)),
            "available_values": non_missing_count,
            "missing_values": missing_count,
            "missing_percentage": (
                round(missing_count / len(series) * 100, 4)
                if len(series) > 0 else 0
            ),
            "unique_values": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            valid = series.replace([np.inf, -np.inf], np.nan).dropna()

            if not valid.empty:
                column_stats.update({
                    "min": valid.min(),
                    "max": valid.max(),
                    "mean": valid.mean(),
                    "median": valid.median(),
                    "std": valid.std(),
                    "variance": valid.var(),
                    "q1": valid.quantile(0.25),
                    "q3": valid.quantile(0.75),
                    "p05": valid.quantile(0.05),
                    "p95": valid.quantile(0.95),
                })

                iqr = valid.quantile(0.75) - valid.quantile(0.25)
                lower_bound = valid.quantile(0.25) - (
                    OUTLIER_IQR_FACTOR * iqr
                )
                upper_bound = valid.quantile(0.75) + (
                    OUTLIER_IQR_FACTOR * iqr
                )

                outliers = valid[
                    (valid < lower_bound) | (valid > upper_bound)
                ]

                column_stats["outlier_detection"] = {
                    "method": "IQR",
                    "factor": OUTLIER_IQR_FACTOR,
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "candidate_count": int(len(outliers)),
                    "candidate_percentage": (
                        round(len(outliers) / len(valid) * 100, 4)
                        if len(valid) else 0
                    ),
                }

            column_stats["infinite_values"] = int(
                np.isinf(series.dropna()).sum()
            )

        elif pd.api.types.is_datetime64_any_dtype(series):
            column_stats.update({
                "min": series.min(),
                "max": series.max(),
            })

        else:
            column_stats["value_counts"] = (
                series.value_counts(dropna=False)
                .head(20)
                .to_dict()
            )

        results[column] = json_safe(column_stats)

    return results


# ============================================================
# TEMPORAL STATISTICS
# ============================================================

def calculate_temporal_statistics(df):
    if TIMESTAMP_COLUMN not in df.columns:
        return {
            "available": False,
            "reason": "Timestamp column not found",
        }

    timestamps = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce"
    )

    valid = timestamps.dropna().sort_values()

    if valid.empty:
        return {
            "available": False,
            "reason": "No valid timestamps",
        }

    differences = valid.diff().dropna()

    gaps = differences[differences > pd.Timedelta(minutes=1)]

    return json_safe({
        "available": True,
        "first_timestamp": valid.min(),
        "last_timestamp": valid.max(),
        "valid_timestamps": int(len(valid)),
        "invalid_timestamps": int(timestamps.isna().sum()),
        "unique_timestamps": int(valid.nunique()),
        "duration_days": (
            valid.max() - valid.min()
        ).total_seconds() / 86400,
        "median_frequency_seconds": (
            differences.median().total_seconds()
            if not differences.empty else None
        ),
        "temporal_gap_count": int(len(gaps)),
        "temporal_gaps": [
            {
                "previous_timestamp": valid.iloc[index - 1],
                "next_timestamp": valid.iloc[index],
                "gap_minutes": difference.total_seconds() / 60,
            }
            for index, difference in enumerate(differences, start=1)
            if difference > pd.Timedelta(minutes=1)
        ],
    })


# ============================================================
# DATASET SUMMARY
# ============================================================

def calculate_dataset_statistics(name, df, path):
    print(f"[STATS] Calculating {name}...")

    numeric_columns = get_numeric_columns(df)

    missing_by_column = df.isna().sum().to_dict()

    total_missing = int(df.isna().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    infinite_values = 0

    if numeric_columns:
        infinite_values = int(
            np.isinf(df[numeric_columns].to_numpy(dtype=float)).sum()
        )

    status_distribution = {}

    if STATUS_COLUMN in df.columns:
        status_distribution = (
            df[STATUS_COLUMN]
            .value_counts(dropna=False)
            .to_dict()
        )

    preview = (
        df.head(PREVIEW_ROWS)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    return {
        "file": str(path),
        "file_size_bytes": path.stat().st_size,
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "column_names": list(df.columns),
        "numeric_columns_count": len(numeric_columns),
        "missing_values_total": total_missing,
        "missing_values_percentage": (
            round(total_missing / (len(df) * len(df.columns)) * 100, 4)
            if len(df) and len(df.columns) else 0
        ),
        "missing_by_column": json_safe(missing_by_column),
        "duplicate_rows": duplicate_rows,
        "infinite_values": infinite_values,
        "machine_status_distribution": json_safe(status_distribution),
        "temporal": calculate_temporal_statistics(df),
        "columns": calculate_column_statistics(df),
        "head": json_safe(preview),
    }


# ============================================================
# SENSOR / MACHINE STATUS ANALYSIS
# ============================================================

def calculate_sensor_status_analysis(df):
    if STATUS_COLUMN not in df.columns:
        return {
            "available": False,
            "reason": "machine_status column not found",
        }

    excluded = {
        TIMESTAMP_COLUMN,
        STATUS_COLUMN,
    }

    sensor_columns = [
        column
        for column in get_numeric_columns(df)
        if column not in excluded
        and not column.endswith("_is_missing")
        and column not in {
            "missing_sensor_count",
            "available_sensor_count",
            "missing_sensor_percentage",
            "available_sensor_percentage",
        }
    ]

    results = {}

    for sensor in sensor_columns:
        sensor_result = {
            "missing_by_status": {},
            "statistics_by_status": {},
            "outlier_candidates_by_status": {},
        }

        for status, group in df.groupby(
            STATUS_COLUMN,
            dropna=False
        ):
            values = group[sensor]
            valid = values.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            missing_count = int(values.isna().sum())

            sensor_result["missing_by_status"][str(status)] = {
                "total_rows": int(len(group)),
                "missing_values": missing_count,
                "missing_percentage": (
                    round(missing_count / len(group) * 100, 4)
                    if len(group) else 0
                ),
            }

            if valid.empty:
                sensor_result["statistics_by_status"][str(status)] = None
                sensor_result["outlier_candidates_by_status"][str(status)] = 0
                continue

            q1 = valid.quantile(0.25)
            q3 = valid.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - OUTLIER_IQR_FACTOR * iqr
            upper = q3 + OUTLIER_IQR_FACTOR * iqr

            candidate_count = int(
                ((valid < lower) | (valid > upper)).sum()
            )

            sensor_result["statistics_by_status"][str(status)] = {
                "count": int(len(valid)),
                "mean": valid.mean(),
                "median": valid.median(),
                "min": valid.min(),
                "max": valid.max(),
                "std": valid.std(),
            }

            sensor_result["outlier_candidates_by_status"][str(status)] = (
                candidate_count
            )

        results[sensor] = json_safe(sensor_result)

    return {
        "available": True,
        "method": "Descriptive association, not causal inference",
        "sensors": results,
    }


# ============================================================
# PDF REPORT STATISTICS
# ============================================================

def calculate_pdf_statistics():
    result = {
        "total_pdfs": 0,
        "by_category": {},
        "files": [],
    }

    for category, config_key in REPORT_DIRECTORIES.items():
        directory = resolve_path(config_key)

        category_files = []

        if directory.exists():
            for pdf_path in sorted(directory.rglob("*.pdf")):
                info = {
                    "name": pdf_path.name,
                    "path": str(pdf_path),
                    "size_bytes": pdf_path.stat().st_size,
                    "category": category,
                }

                category_files.append(info)
                result["files"].append(info)

        result["by_category"][category] = {
            "directory": str(directory),
            "count": len(category_files),
        }

        result["total_pdfs"] += len(category_files)

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n========== DATASET STATISTICS PIPELINE ==========\n")

    datasets_statistics = {}
    loaded_datasets = {}

    # 1. Load and analyze CSV datasets
    for name, config_key in DATASETS.items():
        df, path = load_dataset(name, config_key)

        if df is None:
            datasets_statistics[name] = {
                "available": False,
                "path": str(path),
                "reason": "File not found",
            }
            continue

        loaded_datasets[name] = df

        datasets_statistics[name] = {
            "available": True,
            **calculate_dataset_statistics(name, df, path),
        }

    # 2. Analyze operational states using final temporal dataset
    temporal_df = loaded_datasets.get("sensor_temporal")

    if temporal_df is not None:
        sensor_status_analysis = calculate_sensor_status_analysis(
            temporal_df
        )
    else:
        sensor_status_analysis = {
            "available": False,
            "reason": "Temporal dataset unavailable",
        }

    # 3. Analyze PDF reports
    pdf_statistics = calculate_pdf_statistics()

    # 4. Build final JSON
    output_path = resolve_path(
        "paths.reports.dataset_statistics"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "project": {
            "name": "predictive-maintenance",
            "version": "1.0.0",
        },
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "datasets": datasets_statistics,
        "sensor_status_analysis": sensor_status_analysis,
        "pdf_reports": pdf_statistics,
        "notes": {
            "outliers": (
                "IQR results are statistical candidates, "
                "not confirmed machine faults."
            ),
            "machine_status": (
                "Associations with machine status do not prove causality."
            ),
            "source_data": (
                "This script reads source datasets and does not modify them."
            ),
        },
    }

    # 5. Save JSON
    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            json_safe(report),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n========== FINAL RESULT ==========")
    print(f"Datasets analyzed: {len(loaded_datasets)}")
    print(f"PDF files found: {pdf_statistics['total_pdfs']}")
    print(f"Output JSON: {output_path}")
    print("Source datasets modified: NO")
    print("==================================\n")


if __name__ == "__main__":
    main()
