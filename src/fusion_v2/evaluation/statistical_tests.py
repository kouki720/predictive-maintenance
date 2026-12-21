
from pathlib import Path
from datetime import datetime
from itertools import combinations
import json
import re

import matplotlib
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mlflow

from scipy.stats import binomtest, wilcoxon

from src.common.config_loader import get_path, get_value


# ============================================================
# CONFIGURATION
# ============================================================

POSITIVE_CLASS = 1

MODEL_CONFIGS = {
    "SimpleFusionCNN": {
        "config_key": "fusion_v2.models.simple_fusion_cnn",
        "prediction_type": "single_run",
    },

    "SimpleFusionLSTM": {
        "config_key": "fusion_v2.models.simple_fusion_lstm",
        "prediction_type": "single_run",
    },

    "HybridFusionCNN": {
        "config_key": "fusion_v2.models.hybrid_fusion_cnn",
        "prediction_type": "final_test",
    },

    "HybridFusionLSTM": {
        "config_key": "fusion_v2.models.hybrid_fusion_lstm",
        "prediction_type": "final_test",
    },
}

SELECTED_RUN_IDS = {
    "SimpleFusionCNN": None,
    "SimpleFusionLSTM": None,
}

TRACKING_URI = get_value("mlflow.tracking_uri")

SIMPLE_FUSION_DIR = Path(
    get_path("fusion_v2.models.simple_fusion_cnn")
)

OUTPUT_ROOT = (
    SIMPLE_FUSION_DIR.parent / "statistical_tests"
)

ALPHA = 0.05


# ============================================================
# LOAD AND NORMALIZE PREDICTIONS
# ============================================================

def normalize_predictions(csv_path, model_name):

    df = pd.read_csv(csv_path)

    aliases = {
        "y_true": "target",
        "y_pred": "prediction",
        "probability_abnormal": "probability_failure",
    }

    df = df.rename(columns=aliases)

    required_columns = {
        "target",
        "prediction",
        "probability_failure",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{model_name}: colonnes manquantes dans "
            f"{csv_path}: {missing}"
        )

    if df.empty:
        raise ValueError(
            f"{model_name}: fichier de prédictions vide."
        )

    if "sample_index" not in df.columns:

        print(
            f"[INFO] {model_name}: sample_index absent. "
            "Utilisation de l'ordre des observations."
        )

        df["sample_index"] = np.arange(len(df))

    if df["sample_index"].duplicated().any():
        raise ValueError(
            f"{model_name}: sample_index dupliqué."
        )

    for column in [
        "sample_index",
        "target",
        "prediction",
        "probability_failure",
    ]:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{model_name}: colonne non numérique: {column}"
            )

        if not np.isfinite(
            df[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"{model_name}: valeurs non finies dans {column}."
            )

    df["sample_index"] = df["sample_index"].astype(np.int64)
    df["target"] = df["target"].astype(np.int64)
    df["prediction"] = df["prediction"].astype(np.int64)

    df["probability_failure"] = df[
        "probability_failure"
    ].astype(float)

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError(
            f"{model_name}: target doit contenir uniquement 0 et 1."
        )

    if not set(df["prediction"].unique()).issubset({0, 1}):
        raise ValueError(
            f"{model_name}: prediction doit contenir uniquement 0 et 1."
        )

    if not df["probability_failure"].between(0, 1).all():
        raise ValueError(
            f"{model_name}: probabilités hors de [0, 1]."
        )

    df = df.sort_values(
        "sample_index"
    ).reset_index(drop=True)

    return df[
        [
            "sample_index",
            "target",
            "prediction",
            "probability_failure",
        ]
    ]


# ============================================================
# DISCOVER SELECTED MODELS
# ============================================================

def discover_predictions():

    models = {}

    print(
        "\n========== DISCOVERING SELECTED MODELS ==========\n"
    )

    for model_name, config in MODEL_CONFIGS.items():

        model_dir = Path(
            get_path(config["config_key"])
        )

        test_runs_dir = model_dir / "test_runs"

        if not test_runs_dir.exists():
            raise FileNotFoundError(
                f"{model_name}: dossier absent: {test_runs_dir}"
            )

        # SIMPLE FUSION

        if config["prediction_type"] == "single_run":

            selected_run_id = SELECTED_RUN_IDS.get(
                model_name
            )

            if selected_run_id:

                prediction_file = (
                    test_runs_dir
                    / selected_run_id
                    / "test_predictions.csv"
                )

                if not prediction_file.exists():
                    raise FileNotFoundError(
                        f"{model_name}: fichier absent: "
                        f"{prediction_file}"
                    )

                run_id = selected_run_id

            else:

                prediction_files = sorted(
                    test_runs_dir.glob(
                        "*/test_predictions.csv"
                    )
                )

                if len(prediction_files) == 0:
                    raise FileNotFoundError(
                        f"{model_name}: aucun fichier "
                        "test_predictions.csv trouvé."
                    )

                if len(prediction_files) > 1:

                    files = "\n".join(
                        str(path)
                        for path in prediction_files
                    )

                    raise RuntimeError(
                        f"{model_name}: plusieurs fichiers "
                        "de prédictions trouvés.\n"
                        "Renseigner SELECTED_RUN_IDS avec "
                        "le dossier du meilleur run.\n\n"
                        f"{files}"
                    )

                prediction_file = prediction_files[0]
                run_id = prediction_file.parent.name

        # HYBRID FUSION

        elif config["prediction_type"] == "final_test":

            prediction_file = (
                test_runs_dir
                / "final_test"
                / "test_predictions.csv"
            )

            if not prediction_file.exists():
                raise FileNotFoundError(
                    f"{model_name}: fichier absent: "
                    f"{prediction_file}"
                )

            run_id = "final_test"

        else:
            raise ValueError(
                f"Type de prédiction inconnu: {model_name}"
            )

        df = normalize_predictions(
            prediction_file,
            model_name,
        )

        models[model_name] = {
            "data": df,
            "model_name": model_name,
            "run_id": run_id,
            "prediction_file": str(prediction_file),
        }

        print(f"[OK] {model_name}")
        print(f"     Run: {run_id}")
        print(f"     Samples: {len(df)}")
        print(f"     File: {prediction_file}")

    if len(models) != 4:
        raise RuntimeError(
            f"4 modèles attendus, {len(models)} trouvés."
        )

    return models


# ============================================================
# VALIDATE TEST ALIGNMENT
# ============================================================

def validate_alignment(models):

    print(
        "\n========== VALIDATING TEST ALIGNMENT ==========\n"
    )

    reference_name = next(iter(models))

    reference = models[reference_name]["data"]

    reference_indices = (
        reference["sample_index"].to_numpy()
    )

    reference_targets = (
        reference["target"].to_numpy()
    )

    if len(np.unique(reference_targets)) != 2:
        raise ValueError(
            "Le dataset TEST doit contenir les deux classes."
        )

    for model_id, model in models.items():

        df = model["data"]

        indices = df["sample_index"].to_numpy()
        targets = df["target"].to_numpy()

        if len(df) != len(reference):
            raise ValueError(
                f"{model_id}: nombre d'observations différent."
            )

        if not np.array_equal(
            indices,
            reference_indices,
        ):
            raise ValueError(
                f"{model_id}: sample_index différent de "
                f"{reference_name}."
            )

        if not np.array_equal(
            targets,
            reference_targets,
        ):
            raise ValueError(
                f"{model_id}: target différent de "
                f"{reference_name}."
            )

        print(f"[OK] {model_id}")

    print(
        "\n[OK] All models use the same TEST observations."
    )

    return reference_targets


# ============================================================
# HOLM MULTIPLE TEST CORRECTION
# ============================================================

def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number_of_tests = len(p_values)

    if number_of_tests == 0:
        return np.array([])

    if (
        not np.isfinite(p_values).all()
        or np.any(p_values < 0)
        or np.any(p_values > 1)
    ):
        raise ValueError(
            "P-values invalides pour la correction de Holm."
        )

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = np.empty(
        number_of_tests,
        dtype=float,
    )

    running_max = 0.0

    for rank, p_value in enumerate(sorted_p):

        adjusted = (
            number_of_tests - rank
        ) * p_value

        running_max = max(
            running_max,
            adjusted,
        )

        adjusted_sorted[rank] = min(
            running_max,
            1.0,
        )

    adjusted = np.empty(
        number_of_tests,
        dtype=float,
    )

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# MCNEMAR EXACT TEST
# ============================================================

def calculate_mcnemar(
    model_a,
    model_b,
    y_true,
):

    pred_a = (
        model_a["data"]["prediction"].to_numpy()
    )

    pred_b = (
        model_b["data"]["prediction"].to_numpy()
    )

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true

    b = int(
        np.sum(correct_a & ~correct_b)
    )

    c = int(
        np.sum(~correct_a & correct_b)
    )

    discordant = b + c

    if discordant == 0:

        statistic = 0.0
        p_value = 1.0

    else:

        result = binomtest(
            k=min(b, c),
            n=discordant,
            p=0.5,
            alternative="two-sided",
        )

        statistic = float(
            min(b, c)
        )

        p_value = float(
            result.pvalue
        )

    accuracy_a = float(
        np.mean(correct_a)
    )

    accuracy_b = float(
        np.mean(correct_b)
    )

    return {

        "model_a": model_a["model_name"],
        "model_b": model_b["model_name"],
        "n_samples": int(len(y_true)),
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "discordant_pairs": discordant,
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,

        "accuracy_difference_a_minus_b": (
            accuracy_a - accuracy_b
        ),

        "statistic": statistic,
        "p_value": p_value,

    }


# ============================================================
# WILCOXON PAIRED TEST ON BRIER LOSSES
# ============================================================

def calculate_wilcoxon(
    model_a,
    model_b,
    y_true,
):

    prob_a = (
        model_a["data"]["probability_failure"].to_numpy()
    )

    prob_b = (
        model_b["data"]["probability_failure"].to_numpy()
    )

    loss_a = np.square(
        prob_a - y_true
    )

    loss_b = np.square(
        prob_b - y_true
    )

    differences = loss_a - loss_b

    nonzero_differences = differences[
        differences != 0
    ]

    if len(nonzero_differences) == 0:

        statistic = 0.0
        p_value = 1.0

    else:

        result = wilcoxon(
            loss_a,
            loss_b,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="auto",
        )

        statistic = float(
            result.statistic
        )

        p_value = float(
            result.pvalue
        )

    brier_a = float(
        np.mean(loss_a)
    )

    brier_b = float(
        np.mean(loss_b)
    )

    return {

        "model_a": model_a["model_name"],
        "model_b": model_b["model_name"],
        "n_samples": int(len(y_true)),
        "brier_a": brier_a,
        "brier_b": brier_b,

        "brier_difference_a_minus_b": (
            brier_a - brier_b
        ),

        "mean_paired_loss_difference_a_minus_b": float(
            np.mean(differences)
        ),

        "median_paired_loss_difference_a_minus_b": float(
            np.median(differences)
        ),

        "nonzero_differences": int(
            len(nonzero_differences)
        ),

        "statistic": statistic,
        "p_value": p_value,

    }


# ============================================================
# PAIRWISE STATISTICAL COMPARISONS
# ============================================================

def run_pairwise_tests(models, y_true):

    print(
        "\n========== PAIRWISE STATISTICAL TESTS ==========\n"
    )

    mcnemar_results = []
    wilcoxon_results = []

    model_items = list(
        models.items()
    )

    pairs = list(
        combinations(
            model_items,
            2,
        )
    )

    print(
        f"Number of model comparisons: {len(pairs)}"
    )

    for index, (
        (name_a, model_a),
        (name_b, model_b),
    ) in enumerate(
        pairs,
        start=1,
    ):

        print(
            f"\n[{index}/{len(pairs)}] "
            f"{name_a} vs {name_b}"
        )

        mcnemar_result = calculate_mcnemar(
            model_a,
            model_b,
            y_true,
        )

        mcnemar_result["comparison"] = (
            f"{name_a}_vs_{name_b}"
        )

        mcnemar_results.append(
            mcnemar_result
        )

        print(
            "  McNemar p-value:",
            mcnemar_result["p_value"],
        )

        wilcoxon_result = calculate_wilcoxon(
            model_a,
            model_b,
            y_true,
        )

        wilcoxon_result["comparison"] = (
            f"{name_a}_vs_{name_b}"
        )

        wilcoxon_results.append(
            wilcoxon_result
        )

        print(
            "  Wilcoxon p-value:",
            wilcoxon_result["p_value"],
        )

    mcnemar_adjusted = holm_correction(
        [
            result["p_value"]
            for result in mcnemar_results
        ]
    )

    wilcoxon_adjusted = holm_correction(
        [
            result["p_value"]
            for result in wilcoxon_results
        ]
    )

    for result, adjusted in zip(
        mcnemar_results,
        mcnemar_adjusted,
    ):

        result["p_value_holm"] = float(
            adjusted
        )

        result["significant_after_holm"] = bool(
            adjusted < ALPHA
        )

    for result, adjusted in zip(
        wilcoxon_results,
        wilcoxon_adjusted,
    ):

        result["p_value_holm"] = float(
            adjusted
        )

        result["significant_after_holm"] = bool(
            adjusted < ALPHA
        )

    return (
        pd.DataFrame(mcnemar_results),
        pd.DataFrame(wilcoxon_results),
    )


# ============================================================
# GENERATE GRAPHS
# ============================================================

def generate_plots(
    mcnemar_df,
    wilcoxon_df,
    models,
    y_true,
    output_dir,
):

    print(
        "\n========== GENERATING STATISTICAL PLOTS ==========\n"
    )

    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.rcParams.update({
        "figure.figsize": (12, 7),
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "figure.dpi": 120,
    })

    # --------------------------------------------------------
    # 1. BRIER SCORE COMPARISON
    # --------------------------------------------------------

    model_names = list(models.keys())

    brier_scores = []

    for model_name in model_names:

        probabilities = (
            models[model_name]["data"][
                "probability_failure"
            ].to_numpy()
        )

        losses = np.square(
            probabilities - y_true
        )

        brier_scores.append(
            np.mean(losses)
        )

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        model_names,
        brier_scores,
    )

    ax.set_title(
        "Brier Score Comparison - Test Dataset"
    )

    ax.set_ylabel("Mean Brier Score (lower is better)")
    ax.set_xlabel("Models")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    for bar, value in zip(bars, brier_scores):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.6f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()

    fig.savefig(
        plots_dir / "01_brier_score_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 2. MCNEMAR DISCORDANT PAIRS
    # --------------------------------------------------------

    comparisons = mcnemar_df["comparison"].tolist()

    x = np.arange(len(comparisons))
    width = 0.36

    values_a = mcnemar_df[
        "a_correct_b_wrong"
    ].to_numpy()

    values_b = mcnemar_df[
        "a_wrong_b_correct"
    ].to_numpy()

    fig, ax = plt.subplots(figsize=(13, 7))

    bars_a = ax.bar(
        x - width / 2,
        values_a,
        width,
        label="A correct / B incorrect",
    )

    bars_b = ax.bar(
        x + width / 2,
        values_b,
        width,
        label="A incorrect / B correct",
    )

    ax.set_title(
        "McNemar Test - Discordant Predictions"
    )

    ax.set_ylabel("Number of discordant observations")
    ax.set_xlabel("Pairwise model comparison")

    ax.set_xticks(x)
    ax.set_xticklabels(
        comparisons,
        rotation=25,
        ha="right",
    )

    ax.legend()
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.bar_label(
        bars_a,
        padding=2,
    )

    ax.bar_label(
        bars_b,
        padding=2,
    )

    fig.tight_layout()

    fig.savefig(
        plots_dir / "02_mcnemar_discordant_pairs.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 3. WILCOXON P-VALUES AFTER HOLM CORRECTION
    # --------------------------------------------------------

    comparisons = wilcoxon_df[
        "comparison"
    ].tolist()

    raw_p = wilcoxon_df[
        "p_value"
    ].to_numpy(dtype=float)

    holm_p = wilcoxon_df[
        "p_value_holm"
    ].to_numpy(dtype=float)

    # Transformation for readable logarithmic visualization.
    # The original p-values remain unchanged in the CSV.

    raw_log = -np.log10(
        np.maximum(raw_p, 1e-300)
    )

    holm_log = -np.log10(
        np.maximum(holm_p, 1e-300)
    )

    threshold_log = -np.log10(ALPHA)

    x = np.arange(len(comparisons))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.bar(
        x - width / 2,
        raw_log,
        width,
        label="Raw p-value",
    )

    ax.bar(
        x + width / 2,
        holm_log,
        width,
        label="Holm-adjusted p-value",
    )

    ax.axhline(
        threshold_log,
        linestyle="--",
        linewidth=1.5,
        label=f"Significance threshold (alpha={ALPHA})",
    )

    ax.set_title(
        "Wilcoxon Test - Statistical Significance"
    )

    ax.set_ylabel("-log10(p-value)")
    ax.set_xlabel("Pairwise model comparison")

    ax.set_xticks(x)
    ax.set_xticklabels(
        comparisons,
        rotation=25,
        ha="right",
    )

    ax.legend()
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    fig.tight_layout()

    fig.savefig(
        plots_dir / "03_wilcoxon_pvalues.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 4. PAIRED BRIER LOSS DIFFERENCES
    # --------------------------------------------------------

    pair_labels = []
    paired_differences = []

    model_items = list(models.items())

    for (
        (name_a, model_a),
        (name_b, model_b),
    ) in combinations(model_items, 2):

        prob_a = (
            model_a["data"][
                "probability_failure"
            ].to_numpy()
        )

        prob_b = (
            model_b["data"][
                "probability_failure"
            ].to_numpy()
        )

        loss_a = np.square(
            prob_a - y_true
        )

        loss_b = np.square(
            prob_b - y_true
        )

        # Positive values:
        # Model B has lower loss.
        differences = loss_a - loss_b

        pair_labels.append(
            f"{name_a}\nvs\n{name_b}"
        )

        paired_differences.append(
            differences
        )

    fig, ax = plt.subplots(figsize=(14, 7))

    box = ax.boxplot(
        paired_differences,
        tick_labels=pair_labels,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="No difference",
    )

    ax.set_title(
        "Paired Brier Loss Differences Between Models"
    )

    ax.set_ylabel(
        "Brier loss difference (A - B)"
    )

    ax.set_xlabel(
        "Pairwise model comparison"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        plots_dir / "04_paired_brier_loss_differences.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 5. CLASS-CONDITIONAL BRIER SCORE
    # --------------------------------------------------------

    class_names = {
        0: "NORMAL",
        1: "FAILURE",
    }

    class_brier = {
        0: [],
        1: [],
    }

    for model_name in model_names:

        probabilities = (
            models[model_name]["data"][
                "probability_failure"
            ].to_numpy()
        )

        losses = np.square(
            probabilities - y_true
        )

        for class_id in [0, 1]:

            mask = y_true == class_id

            if not np.any(mask):
                value = np.nan
            else:
                value = float(
                    np.mean(losses[mask])
                )

            class_brier[class_id].append(
                value
            )

    x = np.arange(len(model_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.bar(
        x - width / 2,
        class_brier[0],
        width,
        label="NORMAL",
    )

    ax.bar(
        x + width / 2,
        class_brier[1],
        width,
        label="FAILURE",
    )

    ax.set_title(
        "Class-Conditional Brier Loss"
    )

    ax.set_ylabel(
        "Mean Brier Loss (lower is better)"
    )

    ax.set_xlabel("Models")

    ax.set_xticks(x)
    ax.set_xticklabels(
        model_names,
        rotation=15,
    )

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    fig.tight_layout()

    fig.savefig(
        plots_dir / "05_class_conditional_brier.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # GRAPH SUMMARY
    # --------------------------------------------------------

    generated_plots = sorted(
        plots_dir.glob("*.png")
    )

    print("\nGenerated plots:")

    for plot_path in generated_plots:
        print(f"[OK] {plot_path.name}")

    print(
        f"\nTotal plots generated: {len(generated_plots)}"
    )

    return plots_dir


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    mcnemar_df,
    wilcoxon_df,
    models,
    y_true,
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        OUTPUT_ROOT / f"statistical_tests_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    mcnemar_df.to_csv(
        output_dir / "mcnemar_results.csv",
        index=False,
    )

    wilcoxon_df.to_csv(
        output_dir / "wilcoxon_results.csv",
        index=False,
    )

    metadata = {

        "evaluation": "Pairwise statistical tests",
        "test_dataset": "TEST",
        "alpha": ALPHA,
        "multiple_testing_correction": "Holm",
        "models_count": len(models),

        "number_of_pairwise_comparisons": (
            len(models) * (len(models) - 1) // 2
        ),

        "test_samples": int(len(y_true)),

        "positive_samples": int(
            np.sum(y_true == 1)
        ),

        "negative_samples": int(
            np.sum(y_true == 0)
        ),

        "models": [

            {
                "model": model_name,
                "run_id": model["run_id"],
                "prediction_file": model["prediction_file"],
            }

            for model_name, model in models.items()
        ],

        "tests": {

            "mcnemar": {
                "method": "Exact two-sided binomial McNemar test",
                "null_hypothesis": (
                    "The two classifiers have equal marginal "
                    "probabilities of correct classification."
                ),
            },

            "wilcoxon": {
                "method": "Paired Wilcoxon signed-rank test",
                "comparison_metric": "Individual Brier loss",
                "null_hypothesis": (
                    "The paired Brier loss differences are "
                    "symmetrically distributed around zero."
                ),
            },

        },

        "excluded_models": [
            "ReportEncoder",
            "SensorEncoder",
            "SensorEncoderLSTM",
        ],

        "plots": [
            "01_brier_score_comparison.png",
            "02_mcnemar_discordant_pairs.png",
            "03_wilcoxon_pvalues.png",
            "04_paired_brier_loss_differences.png",
            "05_class_conditional_brier.png",
        ],

    }

    with open(
        output_dir / "statistical_tests_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_dir, metadata


# ============================================================
# MLFLOW LOGGING
# ============================================================

def log_to_mlflow(
    mcnemar_df,
    wilcoxon_df,
    output_dir,
    metadata,
):

    if not TRACKING_URI:
        raise ValueError(
            "mlflow.tracking_uri absent de params.yaml."
        )

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    mlflow.set_experiment(
        "Statistical_Tests"
    )

    with mlflow.start_run(
        run_name="Pairwise_Model_Comparison"
    ):

        mlflow.log_param(
            "models_count",
            metadata["models_count"],
        )

        mlflow.log_param(
            "test_samples",
            metadata["test_samples"],
        )

        mlflow.log_param(
            "alpha",
            ALPHA,
        )

        mlflow.log_param(
            "correction",
            "Holm",
        )

        mlflow.log_param(
            "mcnemar_method",
            "exact_two_sided_binomial",
        )

        mlflow.log_param(
            "wilcoxon_method",
            "paired_brier_loss",
        )

        mlflow.log_param(
            "model_scope",
            "SimpleFusion_and_HybridFusion_only",
        )

        mlflow.log_param(
            "plots_count",
            5,
        )

        # MCNEMAR METRICS

        for _, row in mcnemar_df.iterrows():

            prefix = re.sub(
                r"[^a-zA-Z0-9_]+",
                "_",
                row["comparison"],
            )[:150]

            mlflow.log_metric(
                f"{prefix}_mcnemar_p",
                float(row["p_value"]),
            )

            mlflow.log_metric(
                f"{prefix}_mcnemar_p_holm",
                float(row["p_value_holm"]),
            )

            mlflow.log_metric(
                f"{prefix}_mcnemar_discordant",
                float(row["discordant_pairs"]),
            )

        # WILCOXON METRICS

        for _, row in wilcoxon_df.iterrows():

            prefix = re.sub(
                r"[^a-zA-Z0-9_]+",
                "_",
                row["comparison"],
            )[:150]

            mlflow.log_metric(
                f"{prefix}_wilcoxon_p",
                float(row["p_value"]),
            )

            mlflow.log_metric(
                f"{prefix}_wilcoxon_p_holm",
                float(row["p_value_holm"]),
            )

            mlflow.log_metric(
                f"{prefix}_brier_a",
                float(row["brier_a"]),
            )

            mlflow.log_metric(
                f"{prefix}_brier_b",
                float(row["brier_b"]),
            )

        # CSV + JSON + PLOTS

        mlflow.log_artifacts(
            str(output_dir)
        )

        print(
            "\nStatistical Tests MLflow run:",
            mlflow.active_run().info.run_id,
        )


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    mcnemar_df,
    wilcoxon_df,
):

    print("\n============================================")
    print("MCNEMAR RESULTS")
    print("============================================")

    print(
        mcnemar_df[
            [
                "comparison",
                "a_correct_b_wrong",
                "a_wrong_b_correct",
                "p_value",
                "p_value_holm",
                "significant_after_holm",
            ]
        ].to_string(index=False)
    )

    print("\n============================================")
    print("WILCOXON RESULTS")
    print("============================================")

    print(
        wilcoxon_df[
            [
                "comparison",
                "brier_a",
                "brier_b",
                "p_value",
                "p_value_holm",
                "significant_after_holm",
            ]
        ].to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n============================================")
    print("FUSION V2 - STATISTICAL TESTS")
    print("============================================")

    print("Significance level:", ALPHA)
    print("Correction: Holm")

    print("\nSelected models:")

    for model_name in MODEL_CONFIGS:
        print(" -", model_name)

    # 1. Discover predictions

    models = discover_predictions()

    # 2. Validate alignment

    y_true = validate_alignment(
        models
    )

    print("\nTEST distribution:")

    print(
        "NORMAL:",
        int(np.sum(y_true == 0))
    )

    print(
        "FAILURE:",
        int(np.sum(y_true == 1))
    )

    # 3. Pairwise statistical tests

    mcnemar_df, wilcoxon_df = run_pairwise_tests(
        models,
        y_true,
    )

    # 4. Save CSV and JSON

    output_dir, metadata = save_results(
        mcnemar_df,
        wilcoxon_df,
        models,
        y_true,
    )

    # 5. Generate plots

    plots_dir = generate_plots(
        mcnemar_df,
        wilcoxon_df,
        models,
        y_true,
        output_dir,
    )

    # 6. MLflow

    log_to_mlflow(
        mcnemar_df,
        wilcoxon_df,
        output_dir,
        metadata,
    )

    # 7. Display results

    display_results(
        mcnemar_df,
        wilcoxon_df,
    )

    print("\nOutput directory:")
    print(output_dir)

    print("\nPlots directory:")
    print(plots_dir)

    print("\n============================================")
    print("STATISTICAL TESTS COMPLETED")
    print("============================================")


if __name__ == "__main__":

    main()
