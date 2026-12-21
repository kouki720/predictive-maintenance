
from pathlib import Path
from datetime import datetime
import json
import re

import numpy as np
import pandas as pd
import mlflow

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)

from src.common.config_loader import get_path, get_value


# ============================================================
# CONFIGURATION
# ============================================================

N_BOOTSTRAP = 10_000
CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42

POSITIVE_CLASS = 1

# IMPORTANT:
# Seuls les quatre modèles sélectionnés sont évalués.
# ReportEncoder et SensorOnly sont exclus.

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

# Si plusieurs fichiers Simple Fusion existent dans test_runs,
# renseigner ici le nom exact du dossier du run sélectionné.
#
# Exemple :
# "SimpleFusionCNN": "abc123...",
#
# Laisser None si un seul fichier existe.

SELECTED_RUN_IDS = {
    "SimpleFusionCNN": None,
    "SimpleFusionLSTM": None,
}

TRACKING_URI = get_value("mlflow.tracking_uri")

SIMPLE_FUSION_DIR = Path(
    get_path("fusion_v2.models.simple_fusion_cnn")
)

OUTPUT_ROOT = (
    SIMPLE_FUSION_DIR.parent / "bootstrap_evaluation"
)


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

    # --------------------------------------------------------
    # Sample index
    # --------------------------------------------------------

    if "sample_index" not in df.columns:

        print(
            f"[INFO] {model_name}: sample_index absent. "
            "Utilisation de l'ordre des observations."
        )

        df["sample_index"] = np.arange(len(df))

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Sort by sample index
    # --------------------------------------------------------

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
# DISCOVER SELECTED MODEL PREDICTIONS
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

        # ----------------------------------------------------
        # SIMPLE FUSION
        # ----------------------------------------------------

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
                        f"{model_name}: fichier absent pour "
                        f"le run sélectionné: {prediction_file}"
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

        # ----------------------------------------------------
        # HYBRID FUSION
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Load selected predictions
        # ----------------------------------------------------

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

    print(
        "\n[OK] Exactly four selected models discovered."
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
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob):

    return {

        "f1_class_1": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=POSITIVE_CLASS,
                zero_division=0,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_prob,
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                y_prob,
            )
        ),
    }


# ============================================================
# STRATIFIED BOOTSTRAP INDICES
# ============================================================

def generate_bootstrap_indices(y_true):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    class_0_indices = np.flatnonzero(
        y_true == 0
    )

    class_1_indices = np.flatnonzero(
        y_true == 1
    )

    if (
        len(class_0_indices) == 0
        or len(class_1_indices) == 0
    ):
        raise ValueError(
            "Les deux classes doivent être présentes."
        )

    bootstrap_indices = []

    for _ in range(N_BOOTSTRAP):

        sampled_0 = rng.choice(
            class_0_indices,
            size=len(class_0_indices),
            replace=True,
        )

        sampled_1 = rng.choice(
            class_1_indices,
            size=len(class_1_indices),
            replace=True,
        )

        indices = np.concatenate(
            [
                sampled_0,
                sampled_1,
            ]
        )

        bootstrap_indices.append(indices)

    return bootstrap_indices


# ============================================================
# BOOTSTRAP EVALUATION
# ============================================================

def bootstrap_model(
    model_id,
    model,
    y_true,
    bootstrap_indices,
):

    df = model["data"]

    y_pred = df["prediction"].to_numpy()

    y_prob = df[
        "probability_failure"
    ].to_numpy()

    # Original TEST metrics

    original_metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    bootstrap_results = []

    for indices in bootstrap_indices:

        metrics = calculate_metrics(
            y_true[indices],
            y_pred[indices],
            y_prob[indices],
        )

        bootstrap_results.append(metrics)

    bootstrap_df = pd.DataFrame(
        bootstrap_results
    )

    alpha = 1.0 - CONFIDENCE_LEVEL

    lower_percentile = (
        alpha / 2
    ) * 100

    upper_percentile = (
        1 - alpha / 2
    ) * 100

    summary = []

    for metric_name in original_metrics:

        values = bootstrap_df[
            metric_name
        ].to_numpy()

        lower = float(
            np.percentile(
                values,
                lower_percentile,
            )
        )

        upper = float(
            np.percentile(
                values,
                upper_percentile,
            )
        )

        summary.append({

            "model": model_id,

            "model_architecture": model["model_name"],

            "run_id": model["run_id"],

            "metric": metric_name,

            "test_value": original_metrics[metric_name],

            "bootstrap_mean": float(
                np.mean(values)
            ),

            "bootstrap_std": float(
                np.std(values, ddof=1)
            ),

            "ci_95_lower": lower,

            "ci_95_upper": upper,

            "confidence_level": CONFIDENCE_LEVEL,

            "n_bootstrap": N_BOOTSTRAP,

            "random_state": RANDOM_STATE,

        })

    bootstrap_df.insert(
        0,
        "replicate",
        np.arange(1, N_BOOTSTRAP + 1),
    )

    bootstrap_df.insert(
        0,
        "model",
        model_id,
    )

    return summary, bootstrap_df


# ============================================================
# MLFLOW LOGGING
# ============================================================

def log_to_mlflow(
    summary_df,
    replicates_df,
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
        "Bootstrap_Evaluation"
    )

    with mlflow.start_run(
        run_name="Bootstrap_95CI"
    ):

        mlflow.log_param(
            "n_bootstrap",
            N_BOOTSTRAP,
        )

        mlflow.log_param(
            "confidence_level",
            CONFIDENCE_LEVEL,
        )

        mlflow.log_param(
            "random_state",
            RANDOM_STATE,
        )

        mlflow.log_param(
            "bootstrap_method",
            "stratified_percentile",
        )

        mlflow.log_param(
            "models_count",
            len(metadata["models"]),
        )

        mlflow.log_param(
            "test_samples",
            metadata["test_samples"],
        )

        mlflow.log_param(
            "positive_samples",
            metadata["positive_samples"],
        )

        mlflow.log_param(
            "negative_samples",
            metadata["negative_samples"],
        )

        mlflow.log_param(
            "model_scope",
            "SimpleFusion_and_HybridFusion_only",
        )

        # ----------------------------------------------------
        # Original metrics and confidence intervals
        # ----------------------------------------------------

        for _, row in summary_df.iterrows():

            safe_name = re.sub(
                r"[^a-zA-Z0-9_]+",
                "_",
                row["model"],
            )

            prefix = safe_name[:180]

            mlflow.log_metric(
                f"{prefix}_{row['metric']}_test",
                float(row["test_value"]),
            )

            mlflow.log_metric(
                f"{prefix}_{row['metric']}_ci_lower",
                float(row["ci_95_lower"]),
            )

            mlflow.log_metric(
                f"{prefix}_{row['metric']}_ci_upper",
                float(row["ci_95_upper"]),
            )

        # ----------------------------------------------------
        # Artifacts
        # ----------------------------------------------------

        mlflow.log_artifact(
            str(output_dir / "bootstrap_summary.csv")
        )

        mlflow.log_artifact(
            str(output_dir / "bootstrap_replicates.csv")
        )

        mlflow.log_artifact(
            str(output_dir / "bootstrap_metadata.json")
        )

        mlflow.log_artifact(
            str(output_dir / "bootstrap_summary.json")
        )

        print(
            "\nBootstrap MLflow run:",
            mlflow.active_run().info.run_id,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n============================================")
    print("FUSION V2 - BOOTSTRAP EVALUATION")
    print("============================================")

    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("Confidence level:", CONFIDENCE_LEVEL)
    print("Random state:", RANDOM_STATE)

    print("\nSelected architectures:")

    for model_name in MODEL_CONFIGS:
        print(" -", model_name)

    # --------------------------------------------------------
    # 1. Discover selected predictions
    # --------------------------------------------------------

    models = discover_predictions()

    # --------------------------------------------------------
    # 2. Validate common TEST dataset
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 3. Generate shared bootstrap samples
    # --------------------------------------------------------

    print(
        "\nGenerating shared bootstrap samples..."
    )

    bootstrap_indices = generate_bootstrap_indices(
        y_true
    )

    print(
        f"[OK] {len(bootstrap_indices)} samples generated."
    )

    # --------------------------------------------------------
    # 4. Evaluate selected models
    # --------------------------------------------------------

    all_summaries = []

    all_replicates = []

    for index, (model_id, model) in enumerate(
        models.items(),
        start=1,
    ):

        print("\n--------------------------------------------")

        print(
            f"MODEL {index}/{len(models)}"
        )

        print(model_id)

        print("--------------------------------------------")

        summary, replicates = bootstrap_model(
            model_id=model_id,
            model=model,
            y_true=y_true,
            bootstrap_indices=bootstrap_indices,
        )

        all_summaries.extend(summary)

        all_replicates.append(replicates)

    summary_df = pd.DataFrame(
        all_summaries
    )

    replicates_df = pd.concat(
        all_replicates,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # 5. Create output directory
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        OUTPUT_ROOT / f"bootstrap_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------------
    # 6. Save results
    # --------------------------------------------------------

    summary_df.to_csv(
        output_dir / "bootstrap_summary.csv",
        index=False,
    )

    replicates_df.to_csv(
        output_dir / "bootstrap_replicates.csv",
        index=False,
    )

    with open(
        output_dir / "bootstrap_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_summaries,
            file,
            indent=4,
            ensure_ascii=False,
        )

    metadata = {

        "method": "Stratified percentile bootstrap",

        "n_bootstrap": N_BOOTSTRAP,

        "confidence_level": CONFIDENCE_LEVEL,

        "random_state": RANDOM_STATE,

        "test_samples": int(len(y_true)),

        "positive_samples": int(
            np.sum(y_true == 1)
        ),

        "negative_samples": int(
            np.sum(y_true == 0)
        ),

        "models": [

            {
                "model_id": model_id,

                "architecture": model["model_name"],

                "run_id": model["run_id"],

                "prediction_file": model["prediction_file"],

            }

            for model_id, model in models.items()
        ],

        "metrics": [
            "f1_class_1",
            "balanced_accuracy",
            "roc_auc",
            "average_precision",
        ],

        "excluded_models": [
            "ReportEncoder",
            "SensorEncoder",
            "SensorEncoderLSTM",
        ],

    }

    with open(
        output_dir / "bootstrap_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # 7. MLflow
    # --------------------------------------------------------

    log_to_mlflow(
        summary_df=summary_df,
        replicates_df=replicates_df,
        output_dir=output_dir,
        metadata=metadata,
    )

    # --------------------------------------------------------
    # 8. Display summary
    # --------------------------------------------------------

    print("\n============================================")

    print("BOOTSTRAP RESULTS")

    print("============================================")

    print(
        summary_df[
            [
                "model",
                "metric",
                "test_value",
                "ci_95_lower",
                "ci_95_upper",
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:")

    print(output_dir)

    print("\n============================================")

    print("BOOTSTRAP COMPLETED")

    print("============================================")


if __name__ == "__main__":

    main()
