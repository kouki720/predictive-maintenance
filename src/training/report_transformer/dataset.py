
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.common.config_loader import get_config


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    / "snapshots"
)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

SECTION_NAMES = [
    "header",
    "equipment",
    "operating_conditions",
    "technical_measurements",
    "technical_findings",
    "diagnosis",
    "recommendations",
]

MAX_LENGTH = 128
BATCH_SIZE = 16

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# PATHS
# ============================================================

def get_pipeline_paths():
    config = get_config()

    input_path = (
        PROJECT_ROOT
        / config["paths"]["fusion"]["report_text"]
    )

    output_path = (
        PROJECT_ROOT
        / config["paths"]["fusion"]["report_embeddings"]
    )

    manifest_path = (
        PROJECT_ROOT
        / config["paths"]["fusion"]["report_embeddings_manifest"]
    )

    return input_path, output_path, manifest_path


# ============================================================
# MODEL LOADING
# ============================================================

def find_local_model():
    if not MODEL_CACHE.exists():
        raise FileNotFoundError(
            f"Model cache not found: {MODEL_CACHE}"
        )

    snapshots = [
        path
        for path in MODEL_CACHE.iterdir()
        if path.is_dir()
        and (path / "config.json").exists()
        and (path / "tokenizer.json").exists()
        and (path / "model.safetensors").exists()
    ]

    if not snapshots:
        raise FileNotFoundError(
            "No complete local model snapshot found."
        )

    return max(snapshots, key=lambda path: path.stat().st_mtime)


def load_model():
    model_path = find_local_model()

    logger.info("Loading local model: %s", MODEL_NAME)
    logger.info("Model path: %s", model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_safetensors=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    logger.info("Device: %s", device)
    logger.info("Embedding dimension: %s", model.config.hidden_size)

    return tokenizer, model, device


# ============================================================
# TEXT EXTRACTION
# ============================================================

def extract_section_texts(reports):
    report_ids = []
    texts = []

    for report in reports:
        report_id = report.get("report_id")

        if not report_id:
            raise ValueError("Report without report_id found.")

        sections = report.get("sections", {})

        missing_sections = [
            name
            for name in SECTION_NAMES
            if name not in sections
        ]

        if missing_sections:
            raise ValueError(
                f"{report_id}: missing sections {missing_sections}"
            )

        report_ids.append(report_id)

        for section_name in SECTION_NAMES:
            text = sections[section_name]

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"{report_id}: empty section {section_name}"
                )

            texts.append(text.strip())

    if len(report_ids) != len(set(report_ids)):
        raise ValueError("Duplicate report IDs found.")

    return report_ids, texts


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(
        last_hidden_state.size()
    ).float()

    summed_embeddings = torch.sum(
        last_hidden_state * mask,
        dim=1,
    )

    summed_mask = torch.clamp(
        mask.sum(dim=1),
        min=1e-9,
    )

    return summed_embeddings / summed_mask


def generate_embeddings(texts, tokenizer, model, device):
    all_embeddings = []

    logger.info("Texts to encode: %s", len(texts))

    with torch.no_grad():

        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start:start + BATCH_SIZE]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            outputs = model(**encoded)

            embeddings = mean_pooling(
                outputs.last_hidden_state,
                encoded["attention_mask"],
            )

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1,
            )

            all_embeddings.append(
                embeddings.cpu().numpy()
            )

            logger.info(
                "Processed %s / %s texts",
                min(start + BATCH_SIZE, len(texts)),
                len(texts),
            )

    return np.concatenate(all_embeddings, axis=0).astype(
        np.float32
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_embedding_extraction():
    logger.info("=" * 60)
    logger.info("REPORT TRANSFORMER - EMBEDDING EXTRACTION")
    logger.info("=" * 60)

    input_path, output_path, manifest_path = get_pipeline_paths()

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    reports = data.get("reports", [])

    if not reports:
        raise ValueError("No reports found in input file.")

    logger.info("Reports received: %s", len(reports))

    report_ids, texts = extract_section_texts(reports)

    tokenizer, model, device = load_model()

    embeddings = generate_embeddings(
        texts,
        tokenizer,
        model,
        device,
    )

    expected_shape = (
        len(reports),
        len(SECTION_NAMES),
        model.config.hidden_size,
    )

    embeddings = embeddings.reshape(expected_shape)

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid values found in embeddings.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        embeddings=embeddings,
        report_ids=np.array(report_ids),
        section_names=np.array(SECTION_NAMES),
    )

    manifest = {
        "model": MODEL_NAME,
        "embedding_dimension": model.config.hidden_size,
        "number_of_reports": len(report_ids),
        "number_of_sections": len(SECTION_NAMES),
        "section_names": SECTION_NAMES,
        "embedding_shape": list(embeddings.shape),
        "max_token_length": MAX_LENGTH,
        "pooling": "attention_mask_mean_pooling",
        "normalized": True,
        "device": str(device),
        "source": str(input_path.relative_to(PROJECT_ROOT)),
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "availability_verified_reports": sum(
            bool(report.get("availability_verified", False))
            for report in reports
        ),
    }

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Embedding shape: %s", embeddings.shape)
    logger.info("Output: %s", output_path)
    logger.info("Manifest: %s", manifest_path)
    logger.info("EMBEDDING EXTRACTION COMPLETED")


if __name__ == "__main__":
    run_embedding_extraction()
