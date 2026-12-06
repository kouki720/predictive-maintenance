
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.common.config_loader import get_path


# ============================================================
# CONFIGURATION
# ============================================================

FUSION_DIR = Path(get_path("paths.fusion.root"))

REPORT_FILE = Path(get_path("paths.fusion.report_text"))
SENSOR_FILE = Path(get_path("paths.fusion.root")) / "preprocessed_sequences.npz"

OUTPUT_FILE = Path(get_path("paths.fusion.report_embeddings"))
MANIFEST_FILE = Path(
    get_path("paths.fusion.report_embeddings_manifest")
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

MAX_LENGTH = 128
STRIDE = 32


# ============================================================
# TEXT UTILITIES
# ============================================================

def convert_to_text(value):

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        return "\n".join(
            convert_to_text(item) for item in value
        )

    if isinstance(value, dict):
        return "\n".join(
            f"{key}: {convert_to_text(item)}"
            for key, item in value.items()
        )

    return str(value)


def extract_report_text(report):

    semantic_text = convert_to_text(
        report.get("semantic_text")
    )

    if semantic_text:
        return semantic_text

    sections = [
        "TECHNICAL FINDINGS",
        convert_to_text(report.get("technical_findings")),
        "DIAGNOSIS",
        convert_to_text(report.get("diagnosis")),
        "RECOMMENDATIONS",
        convert_to_text(report.get("recommendations")),
    ]

    return "\n".join(
        section for section in sections if section
    )


# ============================================================
# TEXT EMBEDDING
# ============================================================

def encode_document(text, tokenizer, model, device):

    encoded = tokenizer(
        text,
        max_length=MAX_LENGTH,
        stride=STRIDE,
        truncation=True,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt",
    )

    encoded.pop("overflow_to_sample_mapping", None)
    encoded.pop("num_truncated_tokens", None)

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    with torch.no_grad():

        output = model(**encoded)

        token_embeddings = output.last_hidden_state

        attention_mask = encoded["attention_mask"]

        expanded_mask = attention_mask.unsqueeze(-1).float()

        summed_embeddings = (
            token_embeddings * expanded_mask
        ).sum(dim=1)

        token_counts = expanded_mask.sum(dim=1).clamp(min=1)

        chunk_embeddings = summed_embeddings / token_counts

        # Aggregate all chunks belonging to the report
        document_embedding = chunk_embeddings.mean(dim=0)

        document_embedding = F.normalize(
            document_embedding.unsqueeze(0),
            p=2,
            dim=1
        )

    return document_embedding.squeeze(0).cpu().numpy(), len(chunk_embeddings)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("TRANSFORMER - REPORT TEXT ENCODING")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load report data
    # --------------------------------------------------------

    print("\n[1/5] Loading extracted reports...")

    with open(REPORT_FILE, "r", encoding="utf-8") as file:
        reports = json.load(file)

    if not isinstance(reports, list) or not reports:
        raise ValueError("Invalid report JSON structure")

    # --------------------------------------------------------
    # 2. Align report order with sensor sequences
    # --------------------------------------------------------

    print("\n[2/5] Aligning report IDs with sensor sequences...")

    with np.load(SENSOR_FILE, allow_pickle=False) as data:
        sensor_report_ids = data["report_ids"].astype(str)

    report_by_id = {
        str(report["report_id"]): report
        for report in reports
    }

    if len(report_by_id) != len(reports):
        raise ValueError("Duplicate report IDs detected")

    missing_reports = [
        report_id
        for report_id in sensor_report_ids
        if report_id not in report_by_id
    ]

    extra_reports = [
        report_id
        for report_id in report_by_id
        if report_id not in set(sensor_report_ids)
    ]

    if missing_reports or extra_reports:
        raise ValueError(
            f"Report alignment error. Missing: {missing_reports}; "
            f"Extra: {extra_reports}"
        )

    ordered_reports = [
        report_by_id[report_id]
        for report_id in sensor_report_ids
    ]

    # --------------------------------------------------------
    # 3. Load pretrained Transformer
    # --------------------------------------------------------

    print("\n[3/5] Loading multilingual Transformer...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    # --------------------------------------------------------
    # 4. Encode reports
    # --------------------------------------------------------

    print("\n[4/5] Encoding reports...")

    embeddings = []
    chunk_counts = []
    report_periods = []

    for index, report in enumerate(ordered_reports, start=1):

        report_id = str(report["report_id"])

        text = extract_report_text(report)

        if not text:
            raise ValueError(
                f"Empty report text: {report_id}"
            )

        embedding, number_of_chunks = encode_document(
            text,
            tokenizer,
            model,
            device
        )

        if not np.isfinite(embedding).all():
            raise ValueError(
                f"Invalid embedding: {report_id}"
            )

        embeddings.append(embedding)
        chunk_counts.append(number_of_chunks)

        report_periods.append(
            json.dumps(
                report.get("period", {}),
                ensure_ascii=False
            )
        )

        print(
            f"[{index:02d}/{len(ordered_reports)}] "
            f"{report_id} | chunks: {number_of_chunks}"
        )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # 5. Save and validate
    # --------------------------------------------------------

    print("\n[5/5] Saving report embeddings...")

    if embeddings.shape[0] != len(sensor_report_ids):
        raise ValueError("Embedding count does not match sensors")

    if embeddings.shape[1] != 384:
        raise ValueError(
            f"Unexpected embedding dimension: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings detected")

    FUSION_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,
        report_embeddings=embeddings,
        report_ids=sensor_report_ids,
        report_periods=np.asarray(report_periods),
        chunk_counts=np.asarray(chunk_counts, dtype=np.int32),
        model_name=np.asarray(MODEL_NAME),
    )

    manifest = {
        "dataset": "report_transformer_embeddings",
        "model": MODEL_NAME,
        "number_of_reports": int(len(ordered_reports)),
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_shape": list(embeddings.shape),
        "maximum_tokens_per_chunk": MAX_LENGTH,
        "chunk_stride": STRIDE,
        "chunk_counts": chunk_counts,
        "device": str(device),
        "normalization": "L2",
        "report_order": "Aligned with preprocessed sensor sequences",
        "output_file": str(OUTPUT_FILE),
    }

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("TRANSFORMER ENCODING COMPLETED")
    print("=" * 65)

    print("Reports:", len(ordered_reports))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])
    print("Output:", OUTPUT_FILE)
    print("Manifest:", MANIFEST_FILE)


if __name__ == "__main__":
    main()
