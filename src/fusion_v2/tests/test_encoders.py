
import torch
import numpy as np

from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder
from src.fusion_v2.embeddings.report_encoder import ReportEncoder


def test_sensor_encoder():

    print("\n========== TEST SENSOR ENCODER ==========")

    model = SensorEncoder()

    batch_size = 4

    sensor_values = torch.randn(batch_size, 24, 20)
    feature_mask = torch.ones(batch_size, 24, 20, dtype=torch.bool)

    # Simulate missing measurements.
    sensor_values[0, 0, 0] = float("nan")
    feature_mask[0, 0, 0] = False

    embedding, logits = model(
        sensor_values,
        feature_mask,
    )

    assert embedding.shape == (batch_size, 128)
    assert logits.shape == (batch_size, 2)

    assert torch.isfinite(embedding).all()
    assert torch.isfinite(logits).all()

    # Test get_embedding.
    embedding_only = model.get_embedding(
        sensor_values,
        feature_mask,
    )

    assert embedding_only.shape == (batch_size, 128)

    print("Input:", tuple(sensor_values.shape))
    print("Embedding:", tuple(embedding.shape))
    print("Logits:", tuple(logits.shape))
    print("Finite values: OK")
    print("SensorEncoder: PASSED")


def test_report_encoder():

    print("\n========== TEST REPORT ENCODER ==========")

    model = ReportEncoder(
        device="cpu",
        batch_size=4,
    )

    texts = [
        "La température du moteur est normale.",
        "Une vibration anormale est détectée.",
        "La pression et le débit sont stables.",
        "",
    ]

    report_masks = [1, 1, 1, 0]

    embedding, logits = model(
        texts,
        report_masks,
    )

    assert embedding.shape == (4, 384)
    assert logits.shape == (4, 2)

    assert torch.isfinite(embedding).all()
    assert torch.isfinite(logits).all()

    # Missing report must produce a zero embedding.
    assert torch.all(embedding[3] == 0)

    # Test get_embedding.
    embedding_only = model.get_embedding(
        texts,
        report_masks,
    )

    assert embedding_only.shape == (4, 384)

    print("Number of reports:", len(texts))
    print("Embedding:", tuple(embedding.shape))
    print("Logits:", tuple(logits.shape))
    print("Missing report: OK")
    print("Finite values: OK")
    print("ReportEncoder: PASSED")


if __name__ == "__main__":

    print("\n====================================")
    print("       FUSION V2 - ENCODER TESTS")
    print("====================================")

    test_sensor_encoder()
    test_report_encoder()

    print("\n====================================")
    print("       ALL TESTS PASSED")
    print("====================================")
