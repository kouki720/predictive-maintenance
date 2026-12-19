
import torch

from src.fusion_v2.models.simple_fusion import SimpleFusion
from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder
from src.fusion_v2.embeddings.report_encoder import ReportEncoder


def test_simple_fusion():

    print("\n========== TEST SIMPLE FUSION ==========")

    # Reproducibility.
    torch.manual_seed(42)

    batch_size = 4
    device = torch.device("cpu")

    # --------------------------------------------------
    # 1. Initialize encoders
    # --------------------------------------------------

    sensor_encoder = SensorEncoder()

    report_encoder = ReportEncoder(
        device="cpu",
        batch_size=4,
    )

    model = SimpleFusion(
        sensor_encoder=sensor_encoder,
        report_encoder=report_encoder,
        n_classes=2,
    ).to(device)

    model.eval()

    # --------------------------------------------------
    # 2. Create synthetic sensor inputs
    # --------------------------------------------------

    sensor_values = torch.randn(
        batch_size, 24, 20
    )

    feature_mask = torch.ones(
        batch_size, 24, 20,
        dtype=torch.bool,
    )

    # Simulate missing sensor measurements.
    sensor_values[0, 0, 0] = float("nan")
    feature_mask[0, 0, 0] = False

    # --------------------------------------------------
    # 3. Create synthetic reports
    # --------------------------------------------------

    report_texts = [
        "La température du moteur est normale.",
        "Une vibration anormale est détectée.",
        "La pression du système est stable.",
        "",
    ]

    report_masks = [1, 1, 1, 0]

    # --------------------------------------------------
    # 4. Forward pass
    # --------------------------------------------------

    with torch.no_grad():

        fused_embedding, logits = model(
            sensor_values=sensor_values,
            feature_mask=feature_mask,
            report_texts=report_texts,
            report_masks=report_masks,
        )

    # --------------------------------------------------
    # 5. Verify dimensions
    # --------------------------------------------------

    assert fused_embedding.shape == (batch_size, 512), (
        f"Expected (4, 512), got {tuple(fused_embedding.shape)}"
    )

    assert logits.shape == (batch_size, 2), (
        f"Expected (4, 2), got {tuple(logits.shape)}"
    )

    # --------------------------------------------------
    # 6. Verify numerical stability
    # --------------------------------------------------

    assert torch.isfinite(fused_embedding).all()
    assert torch.isfinite(logits).all()

    # --------------------------------------------------
    # 7. Verify missing report handling
    # --------------------------------------------------

    assert torch.all(
        fused_embedding[3, 128:] == 0
    ), "Missing report embedding should be zero"

    # --------------------------------------------------
    # 8. Verify predictions
    # --------------------------------------------------

    predictions = torch.argmax(
        logits,
        dim=1,
    )

    print("\nInput sensor:", tuple(sensor_values.shape))
    print("Sensor embedding: (4, 128)")
    print("Report embedding: (4, 384)")
    print("Fusion embedding:", tuple(fused_embedding.shape))
    print("Logits:", tuple(logits.shape))
    print("Predictions:", predictions.tolist())

    print("\nMissing sensor values: OK")
    print("Missing report: OK")
    print("Finite embeddings and logits: OK")

    print("\nSimpleFusion: PASSED")


if __name__ == "__main__":

    print("\n====================================")
    print("       FUSION V2 - SIMPLE FUSION")
    print("====================================")

    test_simple_fusion()

    print("\n====================================")
    print("       ALL TESTS PASSED")
    print("====================================")
