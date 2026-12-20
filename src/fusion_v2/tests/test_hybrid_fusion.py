
import torch
import torch.nn as nn

from src.fusion_v2.models.hybrid_fusion import HybridFusion


class DummySensorEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.embedding_dim = embedding_dim

    def get_embedding(self, sensor_values, feature_mask):
        batch_size = sensor_values.size(0)
        return torch.randn(
            batch_size,
            self.embedding_dim,
            device=sensor_values.device,
        )


class DummyReportEncoder(nn.Module):
    def __init__(self, embedding_dim=384):
        super().__init__()
        self.embedding_dim = embedding_dim

    def get_embedding(self, texts, report_masks=None):
        return torch.randn(len(texts), self.embedding_dim)


def test_hybrid_fusion():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    sensor_encoder = DummySensorEncoder()
    report_encoder = DummyReportEncoder()

    model = HybridFusion(
        sensor_encoder=sensor_encoder,
        report_encoder=report_encoder,
        n_classes=2,
    ).to(device)

    batch_size = 8

    sensor_values = torch.randn(
        batch_size, 24, 20, device=device
    )

    feature_mask = torch.ones(
        batch_size, 24, 20,
        dtype=torch.bool,
        device=device,
    )

    report_texts = [
        f"Maintenance report number {i}"
        for i in range(batch_size)
    ]

    model.train()

    fused_embedding, logits = model(
        sensor_values,
        feature_mask,
        report_texts,
    )

    # Verify output dimensions
    assert fused_embedding.shape == (batch_size, 512)
    assert logits.shape == (batch_size, 2)

    # Verify numerical stability
    assert torch.isfinite(fused_embedding).all()
    assert torch.isfinite(logits).all()

    # Verify gradient propagation
    loss = nn.CrossEntropyLoss()(
        logits,
        torch.randint(0, 2, (batch_size,), device=device),
    )

    loss.backward()

    assert model.classifier[0].weight.grad is not None
    assert model.sensor_projection[0].weight.grad is not None
    assert model.report_projection[0].weight.grad is not None

    # Verify encoders remain frozen
    assert all(
        p.grad is None
        for p in model.sensor_encoder.parameters()
    )

    assert all(
        p.grad is None
        for p in model.report_encoder.parameters()
    )

    assert not model.sensor_encoder.training
    assert not model.report_encoder.training

    print("\n========== HYBRID FUSION TEST ==========")
    print("Device:", device)
    print("Fused embedding:", fused_embedding.shape)
    print("Logits:", logits.shape)
    print("Loss:", loss.item())
    print("Gradients: OK")
    print("Encoders frozen: OK")
    print("========================================")


if __name__ == "__main__":
    test_hybrid_fusion()
