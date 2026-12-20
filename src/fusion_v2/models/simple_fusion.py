
import torch
import torch.nn as nn

from src.fusion_v2.embeddings.sensor_encoder import SensorEncoder
from src.fusion_v2.embeddings.report_encoder import ReportEncoder


class SimpleFusion(nn.Module):
    """
    Fusion V2 - Simple Concatenation Fusion.

    Inputs:
        sensor_values: (B, 24, 20)
        feature_mask:  (B, 24, 20)
        report_texts:  list[str]
        report_masks:  (B,)

    Processing:
        1. SensorEncoder -> (B, 128)
        2. ReportEncoder -> (B, 384)
        3. Concatenation -> (B, 512)
        4. Fusion classifier -> (B, 2)

    Outputs:
        embedding: (B, 512)
        logits:    (B, 2)
    """

    def __init__(
        self,
        sensor_encoder=None,
        report_encoder=None,
        n_classes=2,
        dropout=0.2,
    ):
        super().__init__()

        self.sensor_encoder = (
            sensor_encoder
            if sensor_encoder is not None
            else SensorEncoder()
        )

        self.report_encoder = (
            report_encoder
            if report_encoder is not None
            else ReportEncoder()
        )

        self.sensor_embedding_dim = (
            self.sensor_encoder.embedding_dim
        )

        self.report_embedding_dim = (
            self.report_encoder.embedding_dim
        )

        self.fusion_dim = (
            self.sensor_embedding_dim
            + self.report_embedding_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(128, n_classes),
        )

        print("\n========== SIMPLE FUSION ==========")
        print(f"Sensor embedding: {self.sensor_embedding_dim}")
        print(f"Report embedding: {self.report_embedding_dim}")
        print(f"Fusion dimension: {self.fusion_dim}")
        print(f"Classes: {n_classes}")

    # ---------------------------------------------------------
    # KEEP FROZEN ENCODERS IN EVAL MODE
    # ---------------------------------------------------------

    def train(self, mode=True):
        """
        The fusion classifier can train normally.
        Frozen encoders must always remain in evaluation mode.
        """

        super().train(mode)

        self.sensor_encoder.eval()
        self.report_encoder.eval()

        return self

    # ---------------------------------------------------------
    # FORWARD
    # ---------------------------------------------------------

    def forward(
        self,
        sensor_values,
        feature_mask,
        report_texts,
        report_masks=None,
    ):

        # Sensor representation.
        # The sensor encoder is frozen by the training pipeline.
        with torch.no_grad():
            sensor_embedding = (
                self.sensor_encoder.get_embedding(
                    sensor_values,
                    feature_mask,
                )
            )

        # Report representation.
        # MiniLM is frozen and processes report chunks in batches.
        report_embedding = (
            self.report_encoder.get_embedding(
                report_texts,
                report_masks,
            )
        )

        # Align device and dtype.
        report_embedding = report_embedding.to(
            device=sensor_embedding.device,
            dtype=sensor_embedding.dtype,
        )

        # Concatenate both modalities.
        fused_embedding = torch.cat(
            [
                sensor_embedding,
                report_embedding,
            ],
            dim=1,
        )

        # Fusion classifier remains trainable.
        logits = self.classifier(fused_embedding)

        return fused_embedding, logits

    # ---------------------------------------------------------
    # GET EMBEDDING
    # ---------------------------------------------------------

    def get_embedding(
        self,
        sensor_values,
        feature_mask,
        report_texts,
        report_masks=None,
    ):

        embedding, _ = self.forward(
            sensor_values,
            feature_mask,
            report_texts,
            report_masks,
        )

        return embedding
