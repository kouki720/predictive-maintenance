
import torch
import torch.nn as nn


class SensorEncoder(nn.Module):
    """
    Fusion V2 sensor encoder.

    Inputs:
        sensor_values: (B, 24, 20), normalized float values
        feature_mask:  (B, 24, 20), boolean availability mask

    Outputs:
        embedding: (B, 128)
        logits:    (B, 2)

    Missing values are replaced with zero.
    No additional normalization is performed.
    """

    def __init__(
        self,
        n_features=20,
        embedding_dim=128,
        n_classes=2,
    ):
        super().__init__()

        self.n_features = n_features
        self.embedding_dim = embedding_dim

        input_channels = n_features * 2

        self.backbone = nn.Sequential(
            nn.Conv1d(
                input_channels,
                64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.Conv1d(
                128,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.projection = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        self.classifier = nn.Linear(
            embedding_dim,
            n_classes,
        )

    def forward(self, sensor_values, feature_mask):

        if sensor_values.ndim != 3:
            raise ValueError(
                "Expected sensor_values shape (B, 24, 20)"
            )

        if sensor_values.shape[1:] != (24, self.n_features):
            raise ValueError(
                f"Expected (B, 24, {self.n_features}), "
                f"received {tuple(sensor_values.shape)}"
            )

        if feature_mask.shape != sensor_values.shape:
            raise ValueError(
                "feature_mask must have the same shape "
                "as sensor_values"
            )

        if not sensor_values.is_floating_point():
            raise TypeError(
                "sensor_values must be a floating-point tensor"
            )

        # A measurement is usable only if:
        # 1. feature_mask says it is available.
        # 2. The actual value is finite.
        finite_mask = torch.isfinite(sensor_values)

        effective_mask = (
            feature_mask.bool() & finite_mask
        )

        # Replace NaN and +/-Inf before any multiplication.
        values = torch.nan_to_num(
            sensor_values,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        # Missing measurements become zero.
        values = values * effective_mask.to(values.dtype)

        mask_channel = effective_mask.to(values.dtype)

        # (B, 24, 20) + (B, 24, 20)
        # -> (B, 24, 40)
        x = torch.cat(
            [values, mask_channel],
            dim=-1,
        )

        # Conv1d expects (B, channels, sequence_length).
        x = x.transpose(1, 2)

        features = self.backbone(x)

        embedding = self.projection(features)

        logits = self.classifier(embedding)

        return embedding, logits

    def get_embedding(self, sensor_values, feature_mask):

        embedding, _ = self.forward(
            sensor_values,
            feature_mask,
        )

        return embedding
