
import torch
import torch.nn as nn


class SensorEncoder(nn.Module):
    """
    Fusion V2 LSTM sensor encoder.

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
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()

        self.n_features = n_features
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Each sensor has two input channels:
        # 1. Measurement value
        # 2. Availability mask
        input_size = n_features * 2

        # Bidirectional LSTM:
        # hidden_size=64 in each direction
        # Output dimension = 64 * 2 = 128
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_output_dim = hidden_size * 2

        self.projection = nn.Sequential(
            nn.Linear(lstm_output_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        self.classifier = nn.Linear(
            embedding_dim,
            n_classes,
        )

    def forward(self, sensor_values, feature_mask):

        # ------------------------------------------------
        # 1. Input validation
        # ------------------------------------------------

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

        # ------------------------------------------------
        # 2. Missing-value handling
        # ------------------------------------------------

        finite_mask = torch.isfinite(sensor_values)

        effective_mask = (
            feature_mask.bool() & finite_mask
        )

        values = torch.nan_to_num(
            sensor_values,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        values = (
            values * effective_mask.to(values.dtype)
        )

        mask_channel = effective_mask.to(values.dtype)

        # ------------------------------------------------
        # 3. Build LSTM input
        # ------------------------------------------------

        # (B, 24, 20) + (B, 24, 20)
        # -> (B, 24, 40)

        x = torch.cat(
            [values, mask_channel],
            dim=-1,
        )

        # LSTM expects:
        # (batch, sequence_length, input_features)
        # Here: (B, 24, 40)

        # ------------------------------------------------
        # 4. Bidirectional LSTM
        # ------------------------------------------------

        _, (hidden_states, cell_states) = self.lstm(x)

        # Last layer forward hidden state
        forward_hidden = hidden_states[-2]

        # Last layer backward hidden state
        backward_hidden = hidden_states[-1]

        # Concatenate both directions
        # (B, 64) + (B, 64) -> (B, 128)

        features = torch.cat(
            [forward_hidden, backward_hidden],
            dim=1,
        )

        # ------------------------------------------------
        # 5. Embedding projection
        # ------------------------------------------------

        embedding = self.projection(features)

        # ------------------------------------------------
        # 6. Classification
        # ------------------------------------------------

        logits = self.classifier(embedding)

        return embedding, logits

    def get_embedding(self, sensor_values, feature_mask):

        embedding, _ = self.forward(
            sensor_values,
            feature_mask,
        )

        return embedding
