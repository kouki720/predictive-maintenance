
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FEATURES = 60
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.30

LATENT_DIM = HIDDEN_SIZE * 2


# ============================================================
# SENSOR LSTM ENCODER
# ============================================================

class SensorLSTMEncoder(nn.Module):
    """
    Bidirectional LSTM encoder for sensor time series.

    Input:
        X: (batch, 24, 60)
        missing_mask: (batch, 24, 60)

    Output:
        latent: (batch, 128)
    """

    def __init__(
        self,
        input_features=INPUT_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ):
        super().__init__()

        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Sensor values + missing-value indicators.
        self.lstm = nn.LSTM(
            input_size=input_features * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.output_norm = nn.LayerNorm(
            hidden_size * 2
        )

    def forward(self, X, missing_mask):
        """
        Args:
            X: normalized sensor values.
            missing_mask: boolean mask, True means missing.

        Returns:
            Latent sensor representation.
        """

        if X.ndim != 3:
            raise ValueError(
                f"Expected X with 3 dimensions, got {X.shape}"
            )

        if missing_mask.shape != X.shape:
            raise ValueError(
                "X and missing_mask must have identical shapes."
            )

        if X.shape[-1] != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} features, "
                f"got {X.shape[-1]}"
            )

        mask = missing_mask.to(
            dtype=X.dtype
        )

        # Combine measurements and missing-value information.
        combined = torch.cat(
            [X, mask],
            dim=-1
        )

        # LSTM output: (batch, sequence, hidden_size * 2)
        _, (hidden, _) = self.lstm(combined)

        # Last forward and backward hidden states.
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        latent = torch.cat(
            [forward_hidden, backward_hidden],
            dim=-1
        )

        return self.output_norm(latent)


# ============================================================
# SENSOR CLASSIFIER
# ============================================================

class SensorClassifier(nn.Module):
    """
    Binary classifier using the sensor latent representation.

    Output:
        One logit per sample.
    """

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        dropout=DROPOUT
    ):
        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(
                latent_dim,
                64
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                32,
                1
            )
        )

    def forward(self, latent):

        return self.classifier(
            latent
        ).squeeze(-1)


# ============================================================
# COMPLETE SENSOR-ONLY MODEL
# ============================================================

class SensorOnlyModel(nn.Module):
    """
    Complete sensor-only model.

    Combines:
        SensorLSTMEncoder
        SensorClassifier
    """

    def __init__(
        self,
        input_features=INPUT_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ):
        super().__init__()

        self.encoder = SensorLSTMEncoder(
            input_features=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        )

        self.classifier = SensorClassifier(
            latent_dim=hidden_size * 2,
            dropout=dropout
        )

    def forward(self, X, missing_mask):

        latent = self.encoder(
            X,
            missing_mask
        )

        logits = self.classifier(
            latent
        )

        return logits


# ============================================================
# MODEL INFORMATION
# ============================================================

def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


if __name__ == "__main__":

    print("========== SENSOR MODEL TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SensorOnlyModel().to(device)

    # Simulated batch for architecture verification only.
    batch_size = 8
    sequence_length = 24

    X = torch.randn(
        batch_size,
        sequence_length,
        INPUT_FEATURES,
        device=device
    )

    missing_mask = torch.zeros(
        batch_size,
        sequence_length,
        INPUT_FEATURES,
        dtype=torch.bool,
        device=device
    )

    with torch.no_grad():

        logits = model(
            X,
            missing_mask
        )

    print(f"Device: {device}")
    print(f"Input shape: {X.shape}")
    print(f"Mask shape: {missing_mask.shape}")
    print(f"Output shape: {logits.shape}")

    print(
        f"Trainable parameters: "
        f"{count_parameters(model):,}"
    )

    assert logits.shape == (batch_size,)

    print("\nModel architecture test passed.")
