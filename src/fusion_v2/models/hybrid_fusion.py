
import torch
import torch.nn as nn


class HybridFusion(nn.Module):
    """
    Fusion V2 - Hybrid Multimodal Fusion.

    Fusion mechanisms:
        1. Direct concatenation
        2. Multi-Head Attention
        3. Gated fusion

    Inputs:
        sensor_values: (B, 24, 20)
        feature_mask:  (B, 24, 20)
        report_texts:  list[str]
        report_masks:  optional tensor

    Encoders:
        - Pretrained Sensor Encoder (CNN or BiLSTM)
        - Pretrained Report Encoder

    Only the hybrid fusion layers and classifier are trainable.
    """

    def __init__(
        self,
        sensor_encoder,
        report_encoder,
        n_classes=2,
        attention_dim=256,
        num_heads=4,
        dropout=0.2,
    ):
        super().__init__()

        self.sensor_encoder = sensor_encoder
        self.report_encoder = report_encoder

        self.sensor_embedding_dim = sensor_encoder.embedding_dim
        self.report_embedding_dim = report_encoder.embedding_dim

        self.attention_dim = attention_dim

        # Freeze pretrained encoders
        for param in self.sensor_encoder.parameters():
            param.requires_grad = False

        for param in self.report_encoder.parameters():
            param.requires_grad = False

        # Project both modalities into a common dimension
        self.sensor_projection = nn.Sequential(
            nn.Linear(self.sensor_embedding_dim, attention_dim),
            nn.LayerNorm(attention_dim),
            nn.GELU(),
        )

        self.report_projection = nn.Sequential(
            nn.Linear(self.report_embedding_dim, attention_dim),
            nn.LayerNorm(attention_dim),
            nn.GELU(),
        )

        # Cross-modal interaction through attention
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.attention_norm = nn.LayerNorm(attention_dim)

        # Direct concatenation dimension
        self.fusion_dim = attention_dim * 2

        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            nn.Sigmoid(),
        )

        # Hybrid classifier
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

    def train(self, mode=True):
        super().train(mode)

        # Keep pretrained encoders frozen in evaluation mode
        self.sensor_encoder.eval()
        self.report_encoder.eval()

        return self

    def forward(
        self,
        sensor_values,
        feature_mask,
        report_texts,
        report_masks=None,
    ):

        # 1. Extract pretrained representations
        with torch.no_grad():
            sensor_embedding = self.sensor_encoder.get_embedding(
                sensor_values,
                feature_mask,
            )

            report_embedding = self.report_encoder.get_embedding(
                report_texts,
                report_masks,
            )

        report_embedding = report_embedding.to(
            device=sensor_embedding.device,
            dtype=sensor_embedding.dtype,
        )

        # 2. Project modalities into a common dimension
        sensor_projected = self.sensor_projection(sensor_embedding)
        report_projected = self.report_projection(report_embedding)

        # 3. Direct concatenation
        direct_fusion = torch.cat(
            [sensor_projected, report_projected],
            dim=1,
        )

        # 4. Cross-modal attention
        modality_tokens = torch.stack(
            [sensor_projected, report_projected],
            dim=1,
        )

        attention_output, _ = self.cross_modal_attention(
            modality_tokens,
            modality_tokens,
            modality_tokens,
            need_weights=False,
        )

        attention_output = self.attention_norm(
            modality_tokens + attention_output
        )

        attention_fusion = attention_output.flatten(start_dim=1)

        # 5. Gated fusion
        gate_input = torch.cat(
            [direct_fusion, attention_fusion],
            dim=1,
        )

        gate_weights = self.gate(gate_input)

        fused_embedding = (
            gate_weights * attention_fusion
            + (1.0 - gate_weights) * direct_fusion
        )

        # 6. Classification
        logits = self.classifier(fused_embedding)

        return fused_embedding, logits
