
import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer


class ReportEncoder(nn.Module):
    """
    Fusion V2 report encoder.

    Inputs:
        texts: list of technical reports
        report_masks: (B,) report availability mask

    Outputs:
        embedding: (B, 384)
        logits:    (B, 2)

    Missing reports are represented by zero embeddings.
    """

    MODEL_NAME = (
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    def __init__(
        self,
        model_name=MODEL_NAME,
        device=None,
        overlap=32,
        batch_size=16,
        n_classes=2,
    ):
        super().__init__()

        if overlap < 0:
            raise ValueError("overlap must be >= 0")

        self.device_name = device

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        self.tokenizer = self.model.tokenizer

        self.embedding_dim = (
            self.model.get_embedding_dimension()
        )

        self.max_seq_length = self.model.max_seq_length

        special_tokens = (
            self.tokenizer.num_special_tokens_to_add(
                pair=False
            )
        )

        self.chunk_size = (
            self.max_seq_length - special_tokens
        )

        if self.chunk_size <= 0:
            raise ValueError("Invalid maximum sequence length")

        if overlap >= self.chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size"
            )

        self.overlap = overlap
        self.batch_size = batch_size

        # Classification head: NORMAL / ABNORMAL.
        self.classifier = nn.Linear(
            self.embedding_dim,
            n_classes,
        )

        print("\n========== REPORT ENCODER ==========")
        print(f"Model: {model_name}")
        print(f"Embedding dimension: {self.embedding_dim}")
        print(f"Maximum sequence length: {self.max_seq_length}")
        print(f"Chunk size: {self.chunk_size}")
        print(f"Overlap: {self.overlap}")
        print(f"Classes: {n_classes}")

    def split_into_chunks(self, text):

        if not isinstance(text, str):
            raise TypeError("Report text must be a string")

        text = text.strip()

        if not text:
            return [], []

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )

        if not token_ids:
            return [], []

        chunks = []
        weights = []

        step = self.chunk_size - self.overlap

        for start in range(0, len(token_ids), step):

            chunk_ids = token_ids[
                start:start + self.chunk_size
            ]

            if not chunk_ids:
                break

            chunk_text = self.tokenizer.decode(
                chunk_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            if chunk_text.strip():
                chunks.append(chunk_text)
                weights.append(len(chunk_ids))

            if start + self.chunk_size >= len(token_ids):
                break

        return chunks, weights

    def encode_one(self, text, report_mask=1):

        if not report_mask:
            return np.zeros(
                self.embedding_dim,
                dtype=np.float32,
            )

        if text is None or not str(text).strip():
            return np.zeros(
                self.embedding_dim,
                dtype=np.float32,
            )

        chunks, weights = self.split_into_chunks(
            str(text)
        )

        if not chunks:
            return np.zeros(
                self.embedding_dim,
                dtype=np.float32,
            )

        chunk_embeddings = self.model.encode(
            chunks,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        weights = np.asarray(
            weights,
            dtype=np.float32,
        )

        embedding = np.average(
            chunk_embeddings,
            axis=0,
            weights=weights,
        )

        return embedding.astype(np.float32)

    def encode_batch(self, texts, report_masks=None):

        if report_masks is None:
            report_masks = [1] * len(texts)

        if len(texts) != len(report_masks):
            raise ValueError(
                "texts and report_masks must have "
                "the same length"
            )

        embeddings = []

        for text, mask in zip(texts, report_masks):

            embedding = self.encode_one(
                text=text,
                report_mask=mask,
            )

            embeddings.append(embedding)

        if not embeddings:
            return np.empty(
                (0, self.embedding_dim),
                dtype=np.float32,
            )

        return np.stack(
            embeddings,
            axis=0,
        ).astype(np.float32)

    def forward(self, texts, report_masks=None):

        embeddings = self.encode_batch(
            texts,
            report_masks,
        )

        embedding = torch.from_numpy(
            embeddings
        ).to(
            device=self.classifier.weight.device,
            dtype=torch.float32,
        )

        logits = self.classifier(embedding)

        return embedding, logits

    def get_embedding(self, texts, report_masks=None):

        embedding, _ = self.forward(
            texts,
            report_masks,
        )

        return embedding
