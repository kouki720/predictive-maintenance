
from typing import List

import numpy as np
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer


class ReportEncoder(nn.Module):
    """
    Frozen MiniLM Report Encoder.

    Processing:
        1. Tokenize each report.
        2. Split long reports into overlapping chunks.
        3. Decode chunks and tokenize them through SentenceTransformer.
        4. Encode chunks from multiple reports in shared batches.
        5. Compute a token-weighted average per report.

    Output:
        Embeddings: (B, 384)
        Logits:     (B, n_classes)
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

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        self.tokenizer = self.model.tokenizer

        # Keep the encoder's real maximum sequence length.
        self.max_seq_length = self.model.max_seq_length

        # Long reports are intentionally tokenized before chunking.
        # This prevents the tokenizer from warning about the model's
        # 128-token limit when processing a complete report.
        self.tokenizer.model_max_length = 1_000_000

        self.embedding_dim = (
            self.model.get_embedding_dimension()
        )

        self.special_tokens = (
            self.tokenizer.num_special_tokens_to_add(pair=False)
        )

        self.chunk_size = (
            self.max_seq_length - self.special_tokens
        )

        if self.chunk_size <= 0:
            raise ValueError(
                "Invalid chunk size. Check max_seq_length."
            )

        if overlap < 0 or overlap >= self.chunk_size:
            raise ValueError(
                f"overlap must be between 0 and "
                f"{self.chunk_size - 1}."
            )

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.overlap = overlap
        self.batch_size = batch_size

        self.classifier = nn.Linear(
            self.embedding_dim,
            n_classes,
        )

        # MiniLM is frozen. Only the fusion classifier is trained
        # by the SimpleFusion training pipeline.
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        print("\n========== REPORT ENCODER ==========")
        print(f"Model: {model_name}")
        print(f"Embedding dimension: {self.embedding_dim}")
        print(f"Maximum sequence length: {self.max_seq_length}")
        print(f"Chunk size: {self.chunk_size}")
        print(f"Overlap: {self.overlap}")
        print(f"Encoding batch size: {self.batch_size}")

    # ---------------------------------------------------------
    # DEVICE
    # ---------------------------------------------------------

    @property
    def encoder_device(self):
        return next(self.model.parameters()).device

    # ---------------------------------------------------------
    # TOKENIZATION AND CHUNKING
    # ---------------------------------------------------------

    def split_into_chunks(self, text):
        """
        Split a report into overlapping token-ID chunks.

        Special tokens are added later by SentenceTransformer.
        """

        if text is None:
            return []

        text = str(text).strip()

        if not text:
            return []

        token_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        if not token_ids:
            return []

        step = self.chunk_size - self.overlap

        chunks = []

        for start in range(0, len(token_ids), step):
            chunk = token_ids[
                start:start + self.chunk_size
            ]

            if not chunk:
                break

            chunks.append(chunk)

            if start + self.chunk_size >= len(token_ids):
                break

        return chunks

    # ---------------------------------------------------------
    # ENCODE A BATCH OF CHUNKS
    # ---------------------------------------------------------

    def encode_chunks(self, chunks):
        """
        Encode chunks in shared batches using the official
        SentenceTransformer tokenization and forward pipeline.

        This avoids the unsupported tokenizer.prepare_for_model().
        """

        if not chunks:
            return np.empty(
                (0, self.embedding_dim),
                dtype=np.float32,
            )

        # Each chunk contains at most chunk_size token IDs.
        # Decode and re-tokenize through SentenceTransformer,
        # which adds special tokens and creates attention masks.
        chunk_texts = [
            self.tokenizer.decode(
                chunk,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for chunk in chunks
        ]

        encoded_chunks = []

        self.model.eval()

        with torch.inference_mode():

            for start in range(
                0,
                len(chunk_texts),
                self.batch_size,
            ):

                batch_texts = chunk_texts[
                    start:start + self.batch_size
                ]

                # Official SentenceTransformer tokenization.
                features = self.model.tokenize(batch_texts)

                features = {
                    key: value.to(self.encoder_device)
                    for key, value in features.items()
                    if isinstance(value, torch.Tensor)
                }

                output = self.model(features)

                embeddings = output["sentence_embedding"]

                encoded_chunks.append(
                    embeddings.detach().cpu()
                )

        return (
            torch.cat(encoded_chunks, dim=0)
            .numpy()
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # MASK HANDLING
    # ---------------------------------------------------------

    @staticmethod
    def _normalize_masks(report_masks, batch_size):
        if report_masks is None:
            return [1] * batch_size

        if isinstance(report_masks, torch.Tensor):
            masks = (
                report_masks.detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )

        elif isinstance(report_masks, np.ndarray):
            masks = report_masks.reshape(-1).tolist()

        else:
            masks = list(report_masks)

        if len(masks) != batch_size:
            raise ValueError(
                "report_masks length does not match "
                "report_texts length."
            )

        return [int(bool(mask)) for mask in masks]

    # ---------------------------------------------------------
    # ENCODE ONE REPORT
    # ---------------------------------------------------------

    def encode_one(self, text, report_mask=1):
        """
        Encode one report and return a NumPy embedding.
        """

        if not bool(report_mask):
            return np.zeros(
                self.embedding_dim,
                dtype=np.float32,
            )

        chunks = self.split_into_chunks(text)

        if not chunks:
            return np.zeros(
                self.embedding_dim,
                dtype=np.float32,
            )

        chunk_embeddings = self.encode_chunks(chunks)

        weights = np.asarray(
            [len(chunk) for chunk in chunks],
            dtype=np.float32,
        )

        weights /= weights.sum()

        embedding = np.sum(
            chunk_embeddings * weights[:, None],
            axis=0,
        )

        return embedding.astype(np.float32)

    # ---------------------------------------------------------
    # ENCODE MULTIPLE REPORTS
    # ---------------------------------------------------------

    def encode_batch(self, texts, report_masks=None):
        """
        Encode all reports together.

        Chunks belonging to different reports are collected
        before the Transformer processes them.
        """

        texts = list(texts)
        number_of_reports = len(texts)

        if number_of_reports == 0:
            return np.empty(
                (0, self.embedding_dim),
                dtype=np.float32,
            )

        masks = self._normalize_masks(
            report_masks,
            number_of_reports,
        )

        report_chunks = []
        all_chunks = []

        for text, mask in zip(texts, masks):

            if not mask:
                report_chunks.append([])
                continue

            chunks = self.split_into_chunks(text)

            if not chunks:
                report_chunks.append([])
                continue

            report_chunks.append(chunks)
            all_chunks.extend(chunks)

        results = np.zeros(
            (number_of_reports, self.embedding_dim),
            dtype=np.float32,
        )

        if not all_chunks:
            return results

        # Encode all report chunks in shared batches.
        all_embeddings = self.encode_chunks(all_chunks)

        cursor = 0

        for index, chunks in enumerate(report_chunks):

            if not chunks:
                continue

            number_of_chunks = len(chunks)

            report_embeddings = all_embeddings[
                cursor:cursor + number_of_chunks
            ]

            weights = np.asarray(
                [len(chunk) for chunk in chunks],
                dtype=np.float32,
            )

            weights /= weights.sum()

            results[index] = np.sum(
                report_embeddings * weights[:, None],
                axis=0,
            )

            cursor += number_of_chunks

        return results

    # ---------------------------------------------------------
    # FORWARD
    # ---------------------------------------------------------

    def forward(self, texts, report_masks=None):
        """
        Returns:
            embeddings: (B, embedding_dim)
            logits:     (B, n_classes)
        """

        embeddings = self.get_embedding(
            texts,
            report_masks,
        )

        logits = self.classifier(embeddings)

        return embeddings, logits

    # ---------------------------------------------------------
    # GET EMBEDDING
    # ---------------------------------------------------------

    def get_embedding(self, texts, report_masks=None):
        """
        Return report embeddings only.

        Avoid computing the ReportEncoder classifier when
        SimpleFusion only needs the embeddings.
        """

        embeddings_np = self.encode_batch(
            texts,
            report_masks,
        )

        return torch.from_numpy(
            embeddings_np
        ).to(
            device=self.classifier.weight.device,
            dtype=self.classifier.weight.dtype,
        )
