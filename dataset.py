"""Dataset utilities for loading, tokenizing, and batching text corpora."""

import logging
import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from tokenizer import BPETokenizer

logger = logging.getLogger(__name__)


def read_txt_files(directory: str) -> str:
    """Read and concatenate all .txt files in *directory*."""
    texts: List[str] = []
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = sorted(
        f for f in os.listdir(directory) if f.lower().endswith(".txt")
    )
    if not files:
        raise FileNotFoundError(f"No .txt files found in {directory}")

    for fname in files:
        path = os.path.join(directory, fname)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
                if content.strip():
                    texts.append(content)
                    logger.info("  Read %s (%d chars)", fname, len(content))
                else:
                    logger.warning("  Skipping empty file: %s", fname)
        except Exception as exc:
            logger.error("  Error reading %s: %s", fname, exc)

    if not texts:
        raise ValueError("All .txt files were empty or unreadable.")

    corpus = "\n\n".join(texts)
    logger.info(
        "Corpus assembled: %d files, %d characters", len(texts), len(corpus)
    )
    return corpus


def clean_text(text: str) -> str:
    """Normalize whitespace and strip problematic characters."""
    # Normalize various whitespace to single spaces / newlines
    import re

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)  # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)  # max 2 consecutive newlines
    return text.strip()


class TextDataset(Dataset):
    """PyTorch dataset that yields (input_ids, target_ids) pairs.

    Targets are inputs shifted by one position.
    Uses a sliding window with configurable stride.
    """

    def __init__(
        self,
        token_ids: List[int],
        context_length: int,
        stride: int | None = None,
    ) -> None:
        self.context_length = context_length
        self.stride = stride or (context_length // 2)
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)

        # Pre-compute valid start indices
        # Each sample needs context_length + 1 tokens (input + 1 shifted target)
        max_start = len(self.token_ids) - context_length - 1
        if max_start < 0:
            logger.warning(
                "Corpus (%d tokens) is shorter than context_length+1 (%d). "
                "Only one truncated sample will be created.",
                len(self.token_ids),
                context_length + 1,
            )
            self.starts = [0]
        else:
            self.starts = list(range(0, max_start + 1, self.stride))

        logger.info(
            "TextDataset: %d tokens, %d samples (stride=%d, ctx=%d)",
            len(self.token_ids),
            len(self.starts),
            self.stride,
            self.context_length,
        )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.context_length + 1
        chunk = self.token_ids[start:end]

        # Pad if necessary (only for the last/truncated sample)
        if len(chunk) < self.context_length + 1:
            pad_len = self.context_length + 1 - len(chunk)
            chunk = torch.cat([chunk, torch.zeros(pad_len, dtype=torch.long)])

        input_ids = chunk[:-1]  # (context_length,)
        targets = chunk[1:]  # (context_length,)
        return input_ids, targets


def create_datasets(
    token_ids: List[int],
    context_length: int,
    val_split: float = 0.1,
    stride_divisor: int = 2,
) -> Tuple[TextDataset, TextDataset]:
    """Split token IDs into train and validation datasets."""
    split_idx = int(len(token_ids) * (1 - val_split))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    stride = context_length // stride_divisor

    logger.info(
        "Train/Val split: %d / %d tokens (%.0f%% / %.0f%%)",
        len(train_ids),
        len(val_ids),
        100 * (1 - val_split),
        100 * val_split,
    )

    train_ds = TextDataset(train_ids, context_length, stride=stride)
    val_ds = TextDataset(val_ids, context_length, stride=stride)
    return train_ds, val_ds
