"""Zero-copy numpy.memmap reader for flat uint16 .shard files.

The OS maps the file directly into the process address space; assembling a
training mini-batch performs the one unavoidable copy into PyTorch tensors.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

SHARD_HEADER_BYTES = 64


class ShardDataset:
    def __init__(self, path: str):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            header = f.read(SHARD_HEADER_BYTES)
        if header[:4] != b"SHRD":
            raise ValueError(f"{path}: not a SHRD shard")
        self.vocab_size = int(np.frombuffer(header[8:12], dtype="<u4")[0])
        self.eos_token = int(np.frombuffer(header[12:16], dtype="<u4")[0])
        self.num_tokens = int(np.frombuffer(header[16:24], dtype="<u8")[0])
        self.num_docs = int(np.frombuffer(header[24:32], dtype="<u8")[0])
        self.data = np.memmap(self.path, dtype="<u2", mode="r",
                              offset=SHARD_HEADER_BYTES, shape=(self.num_tokens,))

    def __len__(self) -> int:
        return self.num_tokens

    def get_batch(self, start: int, batch_size: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return input/target tensors [B, seq_len] sampled from contiguous windows."""
        max_start = max(0, self.num_tokens - seq_len - 1)
        starts = np.linspace(0, max_start, num=batch_size, dtype=np.int64)
        starts = (starts + int(start)) % max(1, max_start + 1)
        x = np.empty((batch_size, seq_len), dtype=np.int64)
        y = np.empty((batch_size, seq_len), dtype=np.int64)
        for i, s in enumerate(starts):
            x[i] = self.data[s:s + seq_len]
            y[i] = self.data[s + 1:s + seq_len + 1]
        return torch.from_numpy(x), torch.from_numpy(y)


def build_vocab_counts(dataset: ShardDataset, vocab_size: int = 4096) -> np.ndarray:
    counts = np.bincount(np.asarray(dataset.data, dtype=np.int64), minlength=vocab_size)
    return counts[:vocab_size].astype(np.int64)
