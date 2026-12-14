"""Training losses: sampled candidate softmax + count-aware embedding LR."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

MAX_CANDIDATES = 96


def build_candidates(targets: torch.Tensor, counts: np.ndarray,
                     n_top: int = 32, rng: Optional[np.random.Generator] = None) -> torch.Tensor:
    """Union of ground-truth targets, frequent unigrams and sampled negatives."""
    if rng is None:
        rng = np.random.default_rng(0)
    vocab = len(counts)
    tgt = np.unique(targets.detach().cpu().numpy().reshape(-1))
    top = np.argsort(counts)[-n_top:]
    budget = min(MAX_CANDIDATES - len(np.unique(np.concatenate([tgt, top]))),
                 vocab - len(np.unique(np.concatenate([tgt, top]))))
    sampled = rng.choice(vocab, size=max(0, budget), replace=False)
    cand = np.unique(np.concatenate([tgt, top, sampled]))
    return torch.as_tensor(cand, dtype=torch.long, device=targets.device)


def sampled_candidate_softmax(hidden: torch.Tensor, embed: torch.Tensor,
                              targets: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over <=96 candidate rows of the tied output embedding.

    hidden:   [B, T, D]
    embed:    [V, D]  (tied token embedding = LM head)
    targets:  [B, T]
    """
    cw = embed[candidates]                                  # [C, D]
    logits = torch.einsum("btd,cd->btc", hidden, cw)        # [B, T, C]
    lut = torch.full((embed.shape[0],), -1, dtype=torch.long, device=embed.device)
    lut[candidates] = torch.arange(candidates.numel(), device=embed.device)
    t_idx = lut[targets]
    return F.cross_entropy(logits.reshape(-1, candidates.numel()), t_idx.reshape(-1))


def full_vocab_loss(hidden: torch.Tensor, embed: torch.Tensor,
                    targets: torch.Tensor) -> torch.Tensor:
    """Full-vocabulary CE for validation/inference (never used in pretraining)."""
    logits = torch.einsum("btd,vd->btv", hidden, embed)
    return F.cross_entropy(logits.reshape(-1, embed.shape[0]), targets.reshape(-1))


class CountAwareEmbeddingLR:
    """Per-row embedding LR scale: eta(w) = eta_0 / (1 + alpha * log1p(count(w))).

    Equivalent to multiplying each embedding row's gradient by the same factor
    before the optimizer step. Counts come from data/vocab_counts.npy.
    """

    def __init__(self, counts_path: Optional[str] = None, alpha: float = 0.5,
                 vocab_size: int = 4096):
        if counts_path is not None:
            counts = np.load(counts_path).astype(np.float64)
        else:
            counts = np.zeros(vocab_size, dtype=np.float64)
        self.factor = (1.0 / (1.0 + alpha * np.log1p(counts))).astype(np.float32)
        self.factor = self.factor[:, None]

    def scale_grad(self, embedding_weight: torch.nn.Parameter) -> None:
        if embedding_weight.grad is None:
            return
        device = embedding_weight.grad.device
        f = torch.as_tensor(self.factor, device=device, dtype=embedding_weight.grad.dtype)
        with torch.no_grad():
            embedding_weight.grad.mul_(f)
