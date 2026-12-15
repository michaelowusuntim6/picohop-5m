"""Two-stage curriculum training with sampled candidate softmax.

Stage 1: 2,048-token context (85-90% of training tokens).
Stage 2: 4,096-token context (10-15%) with synthetic multi-hop recall.
Gradient checkpointing is intentionally disabled: at 5M params RAM is not the
constraint, and recompute would only slow this CPU-only target down.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from dataset_loader import ShardDataset
from gen_multihop_data import WORDS, build_dataset
from losses import CountAwareEmbeddingLR, build_candidates, sampled_candidate_softmax
from model import build_model


def make_samples(args) -> list[torch.Tensor]:
    if args.data and os.path.exists(args.data):
        ds = ShardDataset(args.data)
        n = args.tokens if args.stage == 1 else args.samples * args.ctx
        if args.stage == 1:
            # One sample per context-sized window, so a token budget of
            # k*ctx exercises k distinct Stage-1 samples at the new context.
            count = max(1, (n + args.ctx - 1) // args.ctx)
            return [ds.get_batch(i, 1, args.ctx)[0][0] for i in range(count)]
        return [ds.get_batch(0, 1, min(args.ctx, max(8, n)))[0][0]]
    kind = "short" if args.stage == 1 else "2hop"
    n = max(2, args.tokens // args.ctx) if args.stage == 1 else args.samples
    return [torch.tensor(s["tokens"][:args.ctx], dtype=torch.long)
            for s in build_dataset(kind, n, args.ctx, args.seed)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=2000)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default="checkpoints/stage1.pt")
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.stage == 2:
        args.ctx = 4096

    model = build_model()
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.train()

    samples = make_samples(args)
    counts = np.zeros(4096, dtype=np.int64)
    for s in samples:
        counts += np.bincount(s.numpy().reshape(-1), minlength=4096)

    lr_hook = CountAwareEmbeddingLR(None, alpha=args.alpha)
    lr_hook.factor = (1.0 / (1.0 + args.alpha * np.log1p(counts))).astype(np.float32)[:, None]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)

    losses: list[float] = []
    t0 = time.time()
    for step in range(args.steps):
        seq = samples[step % len(samples)]
        x = seq.unsqueeze(0)
        targets = x[:, 1:]
        opt.zero_grad(set_to_none=True)
        hidden = model(x[:, :-1], return_hidden=True).unsqueeze(0)  # [1, T-1, D]
        cand = build_candidates(targets, counts, rng=rng)
        loss = sampled_candidate_softmax(
            hidden, model.tok_embeddings.weight, targets, cand
        )
        loss.backward()
        lr_hook.scale_grad(model.tok_embeddings.weight)
        opt.step()
        value = float(loss.item())
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite loss at step {step}")
        losses.append(value)
        print(f"stage{args.stage} step {step + 1}/{args.steps}: loss {value:.6f}", flush=True)

    assert losses[-1] < losses[0], "loss did not decrease over the smoke-test steps"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model": model.state_dict(), "stage": args.stage,
                "loss": losses[-1], "steps": args.steps}, args.out)
    elapsed = time.time() - t0
    ntok = args.steps * args.ctx
    print(f"saved {args.out} | {ntok:,} tokens in {elapsed:.1f}s "
          f"({ntok / max(elapsed, 1e-9):.1f} tok/s) | "
          f"loss {losses[0]:.6f} -> {losses[-1]:.6f}")


if __name__ == "__main__":
    main()
