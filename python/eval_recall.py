"""Needle-in-a-haystack / multi-hop recall benchmark at 4K contexts."""
from __future__ import annotations

import argparse
import time

import torch

from gen_multihop_data import build_dataset
from model import build_model

DEPTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = build_model()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()

    total_correct = 0
    total = 0
    t0 = time.time()
    for depth in DEPTHS:
        correct = 0
        samples = [s for s in build_dataset("niah", args.samples * len(DEPTHS), args.ctx, 7)
                   if abs(s["depth"] - depth) < 1e-9][:args.samples]
        for s in samples:
            tokens = torch.tensor(s["tokens"][:args.ctx], dtype=torch.long)
            with torch.no_grad():
                logits = model(tokens)  # already the final-position logits [V]
            top = torch.topk(logits, args.top_k).indices.tolist()
            correct += int(s["answer"] in top)
        total_correct += correct
        total += len(samples)
        print(f"depth {int(depth * 100):3d}%: {correct}/{len(samples)} "
              f"({100.0 * correct / max(1, len(samples)):.1f}%)")
    elapsed = time.time() - t0
    print(f"overall: {total_correct}/{total} = "
          f"{100.0 * total_correct / max(1, total):.1f}%")
    print(f"eval throughput: {total * args.ctx / max(elapsed, 1e-9):.1f} CPU tok/s")


if __name__ == "__main__":
    main()
