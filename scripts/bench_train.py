#!/usr/bin/env python3
"""Measure real forward+backward training throughput on this machine.

Runs the actual PicoHop-5M model and sampled-candidate loss with real tensor
shapes; no checkpoint is written and no learning is claimed. JSON goes to
stdout, progress goes to stderr.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from config import CONFIG  # noqa: E402
from losses import build_candidates, sampled_candidate_softmax  # noqa: E402
from model import build_model  # noqa: E402

GB = 1024.0 ** 3


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def hardware() -> dict:
    out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    lines = out.splitlines()

    def field(name: str) -> str:
        for line in lines:
            if line.startswith(name + ":"):
                return line.split(":", 1)[1].strip()
        return ""

    model_name = field("Model name")
    logical = int(field("CPU(s)") or 1)
    per_socket = int(field("Core(s) per socket") or 1)
    sockets = int(field("Socket(s)") or 1)
    flags_line = field("Flags")
    avx = sorted({f for f in flags_line.split() if f.startswith("avx") or f == "fma"})
    vm = psutil.virtual_memory()
    return {
        "cpu_model": model_name,
        "cpu_cores_physical": per_socket * sockets,
        "cpu_cores_logical": logical,
        "cpu_avx_support": avx,
        "ram_total_gb": round(vm.total / GB, 2),
        "ram_available_gb_at_start": round(vm.available / GB, 2),
        "os_release": platform.platform(),
    }


def run_mode(name: str, batch_size: int, seq_len: int, steps: int,
             warmup: int, counts: np.ndarray) -> dict:
    log(f"[{name}] batch={batch_size} seq={seq_len} steps={steps} warmup={warmup}")
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    model = build_model().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    psutil.cpu_percent(interval=None)  # prime the CPU meter

    rss_samples: list[float] = []
    cpu_samples: list[float] = []
    measured_wall = 0.0

    for step in range(warmup + steps):
        is_warmup = step < warmup
        t_step = time.perf_counter()
        for _ in range(batch_size):
            # Uniform random ids: throughput measurement, not learning.
            ids = rng.integers(0, CONFIG.vocab_size, size=seq_len, dtype=np.int64)
            x = torch.from_numpy(ids).unsqueeze(0)
            targets = x[:, 1:]
            hidden = model(x[:, :-1], return_hidden=True).unsqueeze(0)
            cand = build_candidates(targets, counts, rng=rng)
            loss = sampled_candidate_softmax(
                hidden, model.tok_embeddings.weight, targets, cand
            ) / batch_size
            loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step_wall = time.perf_counter() - t_step

        rss_samples.append(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))
        cpu_samples.append(psutil.cpu_percent(interval=None))
        if not is_warmup:
            measured_wall += step_wall
        if step % 10 == 0 or step == warmup + steps - 1:
            log(f"[{name}] step {step + 1}/{warmup + steps} "
                f"{'warmup' if is_warmup else 'measured'}")

    tokens = batch_size * seq_len * steps
    result = {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "tokens_measured": tokens,
        "wall_seconds": round(measured_wall, 3),
        "tokens_per_second": round(tokens / max(measured_wall, 1e-9), 2),
        "peak_rss_mb": round(max(rss_samples), 2),
        "avg_cpu_percent": round(float(np.mean(cpu_samples[warmup:] or cpu_samples)), 2),
    }

    del model, optimizer, loss, hidden, cand, x, ids, targets
    gc.collect()
    log(f"[{name}] {result['tokens_per_second']} tok/s, "
        f"peak RSS {result['peak_rss_mb']} MB")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage1", "stage2", "both"], default="both")
    ap.add_argument("--smoke", action="store_true", help="tiny 5-step validation run")
    ap.add_argument("--steps", type=int, default=None,
                    help="measured steps (overrides the mode default)")
    ap.add_argument("--warmup", type=int, default=None,
                    help="warmup steps (overrides the mode default)")
    ap.add_argument("--seq1", type=int, default=2048,
                    help="Stage-1 sequence length (default 2048)")
    args = ap.parse_args()

    counts = np.ones(CONFIG.vocab_size, dtype=np.int64)
    result: dict = {"hardware": hardware()}

    if args.mode in ("stage1", "both"):
        steps = 5 if args.smoke else 200
        warmup = 0 if args.smoke else 5
        if args.steps is not None:
            steps = args.steps
        if args.warmup is not None:
            warmup = args.warmup
        result["stage1"] = run_mode("stage1", 4, args.seq1, steps, warmup, counts)
    if args.mode in ("stage2", "both"):
        steps = 5 if args.smoke else 50
        warmup = 0 if args.smoke else 5
        if args.steps is not None:
            steps = args.steps
        if args.warmup is not None:
            warmup = args.warmup
        result["stage2"] = run_mode("stage2", 1, 4096, steps, warmup, counts)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
