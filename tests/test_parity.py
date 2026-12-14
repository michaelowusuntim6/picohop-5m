"""Numerical parity gate: PyTorch vs C++ at 4,096 tokens.

FP16 KV mode: max_abs_diff < 1e-4. FP8 KV mode: max_abs_diff < 0.01.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from export_weights import export_weights, read_model_bin  # noqa: E402
from model import build_model                    # noqa: E402

T = int(os.environ.get("PARITY_SEQ_LEN", "4096"))
TMP = os.environ.get("PARITY_TMP", "/tmp/opencode")
MODEL_BIN = os.path.join(TMP, "temp_model.bin")
LOGITS_BIN = os.path.join(TMP, "parity_logits.bin")
INFER = os.path.join(ROOT, "bin", "infer")


def main() -> int:
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    model = build_model(std=0.02).eval()
    assert model.count_parameters() == 4_954_240
    tokens = torch.from_numpy(rng.integers(0, 4096, size=T, dtype=np.int64))
    ids_csv = ",".join(str(int(v)) for v in tokens.tolist())

    failures = 0
    for name, fp8, threshold in [("FP16 KV", False, 1e-4), ("FP8 KV", True, 0.01)]:
        size = export_weights(model, MODEL_BIN, dtype=1, use_fp8_kv=fp8)

        # Milestone 6: verify CSA2 / FP8 flags in the 256-byte model.bin header.
        with open(MODEL_BIN, "rb") as f:
            hdr = f.read(256)
        h = lambda off: struct.unpack_from("<I", hdr, off)[0]
        flags_ok = (h(0x00) == 0x354D4C53 and h(0x04) == 1 and h(0x40) == 1
                    and h(0x44) == int(fp8) and h(0x48) == 0
                    and h(0x38) == 0x00CCCCCC
                    and struct.unpack_from("<Q", hdr, 0x50)[0] == 4_954_240)
        print(f"[{'PASS' if flags_ok else 'FAIL'}] {name}: model.bin header "
              f"use_csa2={h(0x40)} use_fp8_kv={h(0x44)} "
              f"global_mask=0x{h(0x38):08X} params=4,954,240")
        if not flags_ok:
            failures += 1

        # Both implementations must operate on the exact weights stored in
        # model.bin (FP16-rounded), otherwise the comparison is meaningless.
        model.load_state_dict(read_model_bin(MODEL_BIN, model.state_dict()))
        with torch.no_grad():
            py = model(tokens, use_fp8_kv=fp8).cpu().numpy().astype(np.float32)

        cmd = [INFER, MODEL_BIN, "-", "", "--ids", ids_csv, "--logits", LOGITS_BIN]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        cpp = np.fromfile(LOGITS_BIN, dtype="<f4")
        if cpp.size != py.size:
            print(f"[FAIL] {name}: logit size mismatch {cpp.size} vs {py.size}")
            failures += 1
            continue

        diff = float(np.max(np.abs(py - cpp)))
        ok = diff < threshold
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_abs_diff = {diff:.3e} "
              f"(threshold {threshold:.0e}, model.bin {size:,} bytes)")
        if not ok:
            failures += 1
            idx = int(np.argmax(np.abs(py - cpp)))
            print(f"       worst index {idx}: torch {py[idx]:.6f} vs cpp {cpp[idx]:.6f}")

    print("ALL TESTS PASSED" if failures == 0 else f"{failures} TEST(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
