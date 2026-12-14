"""Synthetic 4K recall corpus: NIAH, multi-hop, variable tracking, short CoT.

Uses a compact id space (262..261+len(VOCAB)) so the generated .shard files
can be decoded by the C++ trie tokenizer after building a matching wordlist.
"""
from __future__ import annotations

import argparse
import struct
from typing import Dict, List

import numpy as np

# First 262 ids are specials + raw byte fallback tokens (BINARY_FORMAT.md 4A).
WORDS: List[str] = [
    "the", "and", "of", "to", "a", "in", "is", "it", "that", "for", "as", "with",
    "was", "on", "be", "by", "this", "are", "or", "from", "at", "an", "which", "but",
    "have", "had", "has", "not", "what", "all", "were", "we", "when", "your", "can",
    "said", "there", "use", "an", "each", "which", "she", "do", "how", "their",
    "if", "will", "up", "other", "about", "out", "many", "then", "them", "these",
    "so", "some", "her", "would", "make", "like", "into", "him", "time", "has",
    "look", "two", "more", "write", "go", "see", "number", "no", "way", "could",
    "people", "my", "than", "first", "water", "been", "call", "who", "oil", "its",
    "now", "find", "long", "down", "day", "did", "get", "come", "made", "may",
    "part", "over", "new", "sound", "take", "only", "little", "work", "know", "place",
    "year", "live", "me", "back", "give", "most", "very", "after", "thing", "our",
    "just", "name", "good", "sentence", "man", "think", "say", "great", "where",
    "help", "through", "much", "before", "line", "right", "too", "mean", "old",
    "any", "same", "tell", "boy", "follow", "came", "want", "show", "also", "around",
    # key / value / variable vocabulary used by the recall generators
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "key", "value", "query", "answer", "step", "found", "pointer",
    "variable", "equals", "assign", "overwrite", "recall", "needle", "fact", "hop",
]
# de-duplicate while preserving order
WORDS = list(dict.fromkeys(WORDS))
WORD2ID: Dict[str, int] = {w: 262 + i for i, w in enumerate(WORDS)}


def _seq(words: List[str]) -> List[int]:
    return [WORD2ID[w] for w in words]


def _distractors(n: int, rng: np.random.Generator) -> List[int]:
    pool = WORD2ID
    ids = list(pool.values())
    return [int(x) for x in rng.choice(ids, size=n)]


def gen_niah(ctx: int, depth: float, n_needles: int, rng: np.random.Generator) -> dict:
    keys = rng.choice(range(262, 288), size=n_needles, replace=False)
    vals = rng.choice(range(288, 314), size=n_needles, replace=False)
    facts = []
    for k, v in zip(keys, vals):
        facts.append(_seq(["key"]) + [int(k), int(v)])
    target = int(vals[-1])
    body = _distractors(ctx, rng)
    insert = int(depth * len(body))
    for off, fact in enumerate(facts):
        at = min(len(body), insert + off * 3)
        body[at:at] = fact
    prompt = body[:ctx] + _seq(["query", "key"]) + [int(keys[-1])]
    return {"tokens": prompt, "answer": target, "depth": depth, "kind": "niah"}


def gen_multihop(ctx: int, hops: int, rng: np.random.Generator) -> dict:
    chain = [int(x) for x in rng.choice(range(262, 314), size=hops + 1, replace=False)]
    prompt = _distractors(ctx, rng)
    positions = [int(ctx * f) for f in (0.08, 0.60, 0.87)]
    for i in range(hops):
        fact = _seq(["fact"]) + [chain[i], chain[i + 1]]
        at = min(len(prompt), positions[i] if i < len(positions) else int(ctx * 0.9))
        prompt[at:at] = fact
    prompt = prompt[:ctx] + _seq(["query", "fact"]) + [chain[0]]
    return {"tokens": prompt, "answer": chain[-1], "depth": 1.0, "kind": f"{hops}hop"}


def gen_variable_tracking(ctx: int, rng: np.random.Generator) -> dict:
    names = [int(x) for x in rng.choice(range(262, 288), size=4, replace=False)]
    values = [int(x) for x in rng.choice(range(288, 314), size=4, replace=False)]
    prompt = _distractors(ctx, rng)
    for i, (nm, val) in enumerate(zip(names, values)):
        at = min(len(prompt), int(ctx * (0.1 + 0.15 * i)))
        prompt[at:at] = _seq(["variable"]) + [nm] + _seq(["equals"]) + [val]
        # An overwrite of the first variable, which must win over the stale one.
        if i == 2:
            prompt[at:at] = _seq(["overwrite"]) + [nm] + _seq(["equals"]) + [values[-1]]
    prompt = prompt[:ctx] + _seq(["query", "variable"]) + [names[0]]
    return {"tokens": prompt, "answer": values[-1], "depth": 1.0, "kind": "vartrack"}


def gen_short_cot(ctx: int, rng: np.random.Generator) -> dict:
    a, b, c = [int(x) for x in rng.choice(range(262, 314), size=3, replace=False)]
    prompt = _seq(["fact"]) + [a, b] + _seq(["fact"]) + [b, c]
    prompt += _distractors(max(0, ctx - len(prompt) - 20), rng)
    prompt += _seq(["query", "fact"]) + [a] + _seq(["step", "found"]) + [b]
    return {"tokens": prompt[:ctx], "answer": c, "depth": 1.0, "kind": "cot"}


def build_dataset(kind: str, n: int, ctx: int, seed: int = 0) -> List[dict]:
    rng = np.random.default_rng(seed)
    out = []
    depths = [0.0, 0.25, 0.5, 0.75, 1.0]
    for i in range(n):
        if kind == "niah":
            out.append(gen_niah(ctx, depths[i % len(depths)], 1 + i % 5, rng))
        elif kind in ("2hop", "3hop"):
            out.append(gen_multihop(ctx, 2 if kind == "2hop" else 3, rng))
        elif kind == "vartrack":
            out.append(gen_variable_tracking(ctx, rng))
        else:
            out.append(gen_short_cot(ctx, rng))
    return out


def write_shard(path: str, samples: List[dict], eos: int = 2) -> None:
    tokens = []
    for s in samples:
        tokens.extend(s["tokens"])
        tokens.append(eos)
    header = bytearray(64)
    header[:4] = b"SHRD"
    struct.pack_into("<I", header, 4, 1)
    struct.pack_into("<I", header, 8, 4096)
    struct.pack_into("<I", header, 12, eos)
    struct.pack_into("<Q", header, 16, len(tokens))
    struct.pack_into("<Q", header, 24, len(samples))
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<%dH" % len(tokens), *tokens))


def write_wordlist(path: str) -> None:
    with open(path, "w") as f:
        f.write("\n".join(WORDS) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train.shard")
    ap.add_argument("--wordlist", default=None)
    ap.add_argument("--kind", default="niah",
                    choices=["niah", "2hop", "3hop", "vartrack", "short"])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.wordlist:
        write_wordlist(args.wordlist)
    if args.out:
        data = build_dataset(args.kind, args.samples, args.ctx, args.seed)
        write_shard(args.out, data)
        print(f"wrote {args.out}: {args.samples} samples, ctx {args.ctx}")
