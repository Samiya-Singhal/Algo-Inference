"""Random edge-case traces: compare optimized/ablation tokens against the baseline.

  python tests/stress.py --inputs /content/public-inputs.json --seeds 5
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driver import load_context, make_engine, replay  # noqa: E402

import os
MIN_LEN = int(os.environ.get('MIN_LEN', 1))
LENGTHS = [1, 2, 3, 127, 128, 129, 255, 256, 257, 511, 767, 768]


def gen_trace(rng, pool):
    n = rng.randint(1, 24)
    reqs, prev = [], None
    for i in range(n):
        if prev and rng.random() < 0.25:                   # repeated / shared-prefix / near-match prompt
            p = list(prev)
            if rng.random() < 0.5:
                p = p[:rng.randint(min(MIN_LEN, len(p)), len(p))] + pool[rng.randrange(len(pool)):][:rng.randint(0, 40)]
                p = p[:768] or [pool[0]]
        else:
            ln = rng.choice([l for l in LENGTHS if l >= MIN_LEN]) if rng.random() < 0.7 else rng.randint(MIN_LEN, 768)
            s = rng.randrange(len(pool))
            p = (pool[s:] + pool)[:ln]
        prev = p
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rng.choice([0, 0, rng.randint(0, 400)]),
                         prompt_ids=p, output_tokens=rng.choice([1, 2, rng.randint(1, 64)])))
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    data = json.loads(Path(args.inputs).read_text())
    pool = [t for r in data["burst"] for t in r["prompt_ids"]]
    ctx = load_context()
    bad = 0
    for seed in range(args.seeds):
        reqs = gen_trace(random.Random(seed), pool)
        ref, _, _ = replay(make_engine("baseline", ctx), reqs, False)
        for variant in ("optimized", "ablation"):
            tok, _, _ = replay(make_engine(variant, ctx), reqs, False)
            wrong = [k for k in ref if tok[k] != ref[k]]
            print(f"seed {seed} n={len(reqs)} {variant}: {len(ref) - len(wrong)}/{len(ref)} exact", flush=True)
            for k in wrong[:3]:
                i = next(j for j, (a, b) in enumerate(zip(ref[k], tok[k])) if a != b)
                plen = len(next(r for r in reqs if r["request_id"] == k)["prompt_ids"])
                print(f"   {k}: prompt_len={plen} first mismatch at output position {i}")
            bad += len(wrong)
    print("ALL EXACT" if bad == 0 else f"{bad} mismatching requests")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

