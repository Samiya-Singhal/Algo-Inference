"""Clean-process adapter smoke: independent alone-vs-cohort oracle, then two variants."""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driver import load_context, make_engine, replay

def cleanup(torch):
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

def run(ctx, variant, reqs, pressure):
    import torch
    eng = make_engine(variant, ctx)
    tokens, sched, commits = replay(eng, reqs, pressure)
    stats = dict(getattr(eng, "stats", {}))
    del eng
    cleanup(torch)
    return tokens, stats

def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.inputs).read_text())
    pool = [x for r in data["burst"] for x in r["prompt_ids"]]
    ctx = load_context()
    for pressure in (False, True):
        lengths = [1, 129, 255, 129] if not pressure else [128] * 4 + [257, 768]
        reqs = []
        for i, length in enumerate(lengths):
            steady = pressure and i < 4
            reqs.append(dict(request_id=f"smoke{i}", prompt_ids=pool[:length],
                             arrival_ms=0 if steady or not pressure else 40*(i-4),
                             output_tokens=12 if steady else 4, steady=steady))
        alone = {}
        for r in reqs:
            q = dict(r, arrival_ms=0, steady=False)
            t, _ = run(ctx, "baseline", [q], False)
            alone.update(t)
        for variant in ("baseline", "optimized", "ablation"):
            tokens, stats = run(ctx, variant, reqs, pressure)
            if tokens != alone:
                for rid, expected in alone.items():
                    got = tokens.get(rid, [])
                    if got != expected:
                        print("Mismatch", rid, "expected", expected, "actual", got)
                raise AssertionError(f"{variant} differs from individual reference")
            print("pressure" if pressure else "burst", variant,
                  f"{len(reqs)}/{len(reqs)} exact", stats, flush=True)
    print("SMOKE PASSED", flush=True)

if __name__ == "__main__":
    main()
