"""Practice driver: warmup, replay, metrics, correctness check, results/practice.json writer.

  python driver.py --inputs /content/public-inputs.json --out results/practice.json
"""
import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DEADLINE_S = 90.0


def load_context():
    import torch
    from types import SimpleNamespace
    from transformers import AutoTokenizer, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    return SimpleNamespace(target=model, device="cuda", eos_id=int(tok.eos_token_id), max_active=8)


def make_engine(variant, ctx):
    if variant == "baseline":
        from baseline import BaselineEngine
        return BaselineEngine(ctx)
    import submission
    return submission.make_engine(ctx, variant)


def replay(engine, requests, pressure):
    """Run one timed replay. Returns (token_ids, scheduled_arrival_ms, commit_ms) keyed by request id."""
    budget = {r["request_id"]: int(r["output_tokens"]) for r in requests}
    steady = {r["request_id"] for r in requests if pressure and r.get("steady")}
    tokens = {rid: [] for rid in budget}
    commits = {rid: [] for rid in budget}
    sched, pending, held = {}, [], []
    for i, r in enumerate(requests):
        if pressure and not r.get("steady"):
            held.append((i, r))                      # released after the trigger
        else:
            pending.append((float(r["arrival_ms"]), i, r))
            sched[r["request_id"]] = float(r["arrival_ms"])
    state = {"trigger": None, "calls": {}}
    t0 = time.monotonic()
    ms = lambda: (time.monotonic() - t0) * 1000.0

    def emit(rid, tok):
        t = ms()
        if type(tok) is not int:
            raise TypeError("token id must be a Python int")
        if rid not in released_ids or rid not in budget or len(tokens[rid]) >= budget[rid]:
            raise RuntimeError(f"unexpected commit for {rid}")
        state["calls"][rid] = state["calls"].get(rid, 0) + 1
        if state["calls"][rid] > 8:
            raise RuntimeError(f"more than 8 commits for {rid} in one step")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if state["trigger"] is None and rid in steady and len(tokens[rid]) == 4:
            state["trigger"] = t

    released = 0
    released_ids = set()
    while True:
        if state["trigger"] is not None and held:
            for i, r in held:
                a = state["trigger"] + float(r["arrival_ms"])
                pending.append((a, i, r))
                sched[r["request_id"]] = a
            held = []
        pending.sort(key=lambda x: (x[0], x[1]))
        now = ms()
        if now > DEADLINE_S * 1000:
            raise TimeoutError("replay exceeded 90 s")
        due = []
        while pending and pending[0][0] <= now:
            due.append(pending.pop(0)[2])
        outstanding = released + len(due) - sum(len(tokens[k]) == budget[k] for k in budget)
        if not due and outstanding == 0:
            if pending:
                time.sleep(max(0.0, (pending[0][0] - now - 1.0) / 1000.0))
                continue
            if held:
                raise RuntimeError("pressure trigger never fired")
            break
        released += len(due)
        released_ids.update(r["request_id"] for r in due)
        state["calls"].clear()
        arrivals = [dict(request_id=r["request_id"], arrival_ms=sched[r["request_id"]],
                         prompt_ids=r["prompt_ids"], output_tokens=r["output_tokens"]) for r in due]
        engine.step(arrivals, emit)
        if ms() > DEADLINE_S * 1000:
            raise TimeoutError("replay exceeded 90 s")
        if all(len(tokens[k]) == budget[k] for k in budget) and not pending and not held:
            break
    return tokens, sched, commits


def nr_p95(vals):
    s = sorted(vals)
    return s[math.ceil(0.95 * len(s)) - 1]


def metrics(trial, requests, pressure):
    sched, commits = trial["scheduled_arrival_ms"], trial["commit_ms"]
    ttft = [commits[r][0] - sched[r] for r in commits]
    out = {"makespan_ms": max(c[-1] for c in commits.values()) - min(sched.values()),
           "p95_ttft_ms": nr_p95(ttft)}
    if pressure:
        maxima = []
        for r in requests:
            if r.get("steady"):
                c = commits[r["request_id"]]
                maxima.append(max(b - a for a, b in zip(c, c[1:])))
        out["p95_worst_gap_ms"] = nr_p95(maxima)
    return out


def warmup(ctx, variant):
    reqs = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
            dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
    engine = make_engine(variant, ctx)
    replay(engine, reqs, False)
    del engine
    import torch
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def main():
    import torch
    import transformers
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Use exactly one CUDA GPU")
    if "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Use the required NVIDIA T4")
    if torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise RuntimeError("Install the pinned participant-kit environment first")
    if args.variants.split(",")[0] != "baseline":
        raise ValueError("Baseline must run first")
    inputs = json.loads(Path(args.inputs).read_text())
    ctx = load_context()
    result = {"environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                              "transformers": transformers.__version__,
                              "target_revision": TARGET_REVISION},
              "workloads": {}}
    summary = {}
    for wl, pressure in (("burst", False), ("pressure", True)):
        reqs = inputs[wl]
        result["workloads"][wl], summary[wl] = {}, {}
        reference = None
        for variant in args.variants.split(","):
            warmup(ctx, variant)
            trials, rows = [], []
            for _ in range(args.trials):
                gc.collect()
                torch.cuda.empty_cache()
                engine = make_engine(variant, ctx)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tokens, sched, commits = replay(engine, reqs, pressure)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2**20
                trial = {"peak_allocated_mib": peak, "token_ids": tokens,
                         "scheduled_arrival_ms": sched, "commit_ms": commits}
                if reference is None:
                    reference = tokens                 # first baseline trial = reference
                exact = sum(tokens[k] == reference[k] for k in reference) / len(reference)
                rows.append({**metrics(trial, reqs, pressure), "exact": exact, "peak_mib": peak})
                stats = dict(getattr(engine, "stats", {}))
                trial["stats"] = stats
                trial["exact_request_fraction"] = exact
                trials.append(trial)
                del engine
                gc.collect()
                torch.cuda.empty_cache()
            result["workloads"][wl][variant] = {"trials": trials}
            summary[wl][variant] = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
            summary[wl][variant]["min_exact"] = min(r["exact"] for r in rows)
            summary[wl][variant]["stats"] = stats
            print(wl, variant, {k: (round(v, 2) if not isinstance(v, dict) else v)
                                for k, v in summary[wl][variant].items()}, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    (out.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)
    if any(v["min_exact"] != 1.0 for w in summary.values() for v in w.values()):
        raise SystemExit("Correctness failure; inspect raw JSON before interpreting timing")


if __name__ == "__main__":
    main()
