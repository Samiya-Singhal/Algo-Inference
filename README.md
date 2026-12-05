# Drafts on Two Clocks: batched-decode inference engine

Mechanism: all decoding streams share ONE forward pass (batched decode) over preallocated per-request KV
slots. `ablation` runs the same engine with batching off (one forward per decoding request).

## Files
- `submission.py`: judge adapter, `make_engine(context, variant)` for `optimized` / `ablation`
- `engine.py`: the engine (KV slots, batched decode, chunked prefill, HF-matching attention calls)
- `baseline.py`: target-only baseline from the brief
- `driver.py`: practice driver (warmup, replay, metrics, exactness check, writes results)
- `tests/stress.py`: random edge-case traces compared token-by-token against the baseline
- `results/practice.json`: raw output of the practice command

## Reproduce (Colab T4)
1. Runtime -> Change runtime type -> T4 GPU. Upload the participant kit and run its setup
   (`benchmark/setup_t4.py`, then `benchmark/prepare_inputs.py --out /content/public-inputs.json`).
2. From this repo's root:

```
python driver.py --inputs /content/public-inputs.json --out results/practice.json --trials 3
```

Optional correctness stress test:

```
python tests/stress.py --inputs /content/public-inputs.json --seeds 12
```
