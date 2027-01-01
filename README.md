# Drafts on Two Clocks — Exact Head

Standalone integration of the Kaggle notebook's Exact MLP V2 and Exact Head V3 decode path.
The standalone code passed a clean Colab T4 smoke test and three public practice trials per variant on both workloads. The official Qwen canary also passed on Colab and Kaggle, and the additional Colab stress test passed. Private judge results remain unknown.

## Environment

One NVIDIA T4 on **Google Colab**, Python environment installed with the organizer kit's
`benchmark/setup_t4.py` (PyTorch 2.12.0+cu126, Transformers 5.15.1).
Target: Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323, FP16 SDPA.
A working CUDA compiler (nvcc), C++ compiler and ninja are needed for the two torch extensions.
Run the kit setup and restart if instructed. Prepare the public inputs using the kit's
`benchmark/prepare_inputs.py --out /content/public-inputs.json`.
No model downloads or compilation occur during `step`; the driver loads weights and the
factory compiles/captures before the replay clock starts.

## Reproduce official-format practice measurements

From this repository directory, in the pinned Colab T4 environment, install the recorded additional build dependency before running the practice command:

```bash
python -m pip install -r requirements.txt
```

Then run:

```bash
python driver.py --inputs /content/public-inputs.json --out results/practice.json --trials 3
```

A separate process prevents the notebook's packed weights and graphs from contaminating memory readings.
The driver records every token ID, scheduled arrival and actual callback timestamp, peak allocated GPU MiB,
and internal counters. The official fixed warmup is used before each workload/variant, and every timed
trial constructs fresh engine state. The driver compares every run with the first baseline run,
writes raw JSON and summary, and exits nonzero on mismatch. The judge additionally checks an
independent oracle and uses worker IPC timestamps; these local measurements do not predict hidden scores.

Quick integration test before the full command:

```bash
python tests/smoke.py --inputs /content/public-inputs.json
```

Optional broader stress: `python tests/stress.py --inputs /content/public-inputs.json --seeds 5`.
Do not commit a practice run with correctness failures as final evidence.

## Source layout and ablation

- `submission.py`: factory with `optimized` = ExactHeadEngine; `ablation` = ExactMLPEngine.
- `baseline.py`: target-only sequential reference.
- `engine.py`, `final_engine.py`: existing slot-based and partial CUDA graph classes.
- `exact_engine.py`: prefix cache, grouped decode, remainder handling, exact MLP and exact head integration.
- `cuda_kernels.py`, `kernels/`: lazy CUDA compilation and the MLP V2/LM Head V3 source.
- `driver.py`: practice replay, warmup and raw JSON writer.
- `results/practice.json`: actual Colab T4 raw replay records (18 trials).
- `results/summary.json`: corresponding practice summary.
- `results/kaggle_exploratory/`: prior Kaggle summaries, not the required Colab raw replay.

The ablation leaves the scheduler, prefill, KV caches and exact MLP unchanged, replacing the
custom decode head with the notebook's ordinary batched projection and a 0.2 gap fallback.
That empirical fallback is not a mathematical guarantee. The optimized uses the tested V3
decode-head kernel without that heuristic. Prefill uses the original reference-length paths.
The packed head is created per optimized engine outside measurement; the baseline/ablation
do not hold the packed head. Compiled extensions alone are retained in process-level caches.

The CUDA reductions replicate the observed floating-point summation order for the pinned
T4 execution path; sample bitwise tests are not a universal proof. No alternate GPU, precision,
or checkpoint is supported by this candidate. Private-suite correctness is not yet known.

## Additional validation

- Official Qwen canary: baseline, optimized and ablation matched all four reference token IDs on both Colab and Kaggle. Saved records: [Colab](results/validation/official_canary_colab.json) and [Kaggle](results/validation/official_canary_kaggle.json).
- Colab stress test: seeds 0–4, 36/36 exact requests for each of optimized and ablation, compared with the sequential baseline. The [raw log](results/validation/colab_stress_results.txt) includes graph capture and per-seed correctness. This test uses the non-pressure replay path.
- These supplemental tests are separate from the original public practice measurements and do not establish correctness on all unseen workloads.

## Provenance

Extracted from uploaded notebook advanced-inference-research (3).ipynb (physical cells
37, 39, 62, 64, 71, 72, 84, 100, 104, 115, 144, 147, 166, 175, 176, 179, 180, 182),
plus the uploaded repository sources. Packaging changes: lazy compilation, engine-owned
packed weights, adapter mapping, runner cleanup/validation, and smoke tests.
AI-assisted code extraction and packaging should be disclosed in the individual report.

The submitted practice data are the actual Colab output, preserved without modification. The accompanying individual report documents the design, measurements, analysis and AI assistance.
