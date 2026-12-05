"""Judge adapter. optimized = batched decode; ablation = same engine with batching disabled."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_engine(context, variant):
    from engine import OptimizedEngine
    if variant == "optimized":
        return OptimizedEngine(context, batched=True, tie_margin=0.1)
    if variant == "unguarded":                 # experiment only: batching without the tie guard
        return OptimizedEngine(context, batched=True, tie_margin=-1.0)
    if variant == "ablation":
        return OptimizedEngine(context, batched=False)
    raise ValueError(variant)
