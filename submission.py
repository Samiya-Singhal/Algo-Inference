"""Judge adapter. optimized = batched decode; ablation = same engine with batching disabled."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_engine(context, variant):
    from engine import OptimizedEngine
    if variant == "optimized":
        return OptimizedEngine(context, batched=True)
    if variant == "ablation":
        return OptimizedEngine(context, batched=False)
    raise ValueError(variant)
