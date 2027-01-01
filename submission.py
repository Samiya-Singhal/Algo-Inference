"""Judge adapter for the pinned T4 environment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def make_engine(context, variant):
    from exact_engine import ExactHeadEngine, ExactMLPEngine
    if variant == "optimized":
        return ExactHeadEngine(context)
    if variant == "ablation":
        # Same scheduling, prefix caches, grouped transformer and exact MLP;
        # only the decode head changes to standard batching + margin fallback.
        return ExactMLPEngine(context)
    raise ValueError(f"Unsupported variant: {variant}")
