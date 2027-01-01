"""Lazy compilation; only compiled code is retained between replay factories."""
from functools import lru_cache
from pathlib import Path

_KERNEL_DIR = Path(__file__).resolve().parent / "kernels"

def _load(stem, name, entry, flags):
    from torch.utils.cpp_extension import load_inline
    return load_inline(
        name=name,
        cpp_sources=(_KERNEL_DIR / (stem + ".cpp")).read_text(),
        cuda_sources=(_KERNEL_DIR / (stem + ".cu")).read_text(),
        functions=[entry],
        extra_cflags=["-O3"],
        extra_cuda_cflags=flags,
        with_cuda=True,
        verbose=False,
    )

@lru_cache(maxsize=1)
def load_mlp():
    return _load("mlp", "exact_projection_v2", "exact_projection_v2", ["-O3"])

@lru_cache(maxsize=1)
def load_head():
    return _load("head", "exact_lm_head_v3", "exact_head_forward", ["-O3", "--fmad=false"])
