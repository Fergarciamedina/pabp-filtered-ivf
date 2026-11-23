"""Compatibility imports for existing search callers."""

from .baselines.exact_prefilter import exact_prefilter
from .baselines.faiss_bitmap import bitmap_selector, faiss_bitmap
from .baselines.ivf_postfilter import ivf_postfilter
from .ivf import SearchResult, _scores, _topk, build_ivf, list_ids


def metadata_filename(distribution: str, selectivity: float, seed: int, base_sha256: str) -> str:
    basis_points = round(selectivity * 10000)
    if abs(selectivity - basis_points / 10000) > 1e-12:
        raise ValueError("Selectivity must be a whole number of basis points")
    return f"{distribution}_s{basis_points:04d}bp_seed{seed}_base{base_sha256[:12]}.npy"
