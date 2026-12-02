"""Record the source files that determine an experiment run."""
import hashlib
from pathlib import Path


def source_fingerprint() -> str:
    root = Path(__file__).resolve().parents[2]
    files = ('src/04_pabp/pabp/search.py', 'src/04_pabp/pabp/ivf.py', 'src/04_pabp/pabp/categorical_blocks.py',
             'src/01_exact_prefilter/exact_prefilter/__init__.py', 'src/02_ivf_postfilter/ivf_postfilter/__init__.py',
             'src/03_faiss_bitmap/faiss_bitmap/__init__.py', 'src/00_knn_reference/knn/__init__.py',
             'research/05_comparison/metrics/core.py',
             'research/05_comparison/summarize.py', 'research/05_comparison/prepare_hdf5.py',
             'research/05_comparison/prepare_datasets.py', 'research/05_comparison/benchmark_cases.py', 'research/05_comparison/experiment_suite.py',
             'research/05_comparison/provenance.py', 'research/05_comparison/runtime_resources.py', 'research/05_comparison/run_scalability.py',
             'research/05_comparison/scalability_inputs.py', 'research/05_comparison/requirements.txt')
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
