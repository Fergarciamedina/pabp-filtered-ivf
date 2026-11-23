"""Record the source files that determine an experiment run."""
import hashlib
from pathlib import Path


def source_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    files = ('src/pabp/search.py', 'src/pabp/ivf.py', 'src/pabp/categorical_blocks.py',
             'src/pabp/baselines/exact_prefilter.py', 'src/pabp/baselines/ivf_postfilter.py',
             'src/pabp/baselines/faiss_bitmap.py', 'research/summarize.py', 'research/prepare_hdf5.py',
             'research/prepare_datasets.py', 'research/benchmark_cases.py', 'research/experiment_suite.py',
             'research/provenance.py', 'research/runtime_resources.py', 'research/run_scalability.py',
             'research/scalability_inputs.py', 'research/requirements.txt')
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
