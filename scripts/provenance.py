"""Record the source files that determine an experiment run."""
import hashlib
from pathlib import Path


def source_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    files = ('src/pabp/search.py', 'src/pabp/categorical_blocks.py', 'scripts/summarize.py', 'scripts/prepare_hdf5.py',
             'scripts/prepare_datasets.py', 'scripts/benchmark_cases.py', 'scripts/experiment_suite.py',
             'scripts/provenance.py', 'scripts/runtime_resources.py', 'scripts/run_scalability.py',
             'scripts/scalability_inputs.py', 'requirements.txt')
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
