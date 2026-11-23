"""Build one temporary array per family and identify its reproducible prefixes."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import numpy as np

from prepare_datasets import (COHERE_ROOT, COHERE_SHARD_BYTES, DIMENSIONS,
                              HDF5_SOURCE_BYTES, SOURCE_URLS, download_source,
                              prepare_dataset)
from pabp.search import metadata_filename
from runtime_resources import require_disk

SOURCE_ROWS = {'sift_128': 1_000_000, 'gist_960': 1_000_000, 'deep_96': 9_990_000,
               'glove_100': 1_183_514, 'cohere_wikipedia': 600_000}


def source_assets(dataset: str, count: int) -> dict:
    if dataset in SOURCE_URLS:
        url = SOURCE_URLS[dataset]
        return {url.rsplit('/', 1)[1]: (url, HDF5_SOURCE_BYTES[dataset])}
    if dataset != 'cohere_wikipedia' or not 0 < count <= SOURCE_ROWS[dataset]:
        raise ValueError(f'Unsupported dataset or prefix size: {dataset}, {count}')
    # The first six pinned shards have 100,000 base rows each. Shard 0006 supplies queries.
    shard_ids = [*range((count + 99_999) // 100_000), 6]
    return {f'{shard:04d}.parquet': (f'{COHERE_ROOT}/{shard:04d}.parquet', COHERE_SHARD_BYTES[shard])
            for shard in shard_ids}


def source_folder(root: Path, dataset: str, assets: dict) -> Path:
    family = root / dataset
    nested = family / 'source'
    if nested.is_dir() or not any((family / name).exists() for name in assets):
        return nested
    return family  # Compatibility with the original Drive source layout.


def ensure_sources(root: Path, dataset: str, count: int, download: bool, reserve: int) -> Path:
    assets = source_assets(dataset, count)
    folder = source_folder(root, dataset, assets)
    for filename, (url, size) in assets.items():
        target = folder / filename
        if target.is_file():
            if target.stat().st_size != size:
                raise ValueError(f'Unexpected source size: {target}')
            continue
        if not download:
            raise FileNotFoundError(f'Missing source {target}. Place the original file there or use --download.')
        folder.mkdir(parents=True, exist_ok=True)
        require_disk(folder, size + reserve)
        # A separate directory makes the retained source visible only after a complete download.
        with tempfile.TemporaryDirectory(prefix='.pabp-download-', dir=folder) as transfer:
            temporary = Path(transfer) / filename
            print(f'Downloading {dataset}/{filename} once to the source store', flush=True)
            download_source(url, temporary, size)
            temporary.replace(target)
    return folder


def stage_arrays(dataset: str, count: int, queries: int, sources: Path, stage: Path) -> Path:
    destination = stage / 'vectors'
    prepare_dataset(dataset, count, queries, sources, destination)
    return destination


def load_mask(folder: Path, count: int, distribution: str, selectivity: float,
              seed: int, prefix_sha: str) -> tuple[np.ndarray, Path]:
    path = folder / metadata_filename(distribution, selectivity, seed, prefix_sha)
    labels = np.load(path, allow_pickle=False)
    if labels.dtype != np.bool_ or labels.shape != (count,) or int(labels.sum()) != round(count * selectivity):
        raise ValueError(f'Invalid eligibility mask: {path}')
    return labels, path


def prefix_checksums(base: np.ndarray, counts: list[int]) -> dict:
    """Hash row-major float32 bytes once, so a prefix has the same identity in any campaign."""
    digest = hashlib.sha256()
    previous = 0
    hashes = {}
    for count in sorted(set(counts)):
        if not previous < count <= len(base):
            raise ValueError('Prefix is outside the staged base array')
        for start in range(previous, count, 4096):
            block = np.ascontiguousarray(base[start:min(start + 4096, count)], dtype='<f4')
            digest.update(memoryview(block).cast('B'))
        hashes[count] = digest.hexdigest()
        previous = count
    return hashes


def metadata_scores(base: np.ndarray, distributions: set[str], seed: int) -> dict:
    """Assign a stable ranking score to each ID before evaluating different prefixes."""
    scores = {}
    if 'random' in distributions:
        scores['random'] = np.random.default_rng(seed).random(len(base))
    if 'correlated' in distributions:
        direction = np.random.default_rng(seed).standard_normal(base.shape[1]).astype(np.float32)
        direction /= np.linalg.norm(direction)
        projections = np.empty(len(base), dtype=np.float32)
        for start in range(0, len(base), 4096):
            block = base[start:start + 4096]
            projections[start:start + len(block)] = np.einsum('ij,j->i', block, direction)
        scores['correlated'] = projections
    return scores


def save_prefix_masks(folder: Path, scores: dict, count: int, selectivities: set[float],
                      seed: int, prefix_sha: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for distribution, values in scores.items():
        masks = {value: folder / metadata_filename(distribution, value, seed, prefix_sha)
                 for value in selectivities}
        missing = [(value, path) for value, path in masks.items() if not path.exists()]
        if not missing:
            continue
        # Stable sorting resolves equal scores by source ID.
        ranked = np.argsort(values[:count], kind='stable')
        for value, path in missing:
            labels = ranked_mask(ranked, value)
            with tempfile.TemporaryDirectory(dir=folder) as work:
                output = Path(work) / path.name
                np.save(output, labels)
                output.replace(path)


def ranked_mask(ranked_ids: np.ndarray, selectivity: float) -> np.ndarray:
    labels = np.zeros(len(ranked_ids), dtype=np.bool_)
    labels[ranked_ids[:round(len(labels) * selectivity)]] = True
    return labels
