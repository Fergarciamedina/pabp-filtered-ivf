"""Stage CPU workloads locally and checkpoint each completed scenario to Drive."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

from prepare_datasets import (DIMENSIONS, HDF5_SOURCE_BYTES, METRICS, SOURCE_URLS,
                              prepare_dataset, prepared_path)
from provenance import source_fingerprint
from run_benchmark import checked_run_id, load_workload, profile_counts
from run_suite import default_experiment
from runtime_resources import available_ram_bytes, require_disk, required_ram_bytes

ROOT = Path(__file__).resolve().parents[1]
GB = 10**9


def persist_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def choose_count(dataset: str, target: int, local: Path, reserve: int) -> int:
    dimension = DIMENSIONS[dataset]
    ram = available_ram_bytes()
    disk = shutil.disk_usage(local).free
    # Reserve enough space for a whole-file fallback plus output when required.
    source_bytes = HDF5_SOURCE_BYTES.get(dataset, 215_000_000)
    tiers = sorted({target, *(min(target, n) for n in (500_000, 200_000, 100_000))}, reverse=True)
    for count in tiers:
        if required_ram_bytes(count, dimension) <= ram and int(count * dimension * 4 * 1.1) + source_bytes + reserve <= disk:
            return count
    raise OSError(f"No supported workload fits for {dataset}: {ram / GB:.2f} GB available RAM, "
                  f"{disk / GB:.2f} GB free local disk")


def stage_dataset(dataset: str, profile: str, count: int, queries: int, data: Path,
                  drive: Path, results: Path, reserve: float) -> None:
    destination = prepared_path(data, dataset, profile)
    cached = drive / "datasets" / dataset / f"{count}-base-{queries}-queries"
    if cached.is_dir():
        require_disk(data, sum(p.stat().st_size for p in cached.iterdir()) + int(reserve * GB))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cached, destination)
        return

    source = drive / "sources" / dataset
    if source.is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        (destination.parent / "source").symlink_to(source.resolve(), target_is_directory=True)
    try:
        prepare_dataset(dataset, profile, count, queries, data, results, reserve, 100, 4)
    except OSError:
        if dataset not in SOURCE_URLS or destination.exists():
            raise
        # A range failure may have left an incomplete dataset inside this disposable staging area.
        partial = destination.with_name(destination.name + ".partial")
        if partial.is_dir():
            shutil.rmtree(partial)
        prepare_dataset(dataset, profile, count, queries, data, results, reserve, 100, 4, True)
    load_workload(destination, dataset, count, queries, METRICS[dataset])
    cached.parent.mkdir(parents=True, exist_ok=True)
    require_disk(cached.parent, sum(p.stat().st_size for p in destination.iterdir()) + GB)
    with tempfile.TemporaryDirectory(prefix=".publishing-", dir=cached.parent) as work:
        staging = Path(work) / "arrays"
        shutil.copytree(destination, staging)
        staging.rename(cached)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-dir", type=Path, required=True, help="Persistent campaign root")
    parser.add_argument("--local-dir", type=Path, required=True, help="Runtime-local staging root")
    parser.add_argument("--run-id", default="categorical_scale")
    parser.add_argument("--profile", choices=tuple(profile_counts()), default="scale")
    parser.add_argument("--dataset", nargs="+", choices=DIMENSIONS, default=list(DIMENSIONS))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scale_evaluation.json")
    parser.add_argument("--max-vectors", type=int, help="Optional explicit cap per dataset")
    parser.add_argument("--min-local-free-gb", type=float, default=2)
    args = parser.parse_args()
    if args.min_local_free_gb < 0:
        parser.error("--min-local-free-gb must be nonnegative")
    if args.max_vectors is not None and args.max_vectors < 128:
        parser.error("--max-vectors must be at least 128")
    checked_run_id(args.run_id)
    args.drive_dir = args.drive_dir.resolve()
    args.local_dir = args.local_dir.resolve()
    args.drive_dir.mkdir(parents=True, exist_ok=True)
    args.local_dir.mkdir(parents=True, exist_ok=True)
    if args.local_dir.is_relative_to(args.drive_dir):
        parser.error("Local staging must be outside the Drive campaign root")
    campaign = args.drive_dir / "campaigns" / args.run_id
    campaign.mkdir(parents=True, exist_ok=True)
    revision = os.environ.get("PABP_BUNDLED_REVISION")
    if revision is None:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("Expected a full source revision")
    specification = {
        "profile": args.profile, "datasets": list(dict.fromkeys(args.dataset)),
        "target_rows": {
            dataset: min(profile_counts()[args.profile][dataset], args.max_vectors or sys.maxsize)
            for dataset in args.dataset
        },
        "code_sha256": source_fingerprint(),
        "git_revision": revision,
        "config": {**default_experiment(), **json.loads(args.config.read_text())},
    }
    lock_path = args.local_dir / f".{args.run_id}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_campaign(args, campaign, specification)


def run_campaign(args, campaign: Path, specification: dict) -> None:
    manifest = campaign / "campaign.json"
    if manifest.is_file():
        state = json.loads(manifest.read_text())
        if state["specification"] != specification:
            raise ValueError("Campaign code, data selection, or configuration changed. Use a new run ID.")
    else:
        state = {"specification": specification, "workloads": {}}
        persist_json(manifest, state)
    config_path = campaign / "experiment.json"
    persist_json(config_path, specification["config"])
    session = uuid.uuid4().hex
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
           "PABP_RUNTIME_SESSION": session}
    results = campaign / "results"
    queries = specification["config"]["queries"]
    for dataset in specification["datasets"]:
        workload = state["workloads"].get(dataset)
        if workload and workload["status"] == "complete":
            print(f"{dataset}: completed; keeping saved scenarios", flush=True)
            continue
        if not workload:
            count = choose_count(dataset, specification["target_rows"][dataset], args.local_dir,
                                 int(args.min_local_free_gb * GB))
            workload = {"base_count": count, "status": "pending", "suite_id": dataset}
            state["workloads"][dataset] = workload
            persist_json(manifest, state)
        count = workload["base_count"]
        if required_ram_bytes(count, DIMENSIONS[dataset]) > available_ram_bytes():
            raise OSError(f"{dataset}: current runtime cannot resume the saved {count:,}-vector workload")
        print(f"{dataset}: {count:,} rows · {available_ram_bytes() / GB:.2f} GB RAM available", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"pabp-{dataset}-", dir=args.local_dir) as work:
            data = Path(work)
            stage_dataset(dataset, args.profile, count, queries, data, args.drive_dir, results, args.min_local_free_gb)
            masks = campaign / "predicates" / dataset
            masks.mkdir(parents=True, exist_ok=True)
            (data / dataset / "metadata").symlink_to(masks, target_is_directory=True)
            cmd = [sys.executable, str(ROOT / "scripts/run_benchmark.py"), "--suite", "--stage", "run",
                   "--profile", args.profile, "--dataset", dataset, "--pabp-variant", "categorical",
                   "--vector-limit", str(count), "--config", str(config_path), "--run-id", dataset,
                   "--data-dir", str(data), "--results-dir", str(results)]
            suite = results / "suites" / dataset
            if (suite / "plan.json").is_file():
                cmd.append("--resume")
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/analyze_results.py"),
                            "--suite", str(suite), "--data-dir", str(data), "--check-only"],
                           cwd=ROOT, env=env, check=True)
        workload["status"] = "complete"
        persist_json(manifest, state)

    destination = campaign / "measurements.csv"
    temporary = destination.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for dataset in specification["datasets"]:
            source = results / "suites" / dataset / "suite_summary.csv"
            with source.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator="\n")
                    writer.writeheader()
                writer.writerows(reader)
    temporary.replace(destination)
    print(f"All selected datasets complete: {destination}", flush=True)


if __name__ == "__main__":
    main()
