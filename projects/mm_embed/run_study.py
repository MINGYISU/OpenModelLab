#!/usr/bin/env python
"""Run the mm_embed experiment matrix (study.yaml): train -> eval for every run x seed, plus the
zero-shot baseline, scheduling one job per GPU, then build the report.

  python projects/mm_embed/run_study.py projects/mm_embed/study.yaml --dry-run
  python projects/mm_embed/run_study.py projects/mm_embed/study.yaml --gpus 0,1,2,3 --only base,pool_mean
  python projects/mm_embed/run_study.py projects/mm_embed/study.yaml --report-only

Finished work is skipped (run.json exists / result record exists), so an interrupted study resumes and
adding a run or seed only runs what is new. Each job's log is <output_root>/<run>_seed<k>/job.log.
Paths in study.yaml are relative to the repository root, where this script must be launched.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "._+-" else "_" for c in text)


def load_study(path: Path) -> dict:
    study = yaml.safe_load(path.read_text())
    names = [r["name"] for r in study["runs"]]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate run names: {names}")
    if study.get("base_run") and study["base_run"] not in names:
        raise ValueError(f"base_run {study['base_run']!r} is not in runs")
    return study


def eval_dataset_name(data: str) -> str:
    """Mirror of the dataset name `finetune eval mm_retrieval` stores results under."""
    return slug(data.replace("hf:", "").replace(":", "-").replace("/", "_"))


def available(requirement: str | None) -> bool:
    return requirement is None or importlib.util.find_spec(requirement) is not None


def plan(study: dict, only: set[str] | None = None, exclude: set[str] | None = None) -> list[dict]:
    """Jobs in order: the zero-shot eval, then train+eval for each run and seed."""
    ev, dataset = study["eval"], eval_dataset_name(study["eval"]["data"])
    results = ROOT / study["results_dir"]
    jobs = []
    exclude = exclude or set()
    if study.get("zero_shot", True) and (not only or "zero-shot" in only) and "zero-shot" not in exclude:
        jobs.append({"name": "zero-shot", "steps": [("eval", [
            "eval", "mm_retrieval", "--model", ev["model"], "--data", ev["data"], "--batch-size", str(ev["batch_size"]),
            "--results", str(results), "--label", "zero-shot"])],
            "done": (results / dataset / "zero-shot__seedna.json").exists(), "log_dir": ROOT / study["output_root"]})
    for run in study["runs"]:
        if (only and run["name"] not in only) or run["name"] in exclude:
            continue
        if not available(run.get("requires")):
            print(f"skip {run['name']}: requires {run['requires']}, which is not installed", file=sys.stderr)
            continue
        for seed in run.get("seeds", study["seeds"]):
            name = f"{run['name']}_seed{seed}"
            out = ROOT / study["output_root"] / name
            train = ["train", str(HERE / run["config"]), "--set", f"run.name={name}", "--set", f"run.output_dir={out}",
                     "--set", f"run.seed={seed}"]
            if out.is_dir() and not (out / "run.json").exists():
                train += ["--set", "run.overwrite=true"]  # a crashed earlier attempt: start over
            evaluate = ["eval", "mm_retrieval", "--model", ev["model"], "--adapter", str(out), "--data", ev["data"],
                        "--batch-size", str(ev["batch_size"]), "--results", str(results), "--label", name]
            result_file = results / dataset / f"{slug(name)}__seed{seed}.json"
            jobs.append({"name": name, "steps": [("train", train, (out / "run.json").exists()),
                                                 ("eval", evaluate, result_file.exists())],
                         "done": (out / "run.json").exists() and result_file.exists(), "log_dir": out})
    return jobs


def run_job(job: dict, gpu: str, dry: bool) -> int:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "TOKENIZERS_PARALLELISM": "false"}
    if not dry:
        job["log_dir"].mkdir(parents=True, exist_ok=True)
    for step in job["steps"]:
        kind, args = step[0], step[1]
        if len(step) > 2 and step[2]:
            continue
        command = [sys.executable, "-m", "finetune.cli", *args]
        if dry:
            print(f"[gpu {gpu}] {' '.join(command)}")
            continue
        with open(job["log_dir"] / "job.log", "a") as log:
            log.write(f"\n=== {kind}: {' '.join(command)}\n")
            log.flush()
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if code != 0:
            print(f"FAILED {job['name']} ({kind}); see {job['log_dir'] / 'job.log'}", file=sys.stderr)
            return code
    return 0


def schedule(jobs: list[dict], gpus: list[str], dry: bool) -> dict:
    todo, pending = queue.Queue(), [j for j in jobs if not j["done"]]
    for job in pending:
        todo.put(job)
    print(f"{len(pending)} job(s) to run, {len(jobs) - len(pending)} already done, on GPUs {gpus}")
    failed, lock = [], threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            print(f"[gpu {gpu}] start {job['name']}", flush=True)
            code = run_job(job, gpu, dry)
            with lock:
                if code:
                    failed.append(job["name"])
            print(f"[gpu {gpu}] {'done' if not code else 'FAILED'} {job['name']}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return {"failed": failed}


def report(study: dict) -> None:
    command = [sys.executable, "-m", "finetune.cli", "mm-report", str(ROOT / study["results_dir"]),
               "--out", str(ROOT / study["report_dir"]), "--title", f"{study['name']}: image-text embeddings"]
    dataset = eval_dataset_name(study["eval"]["data"])
    base_done = list((ROOT / study["results_dir"] / dataset).glob(f"{slug(study.get('base_run') or '-')}_seed*.json"))
    if study.get("base_run") and base_done:  # ΔRSUM needs at least one finished base run
        command += ["--base", study["base_run"]]
    subprocess.check_call(command, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="comma-separated GPU ids; one job per GPU at a time")
    parser.add_argument("--only", help="comma-separated run names (and/or zero-shot)")
    parser.add_argument("--exclude", help="comma-separated run names to leave out (and/or zero-shot)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    study = load_study(Path(args.study))
    if not args.report_only:
        only = set(args.only.split(",")) if args.only else None
        exclude = set(args.exclude.split(",")) if args.exclude else None
        outcome = schedule(plan(study, only, exclude), args.gpus.split(","), args.dry_run)
        if outcome["failed"]:
            sys.exit(f"failed jobs: {outcome['failed']}")
    if not args.dry_run:
        report(study)


if __name__ == "__main__":
    main()
