"""Ablation table for image-text embedding runs (`finetune mm-report`).

Joins each retrieval result record (task `mm_retrieval`) with the `run.json` of the run that produced
it. Runs that differ only by seed are grouped: recalls are shown as mean ± std over seeds. Rows
without a `run.json` (the zero-shot baseline) show "-" for the training columns.

Writes mm_report.md, mm_runs.csv (one line per run, every field), and mm_table.tex (booktabs).
"""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from finetune.eval.results import load_results
from finetune.training.run_log import read_run_record

RECALLS = ["i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10", "rsum"]
HEADERS = {"i2t_r1": "i2t R@1", "i2t_r5": "i2t R@5", "i2t_r10": "i2t R@10", "t2i_r1": "t2i R@1",
           "t2i_r5": "t2i R@5", "t2i_r10": "t2i R@10", "rsum": "RSUM"}
CONFIG_COLUMNS = ["model", "attn", "lora", "vision", "batch", "gradcache", "warmup", "steps", "lr", "pooling", "temp"]
SEED_SUFFIX = re.compile(r"[-_]?seed[-_]?\d+$")


def describe(run: dict | None) -> dict:
    """The config columns of one run, as display strings (all '-' when there is no run.json)."""
    if run is None:
        return {c: "-" for c in CONFIG_COLUMNS}
    cfg = run["config"]
    train, mm, lora, res = cfg["train"], cfg["mm_embed"], cfg["lora"], run["resolved"]
    warmup = f"{res['warmup_steps']} steps" if train["warmup_steps"] > 0 else f"{train['warmup_ratio']:.0%}"
    vision = "frozen" if mm["freeze_vision"] else "trained"
    vision += "" if not mm["freeze_merger"] else " (merger frozen)"
    temp = f"learn (init {mm['temperature']:g})" if mm["learnable_temperature"] else f"{mm['temperature']:g}"
    return {
        "model": cfg["model"]["path"].rstrip("/").split("/")[-1],
        "attn": cfg["model"]["attn_implementation"],
        "lora": f"r{lora['r']}/α{lora['alpha']}" if lora["enabled"] else "full",
        "vision": vision,
        "batch": str(res["effective_batch_size"]),
        "gradcache": "yes" if mm["gradcache"] else "no",
        "warmup": warmup,
        "steps": str(res["max_steps"]),
        "lr": f"{train['lr']:g}",
        "pooling": mm["pooling"],
        "temp": temp,
    }


def collect_rows(records: list[dict], dataset: str | None = None) -> list[dict]:
    rows = []
    for record in records:
        if record.get("task") != "mm_retrieval" or (dataset and record["dataset"] != dataset):
            continue
        run = read_run_record(record["model"]) if Path(record["model"]).is_dir() else None
        train = (run or {}).get("train", {})
        rows.append({
            "dataset": record["dataset"], "label": record["label"], "seed": record.get("seed"),
            "config": describe(run), "scores": {k: record["scores"][k] for k in RECALLS if k in record["scores"]},
            "peak_memory_gb": train.get("peak_memory_gb"), "samples_per_s": train.get("samples_per_s"),
            "wall_time_s": train.get("wall_time_s"), "final_loss": train.get("final_loss"),
            "git_sha": (run or {}).get("git_sha"), "model_dir": record["model"],
        })
    return rows


def group_rows(rows: list[dict]) -> list[dict]:
    """Merge runs that share dataset + config (i.e. differ only by seed)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["dataset"], SEED_SUFFIX.sub("", row["label"]), tuple(row["config"].values()))
        groups[key].append(row)
    merged = []
    for (dataset, label, _), members in groups.items():
        stats = {}
        for metric in RECALLS:
            values = np.array([m["scores"][metric] for m in members if metric in m["scores"]], dtype=float)
            if len(values):
                stats[metric] = (float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else None)
        def mean_of(field):
            values = [m[field] for m in members if m[field] is not None]
            return float(np.mean(values)) if values else None
        merged.append({
            "dataset": dataset, "label": label, "config": members[0]["config"], "stats": stats,
            "seeds": sorted((m["seed"] for m in members if m["seed"] is not None)), "n_runs": len(members),
            "peak_memory_gb": mean_of("peak_memory_gb"), "samples_per_s": mean_of("samples_per_s"),
        })
    # zero-shot/untrained first, then by dataset and the order runs were named
    merged.sort(key=lambda g: (g["dataset"], g["config"]["model"] != "-", g["label"]))
    return merged


def _cell(stat, delta=None) -> str:
    if stat is None:
        return "-"
    text = f"{stat[0]:.1f}" + (f" ± {stat[1]:.1f}" if stat[1] is not None else "")
    return text


def build_mm_report(records: list[dict], dataset: str | None = None, base: str | None = None,
                    title: str = "Image-text embedding results") -> dict:
    rows = collect_rows(records, dataset)
    if not rows:
        raise ValueError("No mm_retrieval results found (run `finetune eval mm_retrieval --results DIR`)")
    groups = group_rows(rows)
    base_rsum = {}
    if base:
        found = [g for g in groups if g["label"] == base]
        if not found:
            raise ValueError(f"--base {base!r} not found; runs: {sorted({g['label'] for g in groups})}")
        base_rsum = {g["dataset"]: g["stats"]["rsum"][0] for g in found}
    best = {}
    for metric in RECALLS:
        values = [g["stats"][metric][0] for g in groups if metric in g["stats"]]
        best[metric] = max(values) if len(set(values)) > 1 else None

    header = ["Run", *CONFIG_COLUMNS, "Seeds", *[HEADERS[m] for m in RECALLS]]
    if base:
        header.append("ΔRSUM")
    header += ["Peak mem (GB)", "Samples/s"]

    def line(group, latex=False):
        cells = [group["label"], *[group["config"][c] for c in CONFIG_COLUMNS],
                 ",".join(map(str, group["seeds"])) or "-"]
        for metric in RECALLS:
            text = _cell(group["stats"].get(metric))
            if best[metric] is not None and metric in group["stats"] and group["stats"][metric][0] == best[metric]:
                text = rf"\textbf{{{text}}}" if latex else f"**{text}**"
            cells.append(text)
        if base:
            ref = base_rsum.get(group["dataset"])
            cells.append("-" if ref is None or "rsum" not in group["stats"] else f"{group['stats']['rsum'][0] - ref:+.1f}")
        mem, speed = group["peak_memory_gb"], group["samples_per_s"]
        cells += ["-" if mem is None else f"{mem:.1f}", "-" if speed is None else f"{speed:.1f}"]
        return cells

    datasets = sorted({g["dataset"] for g in groups})
    md = [f"# {title}", ""]
    for name in datasets:
        md += [f"## {name}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        md += ["| " + " | ".join(line(g)) + " |" for g in groups if g["dataset"] == name]
        md.append("")
    md += ["Recalls and RSUM are in percent; mean ± std over seeds when a config has several. "
           "Best per column in bold. Batch is the effective (global) batch size. "
           "Peak mem and samples/s come from run.json (samples/s includes in-training eval).", ""]

    tex_cols = "l" + "l" * (len(CONFIG_COLUMNS) + 1) + "r" * (len(header) - len(CONFIG_COLUMNS) - 2)
    esc = lambda t: str(t).replace("_", r"\_").replace("%", r"\%").replace("α", r"$\alpha$").replace("±", r"$\pm$")
    tex = [r"\begin{table*}[t]", r"\centering", r"\resizebox{\textwidth}{!}{", rf"\begin{{tabular}}{{{tex_cols}}}",
           r"\toprule", " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(c if c.startswith(r"\textbf") else esc(c) for c in line(g, latex=True)) + r" \\" for g in groups]
    tex += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{esc(title)}}}", r"\end{table*}"]

    buffer = io.StringIO()
    fields = ["dataset", "label", "seed", *CONFIG_COLUMNS, *RECALLS, "peak_memory_gb", "samples_per_s",
              "wall_time_s", "final_loss", "git_sha", "model_dir"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["dataset"], r["label"], str(r["seed"]))):
        writer.writerow({**{k: row.get(k) for k in fields}, **row["config"], **row["scores"]})
    return {"markdown": "\n".join(md), "latex": "\n".join(tex) + "\n", "csv": buffer.getvalue()}


def write_mm_report(paths, out_dir, dataset=None, base=None, title="Image-text embedding results") -> dict:
    report = build_mm_report(load_results(paths), dataset, base, title)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mm_report.md").write_text(report["markdown"], encoding="utf-8")
    (out / "mm_runs.csv").write_text(report["csv"], encoding="utf-8")
    (out / "mm_table.tex").write_text(report["latex"], encoding="utf-8")
    return report
