"""Task-level forest plot and reliability diagrams from draw-level predictions.

Run this on the machine that holds the per-draw prediction files of the 471-draw
x86-64 replay. It writes two figures in the paper's style and the CSVs behind them.

Expected input: one NPZ per (task, model, context, seed), named
    {task}.{model}.c{context}.s{seed}.clean.npz
with arrays y_true (n,), probs (n, k), classes (k,), test_row_index (n,).
This is the layout read by scripts/experiments/analyze_predictions.py.

Example:
    python scripts/drawlevel_figures.py --predictions /path/to/x86_predictions \
        --model generic=tiny_generic --model mix70=tiny_mixture \
        --model tabpfn=tabpfn_v2_one
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from publication_figures import EV, LABEL, TASKS, C, panel_tag, plt, save  # noqa: E402

NAME = re.compile(r"^(?P<task>.+)\.(?P<model>[^.]+)\.c(?P<ctx>\d+)\.s(?P<seed>\d+)\.clean\.npz$")
COHORT = {"vat_delivery": "vat", "vat_gdm": "vat"}
CONTEXTS = {16, 32, 64}


def auroc(y, p, classes):
    present = np.unique(y)
    if len(present) < 2:
        return np.nan
    if p.shape[1] == 2:
        return roc_auc_score(y == classes[1], p[:, 1])
    return roc_auc_score(y, p, labels=classes, multi_class="ovr", average="macro")


def load(directory, models):
    wanted = {v: k for k, v in models.items()}
    data = defaultdict(dict)
    for f in sorted(Path(directory).glob("*.clean.npz")):
        m = NAME.match(f.name)
        if not m or m["model"] not in wanted or int(m["ctx"]) not in CONTEXTS:
            continue
        with np.load(f, allow_pickle=False) as z:
            rec = {k: z[k] for k in ("y_true", "probs", "classes", "test_row_index")}
        data[(m["task"], int(m["ctx"]), int(m["seed"]))][wanted[m["model"]]] = rec
    complete = {k: v for k, v in data.items() if len(v) == len(models)}
    for key, recs in complete.items():
        ref = recs["tabpfn"]["test_row_index"]
        for name, r in recs.items():
            if not np.array_equal(r["test_row_index"], ref):
                raise ValueError(f"Query rows differ for {key} ({name}); draws are not matched.")
    return complete


def task_forest(draws, nboot, seed):
    rng = np.random.default_rng(seed)
    per_task = defaultdict(lambda: defaultdict(list))
    for (task, _ctx, _s), recs in draws.items():
        y = recs["tabpfn"]["y_true"]
        cls = recs["tabpfn"]["classes"]
        base = auroc(y, recs["tabpfn"]["probs"], cls)
        for m in ("generic", "mix70"):
            per_task[task][m].append(auroc(y, recs[m]["probs"], cls) - base)
    rows = []
    for task, by in per_task.items():
        for m, diffs in by.items():
            d = np.array([x for x in diffs if np.isfinite(x)])
            boot = rng.choice(d, size=(nboot, len(d)), replace=True).mean(axis=1)
            rows.append(
                {
                    "task": task,
                    "model": m,
                    "draws": len(d),
                    "difference": d.mean(),
                    "ci_low": np.percentile(boot, 2.5),
                    "ci_high": np.percentile(boot, 97.5),
                }
            )
    return rows


def reliability(draws, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    tasks_in = defaultdict(set)
    for task, _, _ in draws:
        tasks_in[COHORT.get(task, task)].add(task)
    n_cohorts = len(tasks_in)
    q_per_task = defaultdict(int)
    for (task, _, _), recs in draws.items():
        q_per_task[task] += len(recs["tabpfn"]["y_true"])
    out = {}
    for m in ("generic", "mix70", "tabpfn"):
        w_sum = np.zeros(bins)
        conf_sum = np.zeros(bins)
        acc_sum = np.zeros(bins)
        for (task, _, _), recs in draws.items():
            r = recs[m]
            conf = r["probs"].max(axis=1)
            pred = r["classes"][r["probs"].argmax(axis=1)]
            correct = (pred == r["y_true"]).astype(float)
            w = 1.0 / (q_per_task[task] * len(tasks_in[COHORT.get(task, task)]) * n_cohorts)
            idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
            np.add.at(w_sum, idx, w)
            np.add.at(conf_sum, idx, w * conf)
            np.add.at(acc_sum, idx, w * correct)
        ok = w_sum > 0
        out[m] = {
            "weight": w_sum,
            "confidence": np.where(ok, conf_sum / np.maximum(w_sum, 1e-12), np.nan),
            "accuracy": np.where(ok, acc_sum / np.maximum(w_sum, 1e-12), np.nan),
            "ece": float(
                np.nansum(
                    w_sum
                    * np.abs(
                        conf_sum / np.maximum(w_sum, 1e-12) - acc_sum / np.maximum(w_sum, 1e-12)
                    )
                    * ok
                )
            ),
        }
    return edges, out


def plot_forest(rows):
    gen = {r["task"]: r for r in rows if r["model"] == "generic"}
    order = sorted(gen, key=lambda t: gen[t]["difference"])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for j, m in enumerate(("generic", "mix70")):
        by = {r["task"]: r for r in rows if r["model"] == m}
        for i, t in enumerate(order):
            r = by[t]
            y = i + (j - 0.5) * 0.32
            ax.plot([100 * r["ci_low"], 100 * r["ci_high"]], [y, y], color=C[m], lw=1.3)
            ax.plot(
                100 * r["difference"],
                y,
                "o",
                color=C[m],
                ms=4,
                mec="white",
                mew=0.5,
                label=LABEL[m] if i == 0 else None,
                zorder=3,
            )
    ax.axvline(0, color=C["ink"], lw=0.8, zorder=1.5)
    ax.set_yticks(range(len(order)), [TASKS.get(t, t) for t in order])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("AUROC difference from TabPFN v2, one estimator (pp)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    save(fig, "task-auroc-forest")


def plot_reliability(edges, rel):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35), sharey=True, gridspec_kw={"wspace": 0.12})
    centers = (edges[:-1] + edges[1:]) / 2
    for ax, m, tag in zip(axes, ("generic", "mix70", "tabpfn"), "abc", strict=False):
        r = rel[m]
        ax.plot([0, 1], [0, 1], color=C["muted"], lw=0.7, ls="--", zorder=1)
        ok = np.isfinite(r["accuracy"])
        ax.bar(
            centers[ok],
            r["weight"][ok] / r["weight"].sum() * 0.6,
            width=1 / len(centers),
            bottom=0,
            color=C["shade"],
            edgecolor="white",
            lw=0.4,
            zorder=0,
        )
        ax.plot(
            r["confidence"][ok],
            r["accuracy"][ok],
            marker="o",
            color=C[m],
            lw=1.2,
            ms=3,
            mec="white",
            mew=0.4,
            zorder=3,
        )
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_title(
            f"{LABEL[m] if m != 'tabpfn' else 'TabPFN v2, one estimator'}", fontsize=8, loc="left"
        )
        ax.text(0.98, 0.05, f"ECE15 {r['ece']:.3f}", fontsize=7, color=C["muted"], ha="right")
        ax.set_xlabel("Top-label confidence")
        ax.grid(color=C["grid"], lw=0.5)
        ax.set_axisbelow(True)
        panel_tag(ax, tag, x=-0.06)
    axes[0].set_ylabel("Observed accuracy")
    save(fig, "reliability")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="role=file_model_name; roles: generic, mix70, tabpfn",
    )
    ap.add_argument("--bootstraps", type=int, default=5000)
    a = ap.parse_args()
    models = dict(x.split("=", 1) for x in a.model)
    if set(models) != {"generic", "mix70", "tabpfn"}:
        raise SystemExit("Give exactly the roles generic, mix70 and tabpfn.")
    draws = load(a.predictions, models)
    print(f"Matched draws at 16-64 labels: {len(draws)} (paper: 471)")
    if not draws:
        raise SystemExit("No matched draws found. Check file names and --model values.")
    rows = task_forest(draws, a.bootstraps, 20261203)
    out = EV / "focused"
    with open(out / "task_auroc_forest.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    edges, rel = reliability(draws)
    with open(out / "reliability_bins.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["model", "bin_low", "bin_high", "weight", "confidence", "accuracy"])
        for m, r in rel.items():
            for i in range(len(edges) - 1):
                w.writerow(
                    [
                        m,
                        edges[i],
                        edges[i + 1],
                        r["weight"][i],
                        r["confidence"][i],
                        r["accuracy"][i],
                    ]
                )
    plot_forest(rows)
    plot_reliability(edges, rel)
    for m, r in rel.items():
        print(f"{m}: weighted ECE15 from pooled bins = {r['ece']:.4f}")
    print("Wrote figures/task-auroc-forest.pdf, figures/reliability.pdf and the two CSVs.")


if __name__ == "__main__":
    main()
