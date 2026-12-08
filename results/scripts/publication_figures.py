"""Publication figures for the focused nanoMaternalPFN paper.

Reads only files under evidence/ and writes vector PDFs (and SVGs) to figures/.
Run from the paper folder:  python scripts/publication_figures.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
FIG = ROOT / "figures"

# One palette for every figure: same colour for the same model everywhere.
C = {
    "generic": "#286687",
    "mix70": "#3f8f6f",
    "tabpfn": "#5b6370",
    "grid": "#e3e6ea",
    "ink": "#1f2a36",
    "muted": "#7b838d",
    "shade": "#f2f3f5",
}
LABEL = {"generic": "Tiny Generic v2", "mix70": "Tiny Mix70 v2", "tabpfn": "TabPFN v2"}
TASKS = {
    "cardiotocography": "Fetal state",
    "ctu_cord_acidemia": "Cord acidemia",
    "low_birth_weight": "Low birth weight",
    "uci_maternal_risk": "Maternal risk proxy",
    "pima_diabetes": "Pima diabetes (control)",
    "tpehg_preterm": "Preterm delivery",
    "vat_delivery": "Delivery type",
    "vat_gdm": "Gestational diabetes",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["ink"],
        "text.color": C["ink"],
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def panel_tag(ax, tag, x=-0.02):
    ax.text(
        x, 1.04, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom"
    )


# ---------------------------------------------------------------- Figure 1
def figure_headline():
    gen = json.load(open(EV / "focused/x86_paired_sensitivity.json"))
    mix = json.load(open(EV / "focused/mix70_paired_summary.json"))
    eff = {"generic": gen, "mix70": mix}

    def auroc_effect(d):
        for path in (
            ("contrasts", "auroc"),
            ("auroc",),
            ("metrics", "auroc"),
            ("paired", "auroc"),
            ("x86_one_estimator", "auroc"),
        ):
            node = d
            try:
                for k in path:
                    node = node[k]
                if "difference" in node:
                    return node["difference"], node["cohort_t_ci95"]
            except (KeyError, TypeError):
                continue
        raise KeyError("AUROC effect not found")

    tab = {}
    for r in csv.DictReader(open(EV / "focused/matched_x86_profiles.csv")):
        if r["method"] == "tabpfn_v2_one":
            tab[(r["task"], r["budget"])] = float(r["warm_p50_ms"])
    tiny = {
        (r["task"], r["budget"]): float(r["warm_p50_ms"])
        for r in csv.DictReader(open(EV / "focused/tiny_pytorch_profiles.csv"))
    }
    keys = sorted(tab)
    assert len(keys) == 24 and set(keys) == set(tiny)
    ratio = [tiny[k] / tab[k] for k in keys]

    fig = plt.figure(figsize=(6.75, 2.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    for i, m in enumerate(("generic", "mix70")):
        d, (lo, hi) = auroc_effect(eff[m])
        d, lo, hi = 100 * d, 100 * lo, 100 * hi
        ax.plot([lo, hi], [i, i], color=C[m], lw=1.8, solid_capstyle="butt")
        ax.plot([lo, lo], [i - 0.12, i + 0.12], color=C[m], lw=1.2)
        ax.plot([hi, hi], [i - 0.12, i + 0.12], color=C[m], lw=1.2)
        ax.plot(d, i, "o", ms=5.5, color=C[m], mec="white", mew=0.8, zorder=3)
        ax.text(
            d,
            i - 0.26,
            f"{d:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
            va="bottom",
            ha="center",
            fontsize=7,
            color=C[m],
        )
    ax.axvline(0, color=C["ink"], lw=0.8, zorder=0)
    ax.set_yticks([0, 1], [LABEL["generic"], LABEL["mix70"]])
    ax.set_ylim(1.45, -0.85)
    ax.set_xlim(-6, 6.5)
    ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    ax.set_xlabel("AUROC difference from TabPFN v2, one estimator (pp)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)
    ax.text(-5.8, -0.72, "← TabPFN v2 higher", fontsize=7, color=C["muted"], va="center")
    ax.text(6.3, -0.72, "Tiny higher →", fontsize=7, color=C["muted"], va="center", ha="right")
    panel_tag(ax, "a", x=-0.30)

    bx = fig.add_subplot(gs[1])
    for k in keys:
        bx.plot([0, 1], [tab[k], tiny[k]], color="#c5cad1", lw=0.6, zorder=1)
    bx.scatter(np.zeros(24), [tab[k] for k in keys], s=9, color=C["tabpfn"], zorder=2, lw=0)
    bx.scatter(np.ones(24), [tiny[k] for k in keys], s=9, color=C["generic"], zorder=2, lw=0)
    mt, mg = median(tab.values()), median(tiny.values())
    for x, v, col in ((0, mt, C["tabpfn"]), (1, mg, C["generic"])):
        bx.plot([x - 0.14, x + 0.14], [v, v], color=col, lw=2.0, zorder=3)
    bx.set_yscale("log")
    bx.set_ylim(2, 300)
    bx.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    bx.minorticks_off()
    bx.set_xlim(-0.5, 1.5)
    bx.set_xticks(
        [0, 1], [f"TabPFN v2\n(one estimator)\n{mt:.2f} ms", f"Tiny Generic v2\n\n{mg:.2f} ms"]
    )
    bx.set_ylabel("Warmed latency per query (ms)")
    bx.grid(axis="y", color=C["grid"], lw=0.6)
    bx.set_axisbelow(True)
    panel_tag(bx, "b", x=-0.30)
    save(fig, "performance-and-cpu")
    return {
        "median_ratio": median(ratio),
        "min_ratio": min(ratio),
        "max_ratio": max(ratio),
        "median_tabpfn_ms": mt,
        "median_tiny_ms": mg,
    }


# ---------------------------------------------------------------- Budget curves
def figure_budgets():
    rows = list(csv.DictReader(open(EV / "development/budget_scores_table_d1.csv")))
    budgets = sorted({int(r["budget"]) for r in rows})
    tasks = {int(r["budget"]): int(r["tasks"]) for r in rows}
    key = {"Tiny Generic v2": "generic", "Tiny Mix70 v2": "mix70", "TabPFN v2 Default": "tabpfn"}
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.1), gridspec_kw={"wspace": 0.42})
    specs = (
        ("auroc", "AUROC (higher is better)"),
        ("brier", "Brier score (lower is better)"),
        ("ece15", "ECE15 (lower is better)"),
    )
    for ax, (metric, title), tag in zip(axes, specs, "abc", strict=False):
        ax.axvspan(96, 700, color=C["shade"], zorder=0, lw=0)
        for name, m in key.items():
            ys = [
                float(r[metric])
                for b in budgets
                for r in rows
                if int(r["budget"]) == b and r["method"] == name
            ]
            ax.plot(
                budgets,
                ys,
                marker="o",
                color=C[m],
                lw=1.3,
                ms=3.2,
                mec="white",
                mew=0.5,
                label=name,
                ls="--" if m == "tabpfn" else "-",
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [f"{b}\n({tasks[b]})" for b in budgets])
        ax.minorticks_off()
        ax.set_xlim(12, 680)
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="y", color=C["grid"], lw=0.6)
        ax.set_axisbelow(True)
        panel_tag(ax, tag, x=-0.16)
    axes[1].set_xlabel("Labeled records in context (tasks available)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12)
    )
    save(fig, "budget-curves")


# ---------------------------------------------------------------- Prior sweep
def figure_sweep():
    rows = [
        r
        for r in csv.DictReader(open(EV / "development/e1_e12_all_paired_contrasts.csv"))
        if r["phase"] == "E7"
    ]
    arms = [
        ("E7_maternal_000", "0%"),
        ("E7_maternal_025", "25%"),
        ("E7_maternal_050", "50%"),
        ("E7_maternal_100", "100%"),
    ]
    metrics = (
        ("auroc", "AUROC"),
        ("accuracy", "Accuracy"),
        ("brier", "Brier score"),
        ("ece15", "ECE15"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (metric, title) in zip(axes, metrics, strict=False):
        for i, (arm, _lab) in enumerate(arms):
            r = next(x for x in rows if x["model_a"] == arm and x["metric"] == metric)
            assert r["direction"] == "positive favors model_a"
            d, lo, hi = (100 * float(r[k]) for k in ("effect", "ci_low", "ci_high"))
            col = C["ink"] if hi < 0 or lo > 0 else C["muted"]
            ax.plot([lo, hi], [i, i], color=col, lw=1.5)
            ax.plot(d, i, "o", color=col, ms=4.5, mec="white", mew=0.6, zorder=3)
        ax.axvline(0, color=C["ink"], lw=0.8, zorder=1.5)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", color=C["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-7.5, 5)
        ax.set_xticks([-6, -3, 0, 3])
    axes[0].set_yticks(range(4), [f"{lab} vs 70%" for _, lab in arms])
    axes[0].set_ylim(3.6, -0.6)
    fig.supxlabel(
        "Difference from the 70% reference arm (pp; positive favors the listed arm)",
        fontsize=8,
        y=-0.08,
    )
    save(fig, "prior-sweep")


# ---------------------------------------------------------------- Brier skill
def figure_prevalence():
    rows = list(csv.DictReader(open(EV / "focused/x86_metrics_by_task_budget.csv")))
    acc = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in rows:
        k = (r["method"], r["task"])
        n = int(r["draws"])
        acc[k][0] += n * float(r["brier"])
        acc[k][1] += n * float(r["support_brier"])
        acc[k][2] += n
    methods = {"Generic": "generic", "Mix70": "mix70", "TabPFN": "tabpfn"}
    tasks = sorted(
        {r["task"] for r in rows},
        key=lambda t: -(1 - acc[("Generic", t)][0] / acc[("Generic", t)][1]),
    )
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for j, (name, m) in enumerate(methods.items()):
        xs = [1 - acc[(name, t)][0] / acc[(name, t)][1] for t in tasks]
        ax.scatter(
            xs,
            np.arange(len(tasks)) + (j - 1) * 0.22,
            s=18,
            color=C[m],
            marker="osD"[j],
            label=LABEL[m],
            zorder=3,
            lw=0,
        )
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_yticks(range(len(tasks)), [TASKS[t] for t in tasks])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for i in range(len(tasks)):
        ax.axhline(i, color=C["grid"], lw=0.5, zorder=0)
    ax.set_xlabel("Brier skill against the context class frequencies (positive is better)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    save(fig, "support-prevalence-brier")


if __name__ == "__main__":
    stats = figure_headline()
    figure_budgets()
    figure_sweep()
    figure_prevalence()
    print(json.dumps(stats, indent=2))
