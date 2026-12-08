"""Validate the matched evidence and regenerate the focused manuscript plots."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/focused"
FIGURES = ROOT / "figures"
METRICS = ("auroc", "accuracy", "brier", "ece15")
METHOD_COLORS = ("#286687", "#40836e", "#626977")
TASK_LABELS = {
    "cardiotocography": "Fetal state",
    "ctu_cord_acidemia": "Cord acidemia",
    "low_birth_weight": "Low birth weight",
    "uci_maternal_risk": "Maternal risk proxy",
    "pima_diabetes": "Pima diabetes",
    "tpehg_preterm": "Preterm delivery",
    "vat_delivery": "Delivery type",
    "vat_gdm": "Gestational diabetes",
}


def load_csv(name):
    with (EVIDENCE / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def index():
    methods = defaultdict(dict)
    for row in load_csv("x86_metrics_by_task_budget.csv"):
        key = row["task"], int(row["budget"])
        assert key not in methods[row["method"]]
        methods[row["method"]][key] = row
    return dict(methods)


def weighted(rows, metric):
    counts = [int(row["draws"]) for row in rows]
    return sum(float(row[metric]) * count for row, count in zip(rows, counts, strict=False)) / sum(
        counts
    )


def grouped(rows, metric):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["source"], row["task"]].append(row)
    cohorts = defaultdict(list)
    for (source, _), values in tasks.items():
        cohorts[source].append(weighted(values, metric))
    assert len(tasks) == 8 and len(cohorts) == 7
    return {source: mean(values) for source, values in sorted(cohorts.items())}


def save_plot(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main(regenerate=False):
    repository = index()
    base = repository["TabPFN"]
    assert {k[1] for k in base} == {16, 32, 64}
    ndraw = sum(int(r["draws"]) for r in base.values())
    assert ndraw == 471 and len(base) == 24
    assert all(rows.keys() == base.keys() for rows in repository.values())
    for rows in repository.values():
        for key, row in rows.items():
            assert row["source"] == base[key]["source"]
            assert row["draws"] == base[key]["draws"]
            assert abs(float(row["support_brier"]) - float(base[key]["support_brier"])) < 1e-12

    spec = {"Generic": "x86_paired_sensitivity.json", "Mix70": "mix70_paired_summary.json"}
    means = {
        method: {metric: grouped(rs.values(), metric) for metric in METRICS}
        for method, rs in repository.items()
    }
    for method, name in spec.items():
        recorded = json.loads((EVIDENCE / name).read_text())["contrasts"]
        for metric in METRICS:
            paired = [
                value - means["TabPFN"][metric][source]
                for source, value in means[method][metric].items()
            ]
            difference = mean(paired)
            width = 2.4469118511449692 * stdev(paired) / len(paired) ** 0.5
            actual = [difference, difference - width, difference + width]
            expected = [recorded[metric]["difference"], *recorded[metric]["cohort_t_ci95"]]
            assert np.allclose(actual, expected, rtol=0, atol=1e-9), (
                method,
                metric,
                actual,
                expected,
            )
        spec[method] = recorded["auroc"]

    profiles = defaultdict(dict)
    for row in load_csv("matched_x86_profiles.csv") + load_csv("tiny_pytorch_profiles.csv"):
        key = (row["task"], row["budget"], row["draw"])
        assert key not in profiles[row["method"]]
        profiles[row["method"]][key] = row
    assert len(profiles) == 3
    assert all(
        len(rows) == 24 and rows.keys() == profiles["tabpfn_v2_one"].keys()
        for rows in profiles.values()
    )
    warm = {
        method: median(float(r["warm_p50_ms"]) for r in rows.values())
        for method, rows in profiles.items()
    }
    summary = {}
    for method, rows in profiles.items():
        summary[method] = {
            metric: median(float(r[metric]) for r in rows.values())
            for metric in ("cold_first_ms", "warm_p50_ms", "peak_rss_mib")
        }
    print(
        json.dumps({"paired_draws": ndraw, "profile_settings": 24, "profiles": summary}, indent=2)
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": "#222e3a",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.labelcolor": "#222e3a",
        }
    )
    fig, (ax, cpu) = plt.subplots(1, 2, figsize=(9.3, 2.55), gridspec_kw={"wspace": 0.54})
    for i, effect in enumerate(spec.values()):
        point = 100 * effect["difference"]
        lo, hi = [100 * v for v in effect["cohort_t_ci95"]]
        ax.errorbar(
            point,
            i,
            xerr=[[point - lo], [hi - point]],
            fmt="o",
            capsize=4,
            color=METHOD_COLORS[i],
            lw=2.2,
        )
    ax.axvline(0, color="#6c747d", ls="--", lw=1, zorder=0)
    ax.set(
        yticks=[0, 1],
        yticklabels=["Tiny Generic", "Tiny Mix70"],
        ylim=(1.65, -0.65),
        xlim=(-4.65, 5),
        xlabel="AUROC difference (percentage points)",
    )
    ax.set_title("(a) Paired discrimination", loc="left", fontweight="bold")
    runtime_order = ["tabpfn_v2_one", "tiny_generic_pytorch", "tiny_generic_onnx"]
    amounts = [warm[method] for method in runtime_order]
    names = ["TabPFN · PyTorch", "Tiny · PyTorch", "Tiny · ONNX"]
    cpu.barh(
        names, amounts, color=[METHOD_COLORS[2], METHOD_COLORS[0], METHOD_COLORS[1]], height=0.52
    )
    cpu.invert_yaxis()
    cpu.set(xlim=(0, 80), xlabel="Warmed single-query latency (ms)")
    cpu.set_title("(b) CPU latency", loc="left", fontweight="bold")
    for i, value in enumerate(amounts):
        cpu.text(value + 1.6, i, f"{value:.2f}", va="center", fontsize=9)
    for axis in (ax, cpu):
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=0.19)
        axis.set_axisbelow(True)
    if regenerate:
        save_plot(fig, "performance-and-cpu")

    keys = sorted(base)
    tasks = sorted({k[0] for k in keys})
    skills = defaultdict(dict)
    task_auroc = []
    for task in tasks:
        task_keys = [key for key in keys if key[0] == task]
        ref = weighted([base[key] for key in task_keys], "support_brier")
        for method, rows in repository.items():
            skills[method][task] = 1 - weighted([rows[key] for key in task_keys], "brier") / ref
        task_auroc.append(
            {
                "task": task,
                "draws": sum(int(base[key]["draws"]) for key in task_keys),
                **{
                    method: weighted([rows[key] for key in task_keys], "auroc")
                    - weighted([base[key] for key in task_keys], "auroc")
                    for method, rows in repository.items()
                    if method != "TabPFN"
                },
            }
        )
    assert [sum(value > 0 for value in row.values()) for row in skills.values()] == [4, 4, 5]
    recorded_tasks = load_csv("auroc_difference_by_task.csv")
    assert len(recorded_tasks) == len(task_auroc)
    for actual, recorded in zip(task_auroc, recorded_tasks, strict=False):
        assert actual["task"] == recorded["task"]
        assert actual["draws"] == int(recorded["draws"])
        for method in ("Generic", "Mix70"):
            assert abs(actual[method] - float(recorded[method])) < 1e-12

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    positions = np.arange(len(tasks))
    for i, (method, values) in enumerate(skills.items()):
        ax.scatter(
            [values[t] for t in tasks],
            positions + (i - 1) * 0.20,
            s=34,
            label={"Generic": "Tiny Generic", "Mix70": "Tiny Mix70", "TabPFN": "TabPFN v2"}[method],
            color=METHOD_COLORS[i],
            marker=("o", "D", "s")[i],
            zorder=3,
        )
    ax.axvline(0, color="#6c747d", ls="--", lw=1)
    ax.set(
        yticks=positions,
        yticklabels=[TASK_LABELS[t] for t in tasks],
        xlabel="Brier skill against support prevalence",
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=7)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1), ncol=3, fontsize=9)
    if regenerate:
        save_plot(fig, "support-prevalence-brier")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", action="store_true")
    main(parser.parse_args().figures)
