import csv
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
active = json.loads(
    (PROJECT / "results/environment/active_run.json").read_text()
)
RUN_ID = active["run_id"]
EXPERIMENT = PROJECT / "experiments" / RUN_ID
SUMMARY = PROJECT / "results/summary" / RUN_ID
OUTPUT = PROJECT / "graphs" / RUN_ID

SIZES = [512, 1024, 2048]
THREADS = [1, 2, 4, 8]
METHODS = ["omp_ijk", "omp_ikj", "blocked_omp"]
COLORS = ["#0072B2", "#D55E00", "#009E73"]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=200)
    fig.savefig(OUTPUT / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved: {name}.png and .pdf")


def main():
    timing = read_csv(SUMMARY / "primary_timing_summary.csv")
    scaling = read_csv(SUMMARY / "primary_scaling_summary.csv")

    if OUTPUT.exists():
        raise RuntimeError(
            f"Graph folder already exists; preserving it: {OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)
    shutil.copy2(__file__, OUTPUT / "plot_results.py")

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # 1. Compare all six implementations.
    # Sequential controls use one thread; OpenMP uses eight.
    labels = [
        "Seq ijk", "OMP ijk",
        "Seq ikj", "OMP ikj",
        "Blocked seq", "Blocked OMP",
    ]
    configurations = [
        ("seq_ijk", 1), ("omp_ijk", 8),
        ("seq_ikj", 1), ("omp_ikj", 8),
        ("blocked_seq", 1), ("blocked_omp", 8),
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(14, 5), constrained_layout=True
    )

    for ax, n in zip(axes, SIZES):
        selected = [
            next(
                row for row in timing
                if int(row["n"]) == n
                and row["implementation"] == name
                and int(row["threads"]) == threads
            )
            for name, threads in configurations
        ]

        means = [float(row["mean_ms"]) for row in selected]
        errors = [float(row["sample_sd_ms"]) for row in selected]

        ax.bar(
            range(6),
            means,
            yerr=errors,
            capsize=3,
            color=["#777777", COLORS[0], "#AAAAAA",
                   COLORS[1], "#CCCCCC", COLORS[2]],
        )
        ax.set_yscale("log")
        ax.set_xticks(range(6), labels, rotation=45, ha="right")
        ax.set_title(f"N = {n}")
        ax.set_ylabel("Mean time (ms, logarithmic scale)")
        ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Execution time: sequential controls and 8-thread OpenMP\n"
        "Output zeroing included; bars show mean ± sample SD; blocked tile = 32"
    )
    save_figure(fig, "01_execution_time")

    # 2. Strong scaling for each OpenMP implementation.
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.5), constrained_layout=True
    )

    for ax, n in zip(axes, SIZES):
        for method, color in zip(METHODS, COLORS):
            selected = sorted(
                [
                    row for row in scaling
                    if int(row["n"]) == n
                    and row["implementation"] == method
                ],
                key=lambda row: int(row["threads"]),
            )
            ax.plot(
                THREADS,
                [float(row["speedup"]) for row in selected],
                marker="o",
                label=method,
                color=color,
            )

        ax.plot(THREADS, THREADS, "--", color="gray", label="Ideal")
        ax.set_xticks(THREADS)
        ax.set_xlabel("OpenMP threads")
        ax.set_ylabel("Speedup")
        ax.set_title(f"N = {n}")

    axes[-1].legend(fontsize=8)
    fig.suptitle(
        "Strong scaling: each method uses its own 1-thread baseline\n"
        "Speedup calculated from mean times; blocked tile = 32"
    )
    save_figure(fig, "02_parallel_speedup")

    # 3. Efficiency of omp_ikj across matrix sizes.
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

    for n, color in zip(SIZES, COLORS):
        selected = sorted(
            [
                row for row in scaling
                if int(row["n"]) == n
                and row["implementation"] == "omp_ikj"
            ],
            key=lambda row: int(row["threads"]),
        )
        ax.plot(
            THREADS,
            [float(row["efficiency_percent"]) for row in selected],
            marker="o",
            label=f"N = {n}",
            color=color,
        )

    ax.axhline(100, linestyle="--", color="gray", label="Ideal")
    ax.set_xticks(THREADS)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Parallel efficiency (%)")
    ax.set_title("omp_ikj: efficiency relative to its 1-thread baseline")
    ax.legend()
    save_figure(fig, "03_ikj_efficiency")

    # 4. Keep tile-sweep rounds separate rather than pooling them.
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

    for round_number, color in zip([1, 2], COLORS):
        means = []
        errors = []

        for tile in [16, 32, 64]:
            path = (
                EXPERIMENT / "results/raw/tile_sweep"
                / f"round{round_number}_n1024_threads4_tile{tile}.csv"
            )
            rows = read_csv(path)
            times = [float(row["seconds"]) * 1000 for row in rows]
            means.append(statistics.mean(times))
            errors.append(statistics.stdev(times))

        ax.errorbar(
            [16, 32, 64],
            means,
            yerr=errors,
            marker="o",
            capsize=4,
            label=f"Round {round_number}",
            color=color,
        )

    ax.set_xticks([16, 32, 64])
    ax.set_xlabel("Tile dimension")
    ax.set_ylabel("Mean time (ms)")
    ax.set_title(
        "Blocked OpenMP: tile sensitivity at N=1024, 4 threads\n"
        "Mean ± sample SD; 5 trials per point"
    )
    ax.legend()
    save_figure(fig, "04_tile_sensitivity")

    print("\nGraphs saved in:", OUTPUT)


if __name__ == "__main__":
    main()