"""Validate selected FP32 logs and generate performance/repeatability graphs."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


CODE_DIR = Path(__file__).resolve().parent
MODULE_DIR = CODE_DIR.parent
LOG_DIR = MODULE_DIR / "results" / "training_logs"
GRAPH_DIR = MODULE_DIR / "graphs"

# The selected runs each process this project's 45,000-image training split.
EXPECTED_TRAINING_IMAGES = 45_000
EXPECTED_THREADS = [1, 2, 4, 6, 8, 10, 12, 16]

# The 4-thread scaling point deliberately uses the first completed run.
SCALING_FILES = {
    1: "20261128_041707_fp32_threads1_c6a8923f.csv",
    2: "20261128_192047_fp32_threads2_f4123669.csv",
    4: "20261128_194128_fp32_threads4_a429aecc.csv",
    6: "20261128_203419_fp32_threads6_d05da8fe.csv",
    8: "20261128_205432_fp32_threads8_e5591918.csv",
    10: "20261128_215142_fp32_threads10_b245bb59.csv",
    12: "20261128_221120_fp32_threads12_182c59b8.csv",
    16: "20261128_223632_fp32_threads16_1e9691a0.csv",
}
REPEATABILITY_FILES = {
    "First run": "20261128_194128_fp32_threads4_a429aecc.csv",
    "Repeat run": "20261128_225751_fp32_threads4_92101855.csv",
}
REQUIRED_COLUMNS = {
    "epoch",
    "precision",
    "thread_count",
    "seed",
    "batch_size",
    "learning_rate",
    "momentum",
    "weight_decay",
    "training_time_seconds",
    "training_images_per_second",
}
SETTING_COLUMNS = (
    "precision",
    "seed",
    "batch_size",
    "learning_rate",
    "momentum",
    "weight_decay",
)


def read_valid_result(filename, expected_thread_count):
    """Read and validate one completed, one-epoch FP32 CSV result."""
    csv_path = LOG_DIR / filename
    if not csv_path.is_file():
        raise FileNotFoundError(f"Selected CSV does not exist: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)
        columns = set(reader.fieldnames or [])

    if REQUIRED_COLUMNS - columns:
        missing = ", ".join(sorted(REQUIRED_COLUMNS - columns))
        raise ValueError(f"{filename} is missing required columns: {missing}")
    if len(rows) != 1 or rows[0].get("epoch") != "1":
        raise ValueError(
            f"{filename} must contain exactly one completed epoch 1 row; "
            f"found {len(rows)} row(s)"
        )

    row = rows[0]
    if row["precision"] != "FP32":
        raise ValueError(f"{filename} has precision {row['precision']!r}, expected FP32")

    try:
        thread_count = int(row["thread_count"])
        training_time = float(row["training_time_seconds"])
        throughput = float(row["training_images_per_second"])
        int(row["seed"])
        int(row["batch_size"])
        for column in ("learning_rate", "momentum", "weight_decay"):
            float(row[column])
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"{filename} contains a missing or invalid value: {error}") from error

    if thread_count != expected_thread_count:
        raise ValueError(
            f"{filename} records {thread_count} threads, "
            f"expected {expected_thread_count}"
        )
    if training_time <= 0 or throughput <= 0:
        raise ValueError(f"{filename} must have positive time and throughput")

    calculated_throughput = EXPECTED_TRAINING_IMAGES / training_time
    if not math.isclose(throughput, calculated_throughput, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"{filename} throughput mismatch: CSV says {throughput:.9f}; "
            f"{EXPECTED_TRAINING_IMAGES}/time gives {calculated_throughput:.9f}"
        )

    row["_source_file"] = filename
    row["_thread_count"] = thread_count
    row["_training_time"] = training_time
    row["_throughput"] = throughput
    return row


def load_selected_results():
    """Load the explicit scaling and repeatability CSV sets and check settings."""
    if not LOG_DIR.is_dir():
        raise FileNotFoundError(f"Training log directory not found: {LOG_DIR}")
    if list(SCALING_FILES) != EXPECTED_THREADS:
        raise ValueError("SCALING_FILES must contain one file per expected thread count")

    scaling_rows = [
        read_valid_result(SCALING_FILES[threads], threads)
        for threads in EXPECTED_THREADS
    ]
    repeat_rows = {
        run_name: read_valid_result(filename, expected_thread_count=4)
        for run_name, filename in REPEATABILITY_FILES.items()
    }

    # Every selected run must have the same precision and training settings.
    all_rows = scaling_rows + list(repeat_rows.values())
    reference = scaling_rows[0]
    for row in all_rows[1:]:
        differences = [
            column for column in SETTING_COLUMNS if row[column] != reference[column]
        ]
        if differences:
            raise ValueError(
                f"Inconsistent settings in {row['_source_file']} compared with "
                f"{reference['_source_file']}: {', '.join(differences)}"
            )

    # The scaling set includes the designated first 4-thread run, never the repeat.
    if SCALING_FILES[4] != REPEATABILITY_FILES["First run"]:
        raise ValueError("The designated first 4-thread run differs between graph sets")
    if SCALING_FILES[4] == REPEATABILITY_FILES["Repeat run"]:
        raise ValueError("The repeat run must not replace the first 4-thread scaling run")

    selected_names = set(SCALING_FILES.values()) | set(REPEATABILITY_FILES.values())
    excluded_names = sorted(
        path.name for path in LOG_DIR.glob("*.csv") if path.name not in selected_names
    )
    print("Validated selected CSV records:")
    for row in all_rows:
        calculated = EXPECTED_TRAINING_IMAGES / row["_training_time"]
        print(
            f"  {row['_source_file']} | FP32 | epoch 1 | "
            f"threads={row['_thread_count']} | time={row['_training_time']:.3f}s | "
            f"CSV throughput={row['_throughput']:.6f} | "
            f"calculated={calculated:.6f} images/s"
        )
    for filename in excluded_names:
        print(f"Excluded from requested graphs: {filename}")

    return scaling_rows, repeat_rows


def _save_line_graph(filename, title, y_label, x_values, y_values, value_format):
    """Save one annotated single-series graph at report-ready resolution."""
    figure, axis = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    axis.plot(
        x_values,
        y_values,
        color="#1769aa",
        linewidth=2.2,
        marker="o",
        markersize=7,
    )
    for x_value, y_value in zip(x_values, y_values):
        axis.annotate(
            value_format.format(y_value),
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axis.set_title(title, fontsize=14, weight="semibold", pad=12)
    axis.set_xlabel("CPU thread count", fontsize=11)
    axis.set_ylabel(y_label, fontsize=11)
    axis.set_xticks(x_values)
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    axis.margins(y=0.14)
    output_path = GRAPH_DIR / filename
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Created {output_path}")


def create_scaling_graphs(rows):
    """Create time, throughput, speedup, and efficiency figures."""
    threads = [row["_thread_count"] for row in rows]
    training_times = [row["_training_time"] for row in rows]
    throughputs = [row["_throughput"] for row in rows]

    _save_line_graph(
        "training_time_vs_cpu_threads.png",
        "ResNet-18 CIFAR-10 Training Time vs CPU Threads (FP32)",
        "Training time (seconds)",
        threads,
        training_times,
        "{:.1f}",
    )
    _save_line_graph(
        "throughput_vs_cpu_threads.png",
        "ResNet-18 CIFAR-10 Throughput vs CPU Threads (FP32)",
        "Throughput (images/second)",
        threads,
        throughputs,
        "{:.1f}",
    )

    baseline_time = training_times[0]
    speedups = [baseline_time / training_time for training_time in training_times]
    efficiencies = [
        speedup / thread_count * 100.0
        for speedup, thread_count in zip(speedups, threads)
    ]

    figure, axis = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    axis.plot(
        threads,
        speedups,
        color="#1769aa",
        linewidth=2.2,
        marker="o",
        markersize=7,
        label="Measured speedup",
    )
    axis.plot(
        threads,
        threads,
        color="#555555",
        linewidth=1.8,
        linestyle="--",
        label="Ideal linear speedup",
    )
    for thread_count, speedup in zip(threads, speedups):
        axis.annotate(
            f"{speedup:.2f}×",
            (thread_count, speedup),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axis.set_title(
        "ResNet-18 CIFAR-10 Speedup vs CPU Threads (FP32)",
        fontsize=14,
        weight="semibold",
        pad=12,
    )
    axis.set_xlabel("CPU thread count", fontsize=11)
    axis.set_ylabel("Speedup (1-thread time / measured time)", fontsize=11)
    axis.set_xticks(threads)
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    axis.legend(frameon=False)
    axis.margins(y=0.14)
    speedup_path = GRAPH_DIR / "speedup_vs_cpu_threads.png"
    figure.savefig(speedup_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Created {speedup_path}")

    _save_line_graph(
        "parallel_efficiency_vs_cpu_threads.png",
        "ResNet-18 CIFAR-10 Parallel Efficiency vs CPU Threads (FP32)",
        "Parallel efficiency (percent)",
        threads,
        efficiencies,
        "{:.1f}%",
    )

    print("\nDerived speedup and efficiency:")
    for thread_count, speedup, efficiency in zip(threads, speedups, efficiencies):
        print(
            f"  {thread_count:>2} threads: speedup={speedup:.3f}×, "
            f"efficiency={efficiency:.2f}%"
        )


def create_repeatability_graph(repeat_rows):
    """Compare the measured training time and throughput of both 4-thread runs."""
    run_names = list(REPEATABILITY_FILES)
    rows = [repeat_rows[run_name] for run_name in run_names]
    times = [row["_training_time"] for row in rows]
    throughputs = [row["_throughput"] for row in rows]
    colors = ["#1769aa", "#e07a24"]

    figure, axes = plt.subplots(1, 2, figsize=(11, 5.5), constrained_layout=True)
    panels = [
        (axes[0], times, "Training time (seconds)", "4-thread training time"),
        (axes[1], throughputs, "Throughput (images/second)", "4-thread throughput"),
    ]
    for axis, values, y_label, title in panels:
        bars = axis.bar(run_names, values, color=colors, width=0.62)
        axis.set_title(title, fontsize=13, weight="semibold", pad=10)
        axis.set_ylabel(y_label, fontsize=10)
        axis.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelsize=9)
        upper = max(values) * 1.18
        axis.set_ylim(0, upper)
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.2f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=9,
            )

    figure.suptitle(
        "ResNet-18 CIFAR-10 4-thread Repeatability (FP32)",
        fontsize=14,
        weight="semibold",
    )
    output_path = GRAPH_DIR / "thread4_repeatability_comparison.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Created {output_path}")


def main():
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    scaling_rows, repeat_rows = load_selected_results()
    create_scaling_graphs(scaling_rows)
    create_repeatability_graph(repeat_rows)


if __name__ == "__main__":
    main()
