import csv
import json
import math
from pathlib import Path
import statistics

PROJECT = Path(__file__).resolve().parents[1]

active = json.loads(
    (PROJECT / "results/environment/active_run.json").read_text()
)
RUN_ID = active["run_id"]
EXPERIMENT = PROJECT / "experiments" / RUN_ID
RAW = EXPERIMENT / "results/raw/primary"
OUTPUT = PROJECT / "results/summary" / RUN_ID

METHODS = [
    "seq_ijk", "omp_ijk",
    "seq_ikj", "omp_ikj",
    "blocked_seq", "blocked_omp",
]
PARALLEL = ["omp_ijk", "omp_ikj", "blocked_omp"]
SIZES = [512, 1024, 2048]
THREADS = [1, 2, 4, 8]


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    files = sorted(RAW.glob("*.csv"))
    if len(files) != 12:
        raise RuntimeError(f"Expected 12 primary CSVs; found {len(files)}.")

    groups = {}
    total_rows = 0

    for path in files:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))

        if not rows:
            raise RuntimeError(f"Empty CSV: {path}")

        for row in rows:
            n = int(row["n"])
            name = row["implementation"]
            threads = int(row["threads"])

            if (
                n not in SIZES
                or name not in METHODS
                or row["scope"] != "compute_with_zero"
                or int(row["tile"]) != (
                    32 if name.startswith("blocked_") else 0
                )
                or (
                    name in PARALLEL
                    and threads != int(row["requested_threads"])
                )
                or (
                    name not in PARALLEL
                    and (
                        threads != 1
                        or int(row["requested_threads"]) != 1
                    )
                )
            ):
                raise RuntimeError(f"Unexpected configuration: {path}")

            seconds = float(row["seconds"])
            error = float(row["max_abs_error"])

            if (
                not math.isfinite(seconds)
                or seconds <= 0
                or not math.isfinite(error)
                or error < 0
            ):
                raise RuntimeError(f"Invalid numeric value: {path}")

            key = (n, name, threads)
            groups.setdefault(key, []).append(row)
            total_rows += 1

    expected_keys = {
        (n, name, threads)
        for n in SIZES
        for name in METHODS
        for threads in (THREADS if name in PARALLEL else [1])
    }

    if set(groups) != expected_keys or total_rows != 450:
        raise RuntimeError("Missing or unexpected primary measurements.")

    timing_rows = []
    means = {}

    for key in sorted(groups):
        n, name, threads = key
        rows = groups[key]

        if (
            len(rows) != 10
            or {int(row["trial"]) for row in rows} != set(range(10))
        ):
            raise RuntimeError(f"Incorrect trial records: {key}")

        values = [float(row["seconds"]) for row in rows]
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        means[key] = mean

        timing_rows.append({
            "n": n,
            "implementation": name,
            "threads": threads,
            "tile": 32 if name.startswith("blocked_") else 0,
            "scope": "compute_with_zero",
            "trials": len(values),
            "mean_ms": mean * 1000,
            "median_ms": statistics.median(values) * 1000,
            "sample_sd_ms": sd * 1000,
            "min_ms": min(values) * 1000,
            "max_ms": max(values) * 1000,
            "cv_percent": 100 * sd / mean,
            "gflops_from_mean_time": 2.0 * n**3 / (mean * 1e9),
            "max_abs_error": max(
                float(row["max_abs_error"]) for row in rows
            ),
        })

    scaling_rows = []

    for n in SIZES:
        for name in PARALLEL:
            baseline = means[(n, name, 1)]

            for threads in THREADS:
                seconds = means[(n, name, threads)]
                speedup = baseline / seconds

                scaling_rows.append({
                    "n": n,
                    "implementation": name,
                    "threads": threads,
                    "baseline": f"{name}_1_thread",
                    "speedup": speedup,
                    "efficiency_percent": 100 * speedup / threads,
                })

    if OUTPUT.exists():
        raise RuntimeError(
            f"Summary folder already exists; preserving it: {OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)

    write_csv(OUTPUT / "primary_timing_summary.csv", timing_rows)
    write_csv(OUTPUT / "primary_scaling_summary.csv", scaling_rows)

    # Preserve the analysis script used to produce these summaries.
    (OUTPUT / "analyze_results.py").write_bytes(
        Path(__file__).read_bytes()
    )

    print(f"Validated {len(files)} primary CSVs and {total_rows} rows.")
    print(f"Saved {len(timing_rows)} timing summary rows.")
    print(f"Saved {len(scaling_rows)} scaling summary rows.")

    print("\nOPENMP IKJ SCALING")
    for row in scaling_rows:
        if row["implementation"] == "omp_ikj":
            print(
                f"N={row['n']:4d} | threads={row['threads']} | "
                f"speedup={row['speedup']:.3f}x | "
                f"efficiency={row['efficiency_percent']:.1f}%"
            )

    print("\nOutput folder:", OUTPUT)


if __name__ == "__main__":
    main()