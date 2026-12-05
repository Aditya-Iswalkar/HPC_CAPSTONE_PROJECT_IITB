import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

PROJECT = Path(__file__).resolve().parents[1]

active = json.loads(
    (PROJECT / "results/environment/active_run.json").read_text()
)
EXPERIMENT = PROJECT / "experiments" / active["run_id"]
ENVIRONMENT = EXPERIMENT / "results/environment"
EXECUTABLE = PROJECT / "build/matmul_openmp"

SIZES = [512, 1024, 2048]
THREADS = [1, 2, 4, 8]
TILE = 32
REPETITIONS = 10

ALL_METHODS = [
    "seq_ijk", "omp_ijk",
    "seq_ikj", "omp_ikj",
    "blocked_seq", "blocked_omp",
]
PARALLEL_METHODS = ["omp_ijk", "omp_ikj", "blocked_omp"]


def verify_build():
    fingerprints = json.loads(
        (ENVIRONMENT / "source_sha256.json").read_text()
    )

    for name, expected in fingerprints.items():
        actual = hashlib.sha256(
            (PROJECT / "code" / name).read_bytes()
        ).hexdigest()

        if actual != expected:
            raise RuntimeError(f"Source changed since compilation: {name}")

    expected = (
        ENVIRONMENT / "executable_sha256.txt"
    ).read_text().split()[0]

    actual = hashlib.sha256(EXECUTABLE.read_bytes()).hexdigest()

    if actual != expected:
        raise RuntimeError("Executable changed since compilation.")


def validate_csv(path, n, threads, methods):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != len(methods) * REPETITIONS:
        raise RuntimeError(f"Unexpected row count: {path}")

    if {row["implementation"] for row in rows} != set(methods):
        raise RuntimeError(f"Unexpected implementations: {path}")

    for name in methods:
        selected = [
            row for row in rows
            if row["implementation"] == name
        ]

        if (
            len(selected) != REPETITIONS
            or {int(row["trial"]) for row in selected}
            != set(range(REPETITIONS))
        ):
            raise RuntimeError(f"Incorrect trials for {name}: {path}")

        expected_threads = threads if name in PARALLEL_METHODS else 1
        expected_tile = TILE if name.startswith("blocked_") else 0

        for row in selected:
            if (
                int(row["n"]) != n
                or int(row["threads"]) != expected_threads
                or int(row["requested_threads"]) != threads
                or int(row["tile"]) != expected_tile
                or row["scope"] != "compute_with_zero"
                or int(row["execution_order"]) != methods.index(name)
            ):
                raise RuntimeError(f"Incorrect configuration: {path}")

            for field in ("seconds", "gflops", "max_abs_error"):
                value = float(row[field])
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite {field}: {path}")
                if field == "max_abs_error":
                    if value < 0:
                        raise RuntimeError(f"Negative error: {path}")
                elif value <= 0:
                    raise RuntimeError(f"Non-positive {field}: {path}")

    return len(rows)


def main():
    verify_build()

    raw = EXPERIMENT / "results/raw/primary"
    logs = EXPERIMENT / "results/logs/primary"

    if raw.exists() or logs.exists():
        raise RuntimeError(
            "Primary campaign folders already exist. "
            "Preserving existing evidence; do not delete them."
        )

    raw.mkdir(parents=True)
    logs.mkdir(parents=True)

    # Preserve the exact benchmark driver used for this campaign.
    (logs / "run_primary.py").write_bytes(
        Path(__file__).read_bytes()
    )

    base_env = os.environ.copy()
    base_env.update({
        "OMP_DYNAMIC": "FALSE",
        "OMP_PROC_BIND": "FALSE",
    })

    plan = {
        "sizes": SIZES,
        "threads": THREADS,
        "tile": TILE,
        "measured_repetitions": REPETITIONS,
        "warmups_per_implementation": 1,
        "order": "forward",
        "scope": "compute_with_zero",
        "openmp_environment": {
            key: value
            for key, value in base_env.items()
            if key.startswith(("OMP_", "GOMP_"))
        },
    }
    (logs / "campaign_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )

    total_rows = 0

    for n in SIZES:
        for threads in THREADS:
            # Run sequential controls once per size.
            selection = "all" if threads == 1 else "parallel"
            methods = ALL_METHODS if threads == 1 else PARALLEL_METHODS

            label = f"primary_n{n}_threads{threads}_tile{TILE}"
            output = raw / f"{label}.csv"

            env = base_env.copy()
            env["OMP_NUM_THREADS"] = str(threads)

            command = [
                str(EXECUTABLE),
                str(n),
                str(threads),
                str(TILE),
                str(REPETITIONS),
                str(output),
                selection,
                "forward",
            ]

            print(
                f"\nRunning N={n}, threads={threads}...",
                flush=True,
            )

            result = subprocess.run(
                command,
                cwd=PROJECT,
                env=env,
                capture_output=True,
                text=True,
            )

            (logs / f"{label}.log").write_text(
                "Command: " + shlex.join(command)
                + "\nOMP_NUM_THREADS=" + str(threads)
                + "\n\n" + result.stdout + result.stderr
            )

            print(result.stdout, flush=True)
            if result.stderr:
                print(result.stderr, flush=True)

            if result.returncode != 0:
                raise RuntimeError(f"Execution failed: {label}")

            count = validate_csv(output, n, threads, methods)
            total_rows += count
            print(f"CSV validation PASS: {count} rows.", flush=True)

    print("\nPrimary campaign complete.")
    print("12 benchmark CSV files validated.")
    print(f"{total_rows} timing rows saved.")


if __name__ == "__main__":
    main()