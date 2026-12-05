"""Record the local environment before OpenMP experiments."""

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parents[1]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    run_dir = project / "experiments" / run_id

    for folder in [
        "code",
        "results/raw",
        "results/logs",
        "results/environment",
        "profiling",
    ]:
        (run_dir / folder).mkdir(parents=True, exist_ok=True)

    environment_dir = run_dir / "results/environment"

    commands = {
        "ubuntu_version.txt": ["cat", "/etc/os-release"],
        "cpu_details.txt": ["lscpu"],
        "available_processors.txt": ["nproc"],
        "memory.txt": ["free", "-h"],
        "compiler_version.txt": ["g++", "--version"],
        "openmp_library_path.txt": [
            "g++", "-print-file-name=libgomp.so"
        ],
        "python_packages.txt": [
            sys.executable, "-m", "pip", "freeze"
        ],
        "git_version.txt": ["git", "--version"],
    }

    for filename, command in commands.items():
        result = subprocess.run(
            command,
            input="",
            capture_output=True,
            text=True,
            check=True,
        )

        (environment_dir / filename).write_text(
            result.stdout + result.stderr,
            encoding="utf-8",
        )

    # Check which OpenMP version macro the compiler exposes.
    macro_result = subprocess.run(
        ["g++", "-fopenmp", "-dM", "-E", "-x", "c++", "-"],
        input="",
        capture_output=True,
        text=True,
        check=True,
    )

    openmp_macro = [
        line for line in macro_result.stdout.splitlines()
        if line.startswith("#define _OPENMP ")
    ]

    if not openmp_macro:
        raise RuntimeError(
            "The compiler did not expose the OpenMP macro."
        )

    (environment_dir / "openmp_macro.txt").write_text(
        "\n".join(openmp_macro) + "\n",
        encoding="utf-8",
    )

    affinity = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None
    )

    metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "logical_cpu_count": os.cpu_count(),
        "process_cpu_affinity": affinity,
        "openmp_environment": {
            name: os.environ.get(name)
            for name in [
                "OMP_NUM_THREADS",
                "OMP_DYNAMIC",
                "OMP_THREAD_LIMIT",
                "OMP_PROC_BIND",
                "OMP_PLACES",
            ]
        },
        "openmp_macro": openmp_macro[0],
    }

    (environment_dir / "session.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # Remember the active run for subsequent standalone scripts.
    active_file = project / "results/environment/active_run.json"
    active_file.parent.mkdir(parents=True, exist_ok=True)
    active_file.write_text(
        json.dumps({"run_id": run_id}, indent=2),
        encoding="utf-8",
    )

    print("Environment recorded.")
    print("Run ID:", run_id)
    print("Experiment folder:", run_dir)
    print("OpenMP compiler macro:", openmp_macro[0])
    print("CPU affinity:", affinity)
    print("Python:", sys.executable)


if __name__ == "__main__":
    main()