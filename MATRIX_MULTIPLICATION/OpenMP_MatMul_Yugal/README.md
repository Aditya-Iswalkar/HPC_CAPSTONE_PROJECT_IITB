# OpenMP Matrix Multiplication

CPU matrix multiplication study for an HPC capstone, comparing loop order, OpenMP threading and cache blocking. Six C++ implementations use contiguous row-major FP32 matrices: `seq_ijk`, `omp_ijk`, `seq_ikj`, `omp_ikj`, `blocked_seq` and `blocked_omp`.

## Recorded results

Run: `20261203T195448578812Z`. Intel Core Ultra 5 125U under WSL2, 14 available logical processors, up to eight OpenMP threads; g++ 15.2.0 with `-O3 -std=c++17 -fopenmp`. The virtualized topology does not establish a physical-core count.

| N | Sequential ijk (ms) | Sequential ikj (ms) | OpenMP ikj, 8 threads (ms) | Same-method OpenMP speedup |
| --- | ---: | ---: | ---: | ---: |
| 512 | 101.907 | 16.246 | 3.012 | 3.951x |
| 1024 | 2637.284 | 133.385 | 36.988 | 2.722x |
| 2048 | 35610.179 | 2638.854 | 491.920 | 4.459x |

Means of ten measured trials after one warmup. Speedup uses `omp_ikj` at one thread divided by that same method at eight threads. Timing includes serial output zeroing, dispatch, multiplication and OpenMP entry/completion; allocation, input generation, reference calculation, validation and CSV output are excluded.

Loop reordering produced the largest improvement. Eight-thread `omp_ikj` was the fastest primary method at each tested size. Tile-32 blocking did not improve on it. Exploratory tile-64 and reversed-order checks are preserved separately; they do not establish a universally optimal tile size.

## Build and quick correctness run

Use Linux or Ubuntu WSL with g++ and GNU OpenMP installed. From the repository root:

```bash
mkdir -p build
g++ -O3 -std=c++17 -fopenmp code/openmp_check.cpp -o build/openmp_check
./build/openmp_check
g++ -O3 -std=c++17 -fopenmp code/matmul_openmp.cpp -o build/matmul_openmp
OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE ./build/matmul_openmp 33 4 16 2 build/smoke_local.csv all forward
```

The executable refuses to overwrite an existing CSV. Choose a new output filename for another run. Arguments: dimension, requested threads, tile dimension, repetitions, output CSV, optional method (`all`, `parallel`, or one implementation), optional order (`forward` or `reverse`).

## Evidence and analysis

- `code/`: numerical utilities, OpenMP runtime probe, kernels and benchmark driver.
- `scripts/`: environment capture, guarded primary benchmark, analysis and plotting.
- `experiments/20261203T195448578812Z/`: source snapshots, raw timings, execution logs, environment records and sanitizer evidence.
- `results/summary/20261203T195448578812Z/`: 45 timing summaries and 36 scaling summaries.
- `graphs/20261203T195448578812Z/`: execution time, speedup, efficiency and tile sensitivity.
- `requirements.txt`: recorded Python analysis dependencies.
- `evidence_manifest.json`: SHA-256 hashes of the original 208 archived payload files; it describes the original archive, not this publication's added README or changed ignore rules.

All 450 primary trial outputs and 324 boundary trial outputs passed numerical validation against an independent double-precision reference. The 54 boundary configurations cover non-divisible dimensions and tiles. AddressSanitizer and UndefinedBehaviorSanitizer completed the recorded small diagnostic workload without reported errors. These tools do not prove race freedom; the kernels assign disjoint output rows or row blocks to workers.

Analysis can be regenerated without rerunning multiplication. Create a separate copy of the project, preserve the archived summaries and graphs elsewhere in that copy, then run `python scripts/analyze_results.py` followed by `python scripts/plot_results.py`. Both scripts refuse to overwrite their output directories. Never remove the original evidence.

For new benchmarks, create a new run with `scripts/record_environment.py`, compile and record the new source/executable fingerprints and build command before using `scripts/run_primary.py`. That driver deliberately rejects mismatched fingerprints and existing campaign directories. The archived executable is excluded, so its recorded binary hash cannot be validated from this repository alone.

## Interpretation limits

These are laptop measurements under WSL2, with fixed primary execution order and no processor binding. Trials within a campaign are repeated measurements, not independent machine sessions. No hardware-counter profiling, controlled BLAS comparison or CPU race-detector result is claimed. CUDA measurements from another device and timing scope are a separate study.

Personal reference guides, assessment reports, course material, environments, compiled binaries and export ZIPs are excluded from the public project.
