# ResNet-18 CPU Multithreading

## Environment Setup and Hardware Specifications

## 1. Project Information

**Project title:** Performance Optimisation of ResNet-18 Training on CIFAR-10 and Parallel Matrix Multiplication Using CPU Multithreading and GPU Acceleration.

**Assigned module:** ResNet-18 CPU Multithreading.

**Objective:** Evaluate the effect of CPU thread configurations on ResNet-18 training performance using the CIFAR-10 dataset.

## 2. Hardware Specifications

| Specification | Details |
|---|---|
| Manufacturer | Apple |
| Processor | Apple M4 |
| CPU architecture | ARM64 |
| Total CPU cores | 10 |
| Performance cores | 4 |
| Efficiency cores | 6 |
| Physical CPU count reported | 10 |
| Logical CPU count reported | 10 |
| Unified memory | 16 GB |

## 3. Operating System

| Specification | Details |
|---|---|
| Operating system | macOS |
| Version | 26.5.1 | 

## 4. Python Environment

| Component | Version / Details |
|---|---|
| Python | 3.13.5 |
| Python distribution | Anaconda-packaged Python |
| Python compiler | Clang 14.0.6 |
| Virtual environment | Python venv |
| Package manager | pip 26.3 |
| Environment directory | `.venv` |

## 5. Installed Libraries and Versions

The following versions were verified using Python's `importlib.metadata`:

| Library | Installed version | Purpose |
|---|---:|---|
| PyTorch | 2.15.0 | Deep learning framework and CPU training |
| torchvision | 0.29.2 | CIFAR-10 dataset and computer vision utilities |
| NumPy | 2.5.5 | Numerical operations |
| pandas | 3.1.1 | Experiment results and tabular data |
| Matplotlib | 3.11.2 | Graphs and visualisation |
| scikit-learn | 1.9.1 | Data splitting and evaluation utilities |
| tqdm | 4.70.1 | Training progress display |
| Jupyter | 1.1.1 | Interactive development |
| JupyterLab | 4.6.6 | Interactive development environment |
| Notebook | 7.6.5 | Jupyter Notebook interface |
| pip | 26.3 | Python package management |


## 6. Hardware and Framework Verification

The following capabilities were checked:

- PyTorch import and installation.
- CPU availability.
- CUDA availability.
- Apple Metal Performance Shaders (MPS) availability.
- CPU thread count.

CUDA was unavailable on this Apple Silicon system. MPS was available.

Although MPS is supported, this assigned module deliberately uses CPU execution. The Apple GPU will not be used.

## 7. Project Directory

Project root:

```text
/Users/adityaiswalkar/HPC_CAPSTONE
```

Member 1 directory:

```text
member_1_resnet_cpu/
├── README.md
├── code/
│   ├── model.py, dataset.py, config.py
│   ├── train.py, evaluate_test.py
│   └── graph-generation and validation scripts
├── documentation/
│   ├── member_1_final_report.md and .docx
│   ├── explanation.md
│   └── setup, methodology, implementation and observations
├── graphs/                    # seven report figures
├── profiling/                 # exists; empty (no profiling evidence collected)
└── results/
    ├── checkpoints/
    ├── test_evaluations/
    └── training_logs/
        └── archive/
```

## 8. Completed Experiment Configuration

All reported experiments used CPU execution and FP32 precision. The completed experiments were:

| Experiment | Completed configuration |
|---|---:|
| One-epoch thread scaling | 1, 2, 4, 6, 8, 10, 12 and 16 threads; one run per setting |
| Four-thread repeatability | One additional one-epoch run at 4 threads |
| Ten-epoch learning curve | 10 epochs at 4 threads |

The one-epoch source CSVs are in `results/training_logs/archive/`. Two ten-epoch CSVs are in `results/training_logs/`: `20261129_204435_fp32_threads4_22e7a595554e42c694b1e652e1ed3b01.csv` is the selected report run and source of its learning-curve results; `20261128_231942_fp32_threads4_77863e4a.csv` is a complete additional run retained as unreported raw data. The official test-evaluation CSV and selected checkpoint are in `results/test_evaluations/` and `results/checkpoints/`.

CUDA was unavailable. MPS was available but was not used in these experiments.

## 9. Using the Existing Python Environment

From the repository root, activate the existing virtual environment and confirm the interpreter:

```sh
source .venv/bin/activate
python --version
python -m pip --version
```

The root `requirements.txt` records the installed package versions. To create a fresh environment from the recorded requirements, use:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

These setup commands do not reproduce historical timing results. CPU scheduling, system load and thermal conditions can change measured runtimes.

## 10. Dataset and Results Locations

The CIFAR-10 files are stored at `common/data/`. Training CSVs are under `member_1_resnet_cpu/results/training_logs/`; checkpoints and test-evaluation CSVs are under their corresponding `results/` subdirectories. The seven report graphs are under `member_1_resnet_cpu/graphs/`.

The experiments did not record CPU utilisation, per-core utilisation, temperature, power consumption or runtime memory use. Separate console or per-epoch text training logs were not retained; the CSV files contain structured measurement records, not console logs. The `profiling/` directory exists but is empty.

