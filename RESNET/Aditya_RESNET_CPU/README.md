# Member 1 — ResNet-18 CPU on CIFAR-10

This module implements a CIFAR-10-adapted ResNet-18, CPU training in FP32, thread-scaling and learning-curve analysis, and a separate official test-set evaluator.

## Contents

| Path | Purpose |
|---|---|
| `code/model.py` | Builds the CIFAR-10 ResNet-18 architecture |
| `code/dataset.py` | Loads CIFAR-10 and returns training, validation and official test DataLoaders |
| `code/config.py` | Shared model, dataset and optimizer configuration |
| `code/train.py` | Runs a new training experiment and records CSV/checkpoint artifacts |
| `code/evaluate_test.py` | Evaluates the checkpoint selected by its configured Run ID on the official test set |
| `code/generate_performance_graphs.py` | Generates thread-scaling and repeatability graphs from selected CSV records |
| `code/generate_learning_curve_graphs.py` | Generates learning-curve graphs from the configured ten-epoch CSV |
| `results/training_logs/` | Structured per-run CSV measurements, including the selected and additional ten-epoch runs; archived one-epoch runs and the combined one-epoch summary |
| `results/checkpoints/` | Saved best-validation-loss model checkpoint(s) |
| `results/test_evaluations/` | Official test-evaluation CSV records |
| `graphs/` | Seven existing report graphs |
| `documentation/` | Setup, methodology, implementation notes, observations and final reports |

CIFAR-10 data is stored at the repository-level `common/data/` path, outside this module directory. Separate console or per-epoch text training logs were not retained; the CSV files are structured metric records, not console logs. The `profiling/` directory exists but contains no profiling artifacts.

## Existing Python Environment

From the repository root, activate the existing virtual environment:

```sh
source .venv/bin/activate
```

The recorded environment uses Python 3.13.5 and the package versions listed in the root `requirements.txt` and `documentation/environment_setup.md`.

## Starting a New Training Run

From the repository root, this example starts a **new** one-epoch four-thread run:

```sh
python member_1_resnet_cpu/code/train.py --precision FP32 --threads 4 --epochs 1
```

Change `--threads` and `--epochs` to configure another new run. The script assigns a new Run ID and creates new result files. This command does not reproduce an old run or guarantee identical timing results.

The official test evaluator is:

```sh
python member_1_resnet_cpu/code/evaluate_test.py
```

It uses the Run ID configured in `code/evaluate_test.py` and writes a new evaluation CSV. Check that configured checkpoint before evaluating; the evaluator does not automatically select the checkpoint from an arbitrary new training run.
