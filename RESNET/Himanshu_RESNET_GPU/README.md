# Himanshu — ResNet-18 GPU (FP32 vs FP16 AMP) on CIFAR-10

This module trains the same CIFAR-10-adapted ResNet-18 as Aditya's CPU module (`member_1_resnet_cpu/`) on an NVIDIA Tesla T4 GPU in Google Colab. It compares full FP32 training with FP16 Automatic Mixed Precision (AMP), and uses exactly the same data split, optimiser, epoch count, checkpoint rule and single test evaluation as the CPU run, so the three results can be compared directly.

## Contents

| Path | Purpose |
|---|---|
| `code/model.py` | Builds the CIFAR-10 ResNet-18 (identical to the CPU module) |
| `code/dataset.py` | Loads CIFAR-10 and returns the 45,000 / 5,000 training/validation split and the official test DataLoader; saves and verifies the split indices |
| `code/config.py` | Shared model, dataset, optimiser and GPU settings, plus the CPU reference numbers used in the comparison |
| `code/train_aligned.py` | Runs a new FP32 or AMP experiment: trains, validates every epoch, keeps the best-validation-loss checkpoint and tests it once |
| `code/plot_aligned.py` | Generates the eight comparison graphs and the comparison report/table from the result files |
| `code/test_aligned.py` | Checks the split, shuffle order, timing order, checkpoint rule and a tiny run of both precisions |
| `code/test_model.py`, `code/test_gpu.py`, `code/test_config.py` | Quick model, GPU and configuration checks |
| `code/utils.py` | Seeding, timing and CSV helpers |
| `code/requirements_gpu.txt` | Extra packages needed on Colab |
| `notebooks/Himanshu_ResNet18_GPU_Aligned_Colab.ipynb` | Colab notebook that runs the checks, both experiments and the graphs |
| `results/training_logs/` | Per-epoch CSV records and console logs for both runs |
| `results/checkpoints/` | Best-validation-loss checkpoint for each run |
| `results/test_evaluations/` | Official test-set evaluation CSV for each run |
| `results/configs/` | Full run configuration and environment (GPU, CUDA, cuDNN, PyTorch versions) |
| `results/split_indices/` | The saved 45,000 / 5,000 split indices with their SHA-256 hash |
| `results/reports/` | CPU vs GPU FP32 vs GPU AMP comparison report and table |
| `graphs/` | Eight comparison graphs (`aligned_01` to `aligned_08`) |
| `documentation/` | Setup, methodology, implementation notes, observations, plain-English explanation and final report |

CIFAR-10 data is stored at the repository-level `common/data/` path, outside this module, the same as the CPU module.

## Results at a glance

| | CPU FP32 (Aditya) | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Best epoch (lowest validation loss) | 8 | 7 | 6 |
| Test accuracy | 78.45% | 79.50% | 78.50% |
| Mean epoch training time | 705.85 s | 33.25 s | 17.64 s |
| Training throughput | 65.0 img/s | 1,354 img/s | 2,552 img/s |
| Peak GPU memory allocated | n/a | 748 MB | 443 MB |

GPU FP32 is 21.2× faster than CPU FP32, AMP is 1.88× faster than GPU FP32, and AMP is 40.0× faster than the CPU. Test accuracy is the same within run-to-run noise. The CPU and GPU are different machines, so CPU vs GPU is a platform comparison.

## Running on Google Colab

Open `notebooks/Himanshu_ResNet18_GPU_Aligned_Colab.ipynb`, choose *Runtime → Change runtime type → T4 GPU*, and run the cells in order. The full 10-epoch runs only start when `RUN_FULL = True`.

From the module's `code/` folder the same steps are:

```sh
python test_aligned.py                       # checks
python train_aligned.py --precision FP32     # Experiment A
python train_aligned.py --precision AMP_FP16 # Experiment B
python plot_aligned.py                       # graphs + comparison report
```

Each training run gets a new Run ID and creates new result files; it never overwrites earlier ones. `--smoke` runs 2 short epochs into `results/smoke/` for a quick check. A new run will not reproduce the exact timings, because GPU timing varies between Colab sessions.
