# Aligned CPU-comparison experiment (GPU FP32 and GPU FP16 AMP)

Added 4 December 2026. This explains, in plain English, how and why the GPU experiment was changed so that it can be compared fairly with Aditya's completed CPU FP32 experiment (`member_1_resnet_cpu`).

## 1. Why this was needed

Aditya's CPU run and the first GPU runs did not use the same data or the same method:

| | CPU run (reference) | First GPU runs (28 Nov) |
|---|---|---|
| Training images | 45,000 (split off from the 50,000) | all 50,000 |
| Validation images | 5,000 | none |
| Model chosen for testing | the epoch with the lowest validation loss (epoch 8) | no choice made; the test set was scored after every epoch and the best score was reported |
| Test evaluation | once, at the end | every epoch |
| Throughput | 45,000 ÷ epoch time | 50,000 ÷ epoch time |

So the two sets of numbers answered slightly different questions. Choosing the best test score is also a form of cheating: the test set is supposed to be looked at only once, after every decision has been made. The aligned experiment fixes all of this. The earlier GPU results are kept as they were; they are still valid for the GPU-only FP32 vs AMP speed study but should not be used for the CPU vs GPU comparison.

## 2. What was changed (all additions; no old file's behaviour changed)

| File | What and why |
|---|---|
| `code/config.py` | New block at the end: split sizes and seeds, GPU data-loading options, output folder, and Aditya's reference numbers. Everything above it is unchanged. |
| `code/dataset.py` | New function `get_cifar10_split_loaders()`, a step-by-step copy of Aditya's loader (same split call, same seed, separate shuffle generator). It also saves the split to a file, or checks against that file if it already exists. New `load_split_subsets()` rebuilds the split from the file. The old `get_cifar10_loaders()` is untouched. |
| `code/train_aligned.py` | New training script for Experiment A (FP32) and Experiment B (FP16 AMP). Train, then validate, then save a checkpoint only on a strictly better validation loss, and after 10 epochs test the best checkpoint once. |
| `code/test_aligned.py` | New checks (see section 8). |
| `code/plot_aligned.py` | New: the 8 graphs and the three-way comparison report. |
| `notebooks/Himanshu_ResNet18_GPU_Aligned_Colab.ipynb` | New Colab notebook with a smoke-test stop before the full runs. |
| `documentation/aligned_cpu_comparison.md` | This file. |

## 3. What is identical to the CPU run

* **Model:** torchvision ResNet-18, random start, 3×3 first convolution (stride 1, padding 1, no bias), no max-pool, final layer 512 → 10. 11,173,962 trainable parameters.
* **Starting weights:** the seed is set to 42, the loaders are built, then the model is built on the CPU, in the same order as Aditya's script. So both runs start from the same numbers.
* **Data:** CIFAR-10. The 50,000 training images are split with `random_split(..., [45000, 5000], generator=torch.Generator().manual_seed(42))`. The training shuffle uses its **own** generator, also seeded 42 (Aditya uses two separate generators, so we do too). Validation and test are not shuffled. ToTensor + Normalize with mean (0.4914, 0.4822, 0.4465) and std (0.2470, 0.2435, 0.2616). No augmentation.
* **Training:** batch 128 (the last batch of 72 images is kept), 10 epochs, SGD with lr 0.1, momentum 0.9, weight decay 0.0005, CrossEntropyLoss. No scheduler, no clipping, no accumulation, one optimiser step per batch.
* **Metrics:** training and validation loss and accuracy are weighted by the number of images in each batch.
* **Checkpoint:** saved only when the validation loss is strictly lower than the best so far (a tie does not count).
* **Test:** after all 10 epochs, the best checkpoint is loaded and scored once on the official 10,000 test images. We record loss, accuracy, number correct, number of images, time and images per second.

## 4. What differs, and why (hardware reasons only)

| Setting | CPU | GPU | Why |
|---|---|---|---|
| Device | Apple M4 CPU, 4 threads | NVIDIA Tesla T4 | the point of the study |
| DataLoader workers | 0 (main process) | 2 | with 0 workers the fast GPU waits for the CPU to prepare each batch. Colab gives 2 vCPUs. |
| `pin_memory` | off | on | page-locked memory lets copies to the GPU go faster |
| `non_blocking` copies | n/a | on | the copy to the GPU can overlap with other work |
| `persistent_workers` | n/a | **off on purpose** | see below |
| `cudnn.benchmark` | n/a | on | cuDNN tries several convolution algorithms and keeps the fastest |
| Untimed warm-up | none | 20 synthetic steps, weights reset afterwards | see section 5 |
| NaN/Inf checks | every gradient and weight after every batch, inside the timer | loss checked once per epoch | per-batch checks on the GPU would force hundreds of CPU-GPU waits per step and ruin the timing |
| Per-batch `loss.item()` | yes | no (totals kept on the GPU) | `.item()` makes the CPU wait for the GPU every batch |

None of these changes which images are used, in which order, or how the model learns. They only change how fast batches arrive.

**Why `persistent_workers` is off.** Each time a DataLoader starts an epoch, PyTorch takes one random number from the shuffle generator to seed its worker processes. With `persistent_workers=True` the workers are started only once, so from epoch 2 the generator is one step behind Aditya's, and the images come in a different order. We tested this: with 2 non-persistent workers the order is identical to Aditya's 0-worker loader in every epoch, but with persistent workers it differs from epoch 2. The cost is that 2 worker processes restart at the start of each epoch (well under a second, and inside the timer, as data loading is in Aditya's).

CPU thread settings (`torch.get_num_threads()` and `torch.get_num_interop_threads()`) are recorded in each run's config file.

## 5. How the GPU timer works (CUDA synchronisation)

When Python tells the GPU to do something, the call returns almost straight away and the GPU does the work later, in a queue. If we simply read the clock before and after the loop, we would partly measure how fast Python can *queue* work, not how fast the GPU *finishes* it.

So each epoch does:

1. `torch.cuda.synchronize()`: wait until the GPU has finished everything queued earlier.
2. Start the timer.
3. Go through the training DataLoader: copy each batch to the GPU, forward pass, loss, backward pass, optimiser step.
4. `torch.cuda.synchronize()`: wait until the GPU has really finished the last batch.
5. Stop the timer.

Validation, checkpoint writing and the test run all happen after the timer stops, just like the CPU run. Throughput = 45,000 ÷ epoch time. CUDA events also time the same interval on the GPU's own clock, as a cross-check (`cuda_event_train_time_s`).

**Warm-up.** The first time a GPU runs a model, it spends extra time setting up (creating the CUDA context and letting cuDNN choose algorithms for each new input size). To keep that out of epoch 1, the script runs 20 training steps on random tensors before epoch 1. It also runs the odd last-batch sizes: 72 training images, 8 validation images and 16 test images. These steps change the weights, so afterwards the script puts the original weights back, makes a new optimiser and GradScaler, and checks bit-for-bit that the weights are exactly the starting weights (`weights_restored_bit_identical` in the config file). Random tensors are used rather than real batches, so the data order is not touched. The warm-up time is recorded but not included in training time.

## 6. How FP16 AMP and gradient scaling work

**FP32** uses 32 bits for every number. **FP16** uses 16 bits: it takes half the memory and runs on the T4's Tensor Cores, which do FP16 matrix maths much faster. FP16 has a much smaller range, though. The smallest positive FP16 number is about 6 × 10⁻⁸, and gradients smaller than that become zero ("underflow").

**Automatic Mixed Precision (AMP)** uses `torch.autocast(device_type="cuda", dtype=torch.float16)`. Inside it, PyTorch runs the operations that are safe and fast in FP16 (convolutions, matrix multiplies) in FP16, and keeps the sensitive ones (such as the softmax inside the loss, and the sums) in FP32. The model's master weights stay in FP32.

**GradScaler** fixes underflow:
1. `scaler.scale(loss).backward()`: multiply the loss by a large number (65,536 to start) before the backward pass, so every gradient is multiplied too and stays above the underflow limit.
2. `scaler.step(optimizer)`: divide the gradients back down. If any gradient is infinite or NaN (the scale was too big), skip this step.
3. `scaler.update()`: if a step was skipped, halve the scale. After 2,000 good steps in a row, double it.

The GradScaler scale at the end of every epoch is recorded (`grad_scale_end`). If it went down, at least one step was skipped. Validation and test of the AMP model run under the same FP16 autocast as training. The loss is computed in FP32 by autocast and the totals are added up in FP32, so the numbers are safe. The FP32 experiment uses no autocast and no GradScaler, and TF32 is switched off so that FP32 really is FP32 (the T4 has no TF32 anyway).

### What happens if a validation or test loss is not a finite number

The CPU script stops with an error when a loss is NaN or infinite. The GPU script handles it in two ways:

* **Training loss** that is NaN or infinite (checked at the end of each epoch) still stops the run, just as on the CPU.
* **Validation or test loss** that is NaN or infinite is *recorded* rather than stopping the run. It is marked `val_loss_finite = False` (or `test_loss_finite = False`) and a warning goes in the log and the report. An epoch like that can never be chosen as the checkpoint, because NaN or infinity is never "strictly lower". If no epoch at all has a finite validation loss, the run stops with an error, because there is nothing valid to test.

Why: during the Colab smoke test (4 batches per epoch at lr 0.1), the FP16 AMP model's validation loss overflowed. After only a few large steps, BatchNorm's running averages are far from settled, so in evaluation mode the activations become huge. The FP32 tiny run showed validation losses of 31, 8,911 and 1,993 for the same reason. FP16 cannot hold numbers above 65,504, so in FP16 those activations become infinity. This is a smoke-test artefact, not a bug in the model or the AMP code. In a properly trained network the activations are thousands of times smaller. Recording and flagging the value is honest, and it does not change anything in a normal full run: if every value is finite, the behaviour is identical to the CPU script.

## 7. How to run

In Colab (T4), open `notebooks/Himanshu_ResNet18_GPU_Aligned_Colab.ipynb` and run it top to bottom. Or, from `code/`:

```bash
python test_aligned.py                          # checks (uses the GPU if present)
python train_aligned.py --precision FP32 --smoke       # quick check, 2 epochs x 20 batches
python train_aligned.py --precision AMP_FP16 --smoke
python train_aligned.py --precision FP32        # Experiment A, full 10 epochs
python train_aligned.py --precision AMP_FP16    # Experiment B, full 10 epochs
python plot_aligned.py                          # graphs + comparison report
```

Options: `--num-workers N`, `--no-pin-memory`, `--no-non-blocking`, `--warmup-steps N`. Every value used is written to the run's config JSON. Batch size, learning rate, optimiser and model cannot be changed from the command line on purpose.

**Reproducing.** Run both experiments in the same Colab session (same GPU and same CPU load). The first run writes `split_indices/cifar10_train45000_val5000_seed42.json`. Every later run makes the split again and stops with an error if it does not match that file. Smoke runs keep their own copy under `smoke/`.

**Reusing the split in a future experiment:**

```python
from dataset import load_split_subsets
train_subset, val_subset = load_split_subsets(
    "../results/split_indices/cifar10_train45000_val5000_seed42.json")
```
This gives exactly the same 45,000 / 5,000 images on any PyTorch version.

## 8. Checks (`test_aligned.py`)

* Model: 11,173,962 parameters, output `[128, 10]`, correct first layer, max-pool removed.
* Split: 45,000 / 5,000 / 10,000; train and validation do not overlap and together cover all 50,000; making the split again gives the same indices; validation and test are not shuffled; the last partial batch is kept.
* Shuffle order: 2 non-persistent workers give the same image order as the CPU's 0-worker loader in epochs 1-3; persistent workers would not.
* Rules: a tie in validation loss does not save a checkpoint; in the code, the order is sync → start timer → training loop → sync → stop timer → validation; the test loader is used once, after the epoch loop.
* Tiny real run of each precision: train then validate in every epoch, checkpoints only on strict improvement, test exactly once and last, warm-up reset bit-identical.

## 9. Output files and how to read them

Everything goes into `results/`. Each run has an ID like `aligned_fp32_20261204_101500_1a2b3c4d`, and files are created in "must not exist" mode, so a repeat run can never overwrite an earlier one.

| Folder / file | Contents |
|---|---|
| `training_logs/<run>_epochs.csv` | one row per epoch: training loss and accuracy, validation loss and accuracy, `epoch_train_time_s`, `cuda_event_train_time_s`, `train_throughput_img_s` (45,000 ÷ time), `val_time_s`, learning rate, `peak_mem_allocated_mb`, `peak_mem_reserved_mb`, GradScaler scale, and whether a checkpoint was saved |
| `training_logs/<run>.log` | the same, as readable text |
| `test_evaluations/<run>_test.csv` | best epoch, best validation loss and accuracy, test loss, accuracy, number correct, number of images, evaluation time, test images per second |
| `checkpoints/<run>_best.pth` | weights of the best-validation-loss epoch, plus metadata |
| `configs/<run>_config.json` | every setting, GPU name, CUDA, PyTorch and torchvision versions, CPU threads, AMP and GradScaler settings, warm-up details, split hashes, and at the end a summary (total training time, best epoch, test results) |
| `split_indices/cifar10_train45000_val5000_seed42.json` | the 45,000 and 5,000 indices, their SHA-256 hashes and the PyTorch version |
| `graphs/aligned_01..08_*.png` | training loss, validation loss, training accuracy, validation accuracy, epoch time, throughput, GPU memory, test accuracy |
| `reports/comparison_report_<time>.md` and `comparison_table_<time>.csv` | the three-way comparison |
| `smoke/...` | smoke-test runs, kept apart from the real results and ignored by `plot_aligned.py` |

**Memory: allocated vs reserved.** *Allocated* is the memory actually holding tensors (weights, activations, gradients) at its highest point in the epoch. *Reserved* is what PyTorch's memory cache has taken from the GPU, which is always at least as large, because PyTorch keeps freed blocks to reuse later. `nvidia-smi` shows something close to reserved plus the CUDA context. The peak is reset at the start of each epoch and read straight after training, so it is the training peak.

**Reading the graphs.** Graphs 5 and 6 use a log scale, because the CPU is about 20 times slower; equal gaps on a log scale mean equal ratios. The ring in graphs 2 and 4 marks the epoch whose checkpoint was tested. Throughput is images per second, not "GPU utilisation" (how busy the GPU was is a different measurement). Training throughput and test throughput measure different work (training does forward + backward + update; test does forward only), so never compare one with the other.

## 10. How to read the three comparisons

1. **CPU FP32 vs GPU FP32**: same precision and method, different hardware. It is still a whole-system comparison: the processor, the maths libraries, the data-loading settings and the CPU's per-batch NaN checks all differ.
2. **GPU FP32 vs GPU FP16 AMP**: the same GPU, the same session and the same settings. Only precision changes, so this is the cleanest comparison.
3. **CPU FP32 vs GPU FP16 AMP**: the hardware and the precision both change, so the speed-up cannot be credited to the GPU alone. Use comparisons 1 and 2 to split it into its two parts.

Accuracy will be close but not identical between CPU and GPU, even with the same starting weights and data order. The GPU adds numbers in a different order and cuDNN picks algorithms by speed, so tiny rounding differences grow over 3,520 optimiser steps. Each result comes from one run, so a difference of a few tenths of a percent is within run-to-run noise.

## 11. Limitations

* **Split membership is reproduced by procedure, not verified.** Aditya's run did not save its train/validation indices. We use the identical call, seed and dataset order, so the split should be the same, but we cannot prove it matches his historical run. Our indices are saved so that all future GPU runs are provably identical to each other. Aditya could confirm the match by printing `first_10_train_indices` and `train_sha256` from his loader with his PyTorch version.
* One run per configuration, so there are no error bars.
* Colab T4 speed changes between sessions (shared machines, clock throttling).
* Aditya's CPU epoch times range from 571 s to 939 s (laptop heat and background load), so the CPU mean is noisy.
* The CPU timer includes his per-batch NaN/Inf checks; the GPU timer does not.
