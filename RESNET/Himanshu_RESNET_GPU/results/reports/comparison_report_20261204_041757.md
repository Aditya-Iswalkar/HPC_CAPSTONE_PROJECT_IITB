# Aligned comparison: CPU FP32 vs GPU FP32 vs GPU FP16 AMP

Generated 2026-12-04T04:17:57 by `plot_aligned.py`.
GPU runs: FP32 `aligned_fp32_20261204_035629_a17a549e`, AMP `aligned_amp_fp16_20261204_040526_869de5f4` on Tesla T4 (PyTorch 2.14.1+cu130, CUDA 13.0).
CPU run: `22e7a595554e42c694b1e652e1ed3b01` (Aditya, CPU FP32 (Apple M4, 4 threads)), historical reference, not re-run.

All three use the same model, the same 45,000 / 5,000 `random_split` procedure with seed 42, the same preprocessing, batch 128, 10 epochs, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), validation after every epoch, checkpoint on strictly lower validation loss, and one test evaluation of that checkpoint.

## Results

| | CPU FP32 (reference) | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Best validation epoch | 8 | 7 | 6 |
| Best validation loss | 0.609238 | 0.608136 | 0.613917 |
| Validation accuracy at that epoch (%) | 79.54 | 79.10 | 78.62 |
| Test loss | 0.634096 | 0.618501 | 0.630045 |
| Test accuracy (%) | 78.45 | 79.50 | 78.50 |
| Correct test predictions | 7,845 | 7,950 | 7,850 |
| Test images | 10,000 | 10,000 | 10,000 |
| Test evaluation time (s) | 42.303 | 2.334 | 3.232 |
| Test throughput (img/s, inference) | 236.4 | 4,284.8 | 3,094.4 |
| Mean epoch training time (s) | 705.85 | 33.25 | 17.64 |
| Mean training throughput (img/s) | 65.0 | 1,354.5 | 2,551.7 |
| Total training time, 10 epochs (s) | 7,058.5 | 332.5 | 176.4 |
| Peak GPU memory allocated (MB) | not measured | 748 | 443 |
| Peak GPU memory reserved (MB) | not measured | 1,010 | 558 |

Training throughput (images per second while training, = 45,000 / epoch time) and test throughput (images per second during a forward-only pass over 10,000 test images) measure different operations and must not be compared with each other.
Throughput is not GPU utilisation: it counts images processed, not how busy the GPU was.

## 1. CPU FP32 vs GPU FP32: hardware at matching precision

Mean epoch training time 705.85 s on the CPU vs 33.25 s on the GPU, so the GPU trains **21.2x faster** (throughput 65.0 vs 1,354.5 img/s). Precision, data, model and method match; what differs is the processor and its software stack (Apple M4 CPU, 4 threads, PyTorch CPU kernels vs Tesla T4 with cuDNN). Data loading also differs: the CPU run loaded batches in the main process (0 workers), the GPU run used 2 worker processes, pinned memory and non-blocking copies. The CPU training loop also checked every gradient and weight for NaN/Inf after every batch inside its timer; the GPU loop does not. So the speed-up is a whole-system comparison, not a pure chip-versus-chip number.
Accuracy: test 78.45% (CPU) vs 79.50% (GPU). These are not expected to be identical even with the same starting weights and data order: the GPU adds numbers in a different order and cuDNN chooses convolution algorithms by speed, so tiny rounding differences grow over 3,520 optimiser steps. Each figure is one run.

## 2. GPU FP32 vs GPU FP16 AMP: precision on the same GPU

Same GPU, same session, same data pipeline settings; only precision changes. AMP epoch time 17.64 s vs 33.25 s (**1.88x faster**), peak allocated memory 41% lower. Test accuracy 78.50% vs 79.50%. The T4's Tensor Cores run FP16 matrix maths much faster than FP32, and FP16 activations take half the memory. GradScaler keeps small FP16 gradients from rounding to zero.

## 3. CPU FP32 vs GPU FP16 AMP: hardware and precision together

Mean epoch time 705.85 s vs 17.64 s (40.0x). Two things change at once (the processor and the number format), so this figure cannot be credited to the GPU alone. Read it as 'what the best GPU setting achieves against the CPU baseline', and use comparisons 1 and 2 to split the gain into its hardware part and its precision part.

## Caveats

* The CPU run did not save its split indices. The GPU runs use the same procedure (`random_split`, seed 42, same dataset order) and save their indices, but exact membership has not been independently verified against the historical CPU run.
* One run per configuration; no error bars. Colab GPU speed varies between sessions.
* GPU timing uses `torch.cuda.synchronize()` before starting and after stopping the timer. An untimed warm-up ran before epoch 1 and the weights were reset bit-for-bit afterwards.
* The CPU epoch times vary from 571 s to 939 s (thermal and background load on a laptop), so the CPU mean carries more noise than the GPU means.

## Graphs

* `graphs/aligned_01_training_loss.png`
* `graphs/aligned_02_validation_loss.png`
* `graphs/aligned_03_training_accuracy.png`
* `graphs/aligned_04_validation_accuracy.png`
* `graphs/aligned_05_epoch_training_time.png`
* `graphs/aligned_06_training_throughput.png`
* `graphs/aligned_07_peak_gpu_memory.png`
* `graphs/aligned_08_final_test_accuracy.png`
