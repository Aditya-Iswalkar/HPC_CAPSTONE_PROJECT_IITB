# ResNet-18 GPU Training on CIFAR-10: FP32 vs FP16 Mixed Precision

## 1. Project Objective

I trained the same CIFAR-10 ResNet-18 as Aditya's CPU module on an NVIDIA Tesla T4 GPU, first in FP32 and then in FP16 Automatic Mixed Precision (AMP). I used his data split, optimiser, epoch count, checkpoint rule and single test evaluation, so that the three runs differ only in hardware and precision.

My objective was to measure how much faster training is on a GPU than on the CPU, how much more AMP adds on the same GPU, and whether either change affects accuracy.

## 2. Starting Point / Baseline

The baseline is Aditya's ten-epoch CPU FP32 run: 705.85 s per epoch (65.0 images/s), best validation loss 0.6092 at epoch 8, and 78.45% test accuracy.

The model is `torchvision.models.resnet18(weights=None)` with a 3 × 3 stride-1 first convolution, no initial max-pool and a 10-class output (11,173,962 parameters), identical to the CPU module.

**Table 1. Settings shared with the CPU run**

| Setting | Value |
|---|---|
| Data | 45,000 training / 5,000 validation (`random_split`, seed 42), official 10,000-image test set |
| Training shuffle | Separate generator, seed 42 |
| Optimiser | SGD, learning rate 0.1, momentum 0.9, weight decay 5e-4 |
| Batch size / epochs | 128 / 10 |
| Checkpoint | Saved only on a strictly lower validation loss |
| Test | Once, on the best checkpoint |
| Throughput | 45,000 ÷ epoch training time |

## 3. Hardware and Software

**Table 2. Environment**

| Item | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 16 GB (Google Colab) |
| CPU for data loading | 2 vCPUs, 2 DataLoader workers |
| Software | Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.28.1 |
| CPU reference | Apple M4, 4 threads (Aditya) |

## 4. Approaches

**Experiment A, GPU FP32.** Standard training with TF32 switched off, so that the baseline is true FP32.

**Experiment B, GPU FP16 AMP.** The forward pass and loss run under `torch.autocast(..., dtype=torch.float16)`, so convolutions and matrix multiplications use the T4's FP16 Tensor Cores, while weights, optimiser state and loss stay in FP32. `torch.amp.GradScaler` scales the loss so that small gradients do not underflow in FP16.

**Fair timing.** 20 untimed warm-up steps on synthetic data, with the model and optimiser restored bit-for-bit afterwards; `torch.cuda.synchronize()` before starting and before stopping each epoch timer; validation, checkpointing and testing outside the timer; CUDA events as a cross-check.

## 5. Performance Analysis

**Table 3. Training performance**

| | CPU FP32 | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Mean epoch time | 705.85 s | 33.25 s | 17.64 s |
| Throughput | 65.0 img/s | 1,354 img/s | 2,552 img/s |
| Total training time | 7,058 s | 332 s | 176 s |
| Peak GPU memory allocated / reserved | n/a | 748 / 1,010 MB | 443 / 558 MB |

**Table 4. Speedups**

| Comparison | Speedup | What it measures |
|---|---|---|
| CPU FP32 → GPU FP32 | 21.2× | Hardware, same precision |
| GPU FP32 → GPU AMP | 1.88× | Precision, same hardware |
| CPU FP32 → GPU AMP | 40.0× | Both together |

![Epoch training time](../graphs/aligned_05_epoch_training_time.png)

![Training throughput](../graphs/aligned_06_training_throughput.png)

The GPU is faster because each convolution is millions of independent multiply-adds that it runs in parallel. AMP gives 1.88× rather than the much larger peak FP16 advantage because only part of each step speeds up: data loading on 2 vCPUs, the host-to-device copy, element-wise layers and the optimiser update do not, so they take a larger share of the shorter step (Amdahl's law).

![Peak GPU memory](../graphs/aligned_07_peak_gpu_memory.png)

AMP reduced peak allocated memory by 41%, because the activations kept for the backward pass are stored in FP16.

## 6. Results and Observations

**Table 5. Accuracy**

| | CPU FP32 | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Best epoch | 8 | 7 | 6 |
| Best validation loss | 0.6092 | 0.6081 | 0.6139 |
| Validation accuracy at best epoch | 79.54% | 79.10% | 78.62% |
| Test accuracy | 78.45% | 79.50% | 78.50% |

![Validation loss](../graphs/aligned_02_validation_loss.png)

![Final test accuracy](../graphs/aligned_08_final_test_accuracy.png)

* The three learning curves almost overlap. Accuracy is the same within run-to-run noise, so neither the GPU nor AMP changed what the model learns.
* All three runs overfit after about epoch 6 to 8: training accuracy keeps rising to about 90% while validation loss stops improving.
* The AMP GradScaler rose from 65,536 to 131,072 at epoch 6 with no skipped steps and no non-finite losses.
* GPU epoch times varied by under 10%, while CPU epoch times varied from 571 to 939 s.

**Limitations.** One run per precision; CPU and GPU are different machines; Colab GPUs are shared virtual machines.

## 7. Conclusion

On a Tesla T4, ResNet-18 trained 21× faster than on the CPU at the same FP32 precision, and FP16 mixed precision added a further 1.88×, 40× faster than the CPU overall, while using 41% less GPU memory. All three runs reached the same test accuracy within noise (78.45% to 79.50%). Mixed precision is a near-free speedup on GPUs with FP16 Tensor Cores; beyond that, the next bottleneck is the CPU-side input pipeline.
