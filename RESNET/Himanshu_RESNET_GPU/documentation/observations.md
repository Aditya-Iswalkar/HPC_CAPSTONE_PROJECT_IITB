# Observations

All numbers are from the aligned runs on a Tesla T4 (4 Dec 2026), compared with Aditya's CPU FP32 ten-epoch run.

## Speed

| | CPU FP32 | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Mean epoch training time | 705.85 s | 33.25 s | 17.64 s |
| Training throughput | 65.0 img/s | 1,354 img/s | 2,552 img/s |
| Total training time (10 epochs) | 7,058 s (1 h 58 min) | 332 s (5.5 min) | 176 s (2.9 min) |

* GPU FP32 is **21.2×** faster than CPU FP32 at the same precision.
* AMP is **1.88×** faster than GPU FP32 on the same GPU.
* AMP is **40.0×** faster than the CPU, but this changes the hardware and the precision together.
* GPU epoch times were steady: 31.2 to 33.9 s for FP32 and 17.3 to 18.2 s for AMP. The CPU varied from 571 to 939 s per epoch.

## Accuracy

| | CPU FP32 | GPU FP32 | GPU FP16 AMP |
|---|---|---|---|
| Best epoch | 8 | 7 | 6 |
| Best validation loss | 0.6092 | 0.6081 | 0.6139 |
| Validation accuracy at best epoch | 79.54% | 79.10% | 78.62% |
| Test loss | 0.6341 | 0.6185 | 0.6300 |
| Test accuracy | 78.45% (7,845) | 79.50% (7,950) | 78.50% (7,850) |

* All three reach the same accuracy within run-to-run noise (78.45% to 79.50%). AMP did not cost accuracy.
* The learning curves almost overlap (`graphs/aligned_01` to `aligned_04`). Training accuracy reached about 90% in all three while validation stayed near 78 to 79%, so all three start to overfit after epoch 6 to 8.
* Validation loss is noisy from epoch to epoch, so the best epoch differs (8, 7, 6). This is why the checkpoint is chosen on validation loss and the test set is used once.

## Memory

| | GPU FP32 | GPU FP16 AMP |
|---|---|---|
| Peak allocated | 748 MB | 443 MB |
| Peak reserved | 1,010 MB | 558 MB |

AMP used **41% less** allocated memory, because activations saved for the backward pass are stored in FP16.

## AMP behaviour

The GradScaler started at 65,536 and doubled to 131,072 at epoch 6. No steps were skipped for overflow, and every validation loss was finite.

## Why AMP gives less than 2×

FP16 Tensor Cores on the T4 can do far more than 2× the FP32 arithmetic, but a training step is not only arithmetic. Data loading on the 2 Colab vCPUs, the host-to-device copy, BatchNorm, ReLU and the optimiser update do not speed up as much. Once the convolutions get faster, these parts take a bigger share of the step (Amdahl's law). Test throughput shows the same effect: AMP tested at 3,094 img/s and FP32 at 4,285 img/s, because testing is limited by the CPU preparing images, not by the GPU.
