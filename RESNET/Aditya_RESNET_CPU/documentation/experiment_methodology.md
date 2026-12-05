# Member 1 — ResNet-18 CPU Experiment Methodology

## 1. Objective

I measured the effect of PyTorch CPU thread count on CIFAR-10 ResNet-18 training performance. I also repeated the four-thread configuration once and conducted a separate ten-epoch run to inspect training and validation behaviour. All reported experiments used CPU execution and FP32 precision on an Apple M4 MacBook Air.

## 2. Dataset and Preprocessing

I used CIFAR-10, which contains 50,000 original training images and 10,000 official test images. The loader splits the original training partition reproducibly into 45,000 training images and 5,000 validation images using seed 42. The official test partition is kept separate for final evaluation.

Images are 32 × 32 RGB. The loader applies `ToTensor` and channel normalisation with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. Training batches are shuffled using a seeded generator; validation and test loaders are not shuffled. Batch size is 128 and `num_workers` is 0.

## 3. Model and Shared Training Settings

I used `torchvision.models.resnet18(weights=None)`, replacing the initial convolution with a 3 × 3, stride-1, padding-1 convolution, replacing max-pooling with `Identity`, and changing the classifier to 10 outputs. The residual stages are retained.

| Parameter | Setting |
|---|---|
| Device and precision | CPU, FP32 |
| Optimiser | SGD |
| Learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Loss | `CrossEntropyLoss` |
| Seed | 42 |

The training code seeds Python, NumPy when installed, and PyTorch. It sets the requested intra-op thread count with `torch.set_num_threads(n)` before model and data-tensor creation.

## 4. Experiment 1 — One-Epoch CPU Thread Scaling

I ran one epoch at each of these thread counts: **1, 2, 4, 6, 8, 10, 12 and 16**. Each run used the shared FP32 CPU configuration and processed the 45,000-image training subset in 352 batches. The designated original four-thread run is the four-thread point in this comparison; I did not substitute the repeat run.

## 5. Experiment 2 — Four-Thread Repeatability

I conducted one additional one-epoch run at four threads, using the same seed and training settings as the original four-thread run. This provides one comparison of run-to-run timing variation; two observations do not establish a statistical distribution.

## 6. Experiment 3 — Ten-Epoch Learning Curve

I conducted a separate ten-epoch run using CPU, FP32, four threads, batch size 128, and the same dataset split and training settings. I recorded training and validation loss and accuracy each epoch. Training metrics are measured on examples used for parameter updates; validation metrics are measured on the held-out 5,000-image subset. Validation loss determines the retained checkpoint.

## 7. Timing and Metric Definitions

For each training epoch, the timer starts immediately before iterating over the training DataLoader and stops after the final training batch. It includes data loading and training operations, but excludes dataset setup or download, model initialisation, validation, checkpoint saving, and test evaluation.

For the one-epoch experiments, the training image count is 45,000:

- **Throughput** = training images / training time = 45,000 / training time.
- **Speedup(n)** = T₁ / Tₙ, where T₁ is the one-thread time and Tₙ is the time at n threads.
- **Efficiency(n)** = speedup(n) / n × 100%.

Parallel efficiency is calculated from timing results; it is not a measurement of CPU utilisation. The ten-epoch CSV records per-epoch training time and throughput, as well as training and validation metrics.

## 8. Validation, Checkpointing and Test Evaluation

After each training epoch, the training code evaluates the validation loader in evaluation mode without gradient tracking. It saves the best checkpoint when validation loss is strictly lower than the previous best. The official test loader is reserved for a separate final evaluation of the selected checkpoint and is not used for training or checkpoint selection.

## 9. Result Records and Limitations

The training CSVs record run ID, epoch, precision, thread count, seed, batch size, optimiser settings, training metrics, timing, throughput and validation metrics. The test-evaluation CSV records the checkpoint, best epoch, device, precision, test metrics, evaluation time and throughput. Graph-generation scripts read the selected CSV records; speedup and parallel efficiency are derived from the selected scaling times.

I ran each scaling thread count once, performed one additional four-thread repeat, and conducted one ten-epoch run on one Apple M4 MacBook Air. I did not measure CPU or per-core utilisation, temperature, power consumption or runtime memory use. CUDA was unavailable and I did not use MPS.
