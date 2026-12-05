# Experiment Methodology

## Aim

To measure how much faster ResNet-18 trains on a GPU than on Aditya's CPU, and how much more FP16 Automatic Mixed Precision (AMP) adds on the GPU, without changing anything that affects accuracy.

## Experiments

| Experiment | Hardware | Precision |
|---|---|---|
| Reference (Aditya) | Apple M4 CPU, 4 threads | FP32 |
| A | NVIDIA Tesla T4 | FP32 |
| B | NVIDIA Tesla T4 | FP16 AMP with GradScaler |

## What was kept identical to the CPU run

| Setting | Value |
|---|---|
| Model | torchvision ResNet-18 (`weights=None`), 3 × 3 stride-1 first convolution, no max-pool, 10-class output |
| Data split | 50,000 official training images split 45,000 training / 5,000 validation with `random_split` and `torch.Generator().manual_seed(42)` |
| Training shuffle | A separate `torch.Generator().manual_seed(42)` |
| Test set | The official 10,000 CIFAR-10 test images, used once |
| Preprocessing | `ToTensor` and normalisation with the standard CIFAR-10 mean and standard deviation; no augmentation |
| Optimiser | SGD, learning rate 0.1, momentum 0.9, weight decay 5e-4 |
| Batch size | 128 |
| Epochs | 10 |
| Checkpoint rule | Save only when validation loss is strictly lower than the best so far |
| Test evaluation | Once, on the saved best checkpoint |
| Throughput | 45,000 images ÷ epoch training time |

The split indices are saved in `results/split_indices/` with a SHA-256 hash (`638ea89a3bb3…`) so that any run can check it used the same 45,000 / 5,000 images. The hash was the same on PyTorch 2.14 and 2.15.

## What changed between A and B

Only the precision. Experiment B wraps the forward pass and loss in `torch.autocast(device_type="cuda", dtype=torch.float16)` and uses `torch.amp.GradScaler` for the backward pass and optimiser step. The weights, optimiser state and loss stay in FP32.

## Timing

1. Before timing, 20 untimed training steps on synthetic data warm up CUDA, cuDNN and AMP. The model and optimiser are then restored bit-for-bit to their starting state, so the warm-up does not change training.
2. Each epoch: `torch.cuda.synchronize()`, start the timer, run the whole training loop (host-to-device copy, forward, loss, backward, optimiser step), `torch.cuda.synchronize()`, stop the timer.
3. Validation, checkpoint saving and testing are outside the timer, as in the CPU run.
4. CUDA events record the same interval as a cross-check.

## Measurements recorded

Per epoch: training loss and accuracy, validation loss and accuracy, training time, CUDA-event time, throughput, validation time, learning rate, peak GPU memory allocated and reserved, GradScaler scale (AMP), and whether the checkpoint was saved. Per run: the test loss, accuracy, correct count and evaluation time.

## Limitations

* One run per precision. The CPU repeat runs suggest timings vary by a few percent between runs.
* The CPU and GPU are different machines, so CPU vs GPU compares platforms, not just parallelism.
* Colab GPUs are shared virtual machines; another session could give slightly different timings.
