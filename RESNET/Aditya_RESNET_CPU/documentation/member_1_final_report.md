# ResNet-18 Training Performance on CIFAR-10

## 1. Project Objective

I implemented a CIFAR-10 version of ResNet-18 and trained it on CPU in FP32. I measured one-epoch performance at eight CPU thread counts, repeated the four-thread run, and conducted a separate ten-epoch run to examine training and validation behaviour. I evaluated the best checkpoint from that ten-epoch run on the official CIFAR-10 test set.

My objective was to measure how CPU thread count affected training performance and to analyse the model's training and validation results.

## 2. Starting Point / Baseline

ResNet-18 is a convolutional neural network whose residual connections provide shortcut paths through the network. I used `torchvision.models.resnet18(weights=None)`, retaining its residual stages and starting from random initialisation. I adapted its image input stem and classifier for 32 × 32 CIFAR-10 images and 10 classes.

**Table 1. Architecture changes**

| Component | Original ResNet-18 | My modification | Reason |
|---|---|---|---|
| Initial convolution | 7 × 7, stride 2 | 3 × 3, stride 1, padding 1 | Preserve more spatial detail in 32 × 32 images |
| Initial max-pooling | Max-pooling layer | `Identity` | Avoid an unnecessary early spatial reduction |
| Final fully connected layer | 1,000 outputs | 10 outputs | Match CIFAR-10 classes |

The model has **11,173,962 parameters**. At batch size 128, its input shape is `[128, 3, 32, 32]` and its output shape is `[128, 10]`.

### Dataset, preprocessing and shared training settings

**Table 2. Dataset and preprocessing**

| Item | Configuration |
|---|---|
| Dataset | CIFAR-10; 10 classes; 32 × 32 RGB images |
| Original training partition | 50,000 images, split into 45,000 training and 5,000 validation images |
| Official test partition | 10,000 images, reserved for final evaluation |
| Split and training-order seed | 42 |
| Preprocessing | `ToTensor`; channel normalisation with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)` |

**Table 3. Shared training configuration**

| Parameter | Value |
|---|---|
| Precision and device | FP32, CPU |
| Batch size | 128 |
| Optimiser | SGD; learning rate 0.1; momentum 0.9 |
| Weight decay | 0.0005 |
| Loss | CrossEntropyLoss |
| DataLoader workers | 0 |
| Random seed | 42 |

## 3. Hardware Specifications

**Table 4. Hardware and operating system**

| Item | Recorded configuration |
|---|---|
| Computer | Apple M4 MacBook Air |
| Processor | Apple M4; 10 CPU cores (4 performance, 6 efficiency) |
| Unified memory | 16 GB |
| Operating system | macOS 26.5.1 |
| Architecture | ARM64 |

**Table 5. Software versions in the environment record**

| Software/library | Version |
|---|---:|
| Python | 3.13.5 |
| PyTorch | 2.15.0 |
| torchvision | 0.29.2 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |
| tqdm | 4.70.1 |

CUDA was unavailable. MPS was available but I did not use it. All experiments in this report used CPU execution and FP32 precision.

## 4. Approaches Attempted

The work used three CPU FP32 approaches: one-epoch thread scaling at eight thread counts, one additional four-thread one-epoch repeat, and a separate ten-epoch four-thread learning-curve run. The official test set was evaluated once using the selected best-validation-loss checkpoint.

For the learning-curve run, I used four threads for ten epochs and recorded training and validation loss and accuracy after each epoch. The lowest validation loss selected the retained checkpoint. The official test partition was reserved for a separate evaluation after training.

I measured the time to train one epoch with `torch.set_num_threads(n)` set to 1, 2, 4, 6, 8, 10, 12 and 16. The model and other training settings were held constant. I used the designated original four-thread run for this comparison; the separate repeat run is reported in Section 5.

The timer starts immediately before iteration over the training DataLoader and stops after the last training batch. It includes data loading and training operations, but excludes dataset setup or download, model initialisation, validation and test evaluation.

I calculated throughput as training images divided by training time. Speedup is the one-thread time divided by the time at the selected thread count. Parallel efficiency is speedup divided by thread count, expressed as a percentage. Efficiency is a calculated scaling metric, not measured CPU utilisation.

For these one-epoch runs, **throughput = 45,000 / training time**. I calculated **speedup(n) = T₁ / Tₙ**, where T₁ is the one-thread training time and Tₙ is the time with n threads, and **efficiency(n) = speedup(n) / n × 100%**.

## 5. Performance Analysis

**Table 6. One-epoch thread-scaling results**

| CPU threads | Training time (s) | Throughput (images/s) | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 871.408 | 51.641 | 1.000 | 100.00% |
| 2 | 709.900 | 63.389 | 1.228 | 61.38% |
| 4 | 652.698 | 68.945 | 1.335 | 33.38% |
| 6 | 686.379 | 65.561 | 1.270 | 21.16% |
| 8 | 774.219 | 58.123 | 1.126 | 14.07% |
| 10 | 753.045 | 59.757 | 1.157 | 11.57% |
| 12 | 916.757 | 49.086 | 0.951 | 7.92% |
| 16 | 1009.722 | 44.567 | 0.863 | 5.39% |

Four threads gave the lowest measured time in this experiment: **652.698 seconds**, about **25.1% lower** than the one-thread time. Throughput rose from 51.641 to 68.945 images/s. Performance did not keep improving as I added threads; the 12-thread and 16-thread runs were slower than the one-thread baseline. Thread-management overhead and resource contention may contribute, but I did not measure them directly. Four threads were best among the settings I tested on this machine; this result does not establish a universal optimum.

![Figure 1. Training time by CPU thread count for the one-epoch FP32 runs.](../graphs/training_time_vs_cpu_threads.png){ width=5.8in }

**Figure 1.** Training time by CPU thread count for the one-epoch FP32 runs.

![Figure 2. Training throughput by CPU thread count for the one-epoch FP32 runs.](../graphs/throughput_vs_cpu_threads.png){ width=5.8in }

**Figure 2.** Training throughput by CPU thread count for the one-epoch FP32 runs.

![Figure 3. Measured speedup against the one-thread baseline.](../graphs/speedup_vs_cpu_threads.png){ width=5.8in }

**Figure 3.** Measured speedup against the one-thread baseline.

![Figure 4. Calculated parallel efficiency by CPU thread count.](../graphs/parallel_efficiency_vs_cpu_threads.png){ width=5.8in }

**Figure 4.** Calculated parallel efficiency by CPU thread count.

**Table 7. Original and repeat four-thread runs**

| Run | Training time (s) | Throughput (images/s) |
|---|---:|---:|
| Original four-thread run | 652.698 | 68.945 |
| Repeat four-thread run | 629.596 | 71.474 |

![Figure 5. Training time and throughput for the original and repeat four-thread runs.](../graphs/thread4_repeatability_comparison.png){ width=5.8in }

**Figure 5.** Training time and throughput for the original and repeat four-thread runs.

The repeat was 23.102 seconds faster, a 3.54% reduction in time; its throughput was 3.67% higher. Both runs recorded the same first-epoch training loss (1.8285), training accuracy (35.05%), validation loss (1.4204) and validation accuracy (47.86%). The results are close, but two runs are not enough to establish statistical significance or a reliable distribution of runtime variation.

## 6. Results and Observations

**Table 8. Ten-epoch training and validation results**

| Epoch | Train loss | Train accuracy (%) | Time (s) | Throughput (images/s) | Validation loss | Validation accuracy (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8285 | 35.05 | 571.05 | 78.80 | 1.4204 | 47.86 |
| 2 | 1.2476 | 54.80 | 627.64 | 71.70 | 1.1233 | 60.36 |
| 3 | 0.9537 | 66.13 | 651.59 | 69.06 | 0.9707 | 64.96 |
| 4 | 0.7581 | 73.05 | 659.43 | 68.24 | 0.7655 | 73.06 |
| 5 | 0.6014 | 79.05 | 662.34 | 67.94 | 0.7527 | 75.10 |
| 6 | 0.5071 | 82.50 | 775.02 | 58.06 | 0.7033 | 75.58 |
| 7 | 0.4296 | 85.05 | 938.62 | 47.94 | 0.6147 | 78.20 |
| 8 | 0.3797 | 86.94 | 816.86 | 55.09 | 0.6092 | 79.54 |
| 9 | 0.3413 | 87.99 | 685.55 | 65.64 | 0.7147 | 76.08 |
| 10 | 0.2965 | 89.66 | 670.36 | 67.13 | 0.6615 | 79.08 |

Training loss decreased from 1.8285 to 0.2965, and training accuracy increased from 35.05% to 89.66%. Validation accuracy generally improved, reaching its highest value, 79.54%, at Epoch 8. Validation loss reached its minimum at Epoch 8 (0.6092). Training metrics measure performance on examples used for parameter updates; validation metrics measure performance on a held-out subset and were used to select the checkpoint.

At Epoch 9, validation loss rose to 0.7147 while training loss continued to fall. This divergence may indicate overfitting, because the model continued improving on training examples while validation loss worsened. It does not prove overfitting by itself. At Epoch 10, validation loss recovered to 0.6615 and accuracy to 79.08%, though neither surpassed the Epoch 8 validation result.

![Figure 6. Training and validation accuracy across the ten epochs.](../graphs/training_validation_accuracy.png){ width=5.8in }

**Figure 6.** Training and validation accuracy across the ten epochs.

![Figure 7. Training and validation loss across the ten epochs.](../graphs/training_validation_loss.png){ width=5.8in }

**Figure 7.** Training and validation loss across the ten epochs.

The training code saved a checkpoint only when validation loss was strictly lower than the best value seen so far. Epoch 8 had the lowest validation loss in this run (0.6092379) and validation accuracy of 79.54%. Epoch 10's loss was higher, so it did not replace the Epoch 8 checkpoint.

### Official CIFAR-10 Test Evaluation

I evaluated the selected Epoch 8 checkpoint once on the official CIFAR-10 test partition, which contains 10,000 images. The test partition was not used for training or checkpoint selection. The evaluation ran on CPU in FP32 using `model.eval()` and `torch.no_grad()`.

**Table 9. Official test-set results**

| Metric | Result |
|---|---:|
| Selected checkpoint | Epoch 8 |
| Validation accuracy | 79.54% |
| Test accuracy | 78.45% |
| Test loss | 0.6340962 |
| Correct predictions | 7,845 / 10,000 |
| Evaluation time | 42.3034 s |
| Test throughput | 236.387 images/s |

Test accuracy was 1.09 percentage points below validation accuracy. Test throughput is not directly comparable to training throughput: evaluation does not perform backpropagation or parameter updates, so the work per image differs.

### Additional ten-epoch run retained in the raw results

The file `results/training_logs/20261128_231942_fp32_threads4_77863e4a.csv` is a second complete ten-epoch, four-thread FP32 record. Its model and optimizer settings and all training/validation metrics match the selected report run, while epoch timings differ. It is retained as an unreported run and is not the source of the report's epoch-time table, graphs, selected checkpoint or official test evaluation. No separate console training log or matching checkpoint for this run is present in the package.

## 7. Conclusion

In my one-epoch thread-scaling experiment, four threads gave the fastest measured result. Adding more than four threads did not improve performance in this experiment, and 12- and 16-thread configurations were slower than the one-thread baseline. The repeat run was 3.54% faster than the original four-thread run, a small difference based on only two observations.

Across the separate ten-epoch run, training loss and accuracy improved throughout. Validation performance improved overall, with the best validation loss and accuracy at Epoch 8. The selected checkpoint achieved 79.54% validation accuracy and 78.45% accuracy on the official test set.

**Limitations.** I conducted one run per thread count, one additional four-thread repeat and one ten-epoch training run, all on a single Apple M4 MacBook Air. I did not measure CPU or per-core utilisation, temperature, power consumption or runtime memory use. CUDA was unavailable and I did not use MPS. Additional repeats and hardware profiling would help quantify variability and investigate the causes of slower high-thread-count runs.

### Individual contribution summary

I implemented the CIFAR-10 ResNet-18 CPU training and evaluation workflow, configured and recorded the FP32 thread-scaling, repeatability and learning-curve experiments, generated the result graphs, evaluated the selected checkpoint on the official test set, and prepared the supporting documentation. The recorded runs were conducted on one Apple M4 MacBook Air.

### Evidence records

The eight thread-scaling source CSVs and the four-thread repeat CSV are in `results/training_logs/archive/`; their selected records are listed in `results/training_logs/combined_fp32_one_epoch_runs.csv`. The selected ten-epoch report run has Run ID `22e7a595554e42c694b1e652e1ed3b01` and CSV `results/training_logs/20261129_204435_fp32_threads4_22e7a595554e42c694b1e652e1ed3b01.csv`; it is the source for the report's epoch timings and Figures 6–7. Its checkpoint is `results/checkpoints/resnet18_best_22e7a595554e42c694b1e652e1ed3b01.pth`. The official test record is `results/test_evaluations/test_evaluation_20261129_232524_22e7a595554e42c694b1e652e1ed3b01_6bdeb74c.csv`. CSVs contain measurement rows; separate console or per-epoch text training logs were not retained.
