# Member 1 — ResNet-18 Experiment Observations

## 1. CPU Thread-Scaling Experiment

I compared one-epoch FP32 runs using 1, 2, 4, 6, 8, 10, 12 and 16 CPU threads. Four threads had the lowest measured time (652.698 s) and highest throughput (68.945 images/s). Relative to one thread, the measured time was about 25.1% lower and throughput rose from 51.641 to 68.945 images/s. Increasing the thread count beyond four did not continue to improve performance; the 12- and 16-thread runs were slower than the one-thread baseline. Thread overhead or resource contention may contribute, but I did not measure the cause directly. Each thread count was tested once.

## 2. Four-Thread Repeatability Experiment

The original and repeat four-thread runs took 652.698 s and 629.596 s, respectively. The repeat was 23.102 s faster (3.54%); throughput rose from 68.945 to 71.474 images/s (3.67%). Both runs recorded the same first-epoch training loss and accuracy (1.8285 and 35.05%) and validation loss and accuracy (1.4204 and 47.86%). Two observations are insufficient to establish statistical significance or a runtime distribution.

## 3. Ten-Epoch Training Experiment

In the separate four-thread FP32 learning-curve run, training accuracy increased from 35.05% at Epoch 1 to 89.66% at Epoch 10, while training loss decreased from 1.8285 to 0.2965. Validation accuracy reached 79.54% and validation loss reached its minimum, 0.6092379, at Epoch 8. The checkpoint logic retained that epoch because it saves only on a strict improvement in validation loss. At Epoch 9, validation loss increased while training loss continued to decline. This may indicate overfitting, but one run does not establish that conclusively. Validation loss and accuracy partly recovered at Epoch 10, without surpassing Epoch 8's checkpoint result.

## 4. Official Test Evaluation

I evaluated the selected Epoch 8 checkpoint on all 10,000 official CIFAR-10 test images. It produced 7,845 correct predictions, 78.45% accuracy and 0.6340962 test loss. Evaluation took 42.3034 s at 236.387 images/s. The test partition was reserved for final evaluation and was not used for training or checkpoint selection.

## 5. Overall Limitations

I ran each thread configuration once, performed one additional four-thread repeat and completed one ten-epoch training run on one Apple M4 MacBook Air. I did not measure CPU or per-core utilisation, temperature, power consumption or runtime memory use. CUDA was unavailable and MPS was not used. More repeats and system profiling would be needed to estimate run-to-run variability and test explanations for the observed scaling pattern.
