# Member 1 — Plain-English Project Explanation

This explanation answers the seven required project areas in plain English. It summarizes the completed ResNet-18 CPU FP32 work; it does not describe the separate FP16 feasibility script as a completed experiment.

## 1. What was the project objective?

The goal was to measure how changing the number of CPU threads affects the time needed to train a ResNet-18 image classifier on CIFAR-10. A separate ten-epoch run showed how training and validation performance changed over time. The best validation checkpoint was then evaluated once on the official test set.

## 2. What was the starting point or baseline?

The starting point was torchvision's ResNet-18 with random initial weights. I adapted it for CIFAR-10's 32 by 32 images by using a smaller first convolution, removing the early max-pooling step and changing the final layer to predict 10 classes. The baseline for speedup calculations was one CPU thread. All runs used the same 45,000 training and 5,000 validation split, batch size 128, seed 42 and SGD settings.

## 3. What hardware was used?

The experiment ran on an Apple M4 MacBook Air with 10 CPU cores: 4 performance cores and 6 efficiency cores, with 16 GB of unified memory. The recorded system was ARM64 macOS. Training used the CPU in FP32. CUDA was unavailable; MPS was available but not used.

## 4. What approaches were attempted?

I trained one epoch at 1, 2, 4, 6, 8, 10, 12 and 16 CPU threads, then repeated the four-thread setting once. I also ran a separate four-thread experiment for ten epochs, recorded training and validation metrics each epoch, and evaluated the selected checkpoint on the official 10,000-image test set. Validation loss selected the checkpoint; test data did not influence training or checkpoint selection.

## 5. How was performance analysed?

For the one-epoch comparison, I measured the time spent processing the 45,000 training images. Throughput is images divided by that time. Speedup compares each setting with the one-thread time, and parallel efficiency is speedup divided by the thread count. These are timing-based measures; CPU utilisation was not measured. The report includes graphs of training time, throughput, speedup, efficiency, repeatability, and learning curves.

## 6. What were the results and observations?

Four threads were fastest among the tested settings: 652.698 seconds, compared with 871.408 seconds at one thread. Twelve and sixteen threads were slower than the one-thread baseline. The four-thread repeat took 629.596 seconds, so two runs show some timing variation but are not enough to estimate a reliable distribution.

During the selected ten-epoch run, training accuracy rose from 35.05% to 89.66%. Validation loss was lowest at epoch 8 (0.6092379), with 79.54% validation accuracy. The checkpoint from that epoch reached 78.45% test accuracy (7,845 of 10,000 images) and 0.6340962 test loss. A second complete ten-epoch CSV is retained as an unreported run; it has matching training and validation metrics but different timings and is not the source of the report's selected results. Separate console training logs were not retained; CSV files hold the recorded measurements.

## 7. What is the conclusion?

Four threads gave the best measured training time on this machine among the thread counts tested. Adding more threads did not guarantee faster training. The ten-epoch run improved on the training set throughout and achieved its best validation loss at epoch 8. These findings describe one computer and a small number of runs. More repeats and CPU profiling would be needed to explain timing variation or generalize the best thread count.
