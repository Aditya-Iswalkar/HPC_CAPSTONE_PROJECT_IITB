# Member 1 — ResNet-18 Implementation Notes

## 1. Overview

I implemented CPU training and official test evaluation for a CIFAR-10-adapted ResNet-18. The experiment configuration and result records are in `member_1_resnet_cpu/`; CIFAR-10 data is stored under the repository-level `common/data/` directory.

## 2. Model

`code/model.py` builds `torchvision.models.resnet18(weights=None)`, replaces its first convolution with a 3 × 3 convolution using stride 1 and padding 1, replaces the initial max-pooling layer with `nn.Identity`, and replaces the classifier with a 10-output linear layer. The residual stages are retained. The resulting model has 11,173,962 parameters, accepts batches shaped `[128, 3, 32, 32]`, and produces `[128, 10]` outputs.

## 3. Dataset Pipeline

`code/dataset.py:get_cifar10_loaders` loads the CIFAR-10 training and official test partitions with torchvision. It applies `ToTensor` and normalisation using mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`.

The original 50,000-image training partition is split with seed 42 into:

- Training subset: 45,000 images.
- Validation subset: 5,000 images.
- Official test subset: 10,000 images, separate from training and validation.

The loader returns three DataLoaders in this order: training, validation, official test. Training shuffles with a seeded generator; validation and test do not. The batch size is 128 and the worker count is 0.

## 4. Training Configuration and Workflow

`code/config.py` contains the shared values used by the experiments: CPU, FP32, 10 classes, batch size 128, seed 42, learning rate 0.1, momentum 0.9, weight decay 0.0005, and thread counts 1, 2, 4, 6, 8, 10, 12 and 16. `code/train.py` uses SGD and `CrossEntropyLoss`; it sets threads with `torch.set_num_threads`, seeds Python, NumPy when available, and PyTorch, then writes a unique run-ID CSV and best-validation-loss checkpoint.

The thread-scaling and repeatability runs each used one epoch. The learning-curve run used ten epochs at four threads. These run lengths are separate experiment choices; the thread-scaling runs were not ten epochs each.

The training timer starts immediately before iteration over the training DataLoader and ends after its final batch. It includes data loading and training operations; validation and checkpoint saving occur after the timer. Throughput is the 45,000-image training subset divided by training time. The graph-generation code calculates speedup from the one-thread time and efficiency from speedup divided by thread count.

## 5. Validation and Checkpoint Selection

After each epoch, `train.py` evaluates the validation DataLoader in evaluation mode and without gradient tracking. It saves the checkpoint only when validation loss is strictly lower than the best recorded value. The official test DataLoader is not used in this training or checkpoint-selection path.

## 6. Official Test Evaluation

`code/evaluate_test.py` loads the configured checkpoint on CPU, strictly loads its model state dict into the same model builder, and selects the official test DataLoader returned by `get_cifar10_loaders`. It evaluates in FP32 with the model in evaluation mode and gradient tracking disabled. It checks that exactly 10,000 test images were processed and writes a uniquely named CSV under `results/test_evaluations/`.

## 7. Graphs and Result Files

- `code/generate_performance_graphs.py` reads the explicitly selected one-epoch CSVs under `results/training_logs/archive/` and creates the thread-scaling and four-thread repeatability graphs.
- `code/generate_learning_curve_graphs.py` reads the selected ten-epoch run CSV and creates the training/validation accuracy and loss graphs.
- Training CSVs are stored under `results/training_logs/`; the selected checkpoint is under `results/checkpoints/`; official test metrics are under `results/test_evaluations/`.
- The seven graph PNGs are stored under `graphs/`.

The files contain the recorded experiment data. No separate console-output log is retained. Historical runtimes are measurements from those runs and should not be treated as guaranteed reproduction timings.
