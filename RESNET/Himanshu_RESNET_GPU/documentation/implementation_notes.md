# Implementation Notes

## Model (`code/model.py`)

The same CIFAR-10 ResNet-18 as the CPU module: `torchvision.models.resnet18(weights=None)` with the first convolution changed to 3 × 3, stride 1, padding 1, no bias; the max-pool replaced by `Identity`; and the final layer changed to 512 → 10. It has 11,173,962 parameters.

## Data split (`code/dataset.py`)

`get_cifar10_split_loaders()` splits the 50,000 official training images into 45,000 / 5,000 with `random_split` and a seed-42 generator, then builds the training loader with a separate seed-42 generator for shuffling. The split indices are written to `results/split_indices/` with a SHA-256 hash the first time, and every later run checks against that file. `load_split_subsets()` rebuilds the same subsets from the saved file.

The training loader uses `persistent_workers=False`. With persistent workers the shuffle order changes from epoch 2, which was found with a test that compares batch orders; with 2 non-persistent workers the order is identical to 0 workers.

## Training (`code/train_aligned.py`)

* `run_aligned(precision=...)` runs one experiment. `--precision FP32` or `--precision AMP_FP16`.
* **Warm-up.** 20 untimed steps on random tensors, including the smaller last-batch sizes, so cuDNN has chosen its algorithms before timing. The model, optimiser and GradScaler state are saved before and restored after, and the code checks that the restored weights are bit-identical.
* **AMP.** `torch.autocast("cuda", dtype=torch.float16)` around forward and loss; `scaler.scale(loss).backward()`, `scaler.step(optimizer)`, `scaler.update()`. The scale value is logged every epoch.
* **Validation every epoch** with `torch.no_grad()`. A checkpoint is saved only when the validation loss is strictly lower than the best so far (`v < best`).
* **Non-finite losses.** In AMP, validation can overflow FP16 (above 65,504) in a very early or very short run, before BatchNorm statistics settle. The code records such a value, marks `val_loss_finite = False` and never selects it as the best checkpoint. This did not happen in the full runs.
* **Testing** runs once, after training, on the saved best checkpoint.
* **Outputs** are created with exclusive file creation and a unique Run ID, so a new run can never overwrite an earlier result.

## Graphs and report (`code/plot_aligned.py`)

Reads the training logs, test evaluations and configs, and writes `graphs/aligned_01` to `aligned_08` and `results/reports/comparison_report_<time>.md` and `comparison_table_<time>.csv`. The CPU numbers come from `CPU_REFERENCE` in `config.py`, copied from Aditya's ten-epoch CSV and test evaluation.

## Checks (`code/test_aligned.py`)

Checks the model shape and parameter count, the split sizes and hash, the shuffle order across worker settings, that timing stops before validation, the strict checkpoint rule, the non-finite handling, and a tiny run of both precisions.

## Problems found and fixed

| Problem | Fix |
|---|---|
| Persistent workers changed the shuffle order from epoch 2 | `persistent_workers=False` |
| A tiny AMP check run stopped with a non-finite validation loss | Record and flag it, never select it, instead of stopping the run |
| Earlier GPU runs trained on all 50,000 images and looked at test accuracy every epoch | Replaced by these aligned runs, which use the CPU module's split and rules |
