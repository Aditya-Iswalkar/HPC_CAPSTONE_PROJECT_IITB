"""Train the adapted ResNet-18 on CIFAR-10 using CPU FP32 or pure FP16."""

import argparse
import csv
from datetime import datetime
import os
import random
from pathlib import Path
import time
import uuid

import torch
import torch.nn as nn

try:
    from . import config
    from .dataset import get_cifar10_loaders
    from .model import build_resnet18
except ImportError:  # Support running train.py directly from the code directory.
    import config
    from dataset import get_cifar10_loaders
    from model import build_resnet18


CODE_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = CODE_DIR.parent / "results"
RESULTS_DIR = RESULTS_ROOT / "training_logs"
CHECKPOINT_DIR = RESULTS_ROOT / "checkpoints"


def set_seed(seed):
    """Seed Python, NumPy when installed, and PyTorch CPU randomness."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)


def _dtype_for_precision(precision):
    """Map the supported precision name to the matching PyTorch tensor dtype."""
    normalized = precision.upper()
    if normalized == "FP32":
        return torch.float32
    if normalized == "FP16":
        return torch.float16
    raise ValueError("precision must be 'FP32' or 'FP16'")


def _check_finite(tensor, description):
    """Stop the current run if any value in a tensor is NaN or infinite."""
    if not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"Non-finite {description} detected")


def _save_best_checkpoint(
    model,
    checkpoint_path,
    run_id,
    epoch,
    validation_loss,
    validation_accuracy,
    precision,
    thread_count,
    epochs,
):
    """Atomically create/update this run's checkpoint without replacing another run."""
    if checkpoint_path.exists():
        try:
            existing = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except Exception as error:
            raise RuntimeError(
                f"Cannot verify existing checkpoint {checkpoint_path}: {error}"
            ) from error
        if existing.get("run_id") != run_id:
            raise FileExistsError(
                f"Refusing to replace checkpoint for another run: {checkpoint_path}"
            )

    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "best_epoch": epoch,
        "best_validation_loss": validation_loss,
        "validation_accuracy_percent": validation_accuracy,
        "run_id": run_id,
        "precision": precision,
        "thread_count": thread_count,
        "seed": config.RANDOM_SEED,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": config.LEARNING_RATE,
        "momentum": config.MOMENTUM,
        "weight_decay": config.WEIGHT_DECAY,
        "epochs_requested": epochs,
        "num_classes": config.NUM_CLASSES,
        "num_workers": config.NUM_WORKERS,
        "data_dir": str(config.DATA_DIR),
    }

    # Write to a unique temporary file, then atomically replace only this run's file.
    temporary_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("xb") as temporary_file:
            torch.save(checkpoint, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def train_one_epoch(model, train_loader, criterion, optimizer, dtype, epoch):
    """Train for one epoch and return sample-weighted loss, accuracy, and time."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Start immediately before iterating so data loading is part of epoch time.
    started = time.perf_counter()
    for batch_index, (images, labels) in enumerate(train_loader, start=1):
        # Dataset batches are CPU tensors; set both device and precision explicitly.
        images = images.to(device="cpu", dtype=dtype)
        labels = labels.to(device="cpu", dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)

        try:
            logits = model(images)
            loss = criterion(logits, labels)
            _check_finite(loss, f"loss at epoch {epoch}, batch {batch_index}")

            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    _check_finite(
                        parameter.grad,
                        f"gradient for {name} at epoch {epoch}, batch {batch_index}",
                    )

            optimizer.step()
            for name, parameter in model.named_parameters():
                _check_finite(
                    parameter,
                    f"parameter {name} after epoch {epoch}, batch {batch_index}",
                )
        except Exception as error:
            raise RuntimeError(
                f"{str(dtype).replace('torch.', '')} training failed at "
                f"epoch {epoch}, batch {batch_index}: "
                f"{type(error).__name__}: {error}"
            ) from error

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    elapsed = time.perf_counter() - started
    if total_samples == 0:
        raise RuntimeError("The training loader produced no samples")

    return (
        total_loss / total_samples,
        total_correct / total_samples * 100.0,
        elapsed,
    )


def evaluate(model, data_loader, criterion, dtype):
    """Calculate sample-weighted loss and accuracy without changing the model."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(data_loader, start=1):
            images = images.to(device="cpu", dtype=dtype)
            labels = labels.to(device="cpu", dtype=torch.long)

            logits = model(images)
            loss = criterion(logits, labels)
            _check_finite(loss, f"evaluation loss at batch {batch_index}")

            batch_size = labels.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_samples == 0:
        raise RuntimeError("The evaluation loader produced no samples")

    return total_loss / total_samples, total_correct / total_samples * 100.0


def run_experiment(precision, thread_count, epochs=None):
    """Run one CPU configuration and write one metrics row per epoch to CSV."""
    precision = precision.upper()
    dtype = _dtype_for_precision(precision)
    if not isinstance(thread_count, int) or thread_count < 1:
        raise ValueError("thread_count must be a positive integer")
    if epochs is None:
        epochs = config.EPOCHS
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")

    # Configure CPU intra-op parallelism before creating the model or data tensors.
    torch.set_num_threads(thread_count)
    set_seed(config.RANDOM_SEED)

    train_loader, validation_loader, _test_loader = get_cifar10_loaders(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=config.RANDOM_SEED,
    )

    model = build_resnet18(num_classes=config.NUM_CLASSES)
    model = model.to(device="cpu", dtype=dtype)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / (
        f"{timestamp}_{precision.lower()}_threads{thread_count}_{run_id}.csv"
    )
    checkpoint_path = CHECKPOINT_DIR / f"resnet18_best_{run_id}.pth"
    if csv_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing CSV: {csv_path}")
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Refusing to reuse an existing run ID/checkpoint: {checkpoint_path}"
        )
    fields = [
        "run_id",
        "epoch",
        "precision",
        "thread_count",
        "seed",
        "batch_size",
        "learning_rate",
        "momentum",
        "weight_decay",
        "training_loss",
        "training_accuracy_percent",
        "training_time_seconds",
        "training_images_per_second",
        "validation_loss",
        "validation_accuracy_percent",
    ]

    print(f"Run ID: {run_id}")
    print(f"Precision: {precision}; CPU threads: {thread_count}; epochs: {epochs}")
    print(f"CSV output: {csv_path}")
    print(f"Best checkpoint: {checkpoint_path}")

    best_validation_loss = float("inf")
    best_epoch = None
    best_validation_accuracy = None

    # Exclusive creation ensures this run cannot overwrite an earlier result.
    with csv_path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            training_loss, training_accuracy, training_time = train_one_epoch(
                model, train_loader, criterion, optimizer, dtype, epoch
            )
            # This call is deliberately after the training timer has stopped.
            validation_loss, validation_accuracy = evaluate(
                model, validation_loader, criterion, dtype
            )

            # Validation and checkpoint writing happen after the training timer.
            if validation_loss < best_validation_loss:
                _save_best_checkpoint(
                    model=model,
                    checkpoint_path=checkpoint_path,
                    run_id=run_id,
                    epoch=epoch,
                    validation_loss=validation_loss,
                    validation_accuracy=validation_accuracy,
                    precision=precision,
                    thread_count=thread_count,
                    epochs=epochs,
                )
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_validation_accuracy = validation_accuracy
                print(
                    f"  Updated best checkpoint at epoch {epoch} "
                    f"(validation loss {validation_loss:.4f})"
                )

            # The loader traverses the full training subset, including its final
            # partial batch, so its dataset length is the exact image count.
            training_images = len(train_loader.dataset)
            throughput = training_images / training_time
            row = {
                "run_id": run_id,
                "epoch": epoch,
                "precision": precision,
                "thread_count": thread_count,
                "seed": config.RANDOM_SEED,
                "batch_size": config.BATCH_SIZE,
                "learning_rate": config.LEARNING_RATE,
                "momentum": config.MOMENTUM,
                "weight_decay": config.WEIGHT_DECAY,
                "training_loss": training_loss,
                "training_accuracy_percent": training_accuracy,
                "training_time_seconds": training_time,
                "training_images_per_second": throughput,
                "validation_loss": validation_loss,
                "validation_accuracy_percent": validation_accuracy,
            }
            writer.writerow(row)
            csv_file.flush()

            print(
                f"Epoch {epoch}/{epochs} | "
                f"train loss {training_loss:.4f}, acc {training_accuracy:.2f}% | "
                f"{training_time:.2f}s, {throughput:.2f} images/s | "
                f"validation loss {validation_loss:.4f}, "
                f"acc {validation_accuracy:.2f}%"
            )

    print(
        f"Best checkpoint: epoch {best_epoch}, "
        f"validation loss {best_validation_loss:.4f}, "
        f"accuracy {best_validation_accuracy:.2f}%"
    )
    return csv_path


def main():
    """Parse command-line options and start one experiment configuration."""
    default_threads = config.THREAD_COUNTS[0] if config.THREAD_COUNTS else 1
    parser = argparse.ArgumentParser(
        description="Train the CIFAR-10 ResNet-18 on CPU in FP32 or pure FP16."
    )
    parser.add_argument(
        "--precision",
        type=str.upper,
        choices=("FP32", "FP16"),
        default=config.PRECISION,
        help=f"numeric precision (default: {config.PRECISION})",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help=f"PyTorch CPU intra-op threads (default: {default_threads})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"number of training epochs (default: {config.EPOCHS})",
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be a positive integer")
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    try:
        run_experiment(args.precision, args.threads, args.epochs)
    except Exception as error:
        parser.exit(
            status=1,
            message=f"Training failed: {type(error).__name__}: {error}\n",
        )


if __name__ == "__main__":
    main()
