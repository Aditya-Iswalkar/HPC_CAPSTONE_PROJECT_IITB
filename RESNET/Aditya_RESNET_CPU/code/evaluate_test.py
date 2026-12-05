"""Evaluate the saved best ResNet-18 checkpoint on official CIFAR-10 test data."""

import csv
from datetime import datetime
import time
import uuid
from pathlib import Path

import torch
import torch.nn as nn

try:
    from . import config
    from .dataset import get_cifar10_loaders
    from .model import build_resnet18
except ImportError:  # Support running this file directly from the code directory.
    import config
    from dataset import get_cifar10_loaders
    from model import build_resnet18


CODE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CODE_DIR.parent / "results"
RUN_ID = "22e7a595554e42c694b1e652e1ed3b01"
CHECKPOINT_PATH = (
    RESULTS_DIR / "checkpoints" / f"resnet18_best_{RUN_ID}.pth"
)
EVALUATION_DIR = RESULTS_DIR / "test_evaluations"
EXPECTED_TEST_IMAGES = 10_000


def evaluate_test_set():
    """Run one read-only FP32 evaluation and write a uniquely named CSV result."""
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("run_id") != RUN_ID:
        raise ValueError(
            f"Checkpoint run ID {checkpoint.get('run_id')!r} does not match {RUN_ID}"
        )

    model = build_resnet18(num_classes=config.NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device="cpu", dtype=torch.float32)
    model.eval()

    # The existing loader returns train, validation, and official test loaders.
    # Only the third loader is used below; validation is never iterated.
    _, _, test_loader = get_cifar10_loaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=config.RANDOM_SEED,
    )
    if len(test_loader.dataset) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_IMAGES} official test images, "
            f"found {len(test_loader.dataset)}"
        )

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct_predictions = 0
    total_images = 0
    started = time.perf_counter()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device="cpu", dtype=torch.float32)
            labels = labels.to(device="cpu", dtype=torch.long)

            logits = model(images)
            loss = criterion(logits, labels)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
            total_images += batch_size

    evaluation_time = time.perf_counter() - started
    if total_images != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Evaluated {total_images} images; expected {EXPECTED_TEST_IMAGES}"
        )

    test_loss = total_loss / total_images
    test_accuracy = correct_predictions / total_images * 100.0
    throughput = total_images / evaluation_time if evaluation_time > 0 else float("inf")
    result = {
        "run_id": RUN_ID,
        "checkpoint_filename": CHECKPOINT_PATH.name,
        "best_epoch": checkpoint["best_epoch"],
        "precision": "FP32",
        "device": "cpu",
        "test_loss": test_loss,
        "test_accuracy_percent": test_accuracy,
        "correct_predictions": correct_predictions,
        "total_test_images": total_images,
        "evaluation_time_seconds": evaluation_time,
        "test_images_per_second": throughput,
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = EVALUATION_DIR / (
        f"test_evaluation_{timestamp}_{RUN_ID}_{uuid.uuid4().hex[:8]}.csv"
    )
    fieldnames = list(result)
    # Exclusive creation prevents replacing a prior evaluation result.
    with output_path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(result)

    print("Official CIFAR-10 test evaluation complete")
    print(f"Run ID: {RUN_ID}")
    print(f"Checkpoint: {CHECKPOINT_PATH.name}")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Precision / device: FP32 / CPU")
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Total test images: {total_images}")
    print(f"Evaluation time: {evaluation_time:.2f} seconds")
    print(f"Throughput: {throughput:.2f} images/second")
    print(f"CSV result: {output_path}")
    return result


if __name__ == "__main__":
    evaluate_test_set()
