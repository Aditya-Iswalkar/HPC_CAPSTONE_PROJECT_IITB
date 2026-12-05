"""Generate learning curves for the completed 10-epoch Member 1 run."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


CODE_DIR = Path(__file__).resolve().parent
MODULE_DIR = CODE_DIR.parent
CSV_PATH = (
    MODULE_DIR
    / "results"
    / "training_logs"
    / "20261129_204435_fp32_threads4_22e7a595554e42c694b1e652e1ed3b01.csv"
)
GRAPH_DIR = MODULE_DIR / "graphs"
RUN_ID = "22e7a595554e42c694b1e652e1ed3b01"
EXPECTED_EPOCHS = list(range(1, 11))


def load_run_rows():
    """Read the exact run CSV and validate its epoch sequence and run ID."""
    with CSV_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    epochs = [int(row["epoch"]) for row in rows]
    if epochs != EXPECTED_EPOCHS:
        raise ValueError(f"Expected epochs 1–10 in order, found {epochs}")
    if any(row["run_id"] != RUN_ID for row in rows):
        raise ValueError(f"CSV contains a row with a run ID other than {RUN_ID}")
    return rows


def save_learning_curve(filename, title, y_label, epochs, first, second):
    """Save a two-series learning curve in the existing graph style."""
    output_path = GRAPH_DIR / filename
    if output_path.exists():
        raise FileExistsError(f"Refusing to replace existing graph: {output_path}")

    figure, axis = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    axis.plot(
        epochs,
        first,
        color="#1769aa",
        linewidth=2.2,
        marker="o",
        markersize=7,
        label="Training",
    )
    axis.plot(
        epochs,
        second,
        color="#e07a24",
        linewidth=2.2,
        marker="s",
        markersize=6,
        label="Validation",
    )
    axis.set_title(title, fontsize=14, weight="semibold", pad=12)
    axis.set_xlabel("Epoch", fontsize=11)
    axis.set_ylabel(y_label, fontsize=11)
    axis.set_xticks(epochs)
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    axis.legend(frameon=False)
    axis.margins(y=0.12)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Created {output_path}")


def main():
    rows = load_run_rows()
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in rows]

    save_learning_curve(
        "training_validation_accuracy.png",
        "ResNet-18 CIFAR-10 Training vs Validation Accuracy (FP32)",
        "Accuracy (%)",
        epochs,
        [float(row["training_accuracy_percent"]) for row in rows],
        [float(row["validation_accuracy_percent"]) for row in rows],
    )
    save_learning_curve(
        "training_validation_loss.png",
        "ResNet-18 CIFAR-10 Training vs Validation Loss (FP32)",
        "Loss",
        epochs,
        [float(row["training_loss"]) for row in rows],
        [float(row["validation_loss"]) for row in rows],
    )


if __name__ == "__main__":
    main()
