"""ResNet-18 / CIFAR-10 on an NVIDIA GPU, aligned with Aditya's completed
CPU FP32 experiment (member_1_resnet_cpu) for a fair comparison.

    python train_aligned.py --precision FP32        # Experiment A
    python train_aligned.py --precision AMP_FP16    # Experiment B
    python train_aligned.py --precision FP32 --smoke   # 2 epochs x 20 batches, test only

What is the same as the CPU run
    model, 45,000 / 5,000 random_split with seed 42, separate seed-42 shuffle
    generator, normalisation, no augmentation, batch 128, 10 epochs, SGD
    (lr 0.1, momentum 0.9, wd 5e-4), CrossEntropyLoss, no scheduler, no
    clipping, no accumulation, validation after every epoch, checkpoint only
    when validation loss strictly improves, test set evaluated ONCE at the end
    on the best-validation checkpoint.

Timing (per epoch)
    torch.cuda.synchronize() -> start timer -> iterate the training
    DataLoader (copy to GPU, forward, loss, backward, optimiser step) ->
    torch.cuda.synchronize() -> stop timer.
    GPU work is asynchronous: without the second synchronize the timer
    would stop while the GPU is still working. Validation, checkpoint
    writing and the test evaluation all happen after the timer stops.
    Training throughput = 45,000 / epoch training time.

Warm-up
    Before epoch 1 (untimed) a few synthetic training steps let CUDA create
    its context and let cuDNN choose its convolution algorithms. The model
    weights, BatchNorm statistics, optimiser and GradScaler are then reset to
    the exact starting state; the reset is checked bit-for-bit and recorded.
    The warm-up uses random tensors, not the DataLoader, so the data order
    is not affected.
"""

import argparse
import copy
import csv
import json
import logging
import math
import os
import sys
import time
import uuid
from datetime import datetime

import torch
import torch.nn as nn

import config
from dataset import get_cifar10_split_loaders
from model import build_resnet18
from utils import configure_tf32, get_environment_info, precision_settings, set_seed

EPOCH_FIELDS = [
    "run_id", "experiment", "precision", "epoch",
    "train_loss", "train_acc_pct", "train_images",
    "val_loss", "val_acc_pct", "val_images",
    "epoch_train_time_s", "cuda_event_train_time_s", "train_throughput_img_s",
    "val_time_s", "learning_rate",
    "peak_mem_allocated_mb", "peak_mem_reserved_mb",
    "grad_scale_end", "val_loss_finite", "is_best", "checkpoint_saved", "timestamp",
]
TEST_FIELDS = [
    "run_id", "experiment", "precision", "device", "gpu_name", "checkpoint_file",
    "best_epoch", "best_val_loss", "best_val_acc_pct",
    "test_loss", "test_acc_pct", "test_correct", "test_images",
    "test_eval_time_s", "test_throughput_img_s", "test_loss_finite", "eval_autocast_dtype",
    "timestamp",
]


# --------------------------------------------------------------- helpers

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_logger(path):
    logger = logging.getLogger(os.path.basename(path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(path, mode="x"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger.propagate = False
    return logger


def state_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def warmup(model, optimizer, scaler, criterion, device, use_amp, amp_dtype,
           batch_sizes, steps):
    """Untimed synthetic training steps (CUDA context, cuDNN algorithm choice).
    Also runs the odd final-batch sizes (45000 % 128 = 72 etc.) so cuDNN does
    not have to benchmark a new shape inside a timed epoch."""
    model.train()
    for bs in batch_sizes:
        x = torch.randn(bs, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (bs,), device=device)
        for _ in range(steps if bs == batch_sizes[0] else 2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(x), y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
    # Forward-only eval shapes (validation 5000 % 128 = 8, test 10000 % 128 = 16)
    model.eval()
    with torch.no_grad():
        for bs in batch_sizes:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                model(torch.randn(bs, 3, 32, 32, device=device))
    sync(device)


def evaluate(model, loader, criterion, device, use_amp, amp_dtype, non_blocking,
             max_steps=None):
    """Sample-weighted loss and accuracy. For AMP the forward pass uses the same
    FP16 autocast as training; autocast computes cross-entropy in FP32 and the
    totals are summed in FP32.

    A non-finite loss is RETURNED, not raised. It cannot be selected as a
    checkpoint (NaN/inf is never "strictly lower"), and it is flagged in the
    CSV and log. In FP16 it can only happen if activations exceed 65,504,
    which a model with unsettled BatchNorm statistics can produce after a
    handful of lr-0.1 steps (smoke tests), not a normally trained one."""
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.long)
    seen = 0
    with torch.no_grad():
        for step, (images, labels) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            total_loss += loss.double() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum()
            seen += labels.size(0)
    loss_val = (total_loss / seen).item()
    return loss_val, 100.0 * correct.item() / seen, int(correct.item()), seen


def is_strict_improvement(val_loss, best_val_loss):
    """Same rule as the CPU run: only a strictly lower validation loss counts.
    A tie does NOT replace the earlier checkpoint."""
    return val_loss < best_val_loss


def save_checkpoint(path, model, meta):
    """Write to a temporary file, then atomically replace this run's file."""
    ckpt = {"model_state_dict": {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}, **meta}
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        torch.save(ckpt, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------ experiment

def run_aligned(precision="FP32", epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                num_workers=config.ALIGNED_NUM_WORKERS, pin_memory=config.ALIGNED_PIN_MEMORY,
                non_blocking=config.ALIGNED_NON_BLOCKING,
                persistent_workers=config.ALIGNED_PERSISTENT_WORKERS,
                warmup_steps=config.ALIGNED_WARMUP_STEPS, device_name="cuda",
                data_dir=config.DATA_DIR, results_dir=config.ALIGNED_RESULTS_DIR,
                max_steps=None, smoke=False, allow_cpu=False):
    precision = precision.upper()
    if precision not in config.ALIGNED_PRECISIONS:
        raise ValueError(f"precision must be one of {config.ALIGNED_PRECISIONS}")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        if not allow_cpu:
            raise SystemExit("CUDA is not available. In Colab: Runtime > Change runtime type > T4 GPU.")
        device = torch.device("cpu")
    if device.type != "cuda" and not smoke:
        raise SystemExit("A CPU device is only allowed for --smoke code-path tests.")

    use_amp, amp_dtype, use_scaler = precision_settings(precision)
    cpu_smoke_override = None
    if device.type == "cpu" and use_amp:
        # CPU smoke test only: FP16 autocast on a CPU is extremely slow, so the
        # AMP code path (autocast + GradScaler) is exercised with bfloat16.
        # Real experiments always run FP16 on CUDA (enforced above).
        amp_dtype = torch.bfloat16
        cpu_smoke_override = "autocast dtype bfloat16 on CPU (smoke test only)"

    if smoke:
        results_dir = os.path.join(results_dir, "smoke")
    sub = {k: os.path.join(results_dir, k) for k in
           ["training_logs", "test_evaluations", "checkpoints", "configs", "split_indices"]}
    for d in sub.values():
        os.makedirs(d, exist_ok=True)

    run_id = (f"aligned_{precision.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
              f"{uuid.uuid4().hex[:8]}")
    experiment = "A_GPU_FP32" if precision == "FP32" else "B_GPU_AMP_FP16"
    log = make_logger(os.path.join(sub["training_logs"], f"{run_id}.log"))
    epoch_csv = os.path.join(sub["training_logs"], f"{run_id}_epochs.csv")
    test_csv = os.path.join(sub["test_evaluations"], f"{run_id}_test.csv")
    ckpt_path = os.path.join(sub["checkpoints"], f"{run_id}_best.pth")
    cfg_path = os.path.join(sub["configs"], f"{run_id}_config.json")
    split_path = os.path.join(sub["split_indices"], config.SPLIT_INDICES_FILE)

    # ---- same order of random-number use as the CPU script:
    #      seed -> build loaders (split uses its own generator) -> build model
    configure_tf32(False)                       # FP32 really is FP32 (T4 has no TF32 anyway)
    torch.backends.cudnn.benchmark = config.CUDNN_BENCHMARK
    set_seed(config.RANDOM_SEED)

    train_loader, val_loader, test_loader, split_info = get_cifar10_split_loaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda", persistent_workers=persistent_workers,
        train_size=config.TRAIN_SIZE, val_size=config.VAL_SIZE,
        split_seed=config.SPLIT_SEED, shuffle_seed=config.SHUFFLE_SEED,
        split_indices_path=split_path)
    n_train, n_val, n_test = (len(train_loader.dataset), len(val_loader.dataset),
                              len(test_loader.dataset))
    assert (n_train, n_val, n_test) == (config.TRAIN_SIZE, config.VAL_SIZE, config.TEST_SIZE)

    model = build_resnet18(num_classes=config.NUM_CLASSES)   # built on CPU, like the CPU run
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initial_state = copy.deepcopy(model.state_dict())
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    def make_optimizer():
        return torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE,
                               momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)

    def make_scaler():
        return torch.amp.GradScaler(device.type) if use_scaler else None

    # ---- untimed warm-up, then exact reset
    optimizer, scaler = make_optimizer(), make_scaler()
    t = time.perf_counter()
    last_batches = sorted({n % batch_size for n in (n_train, n_val, n_test)} - {0}, reverse=True)
    warmup(model, optimizer, scaler, criterion, device, use_amp, amp_dtype,
           [batch_size] + last_batches, warmup_steps)
    warmup_time = time.perf_counter() - t
    model.load_state_dict(initial_state)
    optimizer, scaler = make_optimizer(), make_scaler()
    restored = state_equal(model.state_dict(), initial_state)
    if not restored:
        raise RuntimeError("Warm-up reset failed: weights differ from the initial state")

    env = get_environment_info()
    cfg = {
        "run_id": run_id, "experiment": experiment, "smoke_test": smoke,
        "cpu_smoke_override": cpu_smoke_override,
        "max_steps_per_epoch": max_steps, "started": datetime.now().isoformat(timespec="seconds"),
        "device": str(device), "gpu_name": env.get("gpu_name"),
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_version": torch.__version__, "torchvision_version": env.get("torchvision"),
        "python": env.get("python"), "platform": env.get("platform"),
        "cpu_model": env.get("cpu_model"), "logical_cpus": env.get("logical_cpus"),
        "torch_intra_op_threads": torch.get_num_threads(),
        "torch_inter_op_threads": torch.get_num_interop_threads(),
        "precision": precision, "autocast_enabled": use_amp,
        "autocast_dtype": str(amp_dtype) if use_amp else None,
        "grad_scaler_enabled": use_scaler,
        "grad_scaler_init_scale": scaler.get_scale() if scaler is not None else None,
        "eval_precision": "same autocast as training" if use_amp else "FP32",
        "tf32_allowed": False, "cudnn_benchmark": config.CUDNN_BENCHMARK,
        "model": "torchvision resnet18(weights=None), conv1 3x3 s1 p1 no bias, maxpool=Identity, fc 512->10",
        "trainable_parameters": n_params,
        "train_images": n_train, "val_images": n_val, "test_images": n_test,
        "split": {k: v for k, v in split_info.items()},
        "split_indices_file": split_path,
        "train_shuffle": f"separate torch.Generator().manual_seed({config.SHUFFLE_SEED})",
        "normalize_mean": [0.4914, 0.4822, 0.4465], "normalize_std": [0.2470, 0.2435, 0.2616],
        "augmentation": None,
        "batch_size": batch_size, "epochs": epochs, "optimizer": "SGD",
        "learning_rate": config.LEARNING_RATE, "momentum": config.MOMENTUM,
        "weight_decay": config.WEIGHT_DECAY, "loss": "CrossEntropyLoss",
        "lr_scheduler": None, "grad_clipping": None, "grad_accumulation": None,
        "seed": config.RANDOM_SEED,
        "num_workers": num_workers, "pin_memory": pin_memory and device.type == "cuda",
        "non_blocking": non_blocking, "persistent_workers": persistent_workers,
        "warmup": {"synthetic_steps": warmup_steps, "batch_sizes": [batch_size] + last_batches,
                   "time_s": round(warmup_time, 3), "weights_restored_bit_identical": restored,
                   "optimizer_and_scaler_recreated": True, "timed": False},
        "timing": ("cuda.synchronize -> perf_counter start -> train DataLoader loop "
                   "(H2D copy, forward, loss, backward, step) -> cuda.synchronize -> stop; "
                   "validation, checkpointing and test are outside the timer"),
        "checkpoint_rule": "save only when val_loss < best_val_loss (strict)",
        "outputs": {"epoch_csv": epoch_csv, "test_csv": test_csv, "checkpoint": ckpt_path},
    }
    with open(cfg_path, "x") as f:
        json.dump(cfg, f, indent=2, default=str)

    log.info(f"Run {run_id} | {experiment} | device {device} ({cfg['gpu_name']}) | "
             f"torch {torch.__version__} CUDA {torch.version.cuda}" + (" | SMOKE TEST" if smoke else ""))
    log.info(f"Split {n_train}/{n_val}/{n_test} | train sha256 {split_info['train_sha256'][:12]} | "
             f"params {n_params:,} | batch {batch_size} | workers {num_workers} | "
             f"pin {cfg['pin_memory']} | non_blocking {non_blocking} | persistent {persistent_workers}")
    log.info(f"Precision {precision} | autocast {use_amp} {amp_dtype} | GradScaler {use_scaler} | "
             f"warm-up {warmup_steps} steps, {warmup_time:.1f}s, untimed, weights restored: {restored}")

    best_val_loss, best_epoch, best_val_acc = float("inf"), None, None
    total_train_time = 0.0
    events = []                       # order of operations, checked by test_aligned.py
    rows = []

    with open(epoch_csv, "x", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=EPOCH_FIELDS)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
            running_loss = torch.zeros((), device=device, dtype=torch.float64)
            running_correct = torch.zeros((), device=device, dtype=torch.long)
            seen = 0

            # ===================== timed region =====================
            sync(device)
            t0 = time.perf_counter()
            if device.type == "cuda":
                ev_start.record()
            for step, (images, labels) in enumerate(train_loader):
                if max_steps is not None and step >= max_steps:
                    break
                images = images.to(device, non_blocking=non_blocking)
                labels = labels.to(device, non_blocking=non_blocking)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                if scaler is not None:
                    scaler.scale(loss).backward()   # scale up so small FP16 grads don't underflow
                    scaler.step(optimizer)          # unscales; skips the step if grads are inf/NaN
                    scaler.update()                 # adjusts the scale for the next step
                else:
                    loss.backward()
                    optimizer.step()
                # summed on the GPU: no .item() here, so no per-batch sync
                running_loss += loss.detach().double() * labels.size(0)
                running_correct += (outputs.detach().argmax(1) == labels).sum()
                seen += labels.size(0)
            if device.type == "cuda":
                ev_end.record()
            sync(device)
            train_time = time.perf_counter() - t0
            # ========================================================
            events.append(("train", epoch))
            event_time = ev_start.elapsed_time(ev_end) / 1000.0 if device.type == "cuda" else train_time
            total_train_time += train_time
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
            peak_res = torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else 0.0

            train_loss = (running_loss / seen).item()
            train_acc = 100.0 * running_correct.item() / seen
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            if max_steps is None and seen != config.TRAIN_SIZE:
                raise RuntimeError(f"Epoch {epoch} saw {seen} images, expected {config.TRAIN_SIZE}")

            # ---- validation (after the timer has stopped)
            sync(device)
            tv = time.perf_counter()
            val_loss, val_acc, _, val_seen = evaluate(model, val_loader, criterion, device,
                                                      use_amp, amp_dtype, non_blocking, max_steps)
            sync(device)
            val_time = time.perf_counter() - tv
            events.append(("val", epoch))
            val_finite = math.isfinite(val_loss)
            if not val_finite:
                log.warning(f"Epoch {epoch}: validation loss is {val_loss} (non-finite). "
                            f"Recorded and flagged; this epoch cannot be selected.")

            # ---- checkpoint only on STRICT validation-loss improvement
            is_best = is_strict_improvement(val_loss, best_val_loss)
            if is_best:
                best_val_loss, best_epoch, best_val_acc = val_loss, epoch, val_acc
                save_checkpoint(ckpt_path, model, {
                    "run_id": run_id, "best_epoch": epoch, "best_val_loss": val_loss,
                    "best_val_acc_pct": val_acc, "precision": precision,
                    "seed": config.RANDOM_SEED, "batch_size": batch_size,
                    "learning_rate": config.LEARNING_RATE, "momentum": config.MOMENTUM,
                    "weight_decay": config.WEIGHT_DECAY, "epochs_requested": epochs,
                    "split_train_sha256": split_info["train_sha256"]})
                events.append(("checkpoint", epoch))

            row = {
                "run_id": run_id, "experiment": experiment, "precision": precision, "epoch": epoch,
                "train_loss": train_loss, "train_acc_pct": train_acc, "train_images": seen,
                "val_loss": val_loss, "val_acc_pct": val_acc, "val_images": val_seen,
                "epoch_train_time_s": train_time, "cuda_event_train_time_s": event_time,
                "train_throughput_img_s": seen / train_time,   # = 45,000 / time on full runs
                "val_time_s": val_time, "learning_rate": optimizer.param_groups[0]["lr"],
                "peak_mem_allocated_mb": round(peak_alloc, 2), "peak_mem_reserved_mb": round(peak_res, 2),
                "grad_scale_end": scaler.get_scale() if scaler is not None else "",
                "val_loss_finite": val_finite, "is_best": is_best, "checkpoint_saved": is_best,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            writer.writerow(row)
            fcsv.flush()
            rows.append(row)
            log.info(f"Epoch {epoch:2d}/{epochs} | train {train_time:7.2f}s "
                     f"({row['train_throughput_img_s']:7.1f} img/s) | loss {train_loss:.4f} "
                     f"acc {train_acc:6.2f}% | val loss {val_loss:.4f} acc {val_acc:6.2f}% | "
                     f"peak alloc {peak_alloc:6.0f} MB reserved {peak_res:6.0f} MB"
                     + (" | * best, checkpoint saved" if is_best else ""))

    # ---- final test: ONCE, on the best-validation-loss checkpoint
    if best_epoch is None:
        raise RuntimeError("No epoch had a finite validation loss, so there is no checkpoint "
                           "to test. The run is invalid; see the log.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ckpt["run_id"] == run_id and ckpt["best_epoch"] == best_epoch
    test_model = build_resnet18(num_classes=config.NUM_CLASSES)
    test_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    test_model = test_model.to(device)
    sync(device)
    tt = time.perf_counter()
    test_loss, test_acc, test_correct, test_seen = evaluate(
        test_model, test_loader, criterion, device, use_amp, amp_dtype, non_blocking, max_steps)
    sync(device)
    test_time = time.perf_counter() - tt
    events.append(("test", best_epoch))
    if max_steps is None and test_seen != config.TEST_SIZE:
        raise RuntimeError(f"Test evaluated {test_seen} images, expected {config.TEST_SIZE}")

    test_row = {
        "run_id": run_id, "experiment": experiment, "precision": precision,
        "device": str(device), "gpu_name": cfg["gpu_name"],
        "checkpoint_file": os.path.basename(ckpt_path), "best_epoch": best_epoch,
        "best_val_loss": best_val_loss, "best_val_acc_pct": best_val_acc,
        "test_loss": test_loss, "test_acc_pct": test_acc, "test_correct": test_correct,
        "test_images": test_seen, "test_eval_time_s": test_time,
        "test_throughput_img_s": test_seen / test_time,
        "test_loss_finite": math.isfinite(test_loss),
        "eval_autocast_dtype": str(amp_dtype) if use_amp else "none (FP32)",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(test_csv, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TEST_FIELDS)
        w.writeheader()
        w.writerow(test_row)

    summary = {
        "total_train_time_s": total_train_time,
        "mean_epoch_train_time_s": total_train_time / epochs,
        "mean_train_throughput_img_s": sum(r["train_throughput_img_s"] for r in rows) / len(rows),
        "peak_mem_allocated_mb": max(r["peak_mem_allocated_mb"] for r in rows),
        "peak_mem_reserved_mb": max(r["peak_mem_reserved_mb"] for r in rows),
        "best_epoch": best_epoch, "best_val_loss": best_val_loss, "best_val_acc_pct": best_val_acc,
        **{k: test_row[k] for k in ["test_loss", "test_acc_pct", "test_correct", "test_images",
                                    "test_eval_time_s", "test_throughput_img_s"]},
        "events": events, "finished": datetime.now().isoformat(timespec="seconds"),
    }
    cfg["summary"] = summary
    with open(cfg_path, "w") as f:                       # same run's own file
        json.dump(cfg, f, indent=2, default=str)

    log.info(f"Best epoch {best_epoch} | val loss {best_val_loss:.6f} | val acc {best_val_acc:.2f}%")
    log.info(f"TEST (once, best checkpoint) | loss {test_loss:.6f} | acc {test_acc:.2f}% | "
             f"{test_correct}/{test_seen} | {test_time:.2f}s | {test_row['test_throughput_img_s']:.1f} img/s")
    log.info(f"Total training time {total_train_time:.1f}s | outputs: {epoch_csv}, {test_csv}, "
             f"{ckpt_path}, {cfg_path}")
    return {"run_id": run_id, "config_path": cfg_path, "epoch_csv": epoch_csv,
            "test_csv": test_csv, "checkpoint": ckpt_path, **summary}


def parse_args():
    p = argparse.ArgumentParser(description="GPU ResNet-18 aligned with the CPU FP32 reference")
    p.add_argument("--precision", default="FP32", choices=config.ALIGNED_PRECISIONS)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--num-workers", type=int, default=config.ALIGNED_NUM_WORKERS)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--no-non-blocking", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=config.ALIGNED_WARMUP_STEPS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results-dir", default=config.ALIGNED_RESULTS_DIR)
    p.add_argument("--smoke", action="store_true",
                   help="quick code-path test: 2 epochs x 20 batches, written to <results>/smoke/")
    p.add_argument("--max-steps", type=int, default=None, help="batches per epoch (smoke tests only)")
    p.add_argument("--allow-cpu", action="store_true", help="smoke tests only: fall back to CPU")
    a = p.parse_args()
    if a.max_steps is not None and not a.smoke:
        p.error("--max-steps is only allowed together with --smoke")
    if a.smoke:
        if a.epochs == config.EPOCHS:
            a.epochs = 2
        if a.max_steps is None:
            a.max_steps = 20
    return a


if __name__ == "__main__":
    a = parse_args()
    run_aligned(precision=a.precision, epochs=a.epochs, num_workers=a.num_workers,
                pin_memory=not a.no_pin_memory, non_blocking=not a.no_non_blocking,
                warmup_steps=a.warmup_steps, device_name=a.device, data_dir=a.data_dir,
                results_dir=a.results_dir, max_steps=a.max_steps, smoke=a.smoke,
                allow_cpu=a.allow_cpu)
