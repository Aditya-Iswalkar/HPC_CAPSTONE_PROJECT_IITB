
"""Helper functions: seeding, environment capture, logging, CSV output,
precision settings and GPU utilisation monitoring."""

import csv
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime

import numpy as np
import torch


# ---------------------------------------------------------------- seeding

def set_seed(seed=42):
    """Seed every RNG used so that initial weights match Member 1's run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------------------------------------------- precision

def configure_tf32(allow_tf32=False):
    """On Ampere+ GPUs PyTorch may silently run 'FP32' convolutions in TF32.
    We disable it by default so the FP32 baseline really is FP32.
    (T4 / Turing GPUs have no TF32, so this changes nothing there.)"""
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def precision_settings(precision):
    """Return (use_autocast, autocast_dtype, use_grad_scaler)."""
    p = precision.upper()
    if p == "FP32":
        return False, None, False
    if p == "AMP_FP16":
        return True, torch.float16, True
    if p == "AMP_BF16":
        # BF16 has the same exponent range as FP32, so no loss scaling needed
        return True, torch.bfloat16, False
    raise ValueError(f"Unknown precision '{precision}'. Use FP32, AMP_FP16 or AMP_BF16.")


# ------------------------------------------------------------ environment

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def get_environment_info():
    """Hardware / software inventory required by the team guide (Section 3)."""
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": _pkg_version("torchvision"),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_model": platform.processor() or _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _ram_gb(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name": props.name,
            "gpu_count": torch.cuda.device_count(),
            "gpu_vram_gb": round(props.total_memory / 1024**3, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multiprocessors": props.multi_processor_count,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "nvidia_driver": _run(["nvidia-smi", "--query-gpu=driver_version",
                                   "--format=csv,noheader"]),
        })
    else:
        info["gpu_name"] = "none (CPU only)"
    return info


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def _ram_gb():
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
            return round(kb / 1024**2, 2)
    except Exception:
        return None


def save_environment(results_dir):
    os.makedirs(results_dir, exist_ok=True)
    info = get_environment_info()
    with open(os.path.join(results_dir, "environment.json"), "w") as f:
        json.dump(info, f, indent=2)
    smi = _run(["nvidia-smi"])
    if smi:
        with open(os.path.join(results_dir, "nvidia_smi.txt"), "w") as f:
            f.write(smi + "\n")
    return info


# ---------------------------------------------------------------- logging

def get_logger(run_id, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"{run_id}.log"), mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def append_csv(path, row):
    """Append one row (dict) to a CSV, writing the header if the file is new."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ------------------------------------------------------- GPU monitoring

class GPUMonitor:
    """Samples nvidia-smi in a background process while training runs.
    Writes one CSV per run: timestamp, GPU util %, memory util %, memory used,
    power, temperature and SM clock."""

    FIELDS = ("timestamp,utilization.gpu,utilization.memory,memory.used,"
              "memory.total,power.draw,temperature.gpu,clocks.sm")

    def __init__(self, out_path, interval_ms=1000):
        self.out_path = out_path
        self.interval_ms = interval_ms
        self.proc = None
        self._fh = None

    def start(self):
        if not torch.cuda.is_available():
            return self
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        self._fh = open(self.out_path, "w")
        self._fh.write("timestamp,gpu_util_pct,mem_util_pct,mem_used_mb,"
                       "mem_total_mb,power_w,temp_c,sm_clock_mhz\n")
        self._fh.flush()
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={self.FIELDS}",
                 "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
                stdout=self._fh, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            self.proc = None
        return self

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        if self._fh is not None:
            self._fh.close()

    def summary(self):
        """Mean / max GPU utilisation over the run (None if unavailable)."""
        try:
            import pandas as pd
            df = pd.read_csv(self.out_path, skipinitialspace=True)
            util = pd.to_numeric(df["gpu_util_pct"], errors="coerce").dropna()
            mem = pd.to_numeric(df["mem_used_mb"], errors="coerce").dropna()
            power = pd.to_numeric(df["power_w"], errors="coerce").dropna()
            if util.empty:
                return {}
            return {
                "gpu_util_mean_pct": round(util.mean(), 1),
                "gpu_util_max_pct": round(util.max(), 1),
                "nvsmi_mem_used_max_mb": round(mem.max(), 1) if not mem.empty else None,
                "power_mean_w": round(power.mean(), 1) if not power.empty else None,
                "gpu_samples": int(len(util)),
            }
        except Exception:
            return {}


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
