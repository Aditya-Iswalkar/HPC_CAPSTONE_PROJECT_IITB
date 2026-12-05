
# ResNet-18 GPU experiment configuration (Member 2 - Himanshu)
#
# Every shared setting below is kept IDENTICAL to
# member_1_resnet_cpu/code/config.py so that the CPU and GPU results
# can be compared fairly. Only the GPU-specific settings are new.

# Dataset settings (shared with Member 1)
DATA_DIR = "../../common/data"
BATCH_SIZE = 128
NUM_CLASSES = 10

# Data-loading settings
# Member 1 uses NUM_WORKERS = 0 on the CPU. On the GPU a single-process
# loader can starve the GPU, so the main GPU runs use 2 workers (Colab
# gives 2 vCPUs) and pinned memory. This is a documented deviation;
# an optional experiment re-runs with NUM_WORKERS = 0 to show its effect.
NUM_WORKERS = 2
PIN_MEMORY = True

# Model settings (shared with Member 1)
MODEL_NAME = "ResNet18"
DEVICE = "cuda"

# Precision modes studied in this module
#   FP32      : full single precision (TF32 disabled for a true FP32 baseline)
#   AMP_FP16  : torch.autocast(float16) + GradScaler
#   AMP_BF16  : optional, only on GPUs that support bfloat16 (Ampere or newer)
PRECISIONS = ["FP32", "AMP_FP16"]
OPTIONAL_PRECISIONS = ["AMP_BF16"]
ALLOW_TF32 = False

# Training settings (shared with Member 1)
EPOCHS = 10
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

# Reproducibility (shared with Member 1)
RANDOM_SEED = 42

# GPU benchmarking settings
WARMUP_STEPS = 20            # synthetic warm-up steps before timing starts
NUM_TRIALS = 1               # full 10-epoch runs per precision (raise to 2-3 if time allows)
CUDNN_BENCHMARK = True       # let cuDNN pick the fastest convolution algorithms
GPU_SAMPLE_INTERVAL_MS = 1000  # nvidia-smi sampling interval for utilisation

# Throughput sweep (compute-only, synthetic GPU-resident data)
SWEEP_BATCH_SIZES = [64, 128, 256, 512]
SWEEP_STEPS = 50
SWEEP_REPEATS = 3

# Output folders (relative to the code/ folder)
RESULTS_DIR = "../results"
LOG_DIR = "../results/training_logs"
GPU_MONITOR_DIR = "../results/gpu_monitor"
GRAPHS_DIR = "../graphs"
PROFILING_DIR = "../profiling"

# Experiment status
CONFIGURATION_STATUS = "MIRRORS MEMBER 1 PROPOSED CONFIG - PENDING TEAM CONFIRMATION"

# ---------------------------------------------------------------------
# ALIGNED CPU-COMPARISON EXPERIMENT (added 4 Dec 2026)
# Used only by train_aligned.py / plot_aligned.py / test_aligned.py.
# Everything above is unchanged so the earlier 50k-image runs stay
# reproducible. These settings copy Aditya's completed CPU experiment
# (member_1_resnet_cpu) exactly, except for GPU data-loading options.
# ---------------------------------------------------------------------
TRAIN_SIZE = 45_000          # random_split of the 50,000 official training images
VAL_SIZE = 5_000
TEST_SIZE = 10_000           # official CIFAR-10 test partition
SPLIT_SEED = 42              # torch.Generator().manual_seed(42) for random_split
SHUFFLE_SEED = 42            # a SEPARATE generator for the training shuffle

# GPU data-loading options (change HOW batches arrive, not WHAT they contain).
# persistent_workers must stay False: with True, PyTorch draws from the
# shuffle generator only once instead of once per epoch, so from epoch 2
# the batch order would differ from the CPU run (verified in test_aligned.py).
ALIGNED_NUM_WORKERS = 2      # Colab T4 VMs have 2 vCPUs
ALIGNED_PIN_MEMORY = True
ALIGNED_NON_BLOCKING = True
ALIGNED_PERSISTENT_WORKERS = False
ALIGNED_WARMUP_STEPS = 20    # synthetic, untimed; weights are restored afterwards

ALIGNED_PRECISIONS = ["FP32", "AMP_FP16"]
ALIGNED_RESULTS_DIR = "../results"          # repo layout matches member_1_resnet_cpu
ALIGNED_GRAPHS_DIR = "../graphs"
SPLIT_INDICES_FILE = "cifar10_train45000_val5000_seed42.json"

# Historical CPU FP32 reference (Aditya, Apple M4, 4 threads, run 22e7a595...).
# Copied from member_1_resnet_cpu/results/*; used only for the comparison report.
CPU_REFERENCE = {
    "label": "CPU FP32 (Apple M4, 4 threads)",
    "run_id": "22e7a595554e42c694b1e652e1ed3b01",
    "best_val_epoch": 8,
    "best_val_loss": 0.6092378558,
    "best_val_acc_pct": 79.54,
    "test_loss": 0.634096,
    "test_acc_pct": 78.45,
    "test_correct": 7845,
    "test_images": 10000,
    "test_eval_time_s": 42.303,
    "test_img_s": 236.387,
}
# Per-epoch CPU metrics (from 20261129_204435_fp32_threads4_22e7a595...csv)
CPU_REFERENCE_EPOCHS = [
    # epoch, train_loss, train_acc, train_time_s, img_s, val_loss, val_acc
    (1, 1.8285365, 35.0467, 571.051, 78.802, 1.4203965, 47.86),
    (2, 1.2475775, 54.8000, 627.641, 71.697, 1.1232709, 60.36),
    (3, 0.9536760, 66.1267, 651.592, 69.062, 0.9707226, 64.96),
    (4, 0.7581162, 73.0533, 659.427, 68.241, 0.7655256, 73.06),
    (5, 0.6014023, 79.0489, 662.336, 67.941, 0.7526712, 75.10),
    (6, 0.5070919, 82.5000, 775.021, 58.063, 0.7032730, 75.58),
    (7, 0.4295533, 85.0533, 938.620, 47.943, 0.6147192, 78.20),
    (8, 0.3796504, 86.9378, 816.863, 55.089, 0.6092379, 79.54),
    (9, 0.3412767, 87.9911, 685.546, 65.641, 0.7146738, 76.08),
    (10, 0.2964846, 89.6622, 670.359, 67.128, 0.6615197, 79.08),
]
