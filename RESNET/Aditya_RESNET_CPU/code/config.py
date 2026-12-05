
# ResNet-18 CPU experiment configuration

# Dataset settings
DATA_DIR = "../../common/data"
BATCH_SIZE = 128
NUM_WORKERS = 0
NUM_CLASSES = 10

# Model settings
MODEL_NAME = "ResNet18"
PRECISION = "FP32"
DEVICE = "cpu"

# Training settings
EPOCHS = 10
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

# Reproducibility
RANDOM_SEED = 42

# CPU thread configurations to benchmark
THREAD_COUNTS = [1, 2, 4, 6, 8, 10, 12, 16]

# Experiment status
CONFIGURATION_STATUS = "COMPLETED EXPERIMENT CONFIGURATION"
