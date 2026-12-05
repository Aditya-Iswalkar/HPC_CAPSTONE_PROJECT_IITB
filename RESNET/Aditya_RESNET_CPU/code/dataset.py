
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

try:
    from . import config
except ImportError:  # Also support importing dataset.py from the code directory.
    import config


CODE_DIR = Path(__file__).resolve().parent


def get_cifar10_loaders(
    data_dir=None,
    batch_size=None,
    num_workers=None,
    seed=None,
):
    """
    Download and prepare CIFAR-10 training, validation, and test loaders.

    Returns:
        train_loader: shuffled loader for 45,000 training images
        validation_loader: unshuffled loader for 5,000 validation images
        test_loader: unshuffled loader for the official 10,000 test images
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_absolute():
        # config.DATA_DIR is relative to this file, not the caller's working directory.
        data_dir = CODE_DIR / data_dir
    data_dir = data_dir.resolve()

    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if num_workers is None:
        num_workers = config.NUM_WORKERS
    if seed is None:
        seed = config.RANDOM_SEED

    # Standard CIFAR-10 channel-wise mean and standard deviation
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Transformations applied to training images
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Transformations applied to test images
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Load the original CIFAR-10 training set; its transforms remain unchanged.
    train_dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=True,
        transform=train_transform
    )

    # Keep the official test set separate for final evaluation only.
    test_dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=True,
        transform=test_transform
    )

    # Split the original training set reproducibly into 45,000 / 5,000 examples.
    split_generator = torch.Generator().manual_seed(seed)
    train_subset, validation_subset = random_split(
        train_dataset,
        [45_000, 5_000],
        generator=split_generator,
    )

    # Use a separate seeded generator so training order is reproducible too.
    train_generator = torch.Generator().manual_seed(seed)

    # Only training shuffles. Validation and official test order stays fixed.
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=train_generator,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, validation_loader, test_loader
