
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Same preprocessing, normalisation and seeded shuffle as
# member_1_resnet_cpu/code/dataset.py. The only additions are the GPU
# data-loading options (num_workers, pin_memory, persistent_workers),
# which change HOW batches reach the GPU, not WHAT the batches contain.

def get_cifar10_loaders(
    data_dir="../../common/data",
    batch_size=128,
    num_workers=0,
    pin_memory=False
):
    """
    Download and prepare CIFAR-10 dataset.

    Returns:
        train_loader: DataLoader for training images
        test_loader: DataLoader for test images
    """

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

    # Download training dataset
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    # Download test dataset
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    # Reproducible training shuffle
    generator = torch.Generator()
    generator.manual_seed(42)

    # Keep worker processes alive between epochs (avoids re-spawn cost)
    persistent = num_workers > 0

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=pin_memory,
        persistent_workers=persistent
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent
    )

    return train_loader, test_loader


# ---------------------------------------------------------------------
# ALIGNED CPU-COMPARISON LOADERS (added 4 Dec 2026)
# get_cifar10_loaders() above is unchanged (it is used by the earlier
# 50k-image experiments). The function below reproduces
# member_1_resnet_cpu/code/dataset.py step for step:
#   1. load the official train (50k) and test (10k) sets, same transforms
#   2. random_split(train, [45000, 5000], generator=Generator().manual_seed(42))
#   3. a SEPARATE Generator().manual_seed(42) for the training shuffle
#   4. validation and test loaders do not shuffle
# The only differences are GPU data-loading options, which change how
# batches are delivered, never which images are in them or their order.
# ---------------------------------------------------------------------

import hashlib
import json
import os

from torch.utils.data import Subset, random_split


def _indices_sha256(indices):
    return hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()


def get_cifar10_split_loaders(
    data_dir="../../common/data",
    batch_size=128,
    num_workers=0,
    pin_memory=False,
    persistent_workers=False,
    train_size=45_000,
    val_size=5_000,
    split_seed=42,
    shuffle_seed=42,
    split_indices_path=None,
):
    """Return (train_loader, validation_loader, test_loader, split_info).

    If split_indices_path points to an existing JSON file, the split is
    regenerated and checked against it (a mismatch raises an error), so
    every later run is guaranteed to use the same 45k/5k membership.
    If the file does not exist it is written.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True,
                                     transform=transform)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True,
                                    transform=transform)

    # Step 2: identical call to the CPU code
    split_generator = torch.Generator().manual_seed(split_seed)
    train_subset, validation_subset = random_split(
        train_dataset, [train_size, val_size], generator=split_generator)

    train_idx = [int(i) for i in train_subset.indices]
    val_idx = [int(i) for i in validation_subset.indices]
    split_info = {
        "dataset": "CIFAR-10 official training partition (50,000 images)",
        "method": "torch.utils.data.random_split",
        "generator": f"torch.Generator().manual_seed({split_seed})",
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "torch_version": torch.__version__,
        "train_sha256": _indices_sha256(train_idx),
        "val_sha256": _indices_sha256(val_idx),
        "first_10_train_indices": train_idx[:10],
        "first_10_val_indices": val_idx[:10],
        "note": ("Reproduced with the same procedure and seed as the CPU run. "
                 "The CPU run did not save its indices, so exact membership "
                 "has not been independently verified against it."),
    }

    if split_indices_path:
        if os.path.exists(split_indices_path):
            with open(split_indices_path) as f:
                saved = json.load(f)
            if saved["train_indices"] != train_idx or saved["val_indices"] != val_idx:
                raise RuntimeError(
                    f"Split generated now differs from the saved split in "
                    f"{split_indices_path}. Use load_split_subsets() to reuse the "
                    f"saved indices, or investigate the PyTorch version change.")
            split_info["verified_against_saved_file"] = split_indices_path
        else:
            os.makedirs(os.path.dirname(split_indices_path) or ".", exist_ok=True)
            with open(split_indices_path, "x") as f:
                json.dump({**split_info, "train_indices": train_idx,
                           "val_indices": val_idx}, f)
            split_info["saved_to"] = split_indices_path

    # Step 3: separate generator for the training shuffle
    train_generator = torch.Generator().manual_seed(shuffle_seed)
    persistent = persistent_workers and num_workers > 0

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, generator=train_generator,
                              pin_memory=pin_memory, persistent_workers=persistent)
    validation_loader = DataLoader(validation_subset, batch_size=batch_size, shuffle=False,
                                   num_workers=num_workers, pin_memory=pin_memory,
                                   persistent_workers=persistent)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             persistent_workers=persistent)
    return train_loader, validation_loader, test_loader, split_info


def load_split_subsets(split_indices_path, data_dir="../../common/data"):
    """Rebuild the exact train/validation subsets from a saved indices file
    (for future experiments that must reuse this split on any PyTorch version)."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True,
                                     transform=transform)
    with open(split_indices_path) as f:
        saved = json.load(f)
    return Subset(train_dataset, saved["train_indices"]), Subset(train_dataset, saved["val_indices"])
