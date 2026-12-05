
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes=10):

    # Load the standard ResNet-18 architecture
    model = models.resnet18(weights=None)

    # Adapt the first convolution for CIFAR-10 images
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # Remove the initial max-pooling operation
    model.maxpool = nn.Identity()

    # Modify the final layer for CIFAR-10 classification
    model.fc = nn.Linear(
        in_features=model.fc.in_features,
        out_features=num_classes
    )

    return model
