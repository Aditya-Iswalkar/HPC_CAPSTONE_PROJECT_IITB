
import torch
from model import build_resnet18

# Create the model
model = build_resnet18()

# Create a sample batch of 128 CIFAR-10 images
sample_input = torch.randn(128, 3, 32, 32)

# Pass the images through the model
output = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Number of model parameters:",
      sum(p.numel() for p in model.parameters()))

print("\nModel architecture:")
print(model)
