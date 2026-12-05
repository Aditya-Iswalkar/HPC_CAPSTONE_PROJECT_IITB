
import torch
from model import build_resnet18

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create the model and move it to the GPU
model = build_resnet18().to(device)

# Create a sample batch of 128 CIFAR-10 images on the same device
sample_input = torch.randn(128, 3, 32, 32, device=device)

# Pass the images through the model
with torch.no_grad():
    output = model(sample_input)

print("Device:", device)
print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Number of model parameters:",
      sum(p.numel() for p in model.parameters()))

assert output.shape == (128, 10), "Model output must be [batch_size, 10]"
print("Output shape check passed: [batch_size, 10]")
