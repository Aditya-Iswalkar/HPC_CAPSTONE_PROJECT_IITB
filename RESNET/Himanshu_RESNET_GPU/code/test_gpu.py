"""Quick check that the GPU, AMP FP16 and (optionally) BF16 work."""
import torch
from model import build_resnet18

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. In Colab: Runtime > Change runtime type > GPU.")

device = torch.device("cuda")
props = torch.cuda.get_device_properties(0)
print("GPU:", props.name)
print("Compute capability:", f"{props.major}.{props.minor}")
print("VRAM (GB):", round(props.total_memory / 1024**3, 2))
print("PyTorch:", torch.__version__, "| CUDA runtime:", torch.version.cuda,
      "| cuDNN:", torch.backends.cudnn.version())
print("BF16 supported:", torch.cuda.is_bf16_supported())

model = build_resnet18().to(device)
x = torch.randn(128, 3, 32, 32, device=device)

with torch.no_grad():
    out_fp32 = model(x)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out_fp16 = model(x)

print("FP32 output dtype:", out_fp32.dtype)
print("AMP FP16 output dtype:", out_fp16.dtype, "(float16 expected: linear layer ran in FP16)")
print("Max |FP32 - FP16| difference in logits:",
      (out_fp32 - out_fp16.float()).abs().max().item())

scaler = torch.amp.GradScaler("cuda")
print("GradScaler initial scale:", scaler.get_scale())
print("GPU checks passed.")
