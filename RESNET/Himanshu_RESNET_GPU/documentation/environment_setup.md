# Environment Setup

## Hardware and software used for the recorded runs

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 (16 GB, Turing, FP16 Tensor Cores) |
| CPU (for data loading) | 2 vCPUs |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| CUDA | 13.0 |
| cuDNN | 9.28.1 |

The exact environment for each run is saved in `results/configs/<run_id>_config.json`.

## Setting up Colab

1. Open `notebooks/Himanshu_ResNet18_GPU_Aligned_Colab.ipynb` in Colab.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Clone the repository or upload a zip of the `Himanshu_RESNET_GPU` folder, as the first notebook cell describes.
4. Install the extra packages with `pip install -r code/requirements_gpu.txt`. Do not reinstall PyTorch: Colab already ships a CUDA build.
5. Run `python test_gpu.py` from `code/` to confirm that the GPU is visible.

CIFAR-10 is downloaded by torchvision into `common/data/` at the repository level, the same location as the CPU module.

## Settings fixed for a fair FP32 baseline

* TF32 is switched off (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`), so the FP32 run really is FP32. The T4 has no TF32 units, so this only matters on newer GPUs.
* `cudnn.benchmark = True`, so cuDNN picks the fastest convolution algorithm during the untimed warm-up.
* DataLoader: 2 workers (Colab has 2 vCPUs), `pin_memory=True`, non-blocking copies, `persistent_workers=False`. Persistent workers were left off because they change the shuffle order from epoch 2 onwards, which would break the match with the CPU run.
