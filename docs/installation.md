# Installation & Setup Guide

This guide covers every way to install and run NVIDIA SANA 2.6B.

---

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA RTX 3080 (10GB) | NVIDIA RTX 4090 / A100 |
| VRAM | 8 GB | 16+ GB |
| RAM | 16 GB | 32 GB |
| Storage | 15 GB free | 30 GB free |
| Python | 3.9 | 3.11 |
| CUDA | 11.8 | 12.1+ |

---

## Method 1: pip (Recommended)

```bash
# Step 1: Create isolated environment
python -m venv sana-env
source sana-env/bin/activate        # Linux/macOS
# sana-env\Scripts\activate         # Windows

# Step 2: Upgrade pip
pip install --upgrade pip

# Step 3: Install PyTorch with CUDA support
# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Step 4: Install core dependencies
pip install \
  diffusers>=0.31.0 \
  transformers>=4.45.0 \
  accelerate>=0.33.0 \
  sentencepiece \
  protobuf \
  Pillow \
  numpy

# Step 5: (Highly recommended) Flash Attention 2
pip install flash-attn --no-build-isolation
```

---

## Method 2: Conda

```bash
# Create and activate conda environment
conda create -n sana python=3.11 -y
conda activate sana

# Install PyTorch (CUDA 12.1)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# Install Python packages
pip install diffusers transformers accelerate sentencepiece protobuf Pillow

# Flash Attention
pip install flash-attn --no-build-isolation
```

---

## Method 3: Clone Official Repo

For training, custom modifications, or running the original scripts:

```bash
git clone https://github.com/NVlabs/SANA.git
cd SANA

# Install in editable mode
pip install -e ".[training]"

# Download model weights
python tools/download_model.py --model Sana_1600M_1024px
```

---

## Method 4: Docker

```bash
# Pull the NVIDIA-provided container
docker pull nvcr.io/nvidia/pytorch:24.10-py3

# Run with GPU access and mount local directory
docker run --gpus all -it \
  -v $(pwd):/workspace \
  -p 7860:7860 \
  nvcr.io/nvidia/pytorch:24.10-py3

# Inside the container:
pip install diffusers transformers accelerate sentencepiece
```

---

## Verifying Your Installation

Run this script to confirm everything works:

```python
# verify_install.py
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

import diffusers
print(f"Diffusers version: {diffusers.__version__}")

import transformers
print(f"Transformers version: {transformers.__version__}")

# Quick model load test (downloads ~8GB on first run)
from diffusers import SanaPipeline
print("SanaPipeline import: OK")
print("\nAll checks passed! Ready to generate.")
```

```bash
python verify_install.py
```

---

## Downloading Model Weights

Models are hosted on Hugging Face and auto-download on first use:

```python
# Auto-download on first use:
from diffusers import SanaPipeline
pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers")
```

Or pre-download manually:

```bash
# Using huggingface-hub CLI
pip install huggingface-hub
huggingface-cli download Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers \
  --local-dir ./models/sana-1600m

# Using Python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    local_dir="./models/sana-1600m"
)
```

### Available Model IDs

```
Efficient-Large-Model/Sana_600M_512px_diffusers
Efficient-Large-Model/Sana_600M_1024px_diffusers
Efficient-Large-Model/Sana_1600M_1024px_diffusers
Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers    # Recommended
Efficient-Large-Model/Sana_1600M_2Kpx_BF16_diffusers
Efficient-Large-Model/Sana_1600M_4Kpx_BF16_diffusers
```

---

## Low VRAM Setup (8GB GPU)

```python
from diffusers import SanaPipeline
import torch

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_600M_1024px_diffusers",  # Use smaller model
    torch_dtype=torch.float16,
)

# Enable memory optimizations
pipe.enable_model_cpu_offload()          # Offload layers to CPU when idle
pipe.enable_attention_slicing()          # Process attention in slices
pipe.vae.enable_slicing()               # VAE slicing

image = pipe("A sunset over the mountains").images[0]
```

---

## Troubleshooting Installation

### `ImportError: cannot import name 'SanaPipeline'`
Your diffusers version is too old. Upgrade:
```bash
pip install --upgrade diffusers
```

### `CUDA out of memory`
Use the BF16 quantized model and enable offloading:
```python
pipe = SanaPipeline.from_pretrained("...", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
```

### Flash Attention build fails
Flash Attention requires matching CUDA and PyTorch versions. Skip it and use xformers instead:
```bash
pip install xformers
```
Then in code: `pipe.enable_xformers_memory_efficient_attention()`

### Slow downloads from Hugging Face
Set a local cache directory and use the `HF_HUB_OFFLINE=1` env var after first download:
```bash
export HF_HOME=/path/to/large/drive/.huggingface
export HF_HUB_OFFLINE=1  # After models are downloaded
```
