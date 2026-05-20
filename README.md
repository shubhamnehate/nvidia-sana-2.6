# NVIDIA SANA 2.6B — Complete Guide

> **SANA** is NVIDIA Research's ultra-fast, high-quality text-to-image generation model with 2.6 billion parameters. It produces 1024×1024 images in seconds using a Linear Diffusion Transformer (DiT) architecture and Deep Compression AutoEncoder (DC-AE).

---

## Table of Contents

1. [What is SANA?](#what-is-sana)
2. [Key Features](#key-features)
3. [Architecture Overview](#architecture-overview)
4. [Quick Installation](#quick-installation)
5. [Quick Start](#quick-start)
6. [Model Variants](#model-variants)
7. [Detailed Guides](#detailed-guides)
8. [Examples](#examples)
9. [Performance Benchmarks](#performance-benchmarks)
10. [Fine-tuning](#fine-tuning)
11. [API Reference](#api-reference)
12. [Troubleshooting](#troubleshooting)
13. [Citation](#citation)

---

## What is SANA?

**SANA** (Scalable and Agile Diffusion for Text-to-Image Generation) is a family of efficient text-to-image models developed by NVIDIA Research. The 2.6B parameter variant delivers state-of-the-art image quality while remaining fast enough to run on consumer GPUs.

SANA achieves this by combining:
- A **Linear Attention DiT** backbone that dramatically reduces quadratic attention complexity
- A **Deep Compression AutoEncoder (DC-AE)** with 32× spatial compression (vs. 8× in standard latent diffusion)
- An efficient **text encoder** based on Gemma-2

---

## Key Features

| Feature | Detail |
|---|---|
| Parameters | 2.6B |
| Resolution | Up to 4096×4096 |
| Default output | 1024×1024 |
| Inference speed | ~1 second on H100 (1024×1024) |
| Compression ratio | 32× (DC-AE) |
| Architecture | Linear DiT |
| Text encoder | Gemma-2-2B |
| License | Apache 2.0 |

- **Ultra-fast generation** — ~1 sec/image on H100, ~3-5 sec on RTX 4090
- **High resolution** — native support up to 4096×4096
- **Low VRAM usage** — 8GB VRAM for 1024×1024 outputs
- **HuggingFace Diffusers integration** — drop-in pipeline support
- **LoRA fine-tuning** — adapt to custom styles with small datasets

---

## Architecture Overview

```
Text Prompt
     |
     v
[Gemma-2-2B Text Encoder]
     |
     v
[Noise Latent (32x compressed)]
     |
     v
[Linear DiT Blocks x N]          <-- Core denoiser
   - Linear Self-Attention
   - Cross-Attention (text)
   - Feed-Forward (GLU)
   - AdaLN-Single conditioning
     |
     v
[DC-AE Decoder (32x upsample)]
     |
     v
[Final Image 1024x1024]
```

See [docs/architecture.md](docs/architecture.md) for a deep dive.

---

## Quick Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv sana-env
source sana-env/bin/activate   # Windows: sana-env\Scripts\activate

# 2. Install PyTorch (CUDA 12.1 recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install Diffusers + SANA dependencies
pip install diffusers transformers accelerate sentencepiece protobuf

# 4. (Optional) Flash Attention for faster inference
pip install flash-attn --no-build-isolation
```

Full instructions: [docs/installation.md](docs/installation.md)

---

## Quick Start

```python
import torch
from diffusers import SanaPipeline

# Load the SANA 2.6B pipeline
pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")

# Generate an image
image = pipe(
    prompt="A cinematic shot of a futuristic city at night, neon lights, 8K",
    negative_prompt="blurry, low quality, distorted",
    num_inference_steps=20,
    guidance_scale=5.0,
    height=1024,
    width=1024,
).images[0]

image.save("output.png")
print("Image saved to output.png")
```

More examples in the [examples/](examples/) folder.

---

## Model Variants

| Model ID | Params | Resolution | VRAM | Speed (H100) |
|---|---|---|---|---|
| `Sana_600M_512px` | 0.6B | 512×512 | ~4 GB | <0.5s |
| `Sana_600M_1024px` | 0.6B | 1024×1024 | ~6 GB | ~0.7s |
| `Sana_1600M_1024px` | 1.6B | 1024×1024 | ~10 GB | ~1.0s |
| `Sana_1600M_1024px_BF16` | 1.6B | 1024×1024 | ~8 GB | ~1.0s |
| `Sana_1600M_2Kpx` | 1.6B | 2048×2048 | ~14 GB | ~3s |
| `Sana_1600M_4Kpx` | 1.6B | 4096×4096 | ~20 GB | ~10s |

> All models are available on Hugging Face under the `Efficient-Large-Model` organization.

---

## Detailed Guides

- [Installation & Setup](docs/installation.md)
- [Architecture Deep Dive](docs/architecture.md)
- [Inference Options & Parameters](docs/inference.md)
- [Fine-tuning with LoRA](docs/fine_tuning.md)
- [Running on Low VRAM](docs/low_vram.md)
- [Batch & Async Generation](docs/batch_generation.md)

---

## Examples

| Script | Description |
|---|---|
| [basic_generation.py](examples/basic_generation.py) | Simple single-image generation |
| [advanced_usage.py](examples/advanced_usage.py) | Negative prompts, seeds, schedulers |
| [batch_generation.py](examples/batch_generation.py) | Generate many images efficiently |
| [img2img.py](examples/img2img.py) | Image-to-image with SANA |
| [lora_inference.py](examples/lora_inference.py) | Load and use a LoRA adapter |

---

## Performance Benchmarks

### Generation Speed (1024×1024, 20 steps)

| Hardware | Speed | VRAM Used |
|---|---|---|
| NVIDIA H100 | ~1.0s | 10 GB |
| NVIDIA A100 | ~2.2s | 10 GB |
| RTX 4090 | ~3.5s | 10 GB |
| RTX 3090 | ~6.0s | 10 GB |
| RTX 3080 (10GB) | ~9.0s | 9.5 GB |

### Image Quality (GenEval Benchmark)

| Model | Overall Score | Single Obj. | Two Obj. | Count |
|---|---|---|---|---|
| SANA-1.6B | 0.81 | 0.99 | 0.93 | 0.76 |
| SDXL | 0.55 | 0.98 | 0.74 | 0.39 |
| FLUX.1-dev | 0.66 | 0.99 | 0.74 | 0.58 |

---

## Fine-tuning

SANA supports LoRA fine-tuning with as few as 10–50 images.

```bash
# Install training dependencies
pip install peft bitsandbytes datasets

# Run LoRA fine-tuning
python scripts/train_lora.py \
  --model_id Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers \
  --dataset_dir ./my_images \
  --output_dir ./sana-lora-output \
  --num_train_epochs 100 \
  --learning_rate 1e-4 \
  --rank 16
```

Full guide: [docs/fine_tuning.md](docs/fine_tuning.md)

---

## API Reference

See [docs/api_reference.md](docs/api_reference.md) for full documentation of all pipeline parameters.

**Key parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `prompt` | str | required | Text description of the image |
| `negative_prompt` | str | `""` | Things to exclude from the image |
| `height` | int | 1024 | Output image height in pixels |
| `width` | int | 1024 | Output image width in pixels |
| `num_inference_steps` | int | 20 | Denoising steps (higher = better quality) |
| `guidance_scale` | float | 5.0 | Prompt adherence (4.5–7.5 recommended) |
| `generator` | torch.Generator | None | For reproducible results |

---

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md) for common issues. Quick fixes:

- **CUDA OOM** → Use BF16 model, enable `enable_model_cpu_offload()`
- **Slow generation** → Install `flash-attn`, use `torch.compile()`
- **Poor image quality** → Increase `num_inference_steps` to 28–40, adjust `guidance_scale`

---

## Citation

```bibtex
@article{xie2024sana,
  title={SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers},
  author={Xie, Enze and Chen, Junsong and Chen, Junyu and Cai, Han and Tang, Haotian and Lin, Yujun and Zhang, Zhekai and Li, Muyang and Zhu, Ligeng and Shi, Yao and Han, Song},
  journal={arXiv preprint arXiv:2410.10629},
  year={2024}
}
```

---

*Built and maintained as a community reference guide. Official repo: [NVlabs/SANA](https://github.com/NVlabs/SANA)*
