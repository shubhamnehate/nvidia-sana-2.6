# Inference Guide — Parameters & Schedulers

Complete reference for controlling SANA's image generation.

---

## Core Parameters

### `prompt` (str)
The text description of your desired image. SANA uses Gemma-2 as text encoder, so it handles long, descriptive prompts well (up to ~300 tokens).

**Tips:**
- Be specific about style, lighting, composition
- Include quality boosters: `"photorealistic, 8K, detailed, sharp focus"`
- Describe what you want, not what you don't want (use `negative_prompt` for that)

```python
prompt = """
A professional portrait of a young woman in a white lab coat,
soft studio lighting, shallow depth of field, photorealistic,
8K resolution, Canon EOS R5, 85mm lens
"""
```

### `negative_prompt` (str)
What to exclude from the image.

```python
negative_prompt = "blurry, low quality, distorted, watermark, text, ugly, deformed"
```

### `num_inference_steps` (int, default: 20)
Number of denoising steps.

| Steps | Quality | Speed |
|---|---|---|
| 10 | Draft quality | Very fast |
| 20 | Good (recommended) | Fast |
| 28 | High quality | Medium |
| 40 | Best quality | Slow |

### `guidance_scale` (float, default: 5.0)
How strongly to follow the prompt (CFG scale).

| Value | Effect |
|---|---|
| 2.0–3.5 | Loose interpretation, more creative |
| 4.5–6.0 | Balanced (recommended range) |
| 7.0–9.0 | Strict prompt adherence, can cause artifacts |

### `height` / `width` (int, default: 1024)
Output image dimensions. Must be multiples of 32.

```python
# Square
height=1024, width=1024

# Portrait
height=1280, width=768

# Landscape
height=768, width=1280

# High resolution
height=2048, width=2048
```

### `generator` (torch.Generator)
Set a seed for reproducible results:

```python
generator = torch.Generator(device="cuda").manual_seed(42)
image = pipe(prompt, generator=generator).images[0]
```

---

## Complete Example with All Parameters

```python
import torch
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    torch_dtype=torch.bfloat16,
).to("cuda")

image = pipe(
    prompt="A majestic snow leopard on a mountain cliff, golden hour lighting, "
           "National Geographic style, ultra-detailed fur, 8K",
    negative_prompt="blurry, low quality, watermark, cartoon, illustration",
    height=1024,
    width=1024,
    num_inference_steps=28,
    guidance_scale=5.5,
    num_images_per_prompt=1,
    generator=torch.Generator(device="cuda").manual_seed(2024),
).images[0]

image.save("snow_leopard.png")
```

---

## Schedulers

Schedulers control how noise is added and removed during generation.

### Available Schedulers

```python
from diffusers import (
    FlowMatchEulerDiscreteScheduler,   # Default — recommended
    DPMSolverMultistepScheduler,        # Fast, good quality
    EulerAncestralDiscreteScheduler,    # Creative, slightly noisy
    EulerDiscreteScheduler,             # Stable, deterministic
)
```

### Switching Schedulers

```python
from diffusers import SanaPipeline, DPMSolverMultistepScheduler

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers")

# Swap to DPM++ for faster generation (fewer steps needed)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="sde-dpmsolver++"
)

# DPM++ only needs 15 steps for good quality
image = pipe(prompt, num_inference_steps=15).images[0]
```

### Scheduler Comparison (20 steps, 1024×1024)

| Scheduler | Quality | Speed | Best For |
|---|---|---|---|
| FlowMatchEuler | High | Fast | General use (default) |
| DPM-Solver++ | High | Fast | Fewer steps (15) |
| Euler Ancestral | Creative | Fast | Artistic variation |
| Euler | Sharp | Fast | Deterministic |

---

## Memory & Speed Optimizations

### BFloat16 Precision (2× speed, same quality)

```python
pipe = SanaPipeline.from_pretrained("...", torch_dtype=torch.bfloat16)
```

### torch.compile (20-40% speedup, one-time compile cost)

```python
pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")

# First call compiles (slow), subsequent calls are fast
image = pipe(prompt).images[0]  # Slow first time
image = pipe(prompt).images[0]  # Fast after compile
```

### CPU Offloading (for <10GB VRAM)

```python
# Model CPU offload: moves entire model to CPU between uses
pipe.enable_model_cpu_offload()

# Sequential CPU offload: moves layer-by-layer (slower but uses ~3GB VRAM)
pipe.enable_sequential_cpu_offload()
```

### Attention Slicing (reduces peak VRAM ~30%)

```python
pipe.enable_attention_slicing()
```

### Combining Optimizations

```python
import torch
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_600M_1024px_diffusers",  # Smaller model
    torch_dtype=torch.float16,
)
pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()  # For high-res images

image = pipe("a beautiful sunset", height=1024, width=1024).images[0]
```

---

## Batch Generation

Generate multiple images efficiently:

```python
import torch
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    torch_dtype=torch.bfloat16,
).to("cuda")

prompts = [
    "A serene mountain lake at dawn",
    "A bustling Tokyo street at night",
    "An ancient forest with mystical fog",
]

# Generate all at once
images = pipe(
    prompts,
    num_inference_steps=20,
    guidance_scale=5.0,
).images

for i, image in enumerate(images):
    image.save(f"batch_output_{i}.png")
```

---

## Prompt Engineering Tips

### Style Modifiers
```
Photographic: "DSLR photo, f/2.8, golden hour, photorealistic"
Artistic: "oil painting, impasto technique, Monet style"
Digital Art: "digital illustration, concept art, ArtStation"
Cinematic: "movie still, anamorphic lens, cinematic lighting, 35mm film"
```

### Composition
```
"rule of thirds", "centered composition", "bird's eye view",
"low angle shot", "close-up portrait", "wide establishing shot"
```

### Lighting
```
"golden hour lighting", "dramatic chiaroscuro", "soft diffused light",
"neon lights reflecting on wet pavement", "volumetric rays of light"
```

### Quality Boosters (add to any prompt)
```
"8K resolution, ultra-detailed, sharp focus, high quality, masterpiece"
```
