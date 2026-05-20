# Troubleshooting Guide

Common issues and how to fix them.

---

## CUDA Out of Memory (OOM)

**Symptoms:** `torch.cuda.OutOfMemoryError: CUDA out of memory`

**Solutions (try in order):**

```python
# 1. Use BFloat16 precision
pipe = SanaPipeline.from_pretrained("...", torch_dtype=torch.bfloat16)

# 2. Use the smaller 600M model
pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers")

# 3. Enable CPU offloading (slowest but uses least VRAM)
pipe.enable_model_cpu_offload()

# 4. Enable attention slicing
pipe.enable_attention_slicing()

# 5. Enable VAE slicing and tiling
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()

# 6. Clear GPU cache between calls
torch.cuda.empty_cache()
```

---

## Slow Generation

**Symptoms:** Generation takes >30 seconds for a 1024×1024 image

**Solutions:**

```python
# 1. Ensure you're using CUDA
print(torch.cuda.is_available())  # Must be True
pipe.to("cuda")

# 2. Use BF16
pipe = SanaPipeline.from_pretrained("...", torch_dtype=torch.bfloat16)

# 3. Install Flash Attention
# pip install flash-attn --no-build-isolation

# 4. Use torch.compile (one-time compile cost, ~30% speedup)
pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")

# 5. Reduce inference steps
image = pipe(prompt, num_inference_steps=15).images[0]  # Faster, slightly lower quality
```

---

## Poor Image Quality

**Symptoms:** Images are blurry, artifacts, or don't match the prompt

**Solutions:**

```python
# 1. Increase inference steps
image = pipe(prompt, num_inference_steps=28).images[0]

# 2. Adjust guidance scale (try 4.5-6.5)
image = pipe(prompt, guidance_scale=5.5).images[0]

# 3. Add quality terms to your prompt
prompt = "your prompt, photorealistic, 8K, detailed, sharp focus, high quality"

# 4. Add strong negative prompt
negative = "blurry, low quality, distorted, deformed, ugly, watermark, text, artifacts"

# 5. Try different seeds
for seed in [0, 42, 123, 999]:
    gen = torch.Generator("cuda").manual_seed(seed)
    image = pipe(prompt, generator=gen).images[0]
    image.save(f"seed_{seed}.png")
```

---

## `ImportError: cannot import name 'SanaPipeline'`

Your diffusers is outdated. SANA requires diffusers ≥ 0.31.0:

```bash
pip install --upgrade diffusers
python -c "from diffusers import SanaPipeline; print('OK')"
```

---

## Model Download Fails / Slow

```bash
# Use a different HuggingFace endpoint
export HF_ENDPOINT=https://huggingface.co

# Set a custom cache directory on a larger drive
export HF_HOME=/path/to/large/disk/.huggingface

# Resume interrupted downloads (huggingface-hub handles this automatically)
# Just re-run the same from_pretrained call

# Check disk space
df -h
```

---

## `RuntimeError: Expected all tensors to be on the same device`

```python
# Always call .to("cuda") AFTER from_pretrained
pipe = SanaPipeline.from_pretrained("...", torch_dtype=torch.bfloat16)
pipe.to("cuda")  # NOT before from_pretrained

# If using enable_model_cpu_offload(), do NOT call pipe.to("cuda")
# These are mutually exclusive:
pipe.enable_model_cpu_offload()  # This handles device placement automatically
```

---

## Gemma-2 / Tokenizer Warnings

**Symptoms:** `UserWarning: ... sentencepiece` or protobuf warnings

```bash
pip install --upgrade sentencepiece protobuf
```

These are warnings only and usually don't affect generation.

---

## LoRA Weights Not Loading

```python
# Check that the lora directory has the right structure:
# my-lora/
#   adapter_config.json
#   adapter_model.safetensors

import os
files = os.listdir("./my-lora")
print(files)  # Should show adapter_config.json and adapter_model.safetensors

# Make sure lora was saved with peft
from peft import PeftModel
# pipe.transformer = PeftModel.from_pretrained(pipe.transformer, "./my-lora")
```

---

## Windows-Specific Issues

### Long path errors
Enable long paths in Windows:
```
Settings → System → Developer Mode → Enable long paths
```

### Flash Attention on Windows
Flash Attention has limited Windows support. Use xformers instead:
```bash
pip install xformers
```
```python
pipe.enable_xformers_memory_efficient_attention()
```

---

## Getting Help

- Official SANA repo issues: https://github.com/NVlabs/SANA/issues
- Diffusers issues: https://github.com/huggingface/diffusers/issues
- HuggingFace forums: https://discuss.huggingface.co
