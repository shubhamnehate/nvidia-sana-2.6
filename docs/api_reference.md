# API Reference

Complete reference for the `SanaPipeline` and related classes.

---

## SanaPipeline

### `SanaPipeline.from_pretrained()`

```python
SanaPipeline.from_pretrained(
    pretrained_model_name_or_path: str,
    torch_dtype: torch.dtype = torch.float32,
    variant: str = None,
    use_safetensors: bool = True,
    cache_dir: str = None,
    device_map: str = None,
)
```

| Parameter | Type | Description |
|---|---|---|
| `pretrained_model_name_or_path` | str | HF repo ID or local path |
| `torch_dtype` | torch.dtype | `torch.bfloat16` recommended |
| `variant` | str | e.g., `"fp16"` for fp16 variant |
| `use_safetensors` | bool | Use `.safetensors` format |
| `cache_dir` | str | Override HF cache directory |

---

### `SanaPipeline.__call__()` — Generation

```python
pipe(
    prompt: Union[str, List[str]],
    negative_prompt: Union[str, List[str]] = None,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 20,
    guidance_scale: float = 5.0,
    num_images_per_prompt: int = 1,
    eta: float = 0.0,
    generator: Union[torch.Generator, List[torch.Generator]] = None,
    latents: torch.Tensor = None,
    prompt_embeds: torch.Tensor = None,
    negative_prompt_embeds: torch.Tensor = None,
    output_type: str = "pil",
    return_dict: bool = True,
    cross_attention_kwargs: dict = None,
    callback: Callable = None,
    callback_steps: int = 1,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `prompt` | str or List[str] | required | Generation prompt(s) |
| `negative_prompt` | str or List[str] | None | What to exclude |
| `height` | int | 1024 | Image height (multiple of 32) |
| `width` | int | 1024 | Image width (multiple of 32) |
| `num_inference_steps` | int | 20 | Denoising steps |
| `guidance_scale` | float | 5.0 | Prompt strength (CFG) |
| `num_images_per_prompt` | int | 1 | Images per prompt |
| `generator` | Generator | None | Seed for reproducibility |
| `latents` | Tensor | None | Pre-computed noise latents |
| `output_type` | str | "pil" | `"pil"` or `"latent"` |
| `return_dict` | bool | True | Return StableDiffusionPipelineOutput |
| `cross_attention_kwargs` | dict | None | Passed to attention layers (e.g., `{"scale": 0.8}` for LoRA) |
| `callback` | Callable | None | Called every `callback_steps` steps |

#### Returns

`StableDiffusionPipelineOutput`:
- `.images` — List of `PIL.Image.Image` objects
- `.nsfw_content_detected` — List of bool (if safety checker enabled)

---

### Memory Optimization Methods

```python
# Move model components to CPU when not in use
pipe.enable_model_cpu_offload()

# More aggressive: move layer-by-layer
pipe.enable_sequential_cpu_offload()

# Slice attention computation (less VRAM, slightly slower)
pipe.enable_attention_slicing(slice_size: Union[str, int] = "auto")
pipe.disable_attention_slicing()

# VAE optimizations (for high-resolution images)
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()

# xFormers memory-efficient attention
pipe.enable_xformers_memory_efficient_attention()
pipe.disable_xformers_memory_efficient_attention()
```

---

### LoRA Methods

```python
# Load LoRA weights
pipe.load_lora_weights(
    pretrained_model_name_or_path_or_dict: Union[str, dict],
    adapter_name: str = None,
)

# Unload LoRA weights
pipe.unload_lora_weights()

# Fuse LoRA into base model (permanent, faster inference)
pipe.fuse_lora(lora_scale: float = 1.0)

# Unfuse (undo fuse)
pipe.unfuse_lora()
```

---

## SanaTransformer2DModel

The core denoising network.

```python
from diffusers.models import SanaTransformer2DModel

transformer = SanaTransformer2DModel.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    subfolder="transformer",
    torch_dtype=torch.bfloat16,
)
```

### Key Config Properties

```python
transformer.config.in_channels          # Latent channels (32 for DC-AE)
transformer.config.num_attention_heads   # Attention heads
transformer.config.attention_head_dim    # Head dimension
transformer.config.num_layers            # Number of transformer blocks
transformer.config.cross_attention_dim   # Text embedding dimension
```

---

## AutoencoderDC (DC-AE)

SANA's 32× compression autoencoder.

```python
from diffusers.models import AutoencoderDC

vae = AutoencoderDC.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    subfolder="vae",
    torch_dtype=torch.bfloat16,
)

# Encode image to latent
latent = vae.encode(pixel_values).latent_dist.sample()
latent = latent * vae.config.scaling_factor

# Decode latent to image
image = vae.decode(latent / vae.config.scaling_factor).sample
```

### Key Properties

| Property | Value |
|---|---|
| `vae.config.scaling_factor` | ~0.41 |
| Spatial compression | 32× |
| Latent channels | 32 |
| Input channels | 3 (RGB) |

---

## Schedulers

### FlowMatchEulerDiscreteScheduler (Default)

```python
from diffusers import FlowMatchEulerDiscreteScheduler

scheduler = FlowMatchEulerDiscreteScheduler(
    num_train_timesteps=1000,
    shift=1.0,          # Noise schedule shift
    use_dynamic_shifting=True,  # Adaptive shifting for different resolutions
)
```

### DPMSolverMultistepScheduler

```python
from diffusers import DPMSolverMultistepScheduler

scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    algorithm_type="sde-dpmsolver++",
    use_karras_sigmas=True,
    solver_order=2,
)
# Enables good quality with only 15 steps
```

---

## Utility: `encode_prompt()`

Manually encode a prompt to embeddings:

```python
prompt_embeds, prompt_attention_mask = pipe.encode_prompt(
    prompt="A beautiful sunset",
    device="cuda",
    num_images_per_prompt=1,
    do_classifier_free_guidance=True,
    negative_prompt="blurry",
)
```

Returns:
- `prompt_embeds` — shape `[batch * 2, seq_len, hidden_dim]` (includes negative)
- `prompt_attention_mask` — shape `[batch * 2, seq_len]`

These can be cached and reused across multiple generations with the same prompt to save time.

---

## Pipeline Output Types

### Get PIL images (default)

```python
result = pipe(prompt, output_type="pil")
images = result.images  # List[PIL.Image.Image]
```

### Get latents (for chaining pipelines)

```python
result = pipe(prompt, output_type="latent")
latents = result.images  # torch.Tensor, shape [B, C, H, W]

# Decode manually
images = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
```

### Get numpy arrays

```python
result = pipe(prompt, output_type="np")
array = result.images  # np.ndarray, shape [B, H, W, C], float32, range [0, 1]
```
