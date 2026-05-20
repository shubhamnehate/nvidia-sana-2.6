# SANA Architecture Deep Dive

Understanding how SANA achieves both high quality and high speed.

---

## High-Level Architecture

SANA is a **latent diffusion model** built on three key innovations:

```
┌─────────────────────────────────────────────────────────────┐
│                        SANA Pipeline                        │
│                                                             │
│  Text ──► [Gemma-2 Encoder] ──► Text Embeddings            │
│                                        │                    │
│  Noise ──► [DC-AE Encoder]  ──► Latent (32x compressed)   │
│                  │                     │                    │
│                  └──────► [Linear DiT] ◄┘                   │
│                                │                            │
│                         Denoised Latent                     │
│                                │                            │
│                         [DC-AE Decoder]                     │
│                                │                            │
│                           Final Image                       │
└─────────────────────────────────────────────────────────────┘
```

---

## Component 1: Deep Compression AutoEncoder (DC-AE)

### What it does
DC-AE compresses the input image into a latent representation — but at **32× spatial compression** instead of the standard 8× used by Stable Diffusion.

### Why it matters
At 1024×1024 resolution:
- Standard AE (8×): latent size = **128×128×4** = 65,536 tokens
- DC-AE (32×): latent size = **32×32×32** = 32,768 tokens → **4× fewer tokens**

Fewer tokens = faster attention, less memory, faster decoding.

### Architecture
```
Input Image (H×W×3)
      │
   [Encoder]
   ┌─────────────────────────────────┐
   │  Conv2D → ResBlock → Downsample │  ×5 stages (total 32× downsampling)
   │  Each stage: spatial /2, channels ×2             │
   └─────────────────────────────────┘
      │
  Latent (H/32 × W/32 × 32)

   [Decoder] (inverse)
      │
  Output Image (H×W×3)
```

### Key Difference from VAE
Standard VAEs have a **bottleneck** — DC-AE uses **residual connections throughout** the decoder, allowing lossless reconstruction even at 32× compression.

---

## Component 2: Linear DiT (Diffusion Transformer)

### Standard DiT vs Linear DiT

**Standard DiT** uses full quadratic self-attention:
- Complexity: O(n²) where n = sequence length (tokens)
- For 32×32 latents: n = 1024 tokens
- Works well but slows down at high resolutions

**SANA's Linear DiT** replaces quadratic attention with **linear attention**:
- Complexity: O(n) — linear in sequence length
- Enables fast generation at 2K and 4K resolution
- No quality loss at standard resolutions

### Linear Attention Mechanism

Standard attention:
```
Attention(Q, K, V) = softmax(QKᵀ / √d) · V     # O(n²)
```

SANA's linear attention (using kernel trick):
```
LinearAttention(Q, K, V) = φ(Q) · (φ(K)ᵀ · V)  # O(n)
```
Where φ is a feature map (e.g., ELU + 1) that approximates softmax.

### DiT Block Structure

Each DiT block processes (latent tokens + timestep conditioning + text conditioning):

```python
class LinearDiTBlock:
    def forward(self, x, t_emb, text_emb):
        # 1. Adaptive LayerNorm (timestep conditioning)
        x = AdaLN(x, t_emb)

        # 2. Linear Self-Attention (spatial understanding)
        x = x + LinearSelfAttention(x)

        # 3. Cross-Attention (text alignment)
        x = x + CrossAttention(x, text_emb)

        # 4. Feed-Forward with Gated Linear Unit
        x = x + GLU_FFN(x)

        return x
```

### Timestep Conditioning: AdaLN-Single

Instead of standard AdaLN (which has separate parameters per block), SANA uses **AdaLN-Single** — a single shared MLP maps the timestep embedding to scale/shift parameters used across all blocks. This reduces parameter count by ~30% with minimal quality impact.

### Network Depth and Width

| Model | Blocks | Hidden Dim | Attention Heads | Params |
|---|---|---|---|---|
| SANA-0.6B | 20 | 1152 | 16 | 600M |
| SANA-1.6B | 28 | 2240 | 20 | 1600M |

---

## Component 3: Text Encoder — Gemma-2-2B

SANA uses **Gemma-2-2B** (Google's efficient LLM) as the text encoder instead of the CLIP or T5 encoders used in most diffusion models.

### Why Gemma-2?
- **Richer representations** — LLMs understand complex prompts, relationships, and scene descriptions better than CLIP
- **Long context** — handles prompts up to 300 tokens (vs. 77 for CLIP)
- **Instruction following** — better at attributes, spatial relationships, counting

### How Text Conditioning Works

```python
# Encode prompt
text_tokens = tokenizer(prompt, max_length=300, return_tensors="pt")
text_embeds = gemma_model(**text_tokens).last_hidden_state  # [B, seq_len, 2048]

# Project to DiT dimension
text_cond = linear_proj(text_embeds)  # [B, seq_len, hidden_dim]

# Used in cross-attention of each DiT block
```

---

## Training Details

| Aspect | Detail |
|---|---|
| Training data | ~600M image-text pairs (internal + public) |
| Captioning | Re-captioned with VLM for richer descriptions |
| Training stages | 3 stages: low-res pretraining → high-res fine-tuning → RLHF alignment |
| Optimizer | AdamW, cosine LR schedule |
| Loss | Flow matching (continuous-time diffusion) |
| Noise schedule | logit-normal (better for flow matching) |

### Flow Matching vs DDPM

SANA uses **flow matching** instead of the classic DDPM denoising objective:
- Learns to predict the **velocity** (direction from noise → data) rather than the noise
- Supports fewer sampling steps (20 steps vs. 50+ for DDPM)
- Straighter sampling trajectories = faster convergence

```
DDPM:     x_noisy = √α·x_clean + √(1-α)·ε     predict: ε
FlowMatch: x_t = (1-t)·x_clean + t·ε           predict: (x_clean - ε)
```

---

## Inference Pipeline (Step by Step)

```
1. Encode prompt:
   "A futuristic city at night" → Gemma-2 → text_embeds [1, N, 2048]

2. Initialize noise:
   latent = torch.randn(1, 32, 32, 32)  # for 1024×1024 output

3. Denoising loop (20 steps, t = 1.0 → 0.0):
   for t in scheduler.timesteps:
       velocity = linear_dit(latent, t, text_embeds)
       latent = scheduler.step(velocity, t, latent).prev_sample

4. Decode latent:
   image = dc_ae.decode(latent)  # [1, 3, 1024, 1024]

5. Post-process:
   image = (image / 2 + 0.5).clamp(0, 1)
   image = to_pil_image(image)
```

---

## Comparison with Other Architectures

| Model | Architecture | Attention | Compression | Speed |
|---|---|---|---|---|
| SD 1.5 | UNet | Quadratic | 8× | Slow |
| SDXL | UNet | Quadratic | 8× | Slow |
| FLUX.1 | MMDiT | Quadratic | 8× | Medium |
| **SANA** | **Linear DiT** | **Linear** | **32×** | **Fast** |

The combination of **linear attention** + **32× compression** is what makes SANA significantly faster than FLUX.1 at the same resolution.
