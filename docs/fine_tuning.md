# Fine-tuning SANA with LoRA

This guide covers how to fine-tune SANA on your own images using LoRA (Low-Rank Adaptation).

---

## Overview

**LoRA** injects small trainable matrices into the attention layers of the model. Instead of updating all 1.6B parameters, you only train ~10–50M LoRA parameters, making fine-tuning:
- **Fast** — hours instead of days
- **VRAM-efficient** — fits on 16GB GPU
- **Non-destructive** — base model is unchanged; LoRA weights are a separate file

### What you can achieve
- Custom artistic styles (anime, oil painting, pixel art)
- Specific subject/character identity
- Domain-specific content (product photos, architectural renders)
- Consistent visual aesthetics

---

## Requirements

```bash
pip install peft bitsandbytes datasets wandb
pip install -e "git+https://github.com/NVlabs/SANA.git#egg=sana[training]"
```

---

## Dataset Preparation

### Folder Structure

```
my_dataset/
├── images/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
└── captions/
    ├── image_001.txt    # "A [style] portrait of a woman, dramatic lighting"
    ├── image_002.txt
    └── ...
```

### Caption Guidelines

Good captions are critical. Use a trigger word (e.g., `[mystyle]`) to activate the style:

```
[mystyle] a portrait of a woman with golden hair, studio lighting
[mystyle] a landscape with vibrant colors and thick brushstrokes
[mystyle] a cat sitting on a windowsill, impressionist style
```

### Auto-captioning with BLIP-2

```python
# scripts/auto_caption.py
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import torch, os, glob

processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16
).to("cuda")

trigger = "[mystyle]"
image_dir = "./my_dataset/images"
caption_dir = "./my_dataset/captions"
os.makedirs(caption_dir, exist_ok=True)

for img_path in glob.glob(f"{image_dir}/*.jpg"):
    image = Image.open(img_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to("cuda", torch.float16)
    ids = model.generate(**inputs, max_new_tokens=100)
    caption = processor.decode(ids[0], skip_special_tokens=True)
    caption = f"{trigger} {caption}"

    stem = os.path.splitext(os.path.basename(img_path))[0]
    with open(f"{caption_dir}/{stem}.txt", "w") as f:
        f.write(caption)
    print(f"Captioned: {stem}")
```

---

## Training Configuration

Create `configs/lora_config.yaml`:

```yaml
# Model settings
model_id: "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers"
output_dir: "./sana-lora-output"

# Dataset
train_data_dir: "./my_dataset"
resolution: 1024
center_crop: true
random_flip: true

# LoRA settings
lora_rank: 16            # Higher = more capacity, more VRAM (8, 16, 32, 64)
lora_alpha: 32           # Scaling factor (usually 2× rank)
lora_dropout: 0.05
target_modules:          # Which layers to adapt
  - "to_q"
  - "to_k"
  - "to_v"
  - "to_out.0"

# Training hyperparameters
num_train_epochs: 100
train_batch_size: 1
gradient_accumulation_steps: 4    # Effective batch size = 4
learning_rate: 1.0e-4
lr_scheduler: "cosine"
lr_warmup_steps: 100

# Optimization
mixed_precision: "bf16"
gradient_checkpointing: true      # Reduces VRAM at cost of speed
use_8bit_adam: true               # Requires bitsandbytes

# Logging
report_to: "wandb"                # Or "tensorboard"
logging_steps: 10
validation_prompt: "[mystyle] a beautiful landscape"
validation_steps: 50
save_steps: 100
```

---

## Training Script

```python
# scripts/train_lora.py
import argparse
import torch
from diffusers import SanaPipeline
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os, glob

class ImageCaptionDataset(Dataset):
    def __init__(self, data_dir, resolution=1024):
        self.image_paths = sorted(glob.glob(f"{data_dir}/images/*.jpg") +
                                   glob.glob(f"{data_dir}/images/*.png"))
        self.caption_dir = f"{data_dir}/captions"
        self.resolution = resolution

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        caption_path = f"{self.caption_dir}/{stem}.txt"

        image = Image.open(img_path).convert("RGB").resize(
            (self.resolution, self.resolution)
        )
        with open(caption_path) as f:
            caption = f.read().strip()

        return {"image": image, "caption": caption}


def train(config_path: str):
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Load pipeline
    pipe = SanaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.bfloat16)

    # Apply LoRA to transformer
    lora_config = LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
    )
    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.print_trainable_parameters()

    # Dataset and dataloader
    dataset = ImageCaptionDataset(cfg["train_data_dir"], cfg["resolution"])
    dataloader = DataLoader(dataset, batch_size=cfg["train_batch_size"], shuffle=True)

    # Optimizer
    optimizer = torch.optim.AdamW(
        pipe.transformer.parameters(),
        lr=cfg["learning_rate"],
    )

    # Training loop
    pipe.transformer.train()
    pipe.to("cuda")

    for epoch in range(cfg["num_train_epochs"]):
        for step, batch in enumerate(dataloader):
            # Encode images to latents
            with torch.no_grad():
                latents = pipe.vae.encode(
                    pipe.image_processor.preprocess(batch["image"]).to("cuda", dtype=torch.bfloat16)
                ).latent_dist.sample()
                latents = latents * pipe.vae.config.scaling_factor

            # Add noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device="cuda")
            noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

            # Encode text
            with torch.no_grad():
                text_embeds, text_mask = pipe.encode_prompt(batch["caption"])

            # Forward pass
            noise_pred = pipe.transformer(
                noisy_latents, timestep=timesteps,
                encoder_hidden_states=text_embeds,
                encoder_attention_mask=text_mask,
            ).sample

            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0:
                print(f"Epoch {epoch}, Step {step}, Loss: {loss.item():.4f}")

        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            pipe.transformer.save_pretrained(f"{cfg['output_dir']}/epoch_{epoch+1}")

    # Save final LoRA weights
    os.makedirs(cfg["output_dir"], exist_ok=True)
    pipe.transformer.save_pretrained(cfg["output_dir"])
    print(f"LoRA weights saved to {cfg['output_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lora_config.yaml")
    args = parser.parse_args()
    train(args.config)
```

Run training:
```bash
python scripts/train_lora.py --config configs/lora_config.yaml
```

---

## Using Your LoRA

```python
import torch
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    torch_dtype=torch.bfloat16,
).to("cuda")

# Load LoRA weights
pipe.load_lora_weights("./sana-lora-output")

# Use the trigger word
image = pipe(
    prompt="[mystyle] a majestic mountain at sunset",
    num_inference_steps=20,
    guidance_scale=5.0,
    cross_attention_kwargs={"scale": 0.8},  # LoRA strength (0.0-1.0)
).images[0]

image.save("lora_output.png")
```

### Adjusting LoRA Strength

```python
# Subtle style influence
cross_attention_kwargs={"scale": 0.4}

# Full style application
cross_attention_kwargs={"scale": 1.0}
```

---

## Training Tips

### Dataset
- **Minimum**: 10 images (for strong style)
- **Recommended**: 50–200 images (for nuanced style)
- **Quality > Quantity**: 20 high-quality images beat 200 mediocre ones
- Ensure consistent style/subject across all images

### Hyperparameters
- **Learning rate**: Start with `1e-4`, lower to `5e-5` if outputs are noisy
- **LoRA rank**: `r=16` is a good default; increase to `32` for complex styles
- **Steps**: Aim for ~500–2000 total gradient steps
- Watch for **overfitting**: if validation images look exactly like training images, reduce epochs

### Signs of Good Training
- Validation images show the target style
- Loss decreases steadily then plateaus
- Generated images still respond to different prompts

### Signs of Overfitting
- Validation images look like copies of training data
- Loss is near-zero
- Model ignores text prompt

**Fix**: Reduce epochs, increase LoRA dropout, or add more diverse training images.

---

## Sharing LoRA Weights

```bash
# Push to Hugging Face Hub
pip install huggingface-hub
huggingface-cli login

from huggingface_hub import upload_folder
upload_folder(
    folder_path="./sana-lora-output",
    repo_id="your-username/sana-mystyle-lora",
    repo_type="model",
)
```
