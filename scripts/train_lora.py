"""
train_lora.py — Full LoRA fine-tuning script for SANA

Usage:
    python scripts/train_lora.py \
        --model_id Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers \
        --dataset_dir ./my_images \
        --output_dir ./sana-lora-output \
        --num_train_epochs 100 \
        --learning_rate 1e-4 \
        --rank 16

Requirements:
    pip install peft bitsandbytes accelerate diffusers transformers
"""

import argparse
import os
import glob
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm

from diffusers import SanaPipeline
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup


class ImageCaptionDataset(Dataset):
    def __init__(self, data_dir: str, resolution: int = 1024):
        self.resolution = resolution
        image_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
        self.image_paths = []
        for ext in image_exts:
            self.image_paths.extend(glob.glob(os.path.join(data_dir, "images", ext)))
        self.image_paths = sorted(self.image_paths)

        if not self.image_paths:
            # Also support flat directory structure
            for ext in image_exts:
                self.image_paths.extend(glob.glob(os.path.join(data_dir, ext)))
            self.image_paths = sorted(self.image_paths)

        self.caption_dir = os.path.join(data_dir, "captions")
        print(f"Dataset: {len(self.image_paths)} images found")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        stem = Path(img_path).stem

        # Load and resize image
        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.resolution, self.resolution), Image.LANCZOS)

        # Load caption (fall back to filename if no caption file)
        caption_path = os.path.join(self.caption_dir, f"{stem}.txt")
        if os.path.exists(caption_path):
            with open(caption_path) as f:
                caption = f.read().strip()
        else:
            caption = stem.replace("_", " ").replace("-", " ")

        return {"image": image, "caption": caption, "path": img_path}


def train(args):
    print("=" * 60)
    print("SANA LoRA Fine-tuning")
    print("=" * 60)
    print(f"Model: {args.model_id}")
    print(f"Dataset: {args.dataset_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Epochs: {args.num_train_epochs}")
    print(f"LR: {args.learning_rate}")
    print(f"LoRA rank: {args.rank}")
    print()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load pipeline ──
    print("Loading pipeline...")
    pipe = SanaPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    pipe = pipe.to(device)

    # Freeze everything except LoRA layers
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    # ── Apply LoRA ──
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        bias="none",
    )
    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.print_trainable_parameters()

    # ── Dataset ──
    dataset = ImageCaptionDataset(args.dataset_dir, resolution=args.resolution)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, pipe.transformer.parameters()),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    total_steps = len(dataloader) * args.num_train_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(100, total_steps // 10),
        num_training_steps=total_steps,
    )

    # ── Training loop ──
    print(f"\nStarting training ({total_steps} total steps)...\n")
    pipe.transformer.train()
    global_step = 0
    start_time = time.time()

    for epoch in range(args.num_train_epochs):
        epoch_loss = 0.0
        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.num_train_epochs}")):
            captions = batch["caption"]

            # Preprocess images to tensors
            pixel_values = torch.stack([
                torch.tensor(list(img.getdata()), dtype=torch.float32)
                     .reshape(args.resolution, args.resolution, 3)
                     .permute(2, 0, 1) / 127.5 - 1.0
                for img in batch["image"]
            ]).to(device, dtype=torch.bfloat16)

            with torch.no_grad():
                # Encode to latents
                latents = pipe.vae.encode(pixel_values).latent_dist.sample()
                latents = latents * pipe.vae.config.scaling_factor

                # Add noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, pipe.scheduler.config.num_train_timesteps,
                    (bsz,), device=device
                ).long()
                noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

                # Encode text
                text_embeds, text_mask = pipe.encode_prompt(captions)

            # Forward pass
            noise_pred = pipe.transformer(
                noisy_latents,
                timestep=timesteps,
                encoder_hidden_states=text_embeds,
                encoder_attention_mask=text_mask,
            ).sample

            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.transformer.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % args.log_steps == 0:
                elapsed = time.time() - start_time
                steps_per_sec = global_step / elapsed
                print(f"  Step {global_step}/{total_steps} | "
                      f"Loss: {loss.item():.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                      f"{steps_per_sec:.1f} steps/s")

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} complete | Avg Loss: {avg_loss:.4f}")

        # Save checkpoint
        if (epoch + 1) % args.save_epochs == 0:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch+1}")
            pipe.transformer.save_pretrained(ckpt_dir)
            print(f"  Checkpoint saved: {ckpt_dir}")

    # ── Save final weights ──
    pipe.transformer.save_pretrained(args.output_dir)
    print(f"\nFinal LoRA weights saved to: {args.output_dir}")
    print(f"Total training time: {(time.time() - start_time) / 60:.1f} minutes")

    # ── Quick test generation ──
    if args.test_prompt:
        print(f"\nTest generation: '{args.test_prompt}'")
        pipe.transformer.eval()
        with torch.no_grad():
            image = pipe(args.test_prompt, num_inference_steps=20).images[0]
            test_path = os.path.join(args.output_dir, "test_output.png")
            image.save(test_path)
            print(f"Test image saved: {test_path}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SANA with LoRA")
    parser.add_argument("--model_id",
                        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16,
                        help="LoRA rank (8, 16, 32, 64)")
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--save_epochs", type=int, default=10)
    parser.add_argument("--test_prompt", type=str, default=None,
                        help="Prompt for test generation after training")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
