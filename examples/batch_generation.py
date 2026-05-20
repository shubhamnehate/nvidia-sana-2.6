"""
batch_generation.py — Efficient batch image generation with SANA

Demonstrates:
- Batched prompt generation
- Async generation queue
- Progress tracking
- Saving with metadata

Usage:
    python examples/batch_generation.py --prompts_file prompts.txt --output_dir ./results
    python examples/batch_generation.py --batch_size 4 --n_images 20
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import torch
from diffusers import SanaPipeline
from PIL import Image, PngImagePlugin


DEFAULT_PROMPTS = [
    "A vast coral reef teeming with colorful fish, underwater photography, sunrays piercing the water",
    "A cozy cabin interior with a roaring fireplace, wooden beams, warm amber lighting, photorealistic",
    "An aerial view of rolling lavender fields in Provence, France, golden hour, drone photography",
    "A cyberpunk market street with holographic signs, rain-slicked pavement, neon reflections, cinematic",
    "A close-up portrait of a red fox in a snowy forest, sharp eyes, bokeh background",
    "The interior of a grand library with spiral staircases, thousands of books, Renaissance architecture",
    "A lone lighthouse on rocky cliffs at stormy dusk, crashing waves, dramatic sky",
    "A steampunk airship floating above clouds at sunset, brass gears, Victorian aesthetic",
]


def save_with_metadata(image: Image.Image, path: Path, prompt: str, seed: int, params: dict):
    """Save image with embedded metadata."""
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", prompt)
    meta.add_text("seed", str(seed))
    meta.add_text("params", json.dumps(params))
    meta.add_text("generated_at", datetime.now().isoformat())
    image.save(path, pnginfo=meta)


def generate_batch(
    pipe: SanaPipeline,
    prompts: list[str],
    output_dir: Path,
    batch_size: int = 2,
    height: int = 1024,
    width: int = 1024,
    steps: int = 20,
    guidance_scale: float = 5.0,
    base_seed: int = 0,
    negative_prompt: str = "blurry, low quality, distorted, watermark",
):
    """Generate all prompts in batches."""
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(prompts)
    n_batches = (total + batch_size - 1) // batch_size
    all_images = []
    start_time = time.time()

    print(f"Generating {total} images in {n_batches} batches (batch size: {batch_size})")
    print(f"Output directory: {output_dir}\n")

    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, total)
        batch_prompts = prompts[batch_start:batch_end]
        batch_seeds = list(range(base_seed + batch_start, base_seed + batch_end))

        print(f"Batch {batch_idx + 1}/{n_batches} ({len(batch_prompts)} images)...")

        # Build generators for reproducibility
        generators = [
            torch.Generator("cuda").manual_seed(s) for s in batch_seeds
        ]

        t0 = time.time()
        result = pipe(
            prompt=batch_prompts,
            negative_prompt=[negative_prompt] * len(batch_prompts),
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generators,
        )
        batch_time = time.time() - t0

        for i, (image, seed) in enumerate(zip(result.images, batch_seeds)):
            global_idx = batch_start + i
            fname = output_dir / f"image_{global_idx:04d}_seed{seed}.png"
            save_with_metadata(
                image, fname,
                prompt=batch_prompts[i],
                seed=seed,
                params={"steps": steps, "guidance_scale": guidance_scale,
                        "height": height, "width": width},
            )
            all_images.append(image)
            print(f"  [{global_idx + 1}/{total}] Saved: {fname.name}")

        print(f"  Batch time: {batch_time:.1f}s ({batch_time / len(batch_prompts):.1f}s/image)\n")

    total_time = time.time() - start_time
    print(f"Done! {total} images in {total_time:.1f}s ({total_time / total:.1f}s avg/image)")
    print(f"Images saved to: {output_dir}")
    return all_images


def make_contact_sheet(images: list, output_path: Path, cols: int = 4, thumb_size: int = 256):
    """Create a contact sheet from all generated images."""
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_size, rows * thumb_size), color=(20, 20, 20))
    for i, img in enumerate(images):
        thumb = img.resize((thumb_size, thumb_size), Image.LANCZOS)
        x, y = (i % cols) * thumb_size, (i // cols) * thumb_size
        sheet.paste(thumb, (x, y))
    sheet.save(output_path)
    print(f"Contact sheet saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Batch image generation with SANA")
    parser.add_argument("--prompts_file", type=str, default=None,
                        help="Path to text file with one prompt per line")
    parser.add_argument("--output_dir", type=str, default="./batch_output")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Images per batch (limited by VRAM)")
    parser.add_argument("--n_images", type=int, default=8,
                        help="Number of images if using default prompts")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--model",
                        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers")
    parser.add_argument("--contact_sheet", action="store_true",
                        help="Generate a contact sheet of all images")
    args = parser.parse_args()

    # Load prompts
    if args.prompts_file:
        prompts = Path(args.prompts_file).read_text().strip().splitlines()
        prompts = [p.strip() for p in prompts if p.strip()]
    else:
        prompts = DEFAULT_PROMPTS[:args.n_images]

    # Load pipeline
    print(f"Loading {args.model}...")
    pipe = SanaPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")

    # Generate
    images = generate_batch(
        pipe=pipe,
        prompts=prompts,
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        base_seed=args.base_seed,
    )

    # Optional contact sheet
    if args.contact_sheet and images:
        make_contact_sheet(images, Path(args.output_dir) / "contact_sheet.png")


if __name__ == "__main__":
    main()
