"""
basic_generation.py — Simple SANA 2.6B text-to-image generation

Requirements:
    pip install diffusers transformers accelerate torch sentencepiece

Usage:
    python examples/basic_generation.py
    python examples/basic_generation.py --prompt "A forest at sunset" --output forest.png
"""

import argparse
import torch
from diffusers import SanaPipeline
from pathlib import Path


def load_pipeline(model_id: str, device: str = "cuda") -> SanaPipeline:
    """Load SANA pipeline with sensible defaults."""
    print(f"Loading model: {model_id}")
    pipe = SanaPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )
    pipe.to(device)
    print(f"Model loaded on {device}")
    return pipe


def generate_image(
    pipe: SanaPipeline,
    prompt: str,
    negative_prompt: str = "blurry, low quality, distorted, watermark",
    height: int = 1024,
    width: int = 1024,
    steps: int = 20,
    guidance_scale: float = 5.0,
    seed: int = None,
):
    """Generate a single image from a text prompt."""
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        print(f"Using seed: {seed}")

    print(f"Generating: '{prompt[:80]}...' " if len(prompt) > 80 else f"Generating: '{prompt}'")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    return result.images[0]


def main():
    parser = argparse.ArgumentParser(description="SANA 2.6B image generation")
    parser.add_argument(
        "--prompt",
        default="A breathtaking aurora borealis over a snowy mountain range, "
                "crystal clear night sky, vibrant green and purple hues, "
                "photorealistic, 8K, National Geographic",
        help="Text prompt for image generation",
    )
    parser.add_argument(
        "--negative_prompt",
        default="blurry, low quality, distorted, watermark, text, deformed",
        help="Negative prompt",
    )
    parser.add_argument("--output", default="output.png", help="Output image path")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model",
        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
        help="Hugging Face model ID",
    )
    args = parser.parse_args()

    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: Running on CPU will be very slow. A CUDA GPU is recommended.")

    # Load and run
    pipe = load_pipeline(args.model, device)
    image = generate_image(
        pipe,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(f"Image saved to: {output_path} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
