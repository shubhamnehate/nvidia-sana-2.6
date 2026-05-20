"""
lora_inference.py — Load and use LoRA weights with SANA

Usage:
    # With a local LoRA
    python examples/lora_inference.py --lora_path ./my-lora --prompt "[mystyle] a sunset"

    # With a Hugging Face LoRA
    python examples/lora_inference.py --lora_path username/my-sana-lora --prompt "[trigger] ..."

    # Test multiple LoRA strengths
    python examples/lora_inference.py --lora_path ./my-lora --test_scales
"""

import argparse
import torch
from diffusers import SanaPipeline
from pathlib import Path
from PIL import Image


def load_with_lora(model_id: str, lora_path: str, lora_scale: float = 0.8):
    """Load SANA with a LoRA adapter."""
    pipe = SanaPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
    pipe.load_lora_weights(lora_path)
    print(f"Loaded LoRA from: {lora_path} (scale={lora_scale})")
    return pipe, lora_scale


def generate(pipe, prompt, lora_scale=0.8, **kwargs):
    return pipe(
        prompt=prompt,
        cross_attention_kwargs={"scale": lora_scale},
        **kwargs,
    ).images[0]


def test_lora_scales(pipe, prompt, output_dir: Path):
    """Generate images at different LoRA strengths for comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scales = [0.0, 0.25, 0.5, 0.75, 1.0]
    images = []

    for scale in scales:
        gen = torch.Generator("cuda").manual_seed(42)
        img = generate(
            pipe, prompt,
            lora_scale=scale,
            num_inference_steps=20,
            guidance_scale=5.0,
            generator=gen,
        )
        img.save(output_dir / f"lora_scale_{scale:.2f}.png")
        images.append(img)
        print(f"  Scale {scale:.2f} → saved")

    # Make comparison grid
    w, h = images[0].size
    grid = Image.new("RGB", (len(images) * w, h))
    for i, img in enumerate(images):
        grid.paste(img, (i * w, 0))
    grid.save(output_dir / "lora_scale_comparison.png")
    print(f"\nScale comparison grid saved: {output_dir}/lora_scale_comparison.png")
    print("Scales (left to right): " + ", ".join(str(s) for s in scales))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", required=True,
                        help="Path to LoRA weights folder or Hugging Face repo ID")
    parser.add_argument("--prompt", default="[mystyle] a beautiful landscape at golden hour")
    parser.add_argument("--negative_prompt",
                        default="blurry, low quality, watermark")
    parser.add_argument("--output", default="lora_output.png")
    parser.add_argument("--lora_scale", type=float, default=0.8,
                        help="LoRA influence strength (0.0 = no effect, 1.0 = full effect)")
    parser.add_argument("--test_scales", action="store_true",
                        help="Generate at multiple scales for comparison")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model",
                        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers")
    args = parser.parse_args()

    pipe, lora_scale = load_with_lora(args.model, args.lora_path, args.lora_scale)

    if args.test_scales:
        test_lora_scales(pipe, args.prompt, Path("./lora_scale_test"))
    else:
        gen = torch.Generator("cuda").manual_seed(args.seed)
        image = generate(
            pipe,
            prompt=args.prompt,
            lora_scale=lora_scale,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=gen,
        )
        image.save(args.output)
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
