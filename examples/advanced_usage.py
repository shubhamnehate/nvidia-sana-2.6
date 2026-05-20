"""
advanced_usage.py — Advanced SANA generation techniques

Demonstrates:
- Seed-based reproducibility
- Prompt weighting
- Multiple resolutions
- Scheduler swapping
- torch.compile for speed
- Image grids

Requirements:
    pip install diffusers transformers accelerate torch sentencepiece

Usage:
    python examples/advanced_usage.py --demo all
    python examples/advanced_usage.py --demo scheduler
    python examples/advanced_usage.py --demo grid
"""

import argparse
import torch
from diffusers import (
    SanaPipeline,
    FlowMatchEulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
)
from PIL import Image
import time


def make_grid(images: list, cols: int = 2) -> Image.Image:
    """Arrange images into a grid."""
    rows = (len(images) + cols - 1) // cols
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, img in enumerate(images):
        grid.paste(img, ((i % cols) * w, (i // cols) * h))
    return grid


# ─────────────────────────────────────────────────────────
# Demo 1: Reproducible generation with seeds
# ─────────────────────────────────────────────────────────
def demo_seeds(pipe: SanaPipeline):
    print("\n=== Demo: Seed-based Reproducibility ===")
    prompt = "A majestic golden retriever in a field of sunflowers, warm summer light"

    images = []
    for seed in [0, 42, 100, 999]:
        gen = torch.Generator("cuda").manual_seed(seed)
        img = pipe(
            prompt,
            num_inference_steps=20,
            guidance_scale=5.0,
            generator=gen,
        ).images[0]
        images.append(img)
        print(f"  Seed {seed}: generated")

    grid = make_grid(images, cols=2)
    grid.save("output_seeds_grid.png")
    print("Saved: output_seeds_grid.png")


# ─────────────────────────────────────────────────────────
# Demo 2: Guidance scale comparison
# ─────────────────────────────────────────────────────────
def demo_guidance(pipe: SanaPipeline):
    print("\n=== Demo: Guidance Scale Comparison ===")
    prompt = "A futuristic spaceship interior, cinematic lighting, detailed, sci-fi"
    seed = 42

    images = []
    for cfg in [2.0, 4.0, 6.0, 8.0]:
        gen = torch.Generator("cuda").manual_seed(seed)
        img = pipe(
            prompt,
            guidance_scale=cfg,
            num_inference_steps=20,
            generator=gen,
        ).images[0]
        images.append(img)
        print(f"  CFG {cfg}: generated")

    grid = make_grid(images, cols=2)
    grid.save("output_guidance_grid.png")
    print("Saved: output_guidance_grid.png  (CFG: 2.0, 4.0, 6.0, 8.0 left→right top→bottom)")


# ─────────────────────────────────────────────────────────
# Demo 3: Scheduler comparison
# ─────────────────────────────────────────────────────────
def demo_schedulers(pipe: SanaPipeline):
    print("\n=== Demo: Scheduler Comparison ===")
    prompt = "An ancient temple ruins covered in vines, misty jungle, golden light"
    seed = 42

    schedulers = {
        "FlowMatchEuler (default)": FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config
        ),
        "DPM-Solver++ (15 steps)": DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="sde-dpmsolver++",
        ),
        "Euler Ancestral": EulerAncestralDiscreteScheduler.from_config(
            pipe.scheduler.config
        ),
    }

    results = []
    for name, scheduler in schedulers.items():
        pipe.scheduler = scheduler
        steps = 15 if "DPM" in name else 20
        gen = torch.Generator("cuda").manual_seed(seed)

        t0 = time.time()
        img = pipe(prompt, num_inference_steps=steps, guidance_scale=5.0, generator=gen).images[0]
        elapsed = time.time() - t0

        results.append(img)
        print(f"  {name}: {elapsed:.1f}s")

    grid = make_grid(results, cols=3)
    grid.save("output_schedulers_grid.png")
    print("Saved: output_schedulers_grid.png")


# ─────────────────────────────────────────────────────────
# Demo 4: Multi-resolution generation
# ─────────────────────────────────────────────────────────
def demo_resolutions(pipe: SanaPipeline):
    print("\n=== Demo: Multi-Resolution Generation ===")
    prompt = "A serene Japanese zen garden, raked sand, cherry blossom tree, sunrise"

    resolutions = [
        (512, 512, "square_512"),
        (768, 1024, "portrait_768x1024"),
        (1024, 768, "landscape_1024x768"),
    ]

    for h, w, name in resolutions:
        gen = torch.Generator("cuda").manual_seed(42)
        img = pipe(
            prompt,
            height=h,
            width=w,
            num_inference_steps=20,
            guidance_scale=5.0,
            generator=gen,
        ).images[0]
        img.save(f"output_res_{name}.png")
        print(f"  {h}×{w} → output_res_{name}.png")


# ─────────────────────────────────────────────────────────
# Demo 5: Speed benchmark with torch.compile
# ─────────────────────────────────────────────────────────
def demo_compile_speed(pipe: SanaPipeline):
    print("\n=== Demo: torch.compile Speed Benchmark ===")
    prompt = "A dragon soaring over a medieval castle, dramatic storm clouds, fantasy art"

    # Baseline speed
    times = []
    for i in range(3):
        t0 = time.time()
        pipe(prompt, num_inference_steps=20).images[0]
        times.append(time.time() - t0)
    baseline_avg = sum(times) / len(times)
    print(f"  Baseline avg: {baseline_avg:.2f}s")

    # With torch.compile
    print("  Compiling transformer (first call will be slow)...")
    pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")

    compiled_times = []
    for i in range(3):
        t0 = time.time()
        pipe(prompt, num_inference_steps=20).images[0]
        elapsed = time.time() - t0
        compiled_times.append(elapsed)
        label = "compile" if i == 0 else "compiled"
        print(f"  Run {i+1} ({label}): {elapsed:.2f}s")

    compiled_avg = sum(compiled_times[1:]) / len(compiled_times[1:])
    speedup = (baseline_avg - compiled_avg) / baseline_avg * 100
    print(f"  Speedup after compile: {speedup:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        choices=["seeds", "guidance", "scheduler", "resolution", "compile", "all"],
        default="guidance",
    )
    parser.add_argument(
        "--model",
        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    )
    args = parser.parse_args()

    pipe = SanaPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")

    demos = {
        "seeds": demo_seeds,
        "guidance": demo_guidance,
        "scheduler": demo_schedulers,
        "resolution": demo_resolutions,
        "compile": demo_compile_speed,
    }

    if args.demo == "all":
        for fn in demos.values():
            fn(pipe)
    else:
        demos[args.demo](pipe)


if __name__ == "__main__":
    main()
