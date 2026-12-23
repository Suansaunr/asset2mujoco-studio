"""Isolated subprocess worker for local Diffusers image generation.
Exits immediately after saving PNG so 100% of RTX 4060 8GB VRAM is released!
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default="")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from diffusers import AutoPipelineForText2Image

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(args.model, torch_dtype=dtype)
    if torch.cuda.is_available():
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe = pipe.to("cuda")

    kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": args.steps,
        "width": args.size,
        "height": args.size,
    }
    if "turbo" in args.model.lower() or "schnell" in args.model.lower():
        kwargs["guidance_scale"] = 0.0
    elif args.negative:
        kwargs["negative_prompt"] = args.negative

    image = pipe(**kwargs).images[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print("LOCAL_IMG_OK")


if __name__ == "__main__":
    main()
