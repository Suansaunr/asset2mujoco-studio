"""Isolated subprocess worker for local Diffusers Text-to-Image & Image-to-Image.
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
    parser.add_argument("--ref-image", default="")
    parser.add_argument("--strength", type=float, default=0.60)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from PIL import Image

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    use_i2i = bool(args.ref_image and Path(args.ref_image).exists())

    if use_i2i:
        from diffusers import AutoPipelineForImage2Image

        pipe = AutoPipelineForImage2Image.from_pretrained(args.model, torch_dtype=dtype)
    else:
        from diffusers import AutoPipelineForText2Image

        pipe = AutoPipelineForText2Image.from_pretrained(args.model, torch_dtype=dtype)

    if torch.cuda.is_available():
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe = pipe.to("cuda")

    kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": args.steps,
    }
    if use_i2i:
        ref = Image.open(args.ref_image).convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
        kwargs["image"] = ref
        kwargs["strength"] = max(0.15, min(0.95, args.strength))
    else:
        kwargs["width"] = args.size
        kwargs["height"] = args.size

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
