"""Generate persona stills with RealVisXL V5 (SDXL).

The Windows scripts in imagegen/ are unchanged. On a pod, use ./gen_faces.sh,
which calls this file with the imggen virtualenv.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
from PIL import Image, ImageDraw

from face_catalog import ROOT, print_plan, resolve_sets


def resolve_model() -> str:
    override = os.environ.get("REALVIS_PATH", "").strip()
    if override:
        return override
    local = ROOT / "models" / "RealVisXL_V5.0"
    if (local / "model_index.json").is_file():
        return str(local)
    return "SG161222/RealVisXL_V5.0"


def contact_sheet(images: list[tuple[str, Image.Image]], columns: int, strip: str) -> Image.Image:
    count = len(images)
    cols = min(columns, count)
    rows = (count + cols - 1) // cols
    cell = 384
    label_h = 40
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (name, image) in enumerate(images):
        x = (index % cols) * cell
        y = (index // cols) * (cell + label_h)
        sheet.paste(image.resize((cell, cell)), (x, y))
        label = name[len(strip) :] if strip and name.startswith(strip) else name
        draw.text((x + 10, y + cell + 8), label, fill="black")
    return sheet


def generate(which: str, only: str) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. gen_faces needs a GPU.")
    model = resolve_model()
    started = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    print("load_s", round(time.time() - started, 1), flush=True)
    print("model", model, flush=True)
    torch.cuda.reset_peak_memory_stats()
    for face_set in resolve_sets(which):
        out = face_set.output_dir()
        out.mkdir(parents=True, exist_ok=True)
        images: list[tuple[str, Image.Image]] = []
        for person in face_set.selected(only):
            tick = time.time()
            generator = torch.Generator("cuda").manual_seed(person.seed)
            image = pipe(
                prompt=f"RAW photo of {person.description}, {face_set.base}",
                negative_prompt=face_set.negative,
                width=1024,
                height=1024,
                num_inference_steps=30,
                guidance_scale=5.0,
                generator=generator,
            ).images[0]
            dest = out / f"{person.name}.png"
            image.save(dest)
            images.append((person.name, image))
            print(person.name, "gen_s", round(time.time() - tick, 1), flush=True)
        sheet = contact_sheet(images, face_set.columns, face_set.label_prefix_strip)
        sheet.save(out / "contact_sheet.png")
        print("contact_sheet", out / "contact_sheet.png", flush=True)
    print("peak_vram_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
    print("DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate persona faces with RealVisXL V5.")
    parser.add_argument("--set", default="faces", choices=["faces", "faces2", "priya", "all"])
    parser.add_argument("--only", default="", help="comma-separated names inside the set")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.list or args.dry_run:
        print_plan(args.set, args.only)
        return
    generate(args.set, args.only)


if __name__ == "__main__":
    main()
