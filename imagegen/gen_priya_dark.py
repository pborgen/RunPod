import torch, time, os
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from PIL import Image, ImageDraw
out = r"C:\Users\pborg\avatar-studio\persona\faces3"
os.makedirs(out, exist_ok=True)
base = ("medium close-up portrait, head and shoulders and upper chest, generous headroom above the head, facing camera, looking into lens, "
        "warm friendly slight closed-mouth smile, soft even studio light, plain seamless solid backdrop, centered, natural skin texture, 50mm")
neg = ("open mouth, teeth, laughing, tilted head, profile, hands, text, watermark, logo, sunglasses, hat, cartoon, 3d render, painting, "
       "blurry, deformed, cropped head, cut off hair, close-up face only, busy background, gradient background, white clothing, light background, pale backdrop")
# same person description as priya_b; only the backdrop (and nearby seeds) change
people = {
  "priya_charcoal_7302": ("a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain dark charcoal backdrop", 7302),
  "priya_charcoal_7303": ("a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain dark charcoal backdrop", 7303),
  "priya_forest_7302":   ("a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain deep forest green backdrop", 7302),
}
snap = r"C:\Users\pborg\.cache\huggingface\hub\models--SG161222--RealVisXL_V5.0\snapshots\ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc"
t0=time.time()
pipe = StableDiffusionXLPipeline.from_pretrained(snap, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
print("load_s", round(time.time()-t0,1), flush=True)
torch.cuda.reset_peak_memory_stats()
imgs=[]
for name,(desc,seed) in people.items():
    t=time.time()
    g=torch.Generator("cuda").manual_seed(seed)
    im=pipe(prompt=f"RAW photo of {desc}, {base}", negative_prompt=neg, width=1024, height=1024, num_inference_steps=30, guidance_scale=5.0, generator=g).images[0]
    im.save(os.path.join(out, f"{name}.png")); imgs.append((name,im))
    print(name, "gen_s", round(time.time()-t,1), flush=True)
print("peak_vram_GB", round(torch.cuda.max_memory_allocated()/1e9,2))
sheet=Image.new("RGB",(3*384,384+40),"white"); d=ImageDraw.Draw(sheet)
for i,(n,im) in enumerate(imgs):
    sheet.paste(im.resize((384,384)),(i*384,0)); d.text((i*384+8,392),n.replace("priya_",""),fill="black")
sheet.save(os.path.join(out,"contact_sheet.png")); print("DONE")
