import torch, time, sys, os
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from PIL import Image, ImageDraw
out = r"C:\Users\pborg\avatar-studio\persona\faces2"; os.makedirs(out, exist_ok=True)
base = ("medium close-up portrait, head and shoulders and upper chest, generous headroom above the head, facing camera, looking into lens, "
        "warm friendly slight closed-mouth smile, soft even studio light, plain seamless solid backdrop, centered, natural skin texture, 50mm")
neg = ("open mouth, teeth, laughing, tilted head, profile, hands, text, watermark, logo, sunglasses, hat, cartoon, 3d render, painting, "
       "blurry, deformed, cropped head, cut off hair, close-up face only, busy background, gradient background, white clothing, grey clothing")
people = {
  "jordan_a": ("a 32 year old black woman with natural hair in a high puff, deep emerald green blouse, warm off-white backdrop", 5101),
  "jordan_b": ("a 32 year old black woman with natural hair in a high puff, deep emerald green blouse, warm off-white backdrop", 5102),
  "sam_a":    ("a 41 year old white man with short light brown hair and light stubble, navy blue henley shirt, pale peach backdrop", 6201),
  "sam_b":    ("a 41 year old white man with short light brown hair and light stubble, navy blue henley shirt, pale peach backdrop", 6202),
  "priya_a":  ("a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, pale blue backdrop", 7301),
  "priya_b":  ("a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, pale blue backdrop", 7302),
  "marcus_a": ("a 55 year old man with salt and pepper short hair and short beard, burgundy crewneck sweater, deep teal backdrop", 8401),
  "marcus_b": ("a 55 year old man with salt and pepper short hair and short beard, burgundy crewneck sweater, deep teal backdrop", 8402),
}
t0=time.time()
pipe = StableDiffusionXLPipeline.from_pretrained(r"C:\Users\pborg\.cache\huggingface\hub\models--SG161222--RealVisXL_V5.0\snapshots\ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc", torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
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
sheet=Image.new("RGB",(4*384,2*(384+40)),"white"); d=ImageDraw.Draw(sheet)
for i,(n,im) in enumerate(imgs):
    x=(i%4)*384; y=(i//4)*424; sheet.paste(im.resize((384,384)),(x,y)); d.text((x+10,y+392),n,fill="black")
sheet.save(os.path.join(out,"contact_sheet.png")); print("DONE")




