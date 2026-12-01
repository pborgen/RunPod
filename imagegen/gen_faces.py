import torch, time, sys, os
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from PIL import Image, ImageDraw
out = r"C:\Users\pborg\avatar-studio\persona\faces"
base = ("head and shoulders photo, facing camera, looking into lens, neutral expression, mouth closed, "
        "soft studio light, plain light grey backdrop, centered, natural skin texture, 85mm")
neg = ("open mouth, teeth, smiling with teeth, tilted head, profile, side view, hands, text, watermark, logo, "
       "sunglasses, hat, cartoon, 3d render, painting, blurry, deformed, extra fingers, cropped head, busy background")
people = {
  "maya":   ("a 34 year old woman, warm brown skin, shoulder length dark curly hair, wearing a simple navy crew neck sweater", 1101),
  "walter": ("a 64 year old man, short grey hair, neatly trimmed grey beard, light skin, wearing a charcoal blazer over an open collar white shirt", 2202),
  "kai":    ("a 24 year old east asian man, modern textured black hair, clean shaven, wearing a plain black t-shirt, content creator", 3303),
  "elena":  ("a 45 year old hispanic woman, dark hair pulled back, small gold stud earrings, wearing a cream blouse, news anchor look", 4404),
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
sheet=Image.new("RGB",(4*384,384+40),"white"); d=ImageDraw.Draw(sheet)
for i,(n,im) in enumerate(imgs):
    sheet.paste(im.resize((384,384)),(i*384,0)); d.text((i*384+10,392),n,fill="black")
sheet.save(os.path.join(out,"contact_sheet.png")); print("DONE")


