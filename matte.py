"""matte.py - RobustVideoMatting (GPU) background removal.
usage: matte.py IN.mp4 AUDIO.wav --green OUT.mp4 [--alpha OUT.webm|OUT.mov] [--model resnet50|mobilenetv3] [--ffmpeg path]
"""
import argparse, subprocess, cv2, torch, numpy as np, os, time
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("audio")
ap.add_argument("--green"); ap.add_argument("--alpha", action="append", default=[])
ap.add_argument("--model", default="resnet50"); ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--downsample", type=float, default=0)
a = ap.parse_args()
root = os.path.dirname(os.path.abspath(__file__))
net = torch.jit.load(os.path.join(root, "models", f"rvm_{a.model}_fp32.torchscript")).cuda().eval()
cap = cv2.VideoCapture(a.inp); fps = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(3)), int(cap.get(4))
ds = a.downsample or min(1.0, 512 / max(w, h))
size = f"{w}x{h}"
procs = []
if a.green:
    procs.append(("g", subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(fps), "-i", "-",
        "-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.green], stdin=subprocess.PIPE)))
for al in a.alpha:
    if al.lower().endswith(".mov"):
        vc = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-c:a", "pcm_s16le"]
    else:
        vc = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24", "-row-mt", "1", "-auto-alt-ref", "0", "-c:a", "libopus", "-b:a", "160k"]
    procs.append(("a", subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", size, "-r", str(fps), "-i", "-",
        "-i", a.audio, "-map", "0:v", "-map", "1:a"] + vc + ["-shortest", al], stdin=subprocess.PIPE)))
rec = [None] * 4; n = 0; t = time.time()
green = torch.tensor([0, 1.0, 0], device="cuda").view(1, 3, 1, 1)
with torch.no_grad():
    while True:
        ok, fr = cap.read()
        if not ok: break
        src = torch.from_numpy(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).cuda().permute(2, 0, 1)[None].float() / 255
        fgr, pha, *rec = net(src, *rec, ds)
        for kind, p in procs:
            if kind == "g":
                comp = fgr * pha + green * (1 - pha)
                p.stdin.write((comp[0].clamp(0, 1).permute(1, 2, 0) * 255).byte().cpu().numpy().tobytes())
            else:
                rgba = torch.cat([fgr, pha], 1)[0].clamp(0, 1).permute(1, 2, 0)
                p.stdin.write((rgba * 255).byte().cpu().numpy().tobytes())
        n += 1
for _, p in procs:
    p.stdin.close(); p.wait()
    if p.returncode: raise SystemExit(f"ffmpeg failed {p.returncode}")
print(f"matted {n} frames in {time.time()-t:.1f}s (downsample {ds:.2f})")

