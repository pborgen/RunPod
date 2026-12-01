import argparse, numpy as np, soundfile as sf, torch
from kokoro import KPipeline
ap = argparse.ArgumentParser()
ap.add_argument("transcript"); ap.add_argument("out_wav")
ap.add_argument("--voice", default="am_michael"); ap.add_argument("--speed", type=float, default=1.0)
a = ap.parse_args()
text = open(a.transcript, encoding="utf-8").read().strip()
pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda" if torch.cuda.is_available() else "cpu")
chunks = [audio.cpu().numpy() if hasattr(audio, "cpu") else audio for _, _, audio in pipe(text, voice=a.voice, speed=a.speed, split_pattern=r"\n+")]
gap = np.zeros(int(24000 * 0.25), dtype=np.float32)
out = np.concatenate([np.concatenate([c, gap]) for c in chunks])
sf.write(a.out_wav, out, 24000)
print(f"wrote {a.out_wav} ({len(out)/24000:.1f}s)")
