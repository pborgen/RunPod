"""Kokoro TTS with voice blends.
--voice accepts:
  * a Kokoro voice id            e.g. am_michael
  * a blend spec                 e.g. "am_michael:0.5,am_fenrir:0.3,am_puck:0.2"
  * a saved persona voice name   e.g. persona_c (loads voices/persona_c.pt)
  * a path to a .pt voice tensor
"""
import argparse, os, re, numpy as np, soundfile as sf, torch
from kokoro import KPipeline
HERE = os.path.dirname(os.path.abspath(__file__))
VOICE_DIR = os.path.join(HERE, "voices")

def resolve_voice(pipe, spec):
    p = os.path.join(VOICE_DIR, spec + ".pt")
    if os.path.isfile(p):
        return torch.load(p, weights_only=True)
    if spec.endswith(".pt") and os.path.isfile(spec):
        return torch.load(spec, weights_only=True)
    if ":" in spec or "," in spec:
        parts = []
        for item in spec.split(","):
            name, _, w = item.strip().partition(":")
            parts.append((name.strip(), float(w) if w else 1.0))
        total = sum(w for _, w in parts)
        return sum(pipe.load_voice(n) * (w / total) for n, w in parts)
    return spec  # plain kokoro id

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript"); ap.add_argument("out_wav")
    ap.add_argument("--voice", default="am_michael"); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--text", action="store_true", help="treat transcript arg as literal text")
    a = ap.parse_args()
    text = a.transcript if a.text else open(a.transcript, encoding="utf-8-sig").read().strip()
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda" if torch.cuda.is_available() else "cpu")
    voice = resolve_voice(pipe, a.voice)
    chunks = [audio.cpu().numpy() if hasattr(audio, "cpu") else audio
              for _, _, audio in pipe(text, voice=voice, speed=a.speed, split_pattern=r"\n+")]
    gap = np.zeros(int(24000 * 0.25), dtype=np.float32)
    out = np.concatenate([np.concatenate([c, gap]) for c in chunks])
    sf.write(a.out_wav, out, 24000)
    print(f"wrote {a.out_wav} ({len(out)/24000:.1f}s)")

if __name__ == "__main__":
    main()
