"""Build persona voice candidates (Kokoro blends), save .pt tensors + sample wavs."""
import os, torch, numpy as np, soundfile as sf
from kokoro import KPipeline
HERE = os.path.dirname(os.path.abspath(__file__))
VD = os.path.join(HERE, "voices"); os.makedirs(VD, exist_ok=True)
CANDS = {
    "persona_a": {"am_michael": 0.6, "am_fenrir": 0.4},                 # warm, grounded
    "persona_b": {"am_michael": 0.45, "am_puck": 0.35, "am_echo": 0.2},  # brighter, energetic
    "persona_c": {"am_fenrir": 0.5, "am_onyx": 0.3, "am_eric": 0.2},     # deeper, calm
}
TEXT = ("Hey everyone, welcome back to the channel. Today I want to show you something "
        "I've been tinkering with all week, and honestly, I think you're going to love it.")
pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
for name, mix in CANDS.items():
    t = sum(w for w in mix.values())
    v = sum(pipe.load_voice(n) * (w / t) for n, w in mix.items())
    torch.save(v, os.path.join(VD, name + ".pt"))
    audio = np.concatenate([a.cpu().numpy() for _, _, a in pipe(TEXT, voice=v)])
    sf.write(os.path.join(VD, name + ".wav"), audio, 24000)
    print(name, mix, f"{len(audio)/24000:.1f}s")
