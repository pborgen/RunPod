"""Qwen3-TTS voice clone: transcript -> WAV in the voice of a reference clip.

Runs in qwen3tts-venv. The reference is a short WAV plus its exact
transcript; make_video.py makes one from the Kokoro voice when none is given.
Long text is generated in sentence chunks with one shared voice prompt, so
the voice stays the same across chunks.
"""
import argparse
import re

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
GAP_SECONDS = 0.25


def chunks(text: str, limit: int = 300) -> list[str]:
    """Paragraphs, split further at sentence ends to stay under `limit` chars."""
    out = []
    for para in (p.strip() for p in re.split(r"\n+", text)):
        if not para:
            continue
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", para):
            if cur and len(cur) + 1 + len(sent) > limit:
                out.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            out.append(cur)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("out_wav")
    ap.add_argument("--ref-audio", required=True, help="reference WAV to clone")
    ap.add_argument("--ref-text", required=True, help="exact transcript of --ref-audio")
    ap.add_argument("--language", default="English")
    ap.add_argument("--text", action="store_true", help="treat transcript arg as literal text")
    a = ap.parse_args()
    text = a.transcript if a.text else open(a.transcript, encoding="utf-8-sig").read().strip()
    parts = chunks(text)
    if not parts:
        raise SystemExit("transcript is empty")

    try:
        import flash_attn  # noqa: F401
        attn = "flash_attention_2"
    except ImportError:
        attn = "sdpa"
    cuda = torch.cuda.is_available()
    model = Qwen3TTSModel.from_pretrained(
        MODEL,
        device_map="cuda:0" if cuda else "cpu",
        dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation=attn,
    )
    prompt = model.create_voice_clone_prompt(ref_audio=a.ref_audio, ref_text=a.ref_text, x_vector_only_mode=False)

    pieces = []
    sr = None
    for i, part in enumerate(parts, 1):
        wavs, sr = model.generate_voice_clone(text=part, language=a.language, voice_clone_prompt=prompt)
        pieces.append(np.asarray(wavs[0], dtype=np.float32).reshape(-1))
        pieces.append(np.zeros(int(sr * GAP_SECONDS), dtype=np.float32))
        print(f"chunk {i}/{len(parts)}: {len(part)} chars", flush=True)
    out = np.concatenate(pieces[:-1])
    sf.write(a.out_wav, out, sr)
    print(f"wrote {a.out_wav} ({len(out) / sr:.1f}s, {sr} Hz, attention {attn})")


if __name__ == "__main__":
    main()
