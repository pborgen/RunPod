#!/usr/bin/env python3
"""Download model weights onto the persistent volume. Idempotent.

Called by setup_pod.py. Re-running skips files that are already in place.
Standalone: python3 runpod/download_weights.py [--dry-run] [--skip-echomimic]
                [--skip-legacy] [--skip-longcat]
(DRY_RUN=1 / SKIP_ECHOMIMIC=1 / SKIP_LEGACY=1 / SKIP_LONGCAT=1 work too.)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avatar_env  # noqa: E402

ROOT = avatar_env.ROOT
MIB = 1024 * 1024

# LongCat-Video-Avatar 1.6 needs its own repo plus the text encoder,
# tokenizer and VAE from the base LongCat-Video repo, which the inference
# script loads from <checkpoint_dir>/../LongCat-Video.
LONGCAT_AVATAR_REPO = "meituan-longcat/LongCat-Video-Avatar-1.6"
LONGCAT_BASE_REPO = "meituan-longcat/LongCat-Video"
QWEN3_TTS_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN3_TTS_TOKENIZER = "Qwen/Qwen3-TTS-Tokenizer-12Hz"


def longcat_dir(data: Path) -> Path:
    return data / "models" / "longcat"


class DownloadError(Exception):
    pass


def have_file(path: Path, minimum: int) -> bool:
    return path.is_file() and path.stat().st_size >= minimum


def any_file_over(folder: Path, size: int, pattern: str = "*") -> bool:
    """find FOLDER -type f -name PATTERN -size +N, true if anything matches."""
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.stat().st_size > size for p in folder.rglob(pattern))


class Downloader:
    def __init__(self, data: Path, dry_run: bool, skip_echomimic: bool,
                 skip_legacy: bool = False, skip_longcat: bool = False) -> None:
        self.data = data
        self.dry_run = dry_run
        self.skip_echomimic = skip_echomimic
        self.skip_legacy = skip_legacy
        self.skip_longcat = skip_longcat

    def fetch(self, url: str, dest: Path, minimum: int) -> None:
        if have_file(dest, minimum):
            print(f"ok {dest}", flush=True)
            return
        if self.dry_run:
            print(f"DRY-RUN curl {url} -> {dest}", flush=True)
            return
        dest.unlink(missing_ok=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        rc = subprocess.call(["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-o", str(dest), url])
        if rc != 0:
            raise DownloadError(f"curl exited {rc} for {url}")
        if not have_file(dest, minimum):
            dest.unlink(missing_ok=True)
            raise DownloadError(f"{dest} is smaller than {minimum} bytes after downloading {url}")

    def hf(self, *args: str) -> None:
        if self.dry_run:
            print("DRY-RUN hf " + avatar_env.quote(list(args)), flush=True)
            return
        cmd = ["uv", "run", "--python", "3.12", "--with", "huggingface_hub", "python",
               str(ROOT / "runpod" / "hf_snapshot.py"), *args]
        for attempt in (1, 2, 3):
            if subprocess.call(cmd) == 0:
                return
            print(f"Hugging Face download failed (attempt {attempt})", file=sys.stderr, flush=True)
            time.sleep(attempt * 5)
        raise DownloadError(f"Hugging Face download failed: {' '.join(args)}")

    def unzip(self, archive: Path, into: Path) -> None:
        rc = subprocess.call(["unzip", "-o", "-q", str(archive), "-d", str(into)])
        if rc != 0:
            raise DownloadError(f"unzip exited {rc} for {archive}")

    def run(self) -> None:
        st = self.data / "SadTalker"
        lp = self.data / "LivePortrait"
        mt = self.data / "MuseTalk"
        em = self.data / "EchoMimic"
        models = self.data / "models"
        fetch = self.fetch

        print(f"downloading weights into {self.data}", flush=True)
        if self.skip_legacy:
            print("skipping SadTalker, LivePortrait, MuseTalk and RealVisXL weights", flush=True)
        else:
            self.legacy(st, lp, mt, models)
        if self.skip_longcat:
            print("skipping LongCat-Video-Avatar and Qwen3-TTS weights", flush=True)
        else:
            self.longcat()
            self.qwen3_tts()

        # RobustVideoMatting, used by matte.py.
        rvm = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0"
        fetch(f"{rvm}/rvm_resnet50_fp32.torchscript", models / "rvm_resnet50_fp32.torchscript", 1000000)
        fetch(f"{rvm}/rvm_mobilenetv3_fp32.torchscript", models / "rvm_mobilenetv3_fp32.torchscript", 1000000)

        # Kokoro-82M: the voice, and the reference clip Qwen3-TTS clones.
        hf_home = Path(os.environ["HF_HOME"])
        if (hf_home / "hub" / "models--hexgrad--Kokoro-82M").is_dir():
            print("ok Kokoro-82M cache", flush=True)
        else:
            self.hf("hexgrad/Kokoro-82M", "--to-cache")

        # EchoMimic accelerated weights. Optional experiment; not used by make_video.
        if self.skip_echomimic:
            print("skipping EchoMimic weights", flush=True)
        else:
            pw = em / "pretrained_weights"
            if (
                have_file(pw / "denoising_unet_acc.pth", 20000000)
                and have_file(pw / "reference_unet.pth", 20000000)
                and have_file(pw / "face_locator.pth", 100000)
                and have_file(pw / "motion_module_acc.pth", 20000000)
                and have_file(pw / "audio_processor" / "whisper_tiny.pt", 1000000)
                and have_file(pw / "sd-vae-ft-mse" / "config.json", 100)
                and have_file(pw / "sd-image-variations-diffusers" / "model_index.json", 100)
            ):
                print("ok EchoMimic pretrained_weights", flush=True)
            else:
                self.hf("BadToBest/EchoMimic", str(pw),
                        "denoising_unet_acc.pth", "reference_unet.pth", "face_locator.pth",
                        "motion_module_acc.pth", "audio_processor/whisper_tiny.pt",
                        "sd-vae-ft-mse/*", "sd-image-variations-diffusers/*")

        print("weights step done", flush=True)

    def longcat(self) -> None:
        root = longcat_dir(self.data)
        avatar = root / "LongCat-Video-Avatar-1.6"
        base = root / "LongCat-Video"
        if (
            any_file_over(avatar / "base_model", 100 * MIB)
            and any_file_over(avatar / "loraA", MIB)
            and any_file_over(avatar / "loraB", MIB)
            and (avatar / "whisper-large-v3" / "model.safetensors").is_file()
            and any_file_over(avatar / "vocal_separator", MIB)
        ):
            print("ok LongCat-Video-Avatar-1.6", flush=True)
        else:
            # Full-precision DiT only: skip the INT8 copy and the demo assets.
            # WhisperModel.from_pretrained reads model.safetensors only, so the
            # flax, fp32 and .bin copies of Whisper (about 22 GB) are skipped too.
            self.hf(LONGCAT_AVATAR_REPO, str(avatar), "--ignore", "base_model_int8/*", "--ignore", "assets/*",
                    "--ignore", "whisper-large-v3/flax_model.msgpack", "--ignore", "whisper-large-v3/*fp32*",
                    "--ignore", "whisper-large-v3/pytorch_model*.bin")
        if (
            any_file_over(base / "text_encoder", 100 * MIB)
            and any_file_over(base / "vae", 100 * MIB)
            and (base / "tokenizer").is_dir()
        ):
            print("ok LongCat-Video text encoder, tokenizer and VAE", flush=True)
        else:
            # The avatar model brings its own DiT; skip the base one (about 54 GB).
            self.hf(LONGCAT_BASE_REPO, str(base), "tokenizer/*", "text_encoder/*", "vae/*", "*.json",
                    "--ignore", "dit/*", "--ignore", "lora/*")

    def qwen3_tts(self) -> None:
        hub = Path(os.environ["HF_HOME"]) / "hub"
        for repo in (QWEN3_TTS_REPO, QWEN3_TTS_TOKENIZER):
            if (hub / ("models--" + repo.replace("/", "--"))).is_dir():
                print(f"ok {repo} cache", flush=True)
            else:
                self.hf(repo, "--to-cache")

    def legacy(self, st: Path, lp: Path, mt: Path, models: Path) -> None:
        fetch = self.fetch
        # SadTalker checkpoints and GFPGAN.
        rel = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc"
        ck = st / "checkpoints"
        fetch(f"{rel}/mapping_00109-model.pth.tar", ck / "mapping_00109-model.pth.tar", 1000000)
        fetch(f"{rel}/mapping_00229-model.pth.tar", ck / "mapping_00229-model.pth.tar", 1000000)
        fetch(f"{rel}/SadTalker_V0.0.2_256.safetensors", ck / "SadTalker_V0.0.2_256.safetensors", 1000000)
        fetch(f"{rel}/SadTalker_V0.0.2_512.safetensors", ck / "SadTalker_V0.0.2_512.safetensors", 1000000)
        old = "https://github.com/Winfredy/SadTalker/releases/download/v0.0.2"
        fetch(f"{old}/BFM_Fitting.zip", ck / "BFM_Fitting.zip", 1000000)
        fetch(f"{old}/hub.zip", ck / "hub.zip", 1000000)
        if not self.dry_run:
            if not (ck / "BFM_Fitting").is_dir():
                self.unzip(ck / "BFM_Fitting.zip", ck)
            if not (ck / "hub").is_dir():
                self.unzip(ck / "hub.zip", ck)
        else:
            print("DRY-RUN unzip SadTalker BFM_Fitting.zip and hub.zip into checkpoints/", flush=True)
        gw = st / "gfpgan" / "weights"
        fetch("https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth",
              gw / "alignment_WFLW_4HG.pth", 1000000)
        fetch("https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
              gw / "detection_Resnet50_Final.pth", 1000000)
        fetch("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
              gw / "GFPGANv1.4.pth", 1000000)
        fetch("https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
              gw / "parsing_parsenet.pth", 1000000)

        # LivePortrait.
        if any_file_over(lp / "pretrained_weights" / "liveportrait", MIB):
            print("ok LivePortrait pretrained_weights", flush=True)
        else:
            self.hf("KlingTeam/LivePortrait", str(lp / "pretrained_weights"),
                    "--ignore", "*.git*", "--ignore", "README.md", "--ignore", "docs/*")

        # MuseTalk 1.5 and the helpers the inference script loads.
        mm = mt / "models"
        if (
            have_file(mm / "musetalkV15" / "unet.pth", 20000000)
            and have_file(mm / "musetalkV15" / "musetalk.json", 100)
            and have_file(mm / "sd-vae" / "diffusion_pytorch_model.bin", 20000000)
            and have_file(mm / "whisper" / "pytorch_model.bin", 20000000)
            and have_file(mm / "dwpose" / "dw-ll_ucoco_384.pth", 20000000)
            and have_file(mm / "face-parse-bisent" / "79999_iter.pth", 20000000)
            and have_file(mm / "face-parse-bisent" / "resnet18-5c106cde.pth", 20000000)
        ):
            print("ok MuseTalk models", flush=True)
        else:
            self.hf("TMElyralab/MuseTalk", str(mm),
                    "musetalk/musetalk.json", "musetalk/pytorch_model.bin",
                    "musetalkV15/musetalk.json", "musetalkV15/unet.pth")
            self.hf("stabilityai/sd-vae-ft-mse", str(mm / "sd-vae"), "config.json", "diffusion_pytorch_model.bin")
            self.hf("openai/whisper-tiny", str(mm / "whisper"),
                    "config.json", "pytorch_model.bin", "preprocessor_config.json")
            self.hf("yzd-v/DWPose", str(mm / "dwpose"), "dw-ll_ucoco_384.pth")
            self.hf("ManyOtherFunctions/face-parse-bisent", str(mm / "face-parse-bisent"),
                    "79999_iter.pth", "resnet18-5c106cde.pth")

        # RealVisXL V5 fp16, used only by gen_faces.py to make new face stills.
        rv = models / "RealVisXL_V5.0"
        if (rv / "model_index.json").is_file() and any_file_over(rv, 20 * MIB, "*fp16.safetensors"):
            print("ok RealVisXL_V5.0", flush=True)
        else:
            self.hf("SG161222/RealVisXL_V5.0", str(rv), "*.json", "*.txt", "*fp16.safetensors")


def download(dry_run: bool, skip_echomimic: bool, skip_legacy: bool = False, skip_longcat: bool = False) -> None:
    """Entry point for setup_pod.py. Raises DownloadError on failure."""
    if not os.environ.get("HF_HOME"):
        avatar_env.load()
    data = Path(os.environ.get("AVATAR_DATA") or ROOT)
    Downloader(data, dry_run, skip_echomimic, skip_legacy, skip_longcat).run()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="download_weights.py",
        usage="python3 runpod/download_weights.py [--dry-run] [--skip-echomimic] [--skip-legacy] [--skip-longcat]",
    )
    parser.add_argument("--dry-run", action="store_true", default=os.environ.get("DRY_RUN", "0") == "1")
    parser.add_argument("--skip-echomimic", action="store_true",
                        default=os.environ.get("SKIP_ECHOMIMIC", "0") == "1")
    parser.add_argument("--skip-legacy", action="store_true", default=os.environ.get("SKIP_LEGACY", "0") == "1")
    parser.add_argument("--skip-longcat", action="store_true", default=os.environ.get("SKIP_LONGCAT", "0") == "1")
    args = parser.parse_args(argv)
    try:
        download(args.dry_run, args.skip_echomimic, args.skip_legacy, args.skip_longcat)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
