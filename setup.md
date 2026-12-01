# Avatar Studio setup

This repository holds the scripts, persona faces, voice blends, and notes for the local talking-head pipeline on **paul-win-pc** (Windows 11, RTX 4060 Ti 16 GB, 64 GB RAM). It does **not** contain virtual environments, third-party clones, model weights, or rendered videos. Recreate those with the steps below.

## Start command

After the environment is in place, a two-argument run uses the current defaults (Sam, voice C / `persona_c`, `-Motion musetalk`, `-Liveliness 1.3`, `-OutputSize 512`, `-Background transparent`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\pborg\avatar-studio\make_video.ps1 -Transcript C:\path\script.txt -Output C:\path\out.mp4
```

That writes:

- `out.mp4` — H.264/AAC preview (the scaled talking head; background is whatever the source photo had, then matted)
- `out.webm` — VP9 with a real alpha channel (Opus audio), good for overlays
- `out.mov` — ProRes 4444 (`yuva444p10le` / `yuva444p12le`) with PCM audio

Useful overrides: `-Face`, `-Voice` (a Kokoro id, a `voices\` blend such as `persona_c`, or a blend spec like `am_puck:0.6,am_liam:0.4`), `-Motion musetalk|natural|still`, `-Liveliness`, `-OutputSize`, `-Background transparent|green|none`, `-Alpha webm|mov|both`, `-PoseStyle 0-45`, `-ExpressionScale`, `-MouthMargin`.

Helper scripts: `tts.py`, `matte.py`, `gpu_queue.ps1` (waits if Fortnite is using the GPU), `imagegen\gen_faces.py` (and `gen_faces2.py`, `gen_priya_dark.py`).

## Prerequisites

- Git, already installed in this setup (`Git.Git` via winget is fine)
- [uv](https://docs.astral.sh/uv/) for venvs and installs
- Python **3.10** and **3.12** (uv can fetch these)
- NVIDIA GPU driver and CUDA-capable PyTorch wheels as listed per venv
- ffmpeg on `PATH` (this machine used the winget package `Gyan.FFmpeg`)

PowerShell does not accept bash `&&` or `&`. Run scripts with `-ExecutionPolicy Bypass`.

## Third-party repositories

Clone these next to the scripts, at the commits that were working on this PC. Later commits may work, but these are the known-good SHAs.

| Folder | URL | Commit (branch) |
| --- | --- | --- |
| `SadTalker` | https://github.com/OpenTalker/SadTalker.git | `cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8` (`main`) |
| `LivePortrait` | https://github.com/KwaiVGI/LivePortrait.git (also published as KlingTeam/LivePortrait) | `9b294b3d0536135442ea73cb01e6cb3ca7029dd3` (`main`) |
| `MuseTalk` | https://github.com/TMElyralab/MuseTalk.git | `c7513c27150a86d8c11222a5058940269fd06196` (`main`) |
| `EchoMimic` | https://github.com/antgroup/echomimic.git | `c32b3a557003f84ead1483a2d2386035685d984d` (`main`) |

Example:

```powershell
Set-Location C:\Users\pborg\avatar-studio
git clone https://github.com/OpenTalker/SadTalker.git
git -C SadTalker checkout cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8
git clone https://github.com/KwaiVGI/LivePortrait.git
git -C LivePortrait checkout 9b294b3d0536135442ea73cb01e6cb3ca7029dd3
git clone https://github.com/TMElyralab/MuseTalk.git
git -C MuseTalk checkout c7513c27150a86d8c11222a5058940269fd06196
git clone https://github.com/antgroup/echomimic.git EchoMimic
git -C EchoMimic checkout c32b3a557003f84ead1483a2d2386035685d984d
```

## Virtual environments

Each venv was created with uv. Frozen packages are in `requirements-<venv>.txt` at the repo root. Recreate with the torch wheel first (so CUDA builds match), then the freeze file. The commands below assume the current working directory is `C:\Users\pborg\avatar-studio`.

### tts-venv (Kokoro TTS) — Python 3.12, torch 2.11.0+cu128

```powershell
uv venv tts-venv --python 3.12
uv pip install --python tts-venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python tts-venv\Scripts\python.exe "kokoro>=0.9.4" soundfile "misaki[en]"
# or, to match this machine exactly:
# uv pip install --python tts-venv\Scripts\python.exe -r requirements-tts-venv.txt
```

Kokoro weights (`hexgrad/Kokoro-82M`) download from Hugging Face automatically on the first `tts.py` run.

### sadtalker-venv — Python 3.10, torch 2.4.1+cu121

```powershell
uv venv sadtalker-venv --python 3.10
uv pip install --python sadtalker-venv\Scripts\python.exe torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python sadtalker-venv\Scripts\python.exe -r requirements-sadtalker-venv.txt
```

`setup_st.ps1` and `dl_weights.ps1` in this repo cover the original install and weight download.

### lp-venv (LivePortrait, also used by `matte.py`) — Python 3.10, torch 2.4.1+cu121

```powershell
uv venv lp-venv --python 3.10
uv pip install --python lp-venv\Scripts\python.exe torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python lp-venv\Scripts\python.exe -r LivePortrait\requirements.txt
# or match this machine:
# uv pip install --python lp-venv\Scripts\python.exe -r requirements-lp-venv.txt
```

### imggen-venv (RealVisXL face generation) — Python 3.10, torch 2.4.1+cu121

```powershell
uv venv imggen-venv --python 3.10
uv pip install --python imggen-venv\Scripts\python.exe torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python imggen-venv\Scripts\python.exe diffusers==0.31.0 transformers==4.46.3 accelerate safetensors "huggingface_hub<0.26" pillow
# or: uv pip install --python imggen-venv\Scripts\python.exe -r requirements-imggen-venv.txt
```

See `imagegen\setup.ps1`.

### musetalk-venv — Python 3.10, torch 2.0.1+cu118

MuseTalk also needs the OpenMMLab stack. On Windows, two extra fixes were required (see below).

```powershell
uv venv musetalk-venv --python 3.10
uv pip install --python musetalk-venv\Scripts\python.exe torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python musetalk-venv\Scripts\python.exe -r requirements-musetalk-venv.txt
# If building from scratch instead of the freeze file, install MMLab packages like this:
# uv pip install --python musetalk-venv\Scripts\python.exe mmengine==0.10.4
# uv pip install --python musetalk-venv\Scripts\python.exe mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html
# uv pip install --python musetalk-venv\Scripts\python.exe mmdet==3.1.0 mmpose==1.1.0
```

### echomimic-venv — Python 3.10, torch 2.0.1+cu118

```powershell
uv venv echomimic-venv --python 3.10
uv pip install --python echomimic-venv\Scripts\python.exe torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python echomimic-venv\Scripts\python.exe -r requirements-echomimic-venv.txt
```

Do not pin `av==11.0.0` from EchoMimic's own `requirements.txt` on Windows (see fixes).

## Model downloads and where they go

### SadTalker checkpoints and GFPGAN

Run `dl_weights.ps1`, which fills:

- `SadTalker\checkpoints\` — `SadTalker_V0.0.2_256.safetensors`, `SadTalker_V0.0.2_512.safetensors`, mapping `*.pth.tar`, plus `BFM_Fitting` and `hub` zips from the SadTalker GitHub releases
- `SadTalker\gfpgan\weights\` — `GFPGANv1.4.pth`, face detection / alignment / parsing weights from facexlib and GFPGAN releases

### LivePortrait weights

From the LivePortrait repo directory:

```powershell
Set-Location C:\Users\pborg\avatar-studio\LivePortrait
huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"
```

### MuseTalk 1.5 and helpers

Place these under `MuseTalk\models\` (Hugging Face ids in parentheses):

- `musetalk\` and `musetalkV15\` from `TMElyralab/MuseTalk` (`unet.pth` + `musetalk.json` for v1.5)
- `sd-vae\` from `stabilityai/sd-vae-ft-mse` (`config.json`, `diffusion_pytorch_model.bin`)
- `whisper\` from `openai/whisper-tiny` (`config.json`, `pytorch_model.bin`, `preprocessor_config.json`)
- `dwpose\dw-ll_ucoco_384.pth` from `yzd-v/DWPose`
- `face-parse-bisent\79999_iter.pth` and `resnet18-5c106cde.pth` from `ManyOtherFunctions/face-parse-bisent`

### EchoMimic (accelerated audio-to-video)

Download from **`BadToBest/EchoMimic`** into `EchoMimic\pretrained_weights\` (not the original Lambda Labs image-variations repo — see fixes):

- `denoising_unet_acc.pth`, `reference_unet.pth`, `face_locator.pth`, `motion_module_acc.pth`
- `audio_processor\whisper_tiny.pt`
- `sd-image-variations-diffusers\` (`unet`, `image_encoder`, `model_index.json`, `scheduler`, `feature_extractor`)
- `sd-vae-ft-mse\` (`config.json`, `diffusion_pytorch_model.safetensors`)

### RealVisXL V5.0 (face generation)

```powershell
# downloaded by imagegen\setup.ps1 into the Hugging Face cache
# SG161222/RealVisXL_V5.0, fp16 safetensors only
```

`imagegen\gen_faces.py` is pointed at the local snapshot under `%USERPROFILE%\.cache\huggingface\hub\models--SG161222--RealVisXL_V5.0\`. A fresh download from that repo id also works if you change the script back to the repo id (Windows symlink privileges can trip Hugging Face, so a local snapshot is more reliable).

### RobustVideoMatting (transparent / green backgrounds)

Download into `C:\Users\pborg\avatar-studio\models\` from https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/ :

- `rvm_resnet50_fp32.torchscript` (default, used by `matte.py`)
- `rvm_mobilenetv3_fp32.torchscript` (smaller / faster option, `-MatteModel mobilenetv3`)

### Kokoro-82M

Pulled automatically by `tts.py` (`hexgrad/Kokoro-82M`) into the Hugging Face cache on first use.

## Fixes made along the way

- **chumpy / MuseTalk on Windows.** `mmpose` depends on `chumpy==0.70`, which failed to build under uv because it expects `pip` at build time. Fix: `uv pip install --python musetalk-venv\Scripts\python.exe pip` then `uv pip install --python musetalk-venv\Scripts\python.exe --no-build-isolation chumpy==0.70`.
- **setuptools pin for MuseTalk.** A current setuptools build dropped `pkg_resources`, and `mmengine` still imports it, so MuseTalk crashed at import. Fix: `uv pip install --python musetalk-venv\Scripts\python.exe "setuptools<70"` (this machine has `setuptools==69.5.1`).
- **EchoMimic `av==11.0.0`.** That wheel wants Microsoft Visual C++ 14+ to build on Windows. Install `av` 12.x instead (`av>=12,<13`).
- **EchoMimic base model mirror.** `lambdalabs/sd-image-variations-diffusers` returned 401 / repo-not-found. The same files are inside `BadToBest/EchoMimic` under `sd-image-variations-diffusers\`. Download from that repo.
- **MuseTalk is applied to the full-resolution LivePortrait video**, then ffmpeg scales to `-OutputSize`. Scaling to 512 before MuseTalk made the mouth region softer.
- **Ollama is not part of this pipeline** and should be left off (or at least unloaded) during renders so it does not compete for GPU memory. Do not start it from these scripts.
- Renders slow down sharply if a game (for example Fortnite) is using the GPU. `gpu_queue.ps1` waits until that process is gone; never kill the user's apps.

## Defaults and personas

- Default face: `persona\face.png` (currently Sam, copied from `persona\faces2\sam_b.png`). The previous default is backed up as `persona\face_v1_orig.png`.
- Other faces live in `persona\faces\`, `persona\faces2\`, and `persona\faces3\` (including the dark-charcoal Priya still, `faces3\priya.png`).
- Voice blends: `voices\persona_a.pt`, `persona_b.pt`, `persona_c.pt`, with short sample WAVs next to them. See `VOICE_CLONING.md` if you want a custom clone.
- Transcripts: `transcripts\`.

Backups of `make_video.ps1` (`make_video_v1_backup.ps1` … `v4`) are included so older behaviour is easy to compare. Git history now supersedes them for new work.