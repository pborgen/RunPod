# RunPod avatar studio

Paul's talking-head pipeline, set up to run on a rented RunPod GPU. A transcript goes in. Sam comes out: Qwen3-TTS (1.7B) speaking in a clone of the Kokoro voice `persona_c`, animated by LongCat-Video-Avatar 1.6 at 720p, 512 px output, transparent background. This needs an 80 GB GPU (A100 80GB or H100).

The older pipeline (Kokoro voice, SadTalker + LivePortrait motion, MuseTalk lip sync) still works on cheap 16 GB+ cards: `pod_render.py --legacy` on RunPod, or `--motion musetalk --tts kokoro` for `make_video.sh`.

One render writes three files:

- `out.mp4` — H.264 preview
- `out.webm` — VP9 with a real alpha channel
- `out.mov` — ProRes 4444 with a real alpha channel

Setup and the render command live in `runpod/`. Paths are taken from the checkout, so the repo can sit anywhere on the pod volume.

The tooling is Python (standard library only, Python 3.8 or newer, so the Mac's built-in `python3` works). A few `.sh` names are kept as one-line shims so older commands and older checkouts still work; see [Scripts](#scripts).

## Render on a throwaway pod, results to S3

From the Mac, with `python3` and the `aws` CLI installed. Once, run `cp .env.example .env`: the `.env` (git ignores it) sets `AVATAR_S3_URI=s3://avatar-renders-299427288298`, so `--s3` is optional. `--s3` and real environment variables override it. The RunPod API key comes from `$RUNPOD_API_KEY` (environment or `.env`) or, if that is unset, from `runpodctl`'s `~/.runpod/config.toml`. AWS credentials are whatever the `aws` CLI already uses.

```bash
python3 runpod/pod_render.py --dry-run   # GPU plan and pod request
python3 runpod/pod_render.py             # rent, set up, render, upload, terminate
python3 runpod/pod_render.py --transcript my.txt -- --voice persona_c
```

`./runpod/pod_render.sh` takes the same options.

### Quick smoke test (a few minutes, a few cents)

Before spending an hour or two on a real render, check the whole path with `--smoke`:

```bash
python3 runpod/pod_render.py --smoke --dry-run   # plan only
python3 runpod/pod_render.py --smoke             # the real thing
```

It tries every NVIDIA GPU up to $1/hr (any model, Community and Secure, cheapest first, cards the catalog lists without stock last), falling through to the next when one is out of capacity. It clones the repo, runs `nvidia-smi` and a small CUDA matmul with the image's PyTorch, uploads `smoke.txt` and the logs to `s3://…/runs/<timestamp>-smoke/`, prints a 7-day link to `smoke.txt`, and terminates the pod. Setup and the render are skipped. The pod is named `avatar-test-*` (so `--cleanup` covers it), its watchdog fires after 15 minutes instead of 150, and its volume is 10 GB; `--max-minutes` and `--volume-gb` still override those. All the teardown guarantees below apply unchanged.

One process does everything:

1. Reads RunPod's live GPU catalog and tries the cheapest card with stock from an allowlist of 80 GB A100/H100/H200 GPUs (Community or Secure Cloud, at most `--max-price`, default $3.50/hr; about $2.10/hr for an A100 80GB in December 2026). With `--legacy` the allowlist is 16 GB+ Ampere/Ada cards and the default limit is $0.60/hr. `--gpu NAME` (repeatable) and `--cloud` override this.
2. Creates the pod with your global volume at `/workspace` if `RUNPOD_VOLUME_ID` (or `--volume`) is set, otherwise a fresh 200 GB volume (100 GB with `--legacy`), copies `runpod/pod_job.py` onto it, and starts it. The job clones `main` (or `--branch`), runs `setup.sh --skip-echomimic --skip-legacy` (about 70 GB of weights plus ~20 GB of venvs; `--legacy` runs `--skip-echomimic --skip-longcat`), and renders the transcript (default `transcripts/sample.txt`). The launcher talks to the pod through RunPod's exec API, so no SSH key or public IP is needed.
3. Uploads the video, the job's `work/` folder and every log to `s3://…/runs/<timestamp>/`, prints the listing and a 7-day link to the video. `--download` also copies the video to `test-output/<timestamp>/`.
4. Terminates the pod and confirms with the API that it is gone.

**Persistent setup with a global volume.** Setup takes about an hour on a fresh volume, roughly half the cost of a render. Create a global volume in the RunPod console (Storage) and put its id in `.env` as `RUNPOD_VOLUME_ID`. Every render pod then mounts it at `/workspace`, in any data center. The first run installs everything onto it (about 90 GB: ~68 GB of weights, ~20 GB of venvs). Later runs update the checkout to the branch's latest commit, and setup only installs what is missing. After a successful upload the job deletes that run's video and `work/` folder from the volume, so it does not fill up. Only one pod may use the volume at a time: the launcher refuses to start while another `avatar-*` pod is up. `--volume ID` picks another volume, and `--no-volume` falls back to a fresh pod volume.

The pod never gets your AWS keys. The script mints a federation token that can only write under that run's S3 prefix and expires 30 minutes after the pod's own deadline.

The pod is always torn down:

- When the script ends for any reason (success, failure, Ctrl-C, `kill`, closed terminal) it terminates the pod and checks the API until it is gone. If it cannot confirm that, it prints a loud warning. A Ctrl-C while the pod is being deleted is ignored once; a second one gives up on the delete and leaves it to the watchdog. If it is stopped while a create call is still in flight, it looks the pod up by name and deletes it.
- The pod also runs its own watchdog that deletes it after `--max-minutes` (default 180; 150 with `--legacy`), even if the Mac sleeps or the script is killed outright with `kill -9`.
- `python3 runpod/pod_render.py --cleanup` terminates every pod named `avatar-job-*` or `avatar-test-*`.

`--keep` leaves a successful pod up for poking around (the watchdog still deletes it). See `--help`.

## Rent the pod

1. In the RunPod console, open **Storage** and create a **network volume**. Pick a data center that has an **RTX A5000** or an **RTX 4090**. **100 GB**, standard tier, is enough (models, virtualenvs, and a few renders). Network volumes exist only on **Secure Cloud**.
2. Open **Pods → Deploy**. Select that network volume. The GPU list shrinks to cards in the same data center.
3. GPU:
   - **RTX A5000 (24 GB)** is the cheap Secure Cloud choice. As of 26 November 2026 it was about **$0.27/hr**. 16 GB is enough for the default pipeline, because each stage loads, runs, and gets out of the way. 24 GB is more comfortable.
   - **RTX 4090 (24 GB)** is the fast choice. Secure Cloud was about **$0.89/hr**; Community Cloud was about **$0.34/hr**, but Community Cloud cannot attach a network volume.
   - A **48 GB** card (A40, RTX A6000, L40) is worth it for EchoMimic experiments or if a 16 GB card runs out of memory. It is not needed for the default 512 px Sam render.
4. Template: search **PyTorch** and pick the official **Runpod PyTorch** template. Any current CUDA 12 image is fine. This repo installs its own PyTorch in separate virtualenvs.
5. Turn on **SSH terminal access** and paste your public key (`~/.ssh/id_ed25519.pub`) before you deploy. Container disk can stay small. The network volume mounts at `/workspace` and is the disk that survives a stop.
6. Deploy on-demand. Prices move; check [runpod.io/pricing](https://www.runpod.io/pricing) before you leave a pod up.

A Community Cloud 4090 is cheaper per hour, but it has no network volume. Its volume disk survives **Stop** and is deleted when you **Terminate** the pod, so you would run setup again next time. Use Secure Cloud when you want the models to still be there on the next pod.

## SSH in

On the pod's **Connect** tab, use **SSH over exposed TCP** (the command with a public IP and a port). That one supports `scp`. The `ssh.runpod.io` proxy does not.

It looks like this, with your IP, port, and key:

```bash
ssh root@213.192.6.97 -p 40180 -i ~/.ssh/id_ed25519
```

## First boot

Paste this on the pod. It clones the repo onto the volume and installs everything. The first run downloads tens of gigabytes. Re-running it is safe: finished steps are skipped.

```bash
cd /workspace && git clone https://github.com/pborgen/RunPod.git && cd RunPod && bash runpod/setup.sh
```

Skip the optional EchoMimic weights (about 12 GB, not used by any render) and the old SadTalker/LivePortrait/MuseTalk stack with:

```bash
bash runpod/setup.sh --skip-echomimic --skip-legacy
```

Use `--skip-longcat` instead of `--skip-legacy` for the old pipeline only (no LongCat-Video-Avatar or Qwen3-TTS, about 70 GB less).

Stopping a pod wipes the container disk and keeps `/workspace`. `ffmpeg`, Python, the virtualenvs, and the weights are installed under the repo on that volume, so the next start does not need a full setup. If a brand-new container is missing a system library, run `bash runpod/setup.sh` again. It will not re-download weights that are already there.

## Render

On the pod:

```bash
cd /workspace/RunPod
./make_video.sh transcripts/sample.txt output/sam.mp4
```

That is Sam: Qwen3-TTS cloning voice C, LongCat-Video-Avatar 1.6 at 720p, 512 px, transparent. Your own script:

```bash
./make_video.sh /workspace/RunPod/work/inbox/script.txt output/script.mp4
```

Other faces and voices:

```bash
./make_video.sh transcripts/sample.txt output/priya.mp4 --face persona/faces3/priya.png --voice persona_b
./make_video.sh transcripts/sample.txt output/me.mp4 --voice-ref me.wav --voice-ref-text "Exact words in me.wav."
./make_video.sh transcripts/sample.txt output/old.mp4 --motion musetalk --tts kokoro   # the old pipeline
```

LongCat renders in segments: 3.7 s for the first and 3.2 s for each one after it, so long scripts take proportionally longer. The encode step scales LongCat's output to `--output-size` pixels high and keeps its aspect ratio.

| Flag | Default | Values |
| --- | --- | --- |
| `--face` | `persona/face.png` (Sam) | any still |
| `--tts` | `qwen3` | `qwen3` (Qwen3-TTS 1.7B voice clone) or `kokoro` |
| `--voice` | `persona_c` | Kokoro id, `persona_a` / `persona_b` / `persona_c`, a blend like `am_puck:0.6,am_liam:0.4`, or a `.pt` path. With `qwen3`, the voice it clones |
| `--voice-ref` | none | `qwen3`: clone this WAV (5–15 s, clean speech) instead of a Kokoro voice |
| `--voice-ref-text` | none | exact words spoken in `--voice-ref` |
| `--motion` | `longcat` | `longcat` (LongCat-Video-Avatar 1.6), or the old `musetalk`, `natural` (no MuseTalk), `still` |
| `--resolution` | `720p` | `longcat`: `720p` or `480p` |
| `--prompt` | a head-and-shoulders description | `longcat`: the scene text it is conditioned on |
| `--liveliness` | `1.3` | LivePortrait expression multiplier |
| `--mouth-margin` | `10` | MuseTalk jaw room |
| `--output-size` | `512` | final height in pixels |
| `--background` | `transparent` | `transparent`, `green`, `none` |
| `--alpha` | `none` | `webm`, `mov`, `both`. `transparent` forces `both` |
| `--size` | `256` | SadTalker size, `256` or `512` |
| `--pose-style` | `0` | `0`–`45` |
| `--expression-scale` | `1.0` | SadTalker expression |
| `--speed` | `1.0` | Kokoro speech rate (also the cloned reference's) |
| `--matte-model` | `resnet50` | `resnet50` or `mobilenetv3` |
| `--no-enhance` | off | still mode: skip GFPGAN |
| `--keep-temp` | off | keep the work folder |
| `--dry-run` | off | print the plan, do not render |

`./make_video.sh --help` lists the same flags. `-Voice` and `--Voice` work too.

The last line of a successful run is `OUTPUT=/full/path/out.mp4`.

### New faces

RealVisXL V5. This overwrites PNGs in the persona folders. It does not replace `persona/face.png`.

```bash
./gen_faces.sh --list
./gen_faces.sh --dry-run --set faces2
./gen_faces.sh --set faces2
./gen_faces.sh --set priya --only priya_charcoal_7302
```

`--set` is `faces` (maya, walter, kai, elena), `faces2` (jordan, sam, priya, marcus), `priya`, or `all`.

## Copy the files back to the Mac

Use the same IP, port, and key as SSH. `scp` uses `-P` (capital P) for the port.

```bash
scp -P 40180 -i ~/.ssh/id_ed25519 root@213.192.6.97:/workspace/RunPod/output/sam.mp4 .
scp -P 40180 -i ~/.ssh/id_ed25519 root@213.192.6.97:/workspace/RunPod/output/sam.webm .
scp -P 40180 -i ~/.ssh/id_ed25519 root@213.192.6.97:/workspace/RunPod/output/sam.mov .
```

Or, from the Mac, one command that uploads a transcript, renders, and downloads the mp4, webm, and mov:

```bash
export RUNPOD_HOST=root@213.192.6.97
export RUNPOD_PORT=40180
export RUNPOD_KEY="$HOME/.ssh/id_ed25519"
python3 runpod/render_from_mac.py transcript.txt ~/Desktop/sam.mp4
```

Extra render flags go after the two paths: `python3 runpod/render_from_mac.py script.txt ~/Desktop/priya.mp4 --face persona/faces3/priya.png`.

`runpodctl` works too, if you would rather not use `scp`. On the pod, `cd /workspace/RunPod/output` and run `runpodctl send sam.mp4`. On the Mac, run the `runpodctl receive` command it prints.

## Stop the pod

In the console, open the pod and click **Stop**. GPU billing stops. The network volume keeps a small storage charge (standard tier was about $0.07/GB/month under 1 TB) and keeps the models. **Terminate** deletes the pod and does not delete the volume. Do not delete the volume unless you want to download everything again.

## What setup installs

Pinned commits:

| Folder | Repo | Commit |
| --- | --- | --- |
| `LongCat-Video` | meituan-longcat/LongCat-Video | `58eb336edc5c8c63389838727e40b8c18434e54e` |
| `SadTalker` | OpenTalker/SadTalker | `cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8` |
| `LivePortrait` | KwaiVGI/LivePortrait | `9b294b3d0536135442ea73cb01e6cb3ca7029dd3` |
| `MuseTalk` | TMElyralab/MuseTalk | `c7513c27150a86d8c11222a5058940269fd06196` |
| `EchoMimic` | antgroup/echomimic | `c32b3a557003f84ead1483a2d2386035685d984d` |

Separate virtualenvs, because the stacks pin different PyTorch builds: `longcat-venv` (torch 2.6 + CUDA 12.4, flash-attn 2.7.4), `qwen3tts-venv` (qwen-tts 0.1.1), `tts-venv` (Kokoro, Python 3.12), `sadtalker-venv`, `lp-venv` (LivePortrait and background matting), `imggen-venv` (RealVisXL), `musetalk-venv` (torch 2.0.1 + mmcv), `echomimic-venv`. Weights go under those checkouts and `models/`, on the volume. Nothing in that list is committed.

Weights for the default render: `meituan-longcat/LongCat-Video-Avatar-1.6` without its INT8 copy, the text encoder, tokenizer and VAE from `meituan-longcat/LongCat-Video` (its 54 GB DiT is skipped), and `Qwen/Qwen3-TTS-12Hz-1.7B-Base`. All MIT or Apache 2.0.

EchoMimic is downloaded and its venv is built only without `--skip-echomimic`. `make_video.sh` does not call it.

Kokoro TTS uses torch 2.11 + CUDA 12.8 when the pod driver is 570 or newer. On an older driver, setup drops to torch 2.6 + CUDA 12.4, or torch 2.5 + CUDA 12.1, and says so.

## If something fails

- `libGL.so.1: cannot open shared object file` — on the pod, `apt-get update && apt-get install -y libgl1 libglib2.0-0`, or just `bash runpod/setup.sh`.
- CUDA not available in the Kokoro venv — the driver is older than the torch build. Re-run `bash runpod/setup.sh`. It picks a torch build the driver can run.
- A stage fails — the script keeps `work/<job>/` and prints the last lines of `log.txt`.
- Setup is idempotent. Delete one virtualenv (`rm -rf tts-venv`) and re-run setup to rebuild just that one. Delete a weight file to download it again.

## Scripts

Everything is Python. The `.sh` files that remain are one-line shims, kept so existing commands, running pod jobs, and pods with an older checkout keep working.

| Command | Implementation | Runs on |
| --- | --- | --- |
| `python3 runpod/pod_render.py` (or `./runpod/pod_render.sh`) | `runpod/pod_render.py` | Mac |
| `python3 runpod/render_from_mac.py` | `runpod/render_from_mac.py` | Mac |
| `./make_video.sh` (or `python3 runpod/make_video.py`) | `runpod/make_video.py` | pod |
| `./gen_faces.sh` (or `python3 runpod/gen_faces.py`) | `runpod/gen_faces.py` | pod |
| `bash runpod/setup.sh` (or `python3 runpod/setup_pod.py`) | `runpod/setup_pod.py`, `runpod/download_weights.py` | pod |
| started by `pod_render.py` | `runpod/pod_job.py` | pod |

Two bits stay shell on purpose:

- `runpod/setup.sh` installs `python3` with apt if a bare image lacks it, then hands over to `setup_pod.py`.
- The pod's start command (the self-delete watchdog) is a `bash -c` string inside `pod_render.py`, because it runs as the container's entrypoint before anything else exists.

Tests use a fake RunPod API and a fake `aws` CLI, so they rent nothing and need no network:

```bash
python3 -m unittest discover runpod/tests
```
