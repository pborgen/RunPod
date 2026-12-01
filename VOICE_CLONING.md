# Voice cloning (not installed yet)
When Paul sends a clean 10-30 s recording (WAV, one speaker, no music/noise) plus the exact words spoken:
1. uv venv clone-venv --python 3.11
2. uv pip install --python clone-venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu124
3. uv pip install --python clone-venv\Scripts\python.exe f5-tts      (downloads ~1.3 GB F5-TTS weights on first run)
4. Test: clone-venv\Scripts\f5-tts_infer-cli.exe --model F5TTS_v1_Base --ref_audio voices\ref.wav --ref_text "exact words" --gen_file script.txt --output_dir work\clone
5. Wire into make_video.ps1 as -Voice clone:<ref.wav> (TTS step swaps Kokoro for F5-TTS; rest of pipeline unchanged).
Fits easily in 16 GB VRAM; ~real-time or faster on the RTX 4060 Ti. Only clone a voice you have rights to.
