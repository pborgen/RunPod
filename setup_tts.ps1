$ErrorActionPreference = 'Continue'
Set-Location C:\Users\pborg\avatar-studio
uv venv tts-venv --python 3.12
uv pip install --python tts-venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python tts-venv\Scripts\python.exe "kokoro>=0.9.4" soundfile "misaki[en]"
tts-venv\Scripts\python.exe -c "import torch,kokoro;print('TTS OK', torch.__version__, torch.cuda.is_available())"
