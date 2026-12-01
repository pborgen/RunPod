$ErrorActionPreference = 'Continue'
Set-Location C:\Users\pborg\avatar-studio
git clone https://github.com/OpenTalker/SadTalker.git
uv venv sadtalker-venv --python 3.10
uv pip install --python sadtalker-venv\Scripts\python.exe torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
