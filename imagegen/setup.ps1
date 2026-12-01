$ErrorActionPreference = 'Continue'
Set-Location C:\Users\pborg\avatar-studio
uv venv imggen-venv --python 3.10
uv pip install --python imggen-venv\Scripts\python.exe torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python imggen-venv\Scripts\python.exe diffusers==0.31.0 transformers==4.46.3 accelerate safetensors "huggingface_hub<0.26" pillow
imggen-venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; p=s('SG161222/RealVisXL_V5.0', allow_patterns=['*.json','*.txt','*fp16.safetensors']); print('DL', p)"
Write-Output "SETUP_DONE"
