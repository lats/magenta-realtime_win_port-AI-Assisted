# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'use-storage.ps1')
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$TorchRepo = Join-Path $Root '.deps/torch'
$Revision = 'a67c9901523efaeb0b7fae3943547e0e809c0341'
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE)" } }

py -3.12 -m venv $Venv
Check-Exit
$Python = Join-Path $Venv 'Scripts/python.exe'
& $Python -m pip install --upgrade pip
Check-Exit
# Install Windows CUDA wheels, not the parent project's JAX/TFLite stack.
& $Python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
Check-Exit
& $Python -m pip install 'numpy>=1.26,<3' 'safetensors>=0.5,<1' 'sentencepiece>=0.2,<1' 'einops>=0.8,<1' 'huggingface_hub>=0.30,<2'
Check-Exit

if (-not (Test-Path (Join-Path $TorchRepo '.git'))) {
    New-Item -ItemType Directory -Force (Split-Path -Parent $TorchRepo) | Out-Null
    git clone https://github.com/multimodalart/magenta-realtime-torch.git $TorchRepo
    Check-Exit
}
git -C $TorchRepo checkout --detach $Revision
Check-Exit
& $Python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
Check-Exit
Write-Host "Ready. Supply local model checkpoints separately; see windows/README.md."
