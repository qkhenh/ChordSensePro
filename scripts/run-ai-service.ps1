# Runs the chord-recognition model service (CPU, no Demucs) on http://127.0.0.1:8001
# Usage (Windows PowerShell 5.1+):  powershell -File scripts\run-ai-service.ps1
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$ai = Join-Path $repo 'AI'
$model = Join-Path $repo 'model\model_v5_1_fullsong_p3.onnx'

if (-not (Test-Path $model)) {
    Write-Error "Model file not found: $model. Place model_v5_1_fullsong_p3.onnx (and its .meta.json and _decoder.onnx) in the model/ folder."
    exit 1
}

$venv = Join-Path $ai '.venv'
$py = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $py)) {
    Push-Location $ai
    try {
        uv venv --python 3.11 .venv
        if ($LASTEXITCODE -ne 0) { throw 'uv venv failed' }
        uv pip install --python $py -r requirements-serve.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
        if ($LASTEXITCODE -ne 0) { throw 'uv pip install failed' }
    } finally {
        Pop-Location
    }
}

$env:SERVE_PORT = '8001'
$env:SERVE_HOST = '127.0.0.1'
$env:SERVE_USE_DEMUCS = '0'
$env:SERVE_MODEL_PATH = $model

Push-Location $ai
try {
    & $py -m src.serve --no-demucs-preload
} finally {
    Pop-Location
}
