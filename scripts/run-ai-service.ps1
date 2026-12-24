# Runs the chord-recognition model service (v5.1 + Demucs) on http://127.0.0.1:8001
# Usage (Windows PowerShell 5.1+):  powershell -ExecutionPolicy Bypass -File scripts\run-ai-service.ps1
#   Vocals and drums are stripped with htdemucs_ft (other + bass, as in the training data) before
#   the chord model. The backend asks for it per request; INGEST_AI_SEPARATE=0 in DE/.env turns it off.
#   Uses the system Python when it has CUDA and every package, else a CPU-only AI/.venv (slow).
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$ai = Join-Path $repo 'AI'

# The production model is v5.1. All three files must sit in the same folder: without the
# decoder or the meta file the service would load the encoder as another kind of model.
$name = 'model_v5_1_fullsong_p3'
$files = "$name.onnx", "${name}_decoder.onnx", "$name.meta.json"
$folder = (Join-Path $ai 'results'), (Join-Path $repo 'model') |
    Where-Object { $dir = $_; -not ($files | Where-Object { -not (Test-Path (Join-Path $dir $_)) }) } |
    Select-Object -First 1
if (-not $folder) {
    Write-Error "Model v5.1 not found. Place $($files -join ', ') together in AI\results\ or model\."
    exit 1
}
$model = Join-Path $folder "$name.onnx"

$modules = "'yaml', 'pandas', 'transformers', 'torch', 'torchaudio', 'librosa', 'soundfile', 'onnxruntime', 'fastapi', 'uvicorn', 'multipart', 'demucs'"
$hasModules = "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ($modules)))"
$hasCuda = "import sys, torch, onnxruntime as o; sys.exit(not (torch.cuda.is_available() and 'CUDAExecutionProvider' in o.get_available_providers()))"

$py = $null
$system = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($system) {
    & $system.Source -c $hasModules
    if ($LASTEXITCODE -eq 0) {
        & $system.Source -c $hasCuda
        if ($LASTEXITCODE -eq 0) { $py = $system.Source }
    }
}
if ($py) {
    Write-Host "Using the GPU with $py"
} else {
    Write-Warning 'No Python with CUDA and every package: running on the CPU, stem separation will be slow.'
    $venv = Join-Path $ai '.venv'
    $py = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $py)) {
        uv venv --python 3.11 $venv
        if ($LASTEXITCODE -ne 0) { throw 'uv venv failed' }
    }
    # Also catches a half-finished install and a venv older than the current requirements.
    & $py -c $hasModules
    if ($LASTEXITCODE -ne 0) {
        uv pip install --python $py -r (Join-Path $ai 'requirements-serve.txt') --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
        if ($LASTEXITCODE -ne 0) { throw 'uv pip install failed' }
    }
}

$env:SERVE_USE_DEMUCS = '1'

Push-Location $ai
try {
    & $py -m ai.interfaces.cli.serve_cli --model $model --host 127.0.0.1 --port 8001
} finally {
    Pop-Location
}
