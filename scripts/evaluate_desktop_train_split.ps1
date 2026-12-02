$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $weights = '.\runs\detect\runs\desktop_training\traffic_baseline\weights\best.pt'
    if (-not (Test-Path -LiteralPath $weights)) {
        throw "Checkpoint not found: $weights"
    }

    & '.\.venv\Scripts\yolo.exe' detect val `
        "model=$weights" `
        'data=dataset.yaml' `
        'split=train' `
        'imgsz=640' `
        'batch=2' `
        'device=cpu' `
        'workers=0' `
        'name=desktop_train_split_eval'

    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $LASTEXITCODE" }
}
finally {
    Pop-Location
}