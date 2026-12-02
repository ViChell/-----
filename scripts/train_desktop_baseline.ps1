$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    $yolo = '.\.venv\Scripts\yolo.exe'
    if (-not (Test-Path -LiteralPath $yolo)) {
        throw 'Ultralytics executable not found in .venv.'
    }

    $trainArgs = @(
        'detect'
        'train'
        'model=yolo11s.pt'
        'data=dataset.yaml'
        'epochs=20'
        'imgsz=640'
        'batch=2'
        'device=cpu'
        'workers=0'
        'project=runs/desktop_training'
        'name=traffic_baseline_20e'
    )

    & $yolo @trainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
