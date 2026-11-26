$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Push-Location $ProjectRoot

try {
    & $Python -m divergence_meter.data.download
    & $Python -m divergence_meter.data.synthetic --count 5000 --seed 2026
    & $Python -m divergence_meter.data.prepare --seed 2026

    Write-Host "Dataset pipeline completed. See data/splits/dataset_statistics.json"
}
finally {
    Pop-Location
}
