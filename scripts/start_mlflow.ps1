$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Push-Location $ProjectRoot
try {
    & $Python -m mlflow ui --backend-store-uri mlruns --host 127.0.0.1 --port 5000
}
finally {
    Pop-Location
}
