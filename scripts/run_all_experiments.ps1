$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Push-Location $ProjectRoot

try {
    & $Python scripts/train_exp1_word_lr.py
    & $Python scripts/train_exp2_char_lr.py
    & $Python scripts/train_exp3_char_mlp.py
    & $Python scripts/train_exp4_char_cnn.py
    & $Python scripts/train_exp5_s_lstm.py
    & $Python scripts/compare_models.py

    Write-Host "All experiments completed. See results/model_comparison.csv"
}
finally {
    Pop-Location
}
