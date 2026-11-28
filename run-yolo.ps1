$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$app = Join-Path $PSScriptRoot "yolo_viewer_qt.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Chưa có .venv Python 3.11. Hãy cài dependencies trước."
}

& $python $app
