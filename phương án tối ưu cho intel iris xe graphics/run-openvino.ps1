$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$app = Join-Path $PSScriptRoot "yolo_viewer_openvino.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Chưa có OpenVINO .venv. Hãy chạy install-openvino.bat trước."
}

if (-not (Test-Path -LiteralPath $app)) {
    throw "Không tìm thấy yolo_viewer_openvino.py."
}

& $python $app
