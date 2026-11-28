# YOLO11n OpenVINO cho Intel Iris Xe

Đây là viewer độc lập. Nó không sửa hoặc dùng `.venv` của project root.

## Cài một lần

Double-click `install-openvino.bat`. File sẽ:

1. Tạo `.venv` riêng bằng Python 3.11.
2. Cài OpenVINO, PySide6, Ultralytics và OpenCV từ `requirements-openvino.txt`.
3. Sao chép `yolo11n.pt` từ root vào thư mục này.
4. Export thành `yolo11n_openvino_model` để suy luận bằng OpenVINO.

## Chạy

Double-click `run-openvino.ps1` hoặc chạy trong PowerShell:

```powershell
.\run-openvino.ps1
```

Viewer có cùng luồng với bản root: mở ảnh, dò class `person`, camera realtime lật ngang, box OpenCV, confidence, FPS và lưu ảnh. OpenVINO chọn GPU Intel nếu thấy thiết bị `GPU`; nếu driver không expose GPU, viewer báo và dùng CPU.

Thư mục này dùng model/cache/dependency riêng. Bản root vẫn chạy bằng `run-yolo.ps1` như trước.
