# YOLO11n trên Lenovo ThinkBook 14 G2 ITL

Viewer chính hiện dùng **PySide6** với giao diện desktop dark, camera realtime chạy luồng nền và khung hình tràn viền. Luồng xử lý YOLO11n/OpenCV vẫn giữ nguyên; `yolo_viewer.py` Tkinter cũ được giữ lại làm fallback.

## Cài sạch Python 3.11 bằng CMD

Trả lời câu hỏi copy/paste: **Y**. Các lệnh bên dưới có thể copy/paste theo đúng thứ tự.

Mở **Command Prompt (CMD)**. Khối đầu tiên gỡ các bản Python/launcher/install manager được đăng ký với `winget`, sau đó cài đúng Python 3.11. Đây là thao tác gỡ phần mềm; không chạy nếu máy còn ứng dụng khác cần Python.

Cách nhanh hơn là chạy file [reinstall-python311.bat](<D:/camera yolo v1/reinstall-python311.bat>) trong thư mục project. File tự tìm các bản Python khác 3.11, hiển thị danh sách và hỏi xác nhận trước khi gỡ; sau đó tự cài Python 3.11. Tôi không chạy file này trong lúc chỉnh tài liệu.

```cmd
winget list --name Python
winget uninstall --id Python.Python.3.11 --exact --silent --accept-source-agreements
winget uninstall --id Python.Python.3.12 --exact --silent --accept-source-agreements
winget uninstall --id Python.Python.3.15 --exact --silent --accept-source-agreements
winget uninstall --id 9NCVDN91XZQP --exact --silent --accept-source-agreements
winget uninstall --id Python.PythonInstallManager --exact --silent --accept-source-agreements
winget uninstall --id Python.Launcher --exact --silent --accept-source-agreements
winget install --id Python.Python.3.11 --exact --scope user --accept-source-agreements --accept-package-agreements
py -0p
py -3.11 --version
```

`winget list --name Python` là bước kiểm tra. Nếu danh sách còn một ID Python khác, gỡ thêm bằng lệnh sau và thay `<ID>` bằng ID thực tế:

```cmd
winget uninstall --id <ID> --exact --silent --accept-source-agreements
```

Không tự xóa thư mục Python hoặc registry bằng `rmdir`/`reg delete`; hãy dùng uninstaller của `winget` để tránh làm hỏng Python Launcher.

## Cài môi trường YOLO11n

Trong CMD, chuyển đến đúng thư mục project rồi chạy lần lượt:

Cách tiện nhất: double-click [install-requirements.bat](<D:/camera yolo v1/install-requirements.bat>). File sẽ tự tạo `.venv` bằng Python 3.11 nếu chưa có, cài toàn bộ `requirements.txt` và chạy `pip check`. Nó không cài thư viện vào Python hệ thống.

```cmd
cd /d "D:\camera yolo v1"
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run-yolo.ps1"
```

Các lệnh trên chỉ tạo môi trường `.venv`, cài thư viện theo `requirements.txt`, kiểm tra dependency và chạy viewer. Không cần chạy lại mỗi lần dùng; sau khi đã cài xong, mỗi lần sau chỉ cần:

```cmd
cd /d "D:\camera yolo v1"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run-yolo.ps1"
```

Ứng dụng desktop mở ảnh hoặc đọc camera laptop realtime, dùng YOLO11n lọc người (`person`) và vẽ box bằng OpenCV. Camera USB UVC thường cũng hoạt động qua thiết bị camera số 0.

Lần chạy đầu sẽ tự tải `yolo11n.pt` nếu model chưa có. Có thể kéo **Ngưỡng** để thay đổi confidence.

Ứng dụng chủ động chạy `device="cpu"` vì Intel Iris Xe không phải CUDA GPU. CPU i7-1165G7 và model `n` nhẹ phù hợp với máy 8 GB RAM.
