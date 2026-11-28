from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo11n.pt"
OPENVINO_DIR = ROOT / "yolo11n_openvino_model"
OPENVINO_XML = OPENVINO_DIR / "yolo11n.xml"


if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")

if OPENVINO_XML.exists():
    print(f"OpenVINO model already exists: {OPENVINO_DIR}")
else:
    print("Exporting yolo11n.pt to OpenVINO FP32...")
    model = YOLO(str(MODEL_PATH))
    exported = model.export(format="openvino", imgsz=416, dynamic=False, nms=False)
    print(f"Export complete: {exported}")
