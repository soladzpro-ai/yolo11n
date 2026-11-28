from pathlib import Path
import sys
import threading
import time

import cv2
from ultralytics import YOLO
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo11n.pt"


def annotate_persons(frame: object, prediction: object) -> tuple[object, int]:
    annotated = frame.copy()
    count = 0
    for box in prediction.boxes:
        x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 80), 3)
        cv2.putText(
            annotated,
            f"person {confidence:.2f}",
            (x1, max(y1 - 10, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (40, 220, 80),
            2,
            cv2.LINE_AA,
        )
        count += 1
    return annotated, count


class CameraWorker(QObject):
    frame_ready = Signal(object, int, float)
    error = Signal(str)
    finished = Signal()

    def __init__(self, model_path: Path, confidence: float) -> None:
        super().__init__()
        self.model_path = model_path
        self._confidence = confidence
        self._confidence_lock = threading.Lock()
        self._running = True

    def stop(self) -> None:
        self._running = False

    def set_confidence(self, confidence: float) -> None:
        with self._confidence_lock:
            self._confidence = confidence

    def confidence(self) -> float:
        with self._confidence_lock:
            return self._confidence

    @Slot()
    def run(self) -> None:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            self.error.emit("Không tìm thấy camera laptop hoặc camera chưa được cấp quyền.")
            self.finished.emit()
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        try:
            model = YOLO(str(self.model_path))
            previous_time = time.perf_counter()
            while self._running:
                ok, frame = camera.read()
                if not ok:
                    self.error.emit("Không đọc được khung hình từ camera.")
                    break

                frame = cv2.flip(frame, 1)
                predictions = model.predict(
                    source=frame,
                    classes=[0],
                    conf=self.confidence(),
                    imgsz=416,
                    device="cpu",
                    verbose=False,
                )
                annotated, count = annotate_persons(frame, predictions[0])
                now = time.perf_counter()
                fps = 1 / max(now - previous_time, 0.001)
                previous_time = now
                self.frame_ready.emit(annotated, count, fps)
        except Exception as error:
            if self._running:
                self.error.emit(str(error))
        finally:
            camera.release()
            self.finished.emit()


class VideoCanvas(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self._image: QImage | None = None
        self._cover = False
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(760, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #050b14; border: 0;")

    def set_frame(self, frame: object, cover: bool = False) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        self._image = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._cover = cover
        self.update()

    def clear_frame(self) -> None:
        self._image = None
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), "#050b14")
        if self._image is None:
            painter.setPen("#60718b")
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Mở ảnh hoặc bật camera để bắt đầu")
            return

        mode = (
            Qt.AspectRatioMode.KeepAspectRatioByExpanding
            if self._cover
            else Qt.AspectRatioMode.KeepAspectRatio
        )
        pixmap = QPixmap.fromImage(self._image).scaled(
            self.size(),
            mode,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - pixmap.width()) // 2
        y = (self.height() - pixmap.height()) // 2
        painter.drawPixmap(x, y, pixmap)


class YoloViewerQt(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.model: YOLO | None = None
        self.original: object | None = None
        self.result: object | None = None
        self.current_path: Path | None = None
        self.confidence_value = 0.35
        self.camera_thread: QThread | None = None
        self.camera_worker: CameraWorker | None = None
        self.camera_running = False

        self.setWindowTitle("YOLO11n Vision Desk")
        self.resize(1280, 820)
        self.setMinimumSize(920, 620)
        self.setStyleSheet(
            """
            QMainWindow, QWidget#root { background: #0b1220; color: #e5eefb; }
            QFrame#toolbar { background: #111c2e; border-bottom: 1px solid #20304a; }
            QLabel#eyebrow { color: #66e6ca; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
            QLabel#title { color: #f4f8ff; font-size: 17px; font-weight: 700; }
            QLabel#subtitle, QLabel#status { color: #9fb0c7; font-size: 11px; }
            QLabel#status { background: #0b1220; }
            QLabel#confidence { color: #e5eefb; font-size: 11px; font-weight: 700; }
            QPushButton {
                color: #eaf2ff;
                background: #2563eb;
                border: 0;
                border-radius: 8px;
                padding: 10px 14px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton:hover { background: #3b82f6; }
            QPushButton:pressed { background: #1d4ed8; }
            QPushButton:disabled { color: #6b7b91; background: #26354e; }
            QPushButton#cameraButton { background: #0f766e; }
            QPushButton#cameraButton:hover { background: #14b8a6; }
            QPushButton#saveButton { background: #334155; }
            QPushButton#saveButton:hover { background: #475569; }
            QSlider::groove:horizontal { height: 4px; background: #26354e; border-radius: 2px; }
            QSlider::handle:horizontal { width: 14px; margin: -5px 0; background: #60a5fa; border-radius: 7px; }
            QSlider::sub-page:horizontal { background: #2563eb; border-radius: 2px; }
            """
        )

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(20, 14, 20, 14)
        toolbar_layout.setSpacing(9)

        brand = QVBoxLayout()
        brand.setSpacing(1)
        eyebrow = QLabel("VISION DESK  /  PERSON DETECTION")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("YOLO11n Vision Desk")
        title.setObjectName("title")
        subtitle = QLabel("CPU inference · OpenCV camera pipeline")
        subtitle.setObjectName("subtitle")
        brand.addWidget(eyebrow)
        brand.addWidget(title)
        brand.addWidget(subtitle)
        toolbar_layout.addLayout(brand)
        toolbar_layout.addStretch(1)

        self.open_button = self.make_button("Mở ảnh", self.open_image)
        toolbar_layout.addWidget(self.open_button)
        self.camera_button = self.make_button("Bật camera laptop", self.toggle_camera, "cameraButton")
        toolbar_layout.addWidget(self.camera_button)
        self.detect_button = self.make_button("Dò người bằng YOLO11n", self.detect)
        self.detect_button.setEnabled(False)
        toolbar_layout.addWidget(self.detect_button)
        self.save_button = self.make_button("Lưu ảnh kết quả", self.save_result, "saveButton")
        self.save_button.setEnabled(False)
        toolbar_layout.addWidget(self.save_button)

        confidence_text = QLabel("NGƯỠNG")
        confidence_text.setObjectName("subtitle")
        toolbar_layout.addSpacing(10)
        toolbar_layout.addWidget(confidence_text)
        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(10, 95)
        self.confidence_slider.setValue(35)
        self.confidence_slider.setFixedWidth(120)
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)
        toolbar_layout.addWidget(self.confidence_slider)
        self.confidence_label = QLabel("0.35")
        self.confidence_label.setObjectName("confidence")
        self.confidence_label.setFixedWidth(32)
        toolbar_layout.addWidget(self.confidence_label)
        layout.addWidget(toolbar)

        self.canvas = VideoCanvas()
        layout.addWidget(self.canvas, 1)

        self.status = QLabel("Mở ảnh hoặc bật camera laptop để bắt đầu.")
        self.status.setObjectName("status")
        self.status.setContentsMargins(20, 8, 20, 8)
        layout.addWidget(self.status)

    @staticmethod
    def make_button(text: str, callback: object, object_name: str = "") -> QPushButton:
        button = QPushButton(text)
        if object_name:
            button.setObjectName(object_name)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(callback)
        return button

    def on_confidence_changed(self, value: int) -> None:
        self.confidence_value = value / 100
        self.confidence_label.setText(f"{self.confidence_value:.2f}")
        if self.camera_worker is not None:
            self.camera_worker.set_confidence(self.confidence_value)

    def open_image(self) -> None:
        if self.camera_running:
            self.stop_camera()
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh",
            "",
            "Ảnh (*.jpg *.jpeg *.png *.bmp *.webp);;Tất cả tệp (*.*)",
        )
        if not filename:
            return

        image = cv2.imread(filename)
        if image is None:
            QMessageBox.critical(self, "Không mở được ảnh", "OpenCV không đọc được tệp ảnh này.")
            return

        self.current_path = Path(filename)
        self.original = image
        self.result = None
        self.detect_button.setEnabled(True)
        self.save_button.setEnabled(False)
        self.canvas.set_frame(image)
        self.status.setText(f"Đã mở: {self.current_path.name}  ·  Nhấn Dò người để phân tích")

    def detect(self) -> None:
        if self.original is None:
            return

        try:
            self.detect_button.setEnabled(False)
            self.status.setText("Đang tải YOLO11n và phân tích trên CPU...")
            QApplication.processEvents()
            if self.model is None:
                self.model = YOLO(str(MODEL_PATH))
            predictions = self.model.predict(
                source=self.original,
                classes=[0],
                conf=self.confidence_value,
                imgsz=640,
                device="cpu",
                verbose=False,
            )
            self.result, count = annotate_persons(self.original, predictions[0])
            self.canvas.set_frame(self.result)
            self.save_button.setEnabled(True)
            self.status.setText(f"Hoàn tất: {count} người  ·  CPU  ·  YOLO11n + OpenCV")
        except Exception as error:
            self.status.setText("Phân tích thất bại.")
            QMessageBox.critical(self, "Lỗi YOLO", str(error))
        finally:
            self.detect_button.setEnabled(self.original is not None and not self.camera_running)

    def toggle_camera(self) -> None:
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        self.camera_running = True
        self.original = None
        self.current_path = None
        self.result = None
        self.open_button.setEnabled(False)
        self.detect_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.camera_button.setText("Dừng camera")
        self.status.setText("Đang mở camera và tải YOLO11n...")

        self.camera_thread = QThread(self)
        self.camera_worker = CameraWorker(MODEL_PATH, self.confidence_value)
        self.camera_worker.moveToThread(self.camera_thread)
        self.camera_thread.started.connect(self.camera_worker.run)
        self.camera_worker.frame_ready.connect(self.update_camera_view)
        self.camera_worker.error.connect(self.camera_error)
        self.camera_worker.finished.connect(self.camera_thread.quit)
        self.camera_worker.finished.connect(self.camera_worker.deleteLater)
        self.camera_thread.finished.connect(self.camera_thread.deleteLater)
        self.camera_thread.start()

    @Slot(object, int, float)
    def update_camera_view(self, frame: object, count: int, fps: float) -> None:
        if not self.camera_running:
            return
        self.result = frame
        self.canvas.set_frame(frame, cover=True)
        self.save_button.setEnabled(True)
        self.status.setText(f"Camera laptop  ·  {fps:.1f} FPS  ·  {count} người  ·  CPU  ·  YOLO11n")

    @Slot(str)
    def camera_error(self, message: str) -> None:
        self.stop_camera()
        self.status.setText("Camera gặp lỗi.")
        QMessageBox.critical(self, "Lỗi camera", message)

    def stop_camera(self) -> None:
        worker = self.camera_worker
        thread = self.camera_thread
        self.camera_running = False
        if worker is not None:
            worker.stop()
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait(2000)
        self.camera_worker = None
        self.camera_thread = None
        self.open_button.setEnabled(True)
        self.camera_button.setText("Bật camera laptop")
        self.detect_button.setEnabled(self.original is not None)
        self.status.setText("Camera đã dừng. Mở ảnh hoặc bật lại camera.")

    def save_result(self) -> None:
        if self.result is None:
            return

        default_name = f"{self.current_path.stem}_yolo11n.jpg" if self.current_path else "yolo11n_result.jpg"
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu ảnh kết quả",
            default_name,
            "JPEG (*.jpg);;PNG (*.png)",
        )
        if filename and cv2.imwrite(filename, self.result):
            self.status.setText(f"Đã lưu: {Path(filename).name}")

    def closeEvent(self, event: object) -> None:
        self.stop_camera()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    viewer = YoloViewerQt()
    viewer.show()
    sys.exit(app.exec())
