from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo11n.pt"


class YoloViewer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("YOLO11n - Phát hiện người - dành cho camera drone và thử nghiệm tại cam laptop")
        self.root.geometry("1180x820")
        self.root.minsize(760, 520)
        self.surface = "#0b1220"
        self.toolbar_surface = "#111c2e"
        self.text = "#e5eefb"
        self.muted = "#9fb0c7"
        self.root.configure(background=self.surface)

        self.model: YOLO | None = None
        self.original: object | None = None
        self.result: object | None = None
        self.current_path: Path | None = None
        self.tk_image: ImageTk.PhotoImage | None = None
        self.camera: cv2.VideoCapture | None = None
        self.camera_thread: threading.Thread | None = None
        self.camera_stop = threading.Event()
        self.camera_running = False

        toolbar = tk.Frame(root, background=self.toolbar_surface, padx=12, pady=10)
        toolbar.pack(fill="x")
        self.open_button = self.make_button(toolbar, "Mở ảnh", self.open_image, "#2563eb", "#3b82f6")
        self.open_button.pack(side="left")
        self.camera_button = self.make_button(
            toolbar, "Bật camera laptop", self.toggle_camera, "#0f766e", "#14b8a6"
        )
        self.camera_button.pack(side="left", padx=(8, 0))
        self.detect_button = self.make_button(
            toolbar, "Dò người bằng YOLO11n", self.detect, "#2563eb", "#3b82f6", state="disabled"
        )
        self.detect_button.pack(side="left", padx=(8, 0))
        self.save_button = self.make_button(
            toolbar, "Lưu ảnh kết quả", self.save_result, "#334155", "#475569", state="disabled"
        )
        self.save_button.pack(side="left", padx=(8, 0))
        tk.Label(
            toolbar,
            text="Ngưỡng",
            background=self.toolbar_surface,
            foreground=self.muted,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(24, 6))
        self.confidence = tk.DoubleVar(value=0.35)
        self.confidence_value = 0.35
        scale_style = ttk.Style(root)
        scale_style.theme_use("clam")
        scale_style.configure(
            "Viewer.Horizontal.TScale",
            background=self.toolbar_surface,
            troughcolor="#26354e",
            bordercolor=self.toolbar_surface,
            lightcolor="#60a5fa",
            darkcolor="#60a5fa",
        )
        ttk.Scale(
            toolbar,
            from_=0.10,
            to=0.95,
            variable=self.confidence,
            orient="horizontal",
            length=130,
            style="Viewer.Horizontal.TScale",
        ).pack(side="left")
        self.confidence_label = tk.Label(
            toolbar,
            text="0.35",
            background=self.toolbar_surface,
            foreground=self.text,
            font=("Segoe UI", 10, "bold"),
        )
        self.confidence_label.pack(side="left", padx=(6, 0))
        self.confidence.trace_add("write", self.update_confidence_label)

        self.canvas = tk.Canvas(root, background="#050b14", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind(
            "<Configure>",
            lambda _event: self.show_image(
                self.result if self.result is not None else self.original,
                cover=self.camera_running,
            ),
        )

        self.status = tk.Label(
            root,
            text="Mở ảnh hoặc bật camera laptop để bắt đầu.",
            background=self.surface,
            foreground=self.muted,
            anchor="w",
            padx=12,
            pady=7,
            font=("Segoe UI", 9),
        )
        self.status.pack(fill="x")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def make_button(
        self,
        parent: tk.Misc,
        text: str,
        command: object,
        background: str,
        hover_background: str,
        state: str = "normal",
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            state=state,
            background=background,
            foreground=self.text,
            activebackground=hover_background,
            activeforeground="#ffffff",
            disabledforeground="#6b7b91",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            padx=13,
            pady=7,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        )

        def on_enter(_event: object) -> None:
            if str(button["state"]) != "disabled":
                button.configure(background=hover_background)

        def on_leave(_event: object) -> None:
            if str(button["state"]) != "disabled":
                button.configure(background=background)

        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)
        return button

    def update_confidence_label(self, *_args: object) -> None:
        self.confidence_value = self.confidence.get()
        self.confidence_label.configure(text=f"{self.confidence_value:.2f}")

    def open_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả tệp", "*.*")],
        )
        if not filename:
            return

        image = cv2.imread(filename)
        if image is None:
            messagebox.showerror("Không mở được ảnh", "OpenCV không đọc được tệp ảnh này.")
            return

        self.current_path = Path(filename)
        self.original = image
        self.result = None
        self.detect_button.configure(state="normal")
        self.save_button.configure(state="disabled")
        self.show_image(image)
        self.status.configure(text=f"Đã mở: {self.current_path.name} | Nhấn 'Dò người bằng YOLO11n'.")

    def detect(self) -> None:
        if self.original is None:
            return

        try:
            self.status.configure(text="Đang tải YOLO11n và phân tích trên CPU...")
            self.root.update_idletasks()
            if self.model is None:
                self.model = YOLO(str(MODEL_PATH))

            predictions = self.model.predict(
                source=self.original,
                classes=[0],
                conf=self.confidence.get(),
                imgsz=640,
                device="cpu",
                verbose=False,
            )
            annotated, count = self.annotate_persons(self.original, predictions[0])
            self.result = annotated
            self.show_image(self.result)
            self.save_button.configure(state="normal")
            self.status.configure(text=f"Hoàn tất: {count} người | CPU | YOLO11n + OpenCV")
        except Exception as error:
            self.status.configure(text="Phân tích thất bại.")
            messagebox.showerror("Lỗi YOLO", str(error))

    def annotate_persons(self, frame: object, prediction: object) -> tuple[object, int]:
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

    def toggle_camera(self) -> None:
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror(
                "Không mở được camera",
                "Không tìm thấy camera laptop. Kiểm tra quyền Camera của Windows rồi thử lại.",
            )
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera = camera
        self.camera_stop.clear()
        self.camera_running = True
        self.original = None
        self.current_path = None
        self.result = None
        self.camera_button.configure(text="Dừng camera")
        self.detect_button.configure(state="disabled")
        self.save_button.configure(state="disabled")
        self.status.configure(text="Đang mở camera và tải YOLO11n...")
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()

    def camera_loop(self) -> None:
        camera = self.camera
        if camera is None:
            return

        try:
            if self.model is None:
                self.model = YOLO(str(MODEL_PATH))
            previous_time = time.perf_counter()
            while not self.camera_stop.is_set():
                ok, frame = camera.read()
                if not ok:
                    self.root.after(0, self.camera_error, "Không đọc được khung hình từ camera.")
                    return
                frame = cv2.flip(frame, 1)

                predictions = self.model.predict(
                    source=frame,
                    classes=[0],
                    conf=self.confidence_value,
                    imgsz=416,
                    device="cpu",
                    verbose=False,
                )
                annotated, count = self.annotate_persons(frame, predictions[0])
                now = time.perf_counter()
                fps = 1 / max(now - previous_time, 0.001)
                previous_time = now
                self.root.after(0, self.update_camera_view, annotated, count, fps)
        except Exception as error:
            self.root.after(0, self.camera_error, str(error))
        finally:
            camera.release()

    def update_camera_view(self, frame: object, count: int, fps: float) -> None:
        if not self.camera_running:
            return
        self.result = frame
        self.show_image(frame, cover=True)
        self.save_button.configure(state="normal")
        self.status.configure(text=f"Camera laptop | {fps:.1f} FPS | {count} người | CPU | YOLO11n")

    def camera_error(self, message: str) -> None:
        self.stop_camera()
        messagebox.showerror("Lỗi camera", message)

    def stop_camera(self) -> None:
        self.camera_stop.set()
        if self.camera is not None:
            self.camera.release()
        if self.camera_thread and self.camera_thread is not threading.current_thread():
            self.camera_thread.join(timeout=1)
        self.camera = None
        self.camera_thread = None
        self.camera_running = False
        self.camera_button.configure(text="Bật camera laptop")
        self.detect_button.configure(state="normal" if self.original is not None else "disabled")
        self.status.configure(text="Camera đã dừng. Mở ảnh hoặc bật lại camera.")

    def close(self) -> None:
        self.stop_camera()
        self.root.destroy()

    def save_result(self) -> None:
        if self.result is None:
            return

        default_name = f"{self.current_path.stem}_yolo11n.jpg" if self.current_path else "yolo11n_result.jpg"
        filename = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả",
            initialfile=default_name,
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if filename and cv2.imwrite(filename, self.result):
            self.status.configure(text=f"Đã lưu: {Path(filename).name}")

    def show_image(self, image: object | None, cover: bool = False) -> None:
        if image is None or not self.canvas.winfo_exists():
            return

        frame = image
        height, width = frame.shape[:2]
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        if cover:
            scale = max(canvas_width / width, canvas_height / height)
            resized_width = max(canvas_width, int(width * scale))
            resized_height = max(canvas_height, int(height * scale))
            frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
            left = max((resized_width - canvas_width) // 2, 0)
            top = max((resized_height - canvas_height) // 2, 0)
            frame = frame[top : top + canvas_height, left : left + canvas_width]
        else:
            scale = min(canvas_width / width, canvas_height / height, 1.0)
            if scale < 1:
                frame = cv2.resize(
                    frame,
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.tk_image = ImageTk.PhotoImage(Image.fromarray(frame))
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, image=self.tk_image, anchor="center")


if __name__ == "__main__":
    app_root = tk.Tk()
    YoloViewer(app_root)
    app_root.mainloop()
