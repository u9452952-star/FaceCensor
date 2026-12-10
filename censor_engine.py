"""Core face detection and censoring engine for photos and videos."""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

CensorStyle = Literal["black", "blur", "pixelate"]
VideoCodec = Literal["h264", "hevc", "av1", "vp9"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".m4v"}
ALL_MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"

_ENCODER_PROBE_CACHE: dict[tuple[str, str], bool] = {}

CODEC_CANDIDATES: dict[VideoCodec, tuple[list[str], list[str]]] = {
    # (gpu_encoders, cpu_encoders)
    "h264": (["h264_nvenc", "h264_amf", "h264_qsv"], ["libx264"]),
    "hevc": (["hevc_nvenc", "hevc_amf", "hevc_qsv"], ["libx265", "libx264"]),
    "av1": (["av1_nvenc", "av1_amf", "av1_qsv"], ["libsvtav1", "libaom-av1", "libx264"]),
    "vp9": ([], ["libvpx-vp9", "libx264"]),
}


def get_resource_path(relative_path: str) -> Path:
    """Resolve resource path for both development and PyInstaller bundles."""
    base_path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base_path / relative_path


def get_ffmpeg_executable() -> str | None:
    """Return path to ffmpeg executable (system PATH first, then imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def probe_encoder(ffmpeg_exe: str, encoder: str) -> bool:
    """Test whether an FFmpeg video encoder actually works on this machine."""
    key = (ffmpeg_exe, encoder)
    if key in _ENCODER_PROBE_CACHE:
        return _ENCODER_PROBE_CACHE[key]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6,
            creationflags=creationflags,
        )
        ok = proc.returncode == 0
    except Exception:
        ok = False
    _ENCODER_PROBE_CACHE[key] = ok
    return ok


def detect_gpu_label(ffmpeg_exe: str | None = None) -> str | None:
    """Return human-readable GPU acceleration label if a hardware H.264 encoder works."""
    ff = ffmpeg_exe or get_ffmpeg_executable()
    if not ff:
        return None
    for enc, label in (
        ("h264_nvenc", "NVIDIA NVENC"),
        ("h264_amf", "AMD AMF"),
        ("h264_qsv", "Intel QuickSync"),
    ):
        if probe_encoder(ff, enc):
            return label
    return None


def select_video_encoder(ffmpeg_exe: str, codec: VideoCodec, use_gpu: bool = True) -> str:
    """Pick the best working FFmpeg encoder for the requested codec."""
    gpu_list, cpu_list = CODEC_CANDIDATES.get(codec, CODEC_CANDIDATES["h264"])
    candidates = (gpu_list + cpu_list) if use_gpu else cpu_list
    for enc in candidates:
        if probe_encoder(ffmpeg_exe, enc):
            return enc
    return "libx264"


def _estimate_video_bitrate_kbps(
    input_path: Path, total_frames: int, fps: float
) -> int | None:
    """Estimate original video stream bitrate (kbps) from file size and duration."""
    if total_frames <= 0 or fps <= 0:
        return None
    duration = total_frames / fps
    if duration < 0.2:
        return None
    try:
        size_bytes = input_path.stat().st_size
    except OSError:
        return None
    total_kbps = int((size_bytes * 8.0) / duration / 1000.0)
    # Subtract typical audio track overhead (~192 kbps) and clamp to sane bounds
    video_kbps = max(500, min(120_000, total_kbps - 192))
    return video_kbps


def _encoder_args(encoder: str, target_bitrate_kbps: int | None = None) -> list[str]:
    """Return tuned FFmpeg video encoder flags matching original bitrate to avoid bloat."""
    if encoder in {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}:
        # p2 + VBR CQ24 + bitrate cap gives 1.6x higher throughput on 4K/8K with compact file size
        args = ["-c:v", encoder, "-preset", "p2", "-rc", "vbr", "-cq", "24", "-pix_fmt", "yuv420p"]
        if target_bitrate_kbps:
            # HEVC/AV1 need slightly less bitrate for the same visual quality
            factor = 0.85 if encoder in {"hevc_nvenc", "av1_nvenc"} else 1.0
            bv = max(500, int(target_bitrate_kbps * factor))
            maxrate = max(bv + 200, int(bv * 1.15))
            args += ["-b:v", f"{bv}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bv * 2}k"]
        else:
            args += ["-b:v", "0"]
        if encoder == "hevc_nvenc":
            args += ["-tag:v", "hvc1"]
        return args
    if encoder in {"h264_amf", "hevc_amf", "av1_amf"}:
        args = ["-c:v", encoder, "-quality", "balanced", "-pix_fmt", "yuv420p"]
        if target_bitrate_kbps:
            args += ["-b:v", f"{target_bitrate_kbps}k", "-maxrate", f"{int(target_bitrate_kbps * 1.15)}k"]
        if encoder == "hevc_amf":
            args += ["-tag:v", "hvc1"]
        return args
    if encoder in {"h264_qsv", "hevc_qsv", "av1_qsv"}:
        args = ["-c:v", encoder, "-preset", "medium", "-global_quality", "24", "-pix_fmt", "yuv420p"]
        if target_bitrate_kbps:
            args += ["-maxrate", f"{int(target_bitrate_kbps * 1.15)}k", "-bufsize", f"{target_bitrate_kbps * 2}k"]
        if encoder == "hevc_qsv":
            args += ["-tag:v", "hvc1"]
        return args
    if encoder == "libx265":
        args = ["-c:v", "libx265", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]
        if target_bitrate_kbps:
            args += ["-maxrate", f"{int(target_bitrate_kbps * 1.1)}k", "-bufsize", f"{target_bitrate_kbps * 2}k"]
        return args
    if encoder == "libsvtav1":
        return ["-c:v", "libsvtav1", "-preset", "6", "-crf", "30", "-pix_fmt", "yuv420p"]
    if encoder == "libaom-av1":
        return ["-c:v", "libaom-av1", "-cpu-used", "6", "-crf", "32", "-b:v", "0", "-pix_fmt", "yuv420p"]
    if encoder == "libvpx-vp9":
        return [
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            "32",
            "-deadline",
            "realtime",
            "-cpu-used",
            "4",
            "-row-mt",
            "1",
            "-pix_fmt",
            "yuv420p",
        ]
    # Default: libx264
    args = ["-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p"]
    if target_bitrate_kbps:
        args += ["-maxrate", f"{int(target_bitrate_kbps * 1.15)}k", "-bufsize", f"{target_bitrate_kbps * 2}k"]
    return args


@dataclass
class CensorConfig:
    style: CensorStyle = "black"
    padding: float = 0.15  # Relative expansion around detected face box
    score_threshold: float = 0.60
    pixel_blocks: int = 10  # Granularity for pixelation
    keep_audio: bool = True
    persist_frames: int = 5  # Keep covering a face briefly if missed on a frame
    max_detect_dim: int = 960  # Downscale huge frames for faster, cleaner detection
    video_codec: VideoCodec = "h264"
    use_gpu: bool = True


@dataclass
class ProcessResult:
    input_path: Path
    output_path: Path
    media_type: Literal["image", "video"]
    faces_detected: int
    audio_preserved: bool = False
    encoder_used: str = ""


class _FaceTracker:
    """Smooth IoU + velocity tracker to prevent censor jitter and flickering on video."""

    def __init__(
        self,
        persist_frames: int = 6,
        iou_threshold: float = 0.20,
        smooth_alpha: float = 0.65,
    ):
        self.persist_frames = max(0, persist_frames)
        self.iou_threshold = iou_threshold
        self.smooth_alpha = smooth_alpha
        self._tracks: list[dict] = []

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _clamp_box(
        box: tuple[float, float, float, float], frame_size: tuple[int, int] | None
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        if frame_size is not None:
            w, h = frame_size
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(x1 + 1.0, min(float(w), x2))
            y2 = max(y1 + 1.0, min(float(h), y2))
        return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))

    def update(
        self,
        detections: list[tuple[int, int, int, int]],
        frame_size: tuple[int, int] | None = None,
    ) -> list[tuple[int, int, int, int]]:
        if self.persist_frames <= 0:
            return detections

        # Predict existing track positions by velocity before matching
        predicted_boxes: list[tuple[float, float, float, float]] = []
        for track in self._tracks:
            x1, y1, x2, y2 = track["box"]
            vx, vy = track["vel"]
            predicted_boxes.append((x1 + vx, y1 + vy, x2 + vx, y2 + vy))

        matched_track_ids: set[int] = set()
        new_tracks: list[dict] = []
        a = self.smooth_alpha

        for det in detections:
            det_f = (float(det[0]), float(det[1]), float(det[2]), float(det[3]))
            best_idx = -1
            best_iou = self.iou_threshold
            for idx, pred_box in enumerate(predicted_boxes):
                if idx in matched_track_ids:
                    continue
                iou = self._iou(det_f, pred_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                matched_track_ids.add(best_idx)
                prev = self._tracks[best_idx]
                px1, py1, px2, py2 = prev["box"]
                # Smooth coordinates with EMA to eliminate jitter
                sx1 = a * det_f[0] + (1.0 - a) * px1
                sy1 = a * det_f[1] + (1.0 - a) * py1
                sx2 = a * det_f[2] + (1.0 - a) * px2
                sy2 = a * det_f[3] + (1.0 - a) * py2
                # Update smoothed center velocity
                prev_cx, prev_cy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                cur_cx, cur_cy = (sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5
                vx = 0.5 * (cur_cx - prev_cx) + 0.5 * prev["vel"][0]
                vy = 0.5 * (cur_cy - prev_cy) + 0.5 * prev["vel"][1]
                new_tracks.append(
                    {"box": (sx1, sy1, sx2, sy2), "vel": (vx, vy), "ttl": self.persist_frames}
                )
            else:
                new_tracks.append({"box": det_f, "vel": (0.0, 0.0), "ttl": self.persist_frames})

        # Coast missed tracks smoothly along their dampened velocity
        for idx, track in enumerate(self._tracks):
            if idx not in matched_track_ids and track["ttl"] > 0:
                vx, vy = track["vel"][0] * 0.80, track["vel"][1] * 0.80
                x1, y1, x2, y2 = track["box"]
                new_tracks.append(
                    {
                        "box": (x1 + vx, y1 + vy, x2 + vx, y2 + vy),
                        "vel": (vx, vy),
                        "ttl": track["ttl"] - 1,
                    }
                )

        self._tracks = new_tracks
        return [self._clamp_box(t["box"], frame_size) for t in self._tracks]


class _DirectMLYuNet:
    """GPU-accelerated YuNet face detector via ONNX Runtime DirectML (DirectX 12)."""

    INPUT_SIZE = 640
    STRIDES = (8, 16, 32)
    OUT_NAMES = [
        "cls_8",
        "cls_16",
        "cls_32",
        "obj_8",
        "obj_16",
        "obj_32",
        "bbox_8",
        "bbox_16",
        "bbox_32",
    ]

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DmlExecutionProvider unavailable")

        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False  # Recommended for DirectML stability
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._sess = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["DmlExecutionProvider"],
        )
        if "DmlExecutionProvider" not in self._sess.get_providers():
            raise RuntimeError("DirectML provider did not initialize")

        self._input_name = self._sess.get_inputs()[0].name
        self._buf = np.zeros((1, 3, self.INPUT_SIZE, self.INPUT_SIZE), dtype=np.float32)
        self._lock = threading.Lock()

        # Precompute (col, row) anchor grids for strides 8, 16, 32
        self._grids: list[tuple[int, np.ndarray, np.ndarray]] = []
        for s in self.STRIDES:
            g = self.INPUT_SIZE // s
            cols, rows = np.meshgrid(np.arange(g, dtype=np.float32), np.arange(g, dtype=np.float32))
            self._grids.append((s, cols.reshape(-1), rows.reshape(-1)))

    def detect(
        self, frame: np.ndarray, score_threshold: float, nms_threshold: float = 0.3
    ) -> list[tuple[float, float, float, float]]:
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return []

        scale = self.INPUT_SIZE / float(max(w, h))
        dw = max(1, min(self.INPUT_SIZE, int(round(w * scale))))
        dh = max(1, min(self.INPUT_SIZE, int(round(h * scale))))

        # Fast dynamic stride pre-subsample for 4K/8K cuts resize time from ~12ms to <1ms
        step = max(1, max(w, h) // (self.INPUT_SIZE * 2))
        src = frame[::step, ::step] if step > 1 else frame
        resized = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)

        with self._lock:
            self._buf.fill(0.0)
            # HWC BGR uint8 -> CHW float32 [0..255] placed at top-left
            self._buf[0, 0, :dh, :dw] = resized[:, :, 0]
            self._buf[0, 1, :dh, :dw] = resized[:, :, 1]
            self._buf[0, 2, :dh, :dw] = resized[:, :, 2]
            outs = self._sess.run(self.OUT_NAMES, {self._input_name: self._buf})

        all_boxes: list[list[int]] = []
        all_scores: list[float] = []
        raw_boxes: list[tuple[float, float, float, float]] = []

        inv_scale = 1.0 / scale
        for idx, (s, cols, rows) in enumerate(self._grids):
            cls = np.clip(outs[idx][0, :, 0], 0.0, 1.0)
            obj = np.clip(outs[idx + 3][0, :, 0], 0.0, 1.0)
            scores = np.sqrt(cls * obj)
            mask = scores >= score_threshold
            if not np.any(mask):
                continue

            sel_scores = scores[mask]
            sel_bbox = outs[idx + 6][0, mask]
            sel_cols = cols[mask]
            sel_rows = rows[mask]

            cx = (sel_cols + sel_bbox[:, 0]) * s
            cy = (sel_rows + sel_bbox[:, 1]) * s
            bw = np.exp(sel_bbox[:, 2]) * s
            bh = np.exp(sel_bbox[:, 3]) * s
            x1 = cx - bw * 0.5
            y1 = cy - bh * 0.5

            for i in range(len(sel_scores)):
                rx = float(x1[i] * inv_scale)
                ry = float(y1[i] * inv_scale)
                rw = float(bw[i] * inv_scale)
                rh = float(bh[i] * inv_scale)
                raw_boxes.append((rx, ry, rw, rh))
                all_boxes.append([int(round(rx)), int(round(ry)), int(round(rw)), int(round(rh))])
                all_scores.append(float(sel_scores[i]))

        if not all_boxes:
            return []

        keep = cv2.dnn.NMSBoxes(all_boxes, all_scores, float(score_threshold), float(nms_threshold))
        if keep is None or len(keep) == 0:
            return []
        keep_indices = keep.flatten().tolist() if hasattr(keep, "flatten") else list(keep)
        return [raw_boxes[i] for i in keep_indices]


class FaceCensorEngine:
    """Detects faces with YuNet (DirectML GPU when available, OpenCV CPU fallback)."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = model_path or get_resource_path(os.path.join("models", MODEL_FILENAME))
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Не найден файл модели распознавания лиц: {self.model_path}"
            )
        self._detector = None
        self._detector_threshold: float | None = None
        self._lock = threading.Lock()
        self._dml_detector: _DirectMLYuNet | None = None
        try:
            self._dml_detector = _DirectMLYuNet(self.model_path)
        except Exception:
            self._dml_detector = None

    @property
    def gpu_detection_available(self) -> bool:
        return self._dml_detector is not None

    def _get_detector(self, width: int, height: int, score_threshold: float) -> cv2.FaceDetectorYN:
        with self._lock:
            if self._detector is None or self._detector_threshold != score_threshold:
                self._detector = cv2.FaceDetectorYN.create(
                    model=str(self.model_path),
                    config="",
                    input_size=(width, height),
                    score_threshold=float(score_threshold),
                    nms_threshold=0.3,
                    top_k=5000,
                )
                self._detector_threshold = score_threshold
            else:
                self._detector.setInputSize((width, height))
            return self._detector

    def detect_faces(
        self, frame: np.ndarray, config: CensorConfig
    ) -> list[tuple[int, int, int, int]]:
        """Detect faces and return clamped (x1, y1, x2, y2) boxes in original frame coords."""
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return []

        raw_faces: list[tuple[float, float, float, float]] = []

        # Use DirectML GPU YuNet when GPU acceleration is enabled and available
        if config.use_gpu and self._dml_detector is not None:
            try:
                raw_faces = self._dml_detector.detect(frame, config.score_threshold)
            except Exception:
                self._dml_detector = None
                raw_faces = []

        if not (config.use_gpu and self._dml_detector is not None):
            scale = 1.0
            detect_frame = frame
            max_dim = max(w, h)
            if config.max_detect_dim > 0 and max_dim > config.max_detect_dim:
                scale = config.max_detect_dim / float(max_dim)
                dw = max(1, int(round(w * scale)))
                dh = max(1, int(round(h * scale)))
                src = frame[::2, ::2] if max_dim >= 3000 else frame
                detect_frame = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)
            else:
                dw, dh = w, h

            detector = self._get_detector(dw, dh, config.score_threshold)
            _, faces = detector.detect(detect_frame)
            if faces is not None and len(faces) > 0:
                inv_scale = 1.0 / scale
                for face in faces:
                    x, y, bw, bh = face[:4]
                    raw_faces.append((x * inv_scale, y * inv_scale, bw * inv_scale, bh * inv_scale))

        boxes: list[tuple[int, int, int, int]] = []
        for x, y, bw, bh in raw_faces:
            pad_x = bw * config.padding
            pad_y = bh * config.padding

            x1 = max(0, int(round(x - pad_x)))
            y1 = max(0, int(round(y - pad_y)))
            x2 = min(w, int(round(x + bw + pad_x)))
            y2 = min(h, int(round(y + bh + pad_y)))

            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))

        return boxes

    @staticmethod
    def apply_censor(
        frame: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        style: CensorStyle = "black",
        pixel_blocks: int = 10,
    ) -> np.ndarray:
        """Apply chosen censor effect onto frame in-place for each bounding box."""
        for x1, y1, x2, y2 in boxes:
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            if style == "black":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
            elif style == "blur":
                rw, rh = x2 - x1, y2 - y1
                k = max(15, int(min(rw, rh) * 0.45))
                if k % 2 == 0:
                    k += 1
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
            elif style == "pixelate":
                rh, rw = roi.shape[:2]
                blocks = max(3, int(pixel_blocks))
                small_w = max(1, min(rw, blocks))
                small_h = max(1, min(rh, blocks))
                temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
                frame[y1:y2, x1:x2] = cv2.resize(
                    temp, (rw, rh), interpolation=cv2.INTER_NEAREST
                )
        return frame

    @staticmethod
    def read_image_unicode(path: Path) -> np.ndarray:
        """Read an image from any path including Cyrillic/Unicode on Windows."""
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Не удалось открыть изображение: {path}")
        return img

    @staticmethod
    def write_image_unicode(path: Path, image: np.ndarray) -> None:
        """Write an image to any path including Cyrillic/Unicode on Windows."""
        ext = path.suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            ext = ".png"
        params = []
        if ext in {".jpg", ".jpeg"}:
            params = [cv2.IMWRITE_JPEG_QUALITY, 95]
        ok, encoded = cv2.imencode(ext, image, params)
        if not ok:
            raise ValueError(f"Не удалось сохранить изображение: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(path))

    def process_image(
        self,
        input_path: Path,
        output_path: Path,
        config: CensorConfig,
    ) -> ProcessResult:
        img = self.read_image_unicode(input_path)
        boxes = self.detect_faces(img, config)
        if boxes:
            self.apply_censor(img, boxes, style=config.style, pixel_blocks=config.pixel_blocks)
        self.write_image_unicode(output_path, img)
        return ProcessResult(
            input_path=input_path,
            output_path=output_path,
            media_type="image",
            faces_detected=len(boxes),
        )

    def preview_image(self, input_path: Path, config: CensorConfig) -> tuple[np.ndarray, int]:
        """Return censored RGB numpy array and face count without saving to disk."""
        img = self.read_image_unicode(input_path)
        boxes = self.detect_faces(img, config)
        if boxes:
            self.apply_censor(img, boxes, style=config.style, pixel_blocks=config.pixel_blocks)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return rgb, len(boxes)

    def process_video(
        self,
        input_path: Path,
        output_path: Path,
        config: CensorConfig,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ProcessResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = get_ffmpeg_executable()

        with tempfile.TemporaryDirectory(prefix="face_censor_") as tmp_dir:
            tmp_dir_path = Path(tmp_dir)

            # Try opening directly first; only copy to an ASCII temp path if OpenCV fails on non-ASCII path
            src_str = str(input_path)
            cap_path = src_str
            cap = cv2.VideoCapture(cap_path)
            if not cap.isOpened() and not src_str.isascii():
                cap.release()
                tmp_input = tmp_dir_path / f"input{input_path.suffix or '.mp4'}"
                shutil.copy2(input_path, tmp_input)
                cap_path = str(tmp_input)
                cap = cv2.VideoCapture(cap_path)
            if not cap.isOpened():
                raise ValueError(f"Не удалось открыть видео: {input_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 240:
                fps = 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            is_webm = output_path.suffix.lower() == ".webm"
            even_dims = (width % 2 == 0) and (height % 2 == 0)
            use_yuv_pipe = even_dims
            # Write directly to output_path when ASCII & distinct from input (avoids copying huge files at the end)
            direct_write = (
                str(output_path).isascii()
                and output_path.resolve() != input_path.resolve()
            )
            target_out = output_path if direct_write else (tmp_dir_path / ("final.webm" if is_webm else "final.mp4"))
            ffmpeg_proc: subprocess.Popen | None = None
            writer: cv2.VideoWriter | None = None
            audio_preserved = False
            encoder_used = "mp4v"

            if ffmpeg_exe:
                # NVENC/hardware encoders reject tiny frames (<256px), so use CPU for tiny videos
                allow_gpu = config.use_gpu and width >= 256 and height >= 256
                encoder_used = select_video_encoder(
                    ffmpeg_exe, config.video_codec, use_gpu=allow_gpu
                )
                # If VP9 fell back to libx264, ensure container is mp4-compatible
                if is_webm and encoder_used != "libvpx-vp9":
                    is_webm = False
                    if not direct_write:
                        target_out = tmp_dir_path / "final.mp4"

                pipe_pix_fmt = "yuv420p" if use_yuv_pipe else "bgr24"

                # Single-pass pipe directly into FFmpeg (avoids double-encoding & preserves smoothness)
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    pipe_pix_fmt,
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    f"{fps:.6f}",
                    "-i",
                    "pipe:0",
                    "-i",
                    cap_path,
                    "-map",
                    "0:v:0",
                ]
                if config.keep_audio:
                    if is_webm:
                        cmd += ["-map", "1:a?", "-c:a", "libopus", "-b:a", "128k"]
                    elif input_path.suffix.lower() in {".mp4", ".m4v"}:
                        # Stream-copy audio directly from MP4 without slow CPU re-encoding
                        cmd += ["-map", "1:a?", "-c:a", "copy"]
                    else:
                        cmd += ["-map", "1:a?", "-c:a", "aac", "-b:a", "192k"]
                target_kbps = _estimate_video_bitrate_kbps(input_path, total_frames, fps)
                if not even_dims:
                    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
                cmd += _encoder_args(encoder_used, target_bitrate_kbps=target_kbps)
                if not is_webm:
                    cmd += ["-movflags", "+faststart"]
                cmd += ["-shortest", str(target_out)]
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                ffmpeg_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
            else:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(target_out), fourcc, fps, (width, height))
                if not writer.isOpened():
                    cap.release()
                    raise RuntimeError("Не удалось инициализировать кодировщик видео (mp4v).")

            tracker = _FaceTracker(persist_frames=config.persist_frames)
            frame_idx = 0
            max_faces_in_frame = 0
            cancelled = False

            # 3-stage bounded pipeline (Decode || Detect+Censor || YUV+Encode)
            q_size = 4 if max(width, height) <= 1920 else 2
            read_q: queue.Queue = queue.Queue(maxsize=q_size)
            write_q: queue.Queue = queue.Queue(maxsize=q_size)
            stop_workers = threading.Event()
            worker_errors: list[Exception] = []

            def _reader() -> None:
                try:
                    while not stop_workers.is_set():
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        ok, frm = cap.read()
                        if not ok or frm is None:
                            break
                        while not stop_workers.is_set():
                            try:
                                read_q.put(frm, timeout=0.1)
                                break
                            except queue.Full:
                                if cancel_event is not None and cancel_event.is_set():
                                    return
                except Exception as exc:
                    worker_errors.append(exc)
                finally:
                    while True:
                        try:
                            read_q.put(None, timeout=0.1)
                            break
                        except queue.Full:
                            if stop_workers.is_set():
                                break

            def _writer() -> None:
                try:
                    while True:
                        frm = write_q.get()
                        if frm is None:
                            break
                        if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                            if use_yuv_pipe:
                                yuv = cv2.cvtColor(frm, cv2.COLOR_BGR2YUV_I420)
                                ffmpeg_proc.stdin.write(memoryview(yuv))
                            else:
                                buf = memoryview(frm) if frm.flags["C_CONTIGUOUS"] else frm.tobytes()
                                ffmpeg_proc.stdin.write(buf)
                        elif writer is not None:
                            writer.write(frm)
                except Exception as exc:
                    if not stop_workers.is_set():
                        worker_errors.append(exc)
                        stop_workers.set()

            reader_t = threading.Thread(target=_reader, daemon=True)
            writer_t = threading.Thread(target=_writer, daemon=True)
            reader_t.start()
            writer_t.start()

            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        stop_workers.set()
                        break
                    if worker_errors:
                        stop_workers.set()
                        break

                    try:
                        frame = read_q.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    if frame is None:
                        break

                    boxes = self.detect_faces(frame, config)
                    max_faces_in_frame = max(max_faces_in_frame, len(boxes))
                    tracked_boxes = tracker.update(boxes, frame_size=(width, height))
                    if tracked_boxes:
                        self.apply_censor(
                            frame,
                            tracked_boxes,
                            style=config.style,
                            pixel_blocks=config.pixel_blocks,
                        )

                    while not stop_workers.is_set():
                        try:
                            write_q.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled = True
                                stop_workers.set()
                                break
                    if cancelled:
                        break

                    frame_idx += 1

                    if progress_callback is not None:
                        if total_frames > 0:
                            progress_callback(min(frame_idx, total_frames), total_frames)
                        elif frame_idx % 10 == 0:
                            progress_callback(frame_idx, 0)
            finally:
                stop_workers.set()
                # Drain read_q so reader thread never blocks
                while not read_q.empty():
                    try:
                        read_q.get_nowait()
                    except queue.Empty:
                        break
                # Signal writer thread to finish
                try:
                    write_q.put(None, timeout=1.0)
                except queue.Full:
                    pass
                reader_t.join(timeout=3.0)
                writer_t.join(timeout=10.0)
                cap.release()
                if writer is not None:
                    writer.release()
                if ffmpeg_proc is not None:
                    if ffmpeg_proc.stdin is not None:
                        try:
                            ffmpeg_proc.stdin.close()
                        except Exception:
                            pass
                    if cancelled:
                        ffmpeg_proc.terminate()
                        try:
                            ffmpeg_proc.wait(timeout=3)
                        except Exception:
                            ffmpeg_proc.kill()
                    else:
                        ffmpeg_proc.wait()

            if worker_errors and not cancelled:
                raise worker_errors[0]

            if cancelled:
                if direct_write and target_out.exists():
                    try:
                        target_out.unlink()
                    except OSError:
                        pass
                raise InterruptedError("Обработка отменена пользователем.")

            if ffmpeg_proc is not None:
                if ffmpeg_proc.returncode != 0 or not target_out.exists():
                    raise RuntimeError("Ошибка кодирования видео через FFmpeg.")
                audio_preserved = config.keep_audio

            if not direct_write:
                shutil.copy2(target_out, output_path)

            return ProcessResult(
                input_path=input_path,
                output_path=output_path,
                media_type="video",
                faces_detected=max_faces_in_frame,
                audio_preserved=audio_preserved,
                encoder_used=encoder_used,
            )


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def find_media_files(folder: Path, recursive: bool = False) -> list[Path]:
    """Find all supported photo and video files in a folder, skipping *_censored outputs."""
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files: list[Path] = []
    for p in iterator:
        if not p.is_file():
            continue
        if p.suffix.lower() not in ALL_MEDIA_EXTENSIONS:
            continue
        if p.stem.endswith("_censored"):
            continue
        files.append(p)
    files.sort()
    return files


def build_output_path(
    input_path: Path,
    output_dir: Path | None = None,
    video_codec: VideoCodec = "h264",
) -> Path:
    """Build output path preserving extension for images and using .mp4/.webm for videos."""
    target_dir = output_dir if output_dir is not None else input_path.parent
    if is_video_file(input_path):
        ext = ".webm" if video_codec == "vp9" else ".mp4"
    else:
        ext = input_path.suffix.lower()
    return target_dir / f"{input_path.stem}_censored{ext}"


class FastPreviewVideoReader:
    """Lag-free video preview reader.

    For standard videos (<=1080p) uses OpenCV VideoCapture directly.
    For heavy 4K/8K videos (>1920px wide) streams pre-scaled preview frames from
    FFmpeg in a background thread so 8K preview plays smoothly without UI stutter.
    """

    def __init__(self, path: Path, max_w: int = 460, max_h: int = 300) -> None:
        self.path = path
        self.max_w = max_w
        self.max_h = max_h
        self._cap: cv2.VideoCapture | None = None
        self._ff_proc: subprocess.Popen | None = None
        self._ff_thread: threading.Thread | None = None
        self._ff_stop = threading.Event()
        self._ff_queue: queue.Queue = queue.Queue(maxsize=8)
        self._use_ffmpeg = False

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Не удалось открыть видео: {path}")

        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if (fps and 0 < fps <= 240) else 30.0
        self.total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.frame_idx = 0

        # Compute even preview dimensions fitting inside (max_w, max_h)
        scale = min(1.0, max_w / max(1.0, float(self.width)), max_h / max(1.0, float(self.height)))
        self.preview_w = max(2, int(round(self.width * scale)) // 2 * 2)
        self.preview_h = max(2, int(round(self.height * scale)) // 2 * 2)

        ffmpeg_exe = get_ffmpeg_executable()
        if self.width > 1920 and ffmpeg_exe:
            cap.release()
            self._use_ffmpeg = True
            self._ffmpeg_exe = ffmpeg_exe
            self._start_ffmpeg_stream(0)
        else:
            self._cap = cap

    def _stop_ffmpeg_stream(self) -> None:
        self._ff_stop.set()
        if self._ff_proc is not None:
            try:
                self._ff_proc.terminate()
            except Exception:
                pass
            try:
                if self._ff_proc.stdout is not None:
                    self._ff_proc.stdout.close()
            except Exception:
                pass
            try:
                self._ff_proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._ff_proc.kill()
                except Exception:
                    pass
            self._ff_proc = None
        if self._ff_thread is not None:
            self._ff_thread.join(timeout=1.5)
            self._ff_thread = None
        while not self._ff_queue.empty():
            try:
                self._ff_queue.get_nowait()
            except queue.Empty:
                break

    def _start_ffmpeg_stream(self, start_frame: int) -> None:
        self._stop_ffmpeg_stream()
        self._ff_stop.clear()
        self.frame_idx = max(0, min(self.total_frames - 1, start_frame))
        start_sec = self.frame_idx / max(1.0, self.fps)

        cmd = [self._ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
        if start_sec > 0.01:
            cmd += ["-ss", f"{start_sec:.3f}"]
        cmd += [
            "-i",
            str(self.path),
            "-vf",
            f"scale={self.preview_w}:{self.preview_h}:flags=fast_bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.preview_w * self.preview_h * 3 * 2,
            creationflags=creationflags,
        )
        self._ff_proc = proc
        frame_bytes = self.preview_w * self.preview_h * 3

        def _pump() -> None:
            try:
                assert proc.stdout is not None
                while not self._ff_stop.is_set():
                    raw = proc.stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        break
                    frm = np.frombuffer(raw, dtype=np.uint8).reshape(
                        (self.preview_h, self.preview_w, 3)
                    ).copy()
                    while not self._ff_stop.is_set():
                        try:
                            self._ff_queue.put(frm, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except Exception:
                pass
            finally:
                try:
                    self._ff_queue.put(None, timeout=0.2)
                except queue.Full:
                    pass

        self._ff_thread = threading.Thread(target=_pump, daemon=True)
        self._ff_thread.start()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._use_ffmpeg:
            try:
                frm = self._ff_queue.get(timeout=3.0)
            except queue.Empty:
                return False, None
            if frm is None:
                return False, None
            self.frame_idx = min(self.total_frames - 1, self.frame_idx + 1)
            return True, frm
        if self._cap is None:
            return False, None
        ok, frm = self._cap.read()
        if not ok or frm is None:
            return False, None
        pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.frame_idx = min(self.total_frames - 1, max(0, pos))
        return True, frm

    def grab(self) -> bool:
        if self._use_ffmpeg:
            ok, _ = self.read()
            return ok
        if self._cap is None:
            return False
        ok = self._cap.grab()
        if ok:
            self.frame_idx = min(self.total_frames - 1, self.frame_idx + 1)
        return ok

    def seek(self, target_frame: int) -> tuple[bool, np.ndarray | None]:
        target_frame = max(0, min(self.total_frames - 1, int(target_frame)))
        if self._use_ffmpeg:
            self._start_ffmpeg_stream(target_frame)
            ok, frm = self.read()
            if ok:
                self.frame_idx = target_frame
            return ok, frm
        if self._cap is None:
            return False, None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frm = self._cap.read()
        if ok:
            self.frame_idx = target_frame
        return ok, frm

    def release(self) -> None:
        if self._use_ffmpeg:
            self._stop_ffmpeg_stream()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
