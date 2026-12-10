"""FaceCensor — clean everyday desktop app for censoring faces in photos and videos."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
from PIL import Image

from censor_engine import (
    ALL_MEDIA_EXTENSIONS,
    CensorConfig,
    CensorStyle,
    FaceCensorEngine,
    FastPreviewVideoReader,
    VideoCodec,
    _FaceTracker,
    build_output_path,
    detect_gpu_label,
    find_media_files,
    is_image_file,
    is_video_file,
)

STYLE_LABELS: dict[str, CensorStyle] = {
    "Чёрный квадрат": "black",
    "Размытие": "blur",
    "Пиксели": "pixelate",
}

CODEC_LABELS: dict[str, VideoCodec] = {
    "MP4 — H.264 (универсальный)": "h264",
    "MP4 — H.265 (для 4K / 8K)": "hevc",
    "MP4 — AV1 (меньше размер)": "av1",
    "WebM — VP9 (для браузера)": "vp9",
}

# Neutral, calm palette (light, dark) — native desktop feel
BG_WINDOW = ("#F3F4F6", "#181A1F")
BG_PANEL = ("#FFFFFF", "#21242B")
BG_SUBTLE = ("#F8F9FB", "#2A2E37")
BG_CANVAS = ("#EBEEF2", "#14161A")
BORDER_COL = ("#E2E5EC", "#303540")
TEXT_MAIN = ("#1A1D24", "#F1F3F5")
TEXT_MUTED = ("#646B7A", "#9BA3B4")
ACCENT = ("#2563EB", "#3B82F6")
ACCENT_HOVER = ("#1D4ED8", "#2563EB")
BTN_NEUTRAL = ("#E9ECF2", "#2E333E")
BTN_NEUTRAL_HOVER = ("#DCE1EA", "#3A404E")
SUCCESS = ("#15803D", "#22C55E")
SUCCESS_HOVER = ("#166534", "#16A34A")
DANGER = ("#DC2626", "#EF4444")
DANGER_HOVER = ("#B91C1C", "#DC2626")

FONT_FAMILY = "Segoe UI"


class FaceCensorApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("FaceCensor")
        self.geometry("1040x680")
        self.minsize(880, 580)
        self.configure(fg_color=BG_WINDOW)

        self.engine: FaceCensorEngine | None = None
        self.engine_error: str | None = None
        try:
            self.engine = FaceCensorEngine()
        except Exception as exc:
            self.engine_error = str(exc)

        self.selected_files: list[Path] = []
        self.selected_folder: Path | None = None
        self.output_dir: Path | None = None
        self.last_output_folder: Path | None = None

        self._worker_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._preview_ctk_image: ctk.CTkImage | None = None
        self._preview_source_bgr = None
        self._preview_index: int = 0
        self._show_original: bool = False
        self._advanced_open: bool = False
        self._history_open: bool = False
        self._is_dark: bool = True

        # Video preview player state
        self._preview_cap: FastPreviewVideoReader | None = None
        self._preview_video_fps: float = 30.0
        self._preview_video_total_frames: int = 0
        self._preview_video_frame_idx: int = 0
        self._preview_playing: bool = False
        self._preview_after_id: str | None = None
        self._preview_tracker: _FaceTracker | None = None
        self._preview_seeking: bool = False
        self._preview_next_ts: float = 0.0

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        threading.Thread(target=self._probe_gpu_async, daemon=True).start()

        if self.engine_error:
            self._log(f"Ошибка: {self.engine_error}")
            messagebox.showerror("Ошибка запуска", self.engine_error)

    def _font(self, size: int = 13, weight: str = "normal") -> ctk.CTkFont:
        return ctk.CTkFont(family=FONT_FAMILY, size=size, weight=weight)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=340)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- Top bar ---
        topbar = ctk.CTkFrame(self, fg_color="transparent", height=44)
        topbar.grid(row=0, column=0, columnspan=2, padx=18, pady=(12, 4), sticky="ew")
        topbar.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            topbar,
            text="FaceCensor",
            font=self._font(18, "bold"),
            text_color=TEXT_MAIN,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            topbar,
            text="Скрытие лиц на фото и видео",
            font=self._font(13),
            text_color=TEXT_MUTED,
        ).grid(row=0, column=1, padx=(12, 0), sticky="w")

        self.btn_theme = ctk.CTkButton(
            topbar,
            text="Светлая тема",
            width=112,
            height=28,
            corner_radius=8,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=self._toggle_theme,
        )
        self.btn_theme.grid(row=0, column=2, sticky="e")

        # --- Left sidebar (scrollable so nothing ever clips) ---
        left_wrap = ctk.CTkFrame(
            self,
            fg_color=BG_PANEL,
            corner_radius=14,
            border_width=1,
            border_color=BORDER_COL,
        )
        left_wrap.grid(row=1, column=0, padx=(18, 10), pady=(6, 18), sticky="nsew")
        left_wrap.grid_rowconfigure(0, weight=1)
        left_wrap.grid_columnconfigure(0, weight=1)

        left = ctk.CTkScrollableFrame(
            left_wrap,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=BORDER_COL,
        )
        left.grid(row=0, column=0, padx=4, pady=4, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)

        # 1. Source selection
        ctk.CTkLabel(
            left,
            text="Файлы",
            font=self._font(13, "bold"),
            text_color=TEXT_MAIN,
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        pick_row = ctk.CTkFrame(left, fg_color="transparent")
        pick_row.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="ew")
        pick_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_pick_file = ctk.CTkButton(
            pick_row,
            text="Выбрать файлы",
            height=36,
            corner_radius=9,
            font=self._font(13, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._choose_file,
        )
        self.btn_pick_file.grid(row=0, column=0, padx=(0, 5), sticky="ew")

        self.btn_pick_folder = ctk.CTkButton(
            pick_row,
            text="Выбрать папку",
            height=36,
            corner_radius=9,
            font=self._font(13),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=self._choose_folder,
        )
        self.btn_pick_folder.grid(row=0, column=1, padx=(5, 0), sticky="ew")

        self.lbl_source = ctk.CTkLabel(
            left,
            text="Файлы не выбраны",
            font=self._font(12),
            text_color=TEXT_MUTED,
            anchor="w",
            justify="left",
            wraplength=290,
        )
        self.lbl_source.grid(row=2, column=0, padx=12, pady=(0, 12), sticky="ew")

        # Divider
        ctk.CTkFrame(left, height=1, fg_color=BORDER_COL).grid(
            row=3, column=0, padx=12, pady=(0, 12), sticky="ew"
        )

        # 2. Censor style
        ctk.CTkLabel(
            left,
            text="Как скрывать лица",
            font=self._font(13, "bold"),
            text_color=TEXT_MAIN,
        ).grid(row=4, column=0, padx=12, pady=(0, 6), sticky="w")

        self.style_var = ctk.StringVar(value="Чёрный квадрат")
        self.style_selector = ctk.CTkSegmentedButton(
            left,
            values=list(STYLE_LABELS.keys()),
            variable=self.style_var,
            height=34,
            corner_radius=9,
            font=self._font(12),
            selected_color=ACCENT,
            selected_hover_color=ACCENT_HOVER,
            unselected_color=BTN_NEUTRAL,
            unselected_hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=lambda _: self._update_preview_image(),
        )
        self.style_selector.grid(row=5, column=0, padx=12, pady=(0, 12), sticky="ew")

        # 3. Everyday options: output folder & audio
        out_row = ctk.CTkFrame(left, fg_color=BG_SUBTLE, corner_radius=9)
        out_row.grid(row=6, column=0, padx=12, pady=(0, 10), sticky="ew")
        out_row.grid_columnconfigure(0, weight=1)

        self.lbl_output = ctk.CTkLabel(
            out_row,
            text="Сохранить рядом с исходником",
            font=self._font(12),
            text_color=TEXT_MUTED,
            anchor="w",
            wraplength=195,
        )
        self.lbl_output.grid(row=0, column=0, padx=(10, 6), pady=8, sticky="ew")

        self.btn_output_dir = ctk.CTkButton(
            out_row,
            text="Изменить",
            width=80,
            height=26,
            corner_radius=7,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=self._choose_output_dir,
        )
        self.btn_output_dir.grid(row=0, column=1, padx=(0, 8), pady=8)

        self.keep_audio_var = ctk.BooleanVar(value=True)
        self.chk_audio = ctk.CTkCheckBox(
            left,
            text="Сохранять звук в видео",
            variable=self.keep_audio_var,
            font=self._font(12),
            text_color=TEXT_MAIN,
            checkbox_width=18,
            checkbox_height=18,
            corner_radius=5,
        )
        self.chk_audio.grid(row=7, column=0, padx=12, pady=(2, 10), sticky="w")

        # 4. Collapsible advanced settings (clean everyday default!)
        self.btn_advanced = ctk.CTkButton(
            left,
            text="▸  Дополнительные настройки",
            anchor="w",
            height=30,
            corner_radius=8,
            font=self._font(12),
            fg_color="transparent",
            hover_color=BG_SUBTLE,
            text_color=TEXT_MUTED,
            command=self._toggle_advanced,
        )
        self.btn_advanced.grid(row=8, column=0, padx=8, pady=(0, 4), sticky="ew")

        self.adv_frame = ctk.CTkFrame(left, fg_color=BG_SUBTLE, corner_radius=10)
        self.adv_frame.grid(row=9, column=0, padx=12, pady=(0, 10), sticky="ew")
        self.adv_frame.grid_columnconfigure(0, weight=1)

        # Padding slider
        self.padding_var = ctk.DoubleVar(value=0.15)
        self.lbl_padding = ctk.CTkLabel(
            self.adv_frame,
            text="Запас вокруг лица: 15%",
            font=self._font(12),
            text_color=TEXT_MAIN,
        )
        self.lbl_padding.grid(row=0, column=0, padx=12, pady=(10, 2), sticky="w")

        self.slider_padding = ctk.CTkSlider(
            self.adv_frame,
            from_=0.0,
            to=0.45,
            number_of_steps=45,
            variable=self.padding_var,
            command=self._on_padding_change,
        )
        self.slider_padding.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="ew")

        # Confidence slider
        self.threshold_var = ctk.DoubleVar(value=0.60)
        self.lbl_threshold = ctk.CTkLabel(
            self.adv_frame,
            text="Точность поиска: 0.60",
            font=self._font(12),
            text_color=TEXT_MAIN,
        )
        self.lbl_threshold.grid(row=2, column=0, padx=12, pady=(0, 2), sticky="w")

        self.slider_threshold = ctk.CTkSlider(
            self.adv_frame,
            from_=0.35,
            to=0.90,
            number_of_steps=55,
            variable=self.threshold_var,
            command=self._on_threshold_change,
        )
        self.slider_threshold.grid(row=3, column=0, padx=12, pady=(0, 10), sticky="ew")

        # Video codec
        ctk.CTkLabel(
            self.adv_frame,
            text="Формат видео",
            font=self._font(12),
            text_color=TEXT_MAIN,
        ).grid(row=4, column=0, padx=12, pady=(0, 4), sticky="w")

        self.codec_var = ctk.StringVar(value="MP4 — H.264 (универсальный)")
        self.codec_menu = ctk.CTkOptionMenu(
            self.adv_frame,
            values=list(CODEC_LABELS.keys()),
            variable=self.codec_var,
            height=30,
            corner_radius=8,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            button_color=BTN_NEUTRAL_HOVER,
            button_hover_color=BORDER_COL,
            text_color=TEXT_MAIN,
        )
        self.codec_menu.grid(row=5, column=0, padx=12, pady=(0, 10), sticky="ew")

        # GPU toggle
        self.use_gpu_var = ctk.BooleanVar(value=True)
        self.chk_gpu = ctk.CTkCheckBox(
            self.adv_frame,
            text="Ускорение видеокартой (поиск...)",
            variable=self.use_gpu_var,
            font=self._font(12),
            text_color=TEXT_MAIN,
            checkbox_width=18,
            checkbox_height=18,
            corner_radius=5,
        )
        self.chk_gpu.grid(row=6, column=0, padx=12, pady=(0, 8), sticky="w")

        # Recursive folder checkbox
        self.recursive_var = ctk.BooleanVar(value=False)
        self.chk_recursive = ctk.CTkCheckBox(
            self.adv_frame,
            text="Искать файлы в подпапках",
            variable=self.recursive_var,
            command=self._refresh_folder_selection,
            font=self._font(12),
            text_color=TEXT_MAIN,
            checkbox_width=18,
            checkbox_height=18,
            corner_radius=5,
        )
        self.chk_recursive.grid(row=7, column=0, padx=12, pady=(0, 12), sticky="w")

        self.adv_frame.grid_remove()

        # --- Bottom pinned action bar inside left panel ---
        action_box = ctk.CTkFrame(left_wrap, fg_color="transparent")
        action_box.grid(row=1, column=0, padx=14, pady=(4, 14), sticky="ew")
        action_box.grid_columnconfigure(0, weight=1)

        ctk.CTkFrame(action_box, height=1, fg_color=BORDER_COL).grid(
            row=0, column=0, pady=(0, 10), sticky="ew"
        )

        self.progress_bar = ctk.CTkProgressBar(
            action_box, height=6, corner_radius=3, progress_color=ACCENT
        )
        self.progress_bar.grid(row=1, column=0, pady=(0, 6), sticky="ew")
        self.progress_bar.set(0)

        self.lbl_status = ctk.CTkLabel(
            action_box,
            text="Выберите фото или видео",
            font=self._font(12),
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self.lbl_status.grid(row=2, column=0, pady=(0, 10), sticky="ew")

        btns = ctk.CTkFrame(action_box, fg_color="transparent")
        btns.grid(row=3, column=0, sticky="ew")
        btns.grid_columnconfigure(0, weight=1)

        self.btn_start = ctk.CTkButton(
            btns,
            text="Обработать",
            height=42,
            corner_radius=10,
            font=self._font(14, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._start_processing,
        )
        self.btn_start.grid(row=0, column=0, sticky="ew")

        self.btn_cancel = ctk.CTkButton(
            btns,
            text="Стоп",
            width=74,
            height=42,
            corner_radius=10,
            font=self._font(13, "bold"),
            fg_color=DANGER,
            hover_color=DANGER_HOVER,
            command=self._cancel_processing,
        )
        self.btn_cancel.grid(row=0, column=1, padx=(8, 0))
        self.btn_cancel.grid_remove()

        self.btn_open_result = ctk.CTkButton(
            action_box,
            text="Открыть папку с результатом",
            height=34,
            corner_radius=9,
            font=self._font(12, "bold"),
            fg_color=SUCCESS,
            hover_color=SUCCESS_HOVER,
            command=self._open_result_folder,
        )
        self.btn_open_result.grid(row=4, column=0, pady=(8, 0), sticky="ew")
        self.btn_open_result.grid_remove()

        # --- Right panel: hero preview + clean player + optional history ---
        right = ctk.CTkFrame(
            self,
            fg_color=BG_PANEL,
            corner_radius=14,
            border_width=1,
            border_color=BORDER_COL,
        )
        right.grid(row=1, column=1, padx=(0, 18), pady=(6, 18), sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        # Preview header
        p_head = ctk.CTkFrame(right, fg_color="transparent")
        p_head.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")
        p_head.grid_columnconfigure(0, weight=1)

        self.lbl_preview_title = ctk.CTkLabel(
            p_head,
            text="Предпросмотр",
            font=self._font(14, "bold"),
            text_color=TEXT_MAIN,
            anchor="w",
        )
        self.lbl_preview_title.grid(row=0, column=0, sticky="ew")

        # Original / Censored quick compare toggle
        self.btn_compare = ctk.CTkButton(
            p_head,
            text="Оригинал",
            width=84,
            height=28,
            corner_radius=8,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=self._toggle_compare_original,
        )
        self.btn_compare.grid(row=0, column=1, padx=(8, 0))
        self.btn_compare.grid_remove()

        # Multi-file switcher
        self.nav_frame = ctk.CTkFrame(p_head, fg_color="transparent")
        self.nav_frame.grid(row=0, column=2, padx=(8, 0))

        self.btn_prev_file = ctk.CTkButton(
            self.nav_frame,
            text="◀",
            width=30,
            height=28,
            corner_radius=8,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=lambda: self._step_preview_file(-1),
        )
        self.btn_prev_file.grid(row=0, column=0, padx=(0, 4))

        self.btn_next_file = ctk.CTkButton(
            self.nav_frame,
            text="▶",
            width=30,
            height=28,
            corner_radius=8,
            font=self._font(12),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            text_color=TEXT_MAIN,
            command=lambda: self._step_preview_file(1),
        )
        self.btn_next_file.grid(row=0, column=1)
        self.nav_frame.grid_remove()

        # Big hero preview canvas (clickable when empty!)
        self.preview_box = ctk.CTkLabel(
            right,
            text="Нажмите здесь, чтобы выбрать фото или видео\n\nПоддерживаются JPG, PNG, WebP, MP4, MOV, MKV, AVI",
            fg_color=BG_CANVAS,
            corner_radius=12,
            font=self._font(13),
            text_color=TEXT_MUTED,
            cursor="hand2",
        )
        self.preview_box.grid(row=1, column=0, padx=16, pady=(0, 10), sticky="nsew")
        self.preview_box.bind("<Button-1>", self._on_preview_click)

        # Video playback controls
        self.video_controls = ctk.CTkFrame(right, fg_color=BG_SUBTLE, corner_radius=10)
        self.video_controls.grid(row=2, column=0, padx=16, pady=(0, 10), sticky="ew")
        self.video_controls.grid_columnconfigure(1, weight=1)

        self.btn_play_pause = ctk.CTkButton(
            self.video_controls,
            text="▶",
            width=38,
            height=32,
            corner_radius=8,
            font=self._font(14, "bold"),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._toggle_video_playback,
        )
        self.btn_play_pause.grid(row=0, column=0, padx=(8, 10), pady=7)

        self.video_slider = ctk.CTkSlider(
            self.video_controls,
            from_=0,
            to=1,
            command=self._on_video_seek,
        )
        self.video_slider.grid(row=0, column=1, padx=(0, 10), pady=7, sticky="ew")
        self.video_slider.set(0)

        self.lbl_video_time = ctk.CTkLabel(
            self.video_controls,
            text="0:00 / 0:00",
            font=self._font(12),
            text_color=TEXT_MUTED,
            width=82,
        )
        self.lbl_video_time.grid(row=0, column=2, padx=(0, 10), pady=7)
        self.video_controls.grid_remove()

        # Compact collapsible history bar
        hist_bar = ctk.CTkFrame(right, fg_color="transparent")
        hist_bar.grid(row=3, column=0, padx=16, pady=(0, 10), sticky="ew")
        hist_bar.grid_columnconfigure(1, weight=1)

        self.btn_history = ctk.CTkButton(
            hist_bar,
            text="▸  История обработки",
            anchor="w",
            width=160,
            height=26,
            corner_radius=7,
            font=self._font(12),
            fg_color="transparent",
            hover_color=BG_SUBTLE,
            text_color=TEXT_MUTED,
            command=self._toggle_history,
        )
        self.btn_history.grid(row=0, column=0, sticky="w")

        self.lbl_faces_badge = ctk.CTkLabel(
            hist_bar,
            text="",
            font=self._font(12),
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self.lbl_faces_badge.grid(row=0, column=1, sticky="e")

        self.log_box = ctk.CTkTextbox(
            right,
            height=110,
            corner_radius=10,
            fg_color=BG_SUBTLE,
            text_color=TEXT_MAIN,
            font=self._font(12),
            state="disabled",
        )
        self.log_box.grid(row=4, column=0, padx=16, pady=(0, 14), sticky="ew")
        self.log_box.grid_remove()

    def _toggle_theme(self) -> None:
        self._is_dark = not self._is_dark
        ctk.set_appearance_mode("dark" if self._is_dark else "light")
        self.btn_theme.configure(text="Светлая тема" if self._is_dark else "Тёмная тема")

    def _toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        if self._advanced_open:
            self.adv_frame.grid()
            self.btn_advanced.configure(text="▾  Дополнительные настройки")
        else:
            self.adv_frame.grid_remove()
            self.btn_advanced.configure(text="▸  Дополнительные настройки")

    def _toggle_history(self) -> None:
        self._history_open = not self._history_open
        if self._history_open:
            self.log_box.grid()
            self.btn_history.configure(text="▾  История обработки")
        else:
            self.log_box.grid_remove()
            self.btn_history.configure(text="▸  История обработки")

    def _toggle_compare_original(self) -> None:
        self._show_original = not self._show_original
        if self._show_original:
            self.btn_compare.configure(fg_color=ACCENT, text_color="#FFFFFF", text="С цензурой")
        else:
            self.btn_compare.configure(fg_color=BTN_NEUTRAL, text_color=TEXT_MAIN, text="Оригинал")
        self._update_preview_image()

    def _on_preview_click(self, _event=None) -> None:
        if not self.selected_files:
            self._choose_file()
        elif self._preview_cap is not None:
            self._toggle_video_playback()

    def _probe_gpu_async(self) -> None:
        parts: list[str] = []
        if self.engine is not None and self.engine.gpu_detection_available:
            parts.append("DirectML")
        gpu_enc = detect_gpu_label()
        if gpu_enc:
            parts.append(gpu_enc)
        if parts:
            text = f"Ускорение GPU ({' + '.join(parts)})"
        else:
            text = "Ускорение GPU (не найдено, используется CPU)"
        try:
            self.after(0, lambda: self.chk_gpu.configure(text=text))
        except Exception:
            pass

    def _current_config(self) -> CensorConfig:
        style = STYLE_LABELS.get(self.style_var.get(), "black")
        codec = CODEC_LABELS.get(self.codec_var.get(), "h264")
        return CensorConfig(
            style=style,
            padding=round(float(self.padding_var.get()), 2),
            score_threshold=round(float(self.threshold_var.get()), 2),
            keep_audio=bool(self.keep_audio_var.get()),
            video_codec=codec,
            use_gpu=bool(self.use_gpu_var.get()),
        )

    def _on_padding_change(self, val: float) -> None:
        self.lbl_padding.configure(text=f"Запас вокруг лица: {int(round(val * 100))}%")
        self._update_preview_image()

    def _on_threshold_change(self, val: float) -> None:
        self.lbl_threshold.configure(text=f"Точность поиска: {val:.2f}")
        self._update_preview_image()

    def _choose_file(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(ALL_MEDIA_EXTENSIONS))
        paths = filedialog.askopenfilenames(
            title="Выберите фото или видео",
            filetypes=[
                ("Фото и видео", exts),
                ("Все файлы", "*.*"),
            ],
        )
        if not paths:
            return
        self.selected_folder = None
        self.selected_files = [Path(p) for p in paths]
        self._preview_index = 0
        if len(self.selected_files) == 1:
            self.lbl_source.configure(text=self.selected_files[0].name, text_color=TEXT_MAIN)
        else:
            self.lbl_source.configure(
                text=f"Выбрано файлов: {len(self.selected_files)}", text_color=TEXT_MAIN
            )
        self.btn_open_result.grid_remove()
        self.progress_bar.set(0)
        self.lbl_status.configure(text="Готово к обработке")
        self._update_nav_buttons()
        self._load_preview_source(self.selected_files[0])

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Выберите папку с фото и видео")
        if not folder:
            return
        self.selected_folder = Path(folder)
        self._refresh_folder_selection()

    def _refresh_folder_selection(self) -> None:
        if self.selected_folder is None:
            return
        self.selected_files = find_media_files(
            self.selected_folder, recursive=bool(self.recursive_var.get())
        )
        n_img = sum(1 for p in self.selected_files if is_image_file(p))
        n_vid = sum(1 for p in self.selected_files if is_video_file(p))
        self.lbl_source.configure(
            text=f"{self.selected_folder.name} — {n_img} фото, {n_vid} видео",
            text_color=TEXT_MAIN if self.selected_files else TEXT_MUTED,
        )
        self.btn_open_result.grid_remove()
        self.progress_bar.set(0)
        if self.selected_files:
            self._preview_index = 0
            self.lbl_status.configure(text="Готово к обработке")
            self._update_nav_buttons()
            self._load_preview_source(self.selected_files[0])
        else:
            self._release_video_preview()
            self._preview_source_bgr = None
            self.btn_compare.grid_remove()
            self.lbl_faces_badge.configure(text="")
            self._update_nav_buttons()
            self.preview_box.configure(
                image=None, text="В этой папке нет фото или видео"
            )

    def _choose_output_dir(self) -> None:
        folder = filedialog.askdirectory(title="Куда сохранять готовые файлы")
        if folder:
            self.output_dir = Path(folder)
            self.lbl_output.configure(text=f"Папка: {self.output_dir.name}")
        else:
            self.output_dir = None
            self.lbl_output.configure(text="Сохранить рядом с исходником")

    @staticmethod
    def _format_time(seconds: float) -> str:
        secs = max(0, int(seconds))
        mins, rem = divmod(secs, 60)
        return f"{mins}:{rem:02d}"

    def _update_nav_buttons(self) -> None:
        if len(self.selected_files) > 1:
            self.nav_frame.grid()
        else:
            self.nav_frame.grid_remove()

    def _step_preview_file(self, delta: int) -> None:
        if not self.selected_files:
            return
        self._preview_index = (self._preview_index + delta) % len(self.selected_files)
        self._load_preview_source(self.selected_files[self._preview_index])

    def _stop_video_preview(self) -> None:
        self._preview_playing = False
        if self._preview_after_id is not None:
            try:
                self.after_cancel(self._preview_after_id)
            except Exception:
                pass
            self._preview_after_id = None
        self.btn_play_pause.configure(text="▶")

    def _release_video_preview(self) -> None:
        self._stop_video_preview()
        if self._preview_cap is not None:
            try:
                self._preview_cap.release()
            except Exception:
                pass
            self._preview_cap = None
        self._preview_tracker = None
        self._preview_video_total_frames = 0
        self._preview_video_frame_idx = 0
        self.video_controls.grid_remove()

    def _load_preview_source(self, path: Path) -> None:
        if self.engine is None:
            return
        self._release_video_preview()
        prefix = (
            f"{self._preview_index + 1} из {len(self.selected_files)} · "
            if len(self.selected_files) > 1
            else ""
        )
        try:
            if is_image_file(path):
                frame = self.engine.read_image_unicode(path)
                self.lbl_preview_title.configure(text=f"{prefix}{path.name}")
                self._preview_source_bgr = frame
                self.btn_compare.grid()
                self._update_preview_image()
            elif is_video_file(path):
                reader = FastPreviewVideoReader(path, max_w=580, max_h=420)
                ok, frame = reader.read()
                if not ok or frame is None:
                    reader.release()
                    self._preview_source_bgr = None
                    self.btn_compare.grid_remove()
                    self.preview_box.configure(
                        image=None, text=f"Не удалось открыть предпросмотр:\n{path.name}"
                    )
                    return

                self._preview_cap = reader
                self._preview_video_fps = reader.fps
                self._preview_video_total_frames = reader.total_frames
                self._preview_video_frame_idx = 0
                self._preview_tracker = _FaceTracker(persist_frames=6)
                self._preview_source_bgr = frame

                self.lbl_preview_title.configure(text=f"{prefix}{path.name}")
                self.btn_compare.grid()
                self.video_controls.grid()
                self._preview_seeking = True
                self.video_slider.configure(from_=0, to=max(1, reader.total_frames - 1))
                self.video_slider.set(0)
                self._preview_seeking = False
                self._update_video_time_label()
                self._render_preview_frame(frame, use_tracker=False)
        except Exception as exc:
            self._preview_source_bgr = None
            self.btn_compare.grid_remove()
            self.preview_box.configure(image=None, text=f"Ошибка предпросмотра:\n{exc}")

    def _update_video_time_label(self) -> None:
        cur_sec = self._preview_video_frame_idx / max(1.0, self._preview_video_fps)
        tot_sec = self._preview_video_total_frames / max(1.0, self._preview_video_fps)
        self.lbl_video_time.configure(
            text=f"{self._format_time(cur_sec)} / {self._format_time(tot_sec)}"
        )

    def _toggle_video_playback(self) -> None:
        if self._preview_cap is None:
            return
        if self._preview_playing:
            self._stop_video_preview()
        else:
            if self._preview_video_frame_idx >= self._preview_video_total_frames - 1:
                self._preview_cap.seek(0)
                self._preview_video_frame_idx = 0
                self._preview_tracker = _FaceTracker(persist_frames=6)
            self._preview_playing = True
            self._preview_next_ts = time.perf_counter()
            self.btn_play_pause.configure(text="⏸")
            self._video_preview_step()

    def _on_video_seek(self, val: float) -> None:
        if self._preview_seeking or self._preview_cap is None:
            return
        target_frame = max(0, min(self._preview_video_total_frames - 1, int(round(val))))
        ok, frame = self._preview_cap.seek(target_frame)
        if ok and frame is not None:
            self._preview_video_frame_idx = target_frame
            self._preview_source_bgr = frame
            self._preview_tracker = _FaceTracker(persist_frames=6)
            self._preview_next_ts = time.perf_counter()
            self._update_video_time_label()
            self._render_preview_frame(frame, use_tracker=False)

    def _loop_video_to_start(self) -> tuple[bool, object]:
        if self._preview_cap is None:
            return False, None
        self._preview_video_frame_idx = 0
        self._preview_tracker = _FaceTracker(persist_frames=6)
        return self._preview_cap.seek(0)

    def _video_preview_step(self) -> None:
        if not self._preview_playing or self._preview_cap is None:
            return

        ok, frame = self._preview_cap.read()
        if not ok or frame is None:
            ok, frame = self._loop_video_to_start()
            if not ok or frame is None:
                self._stop_video_preview()
                return

        self._preview_video_frame_idx = self._preview_cap.frame_idx
        self._preview_source_bgr = frame
        self._render_preview_frame(frame, use_tracker=True)

        self._preview_seeking = True
        self.video_slider.set(self._preview_video_frame_idx)
        self._preview_seeking = False
        self._update_video_time_label()

        frame_interval = 1.0 / max(1.0, self._preview_video_fps)
        now = time.perf_counter()
        self._preview_next_ts += frame_interval

        if self._preview_next_ts < now:
            behind = now - self._preview_next_ts
            frames_behind = min(2, int(behind / frame_interval))
            for _ in range(frames_behind):
                if not self._preview_cap.grab():
                    self._preview_cap.seek(0)
                    self._preview_tracker = _FaceTracker(persist_frames=6)
                    break
            self._preview_next_ts = now
            delay_ms = 1
        else:
            delay_ms = max(1, int((self._preview_next_ts - now) * 1000))

        self._preview_after_id = self.after(delay_ms, self._video_preview_step)

    @staticmethod
    def _resize_for_preview(frame_bgr, max_w: int = 580, max_h: int = 420):
        h, w = frame_bgr.shape[:2]
        if w <= max_w and h <= max_h:
            return frame_bgr.copy()
        scale = min(max_w / float(w), max_h / float(h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    def _render_preview_frame(self, source_bgr, use_tracker: bool = False) -> None:
        if self.engine is None or source_bgr is None:
            return
        frame = self._resize_for_preview(source_bgr, max_w=580, max_h=420)
        fh, fw = frame.shape[:2]

        if not self._show_original:
            cfg = self._current_config()
            boxes = self.engine.detect_faces(frame, cfg)
            if use_tracker and self._preview_tracker is not None:
                boxes_to_draw = self._preview_tracker.update(boxes, frame_size=(fw, fh))
            else:
                boxes_to_draw = boxes
            if boxes_to_draw:
                self.engine.apply_censor(
                    frame, boxes_to_draw, style=cfg.style, pixel_blocks=cfg.pixel_blocks
                )
            if not self._preview_playing:
                self.lbl_faces_badge.configure(text=f"Найдено лиц в кадре: {len(boxes)}")
        else:
            if not self._preview_playing:
                self.lbl_faces_badge.configure(text="Показан оригинал")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._preview_ctk_image = ctk.CTkImage(
            light_image=pil_img, dark_image=pil_img, size=(fw, fh)
        )
        self.preview_box.configure(image=self._preview_ctk_image, text="")

    def _update_preview_image(self) -> None:
        if self.engine is None or self._preview_source_bgr is None:
            return
        if not self._preview_playing:
            self._render_preview_frame(self._preview_source_bgr, use_tracker=False)

    def _log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.btn_start.configure(state=state)
        self.btn_pick_file.configure(state=state)
        self.btn_pick_folder.configure(state=state)
        self.btn_output_dir.configure(state=state)
        self.chk_recursive.configure(state=state)
        self.codec_menu.configure(state=state)
        if busy:
            self.btn_cancel.grid()
        else:
            self.btn_cancel.grid_remove()

    def _start_processing(self) -> None:
        if self.engine is None:
            messagebox.showerror("Ошибка", self.engine_error or "Модель не загружена.")
            return
        if not self.selected_files:
            self._choose_file()
            return

        self._stop_video_preview()
        self._cancel_event.clear()
        self._set_busy(True)
        self.progress_bar.set(0)
        self.btn_open_result.grid_remove()

        files = list(self.selected_files)
        cfg = self._current_config()
        out_dir = self.output_dir

        self._log(f"Начало обработки ({len(files)} файл., стиль: {self.style_var.get()})")

        self._worker_thread = threading.Thread(
            target=self._run_batch,
            args=(files, out_dir, cfg),
            daemon=True,
        )
        self._worker_thread.start()

    def _cancel_processing(self) -> None:
        self._cancel_event.set()
        self.lbl_status.configure(text="Остановка...")

    def _run_batch(
        self, files: list[Path], out_dir: Path | None, cfg: CensorConfig
    ) -> None:
        assert self.engine is not None
        total = len(files)
        succeeded = 0
        failed = 0
        last_folder: Path | None = None

        for idx, file_path in enumerate(files, start=1):
            if self._cancel_event.is_set():
                self.after(0, self._log, "Обработка отменена.")
                break

            out_path = build_output_path(file_path, out_dir, video_codec=cfg.video_codec)
            last_folder = out_path.parent
            self.after(
                0,
                lambda i=idx, name=file_path.name: self.lbl_status.configure(
                    text=f"Обработка {i} из {total}: {name}"
                ),
            )

            try:
                if is_image_file(file_path):
                    res = self.engine.process_image(file_path, out_path, cfg)
                    succeeded += 1
                    self.after(
                        0,
                        self._log,
                        f"Фото готово: {out_path.name} (лиц: {res.faces_detected})",
                    )
                    self.after(0, self.progress_bar.set, idx / total)
                elif is_video_file(file_path):
                    def on_video_progress(
                        cur: int, tot: int, file_i: int = idx, name: str = file_path.name
                    ) -> None:
                        if tot > 0:
                            frac = ((file_i - 1) + (cur / tot)) / total
                            self.after(0, self.progress_bar.set, frac)
                            if cur % 15 == 0 or cur == tot:
                                pct = int(cur * 100 / tot)
                                self.after(
                                    0,
                                    lambda: self.lbl_status.configure(
                                        text=f"Видео {file_i}/{total}: {pct}% ({name})"
                                    ),
                                )

                    res = self.engine.process_video(
                        file_path,
                        out_path,
                        cfg,
                        progress_callback=on_video_progress,
                        cancel_event=self._cancel_event,
                    )
                    succeeded += 1
                    audio_note = ", со звуком" if res.audio_preserved else ""
                    codec_note = f", {res.encoder_used}" if res.encoder_used else ""
                    self.after(
                        0,
                        self._log,
                        f"Видео готово: {out_path.name} (лиц: {res.faces_detected}{codec_note}{audio_note})",
                    )
                    self.after(0, self.progress_bar.set, idx / total)
            except InterruptedError:
                self.after(0, self._log, "Обработка остановлена.")
                break
            except Exception as exc:
                failed += 1
                self.after(0, self._log, f"Ошибка ({file_path.name}): {exc}")

        self.last_output_folder = last_folder

        def finish_ui() -> None:
            self._set_busy(False)
            if self._cancel_event.is_set():
                self.lbl_status.configure(text=f"Остановлено. Готово: {succeeded}")
            elif failed > 0:
                self.progress_bar.set(1.0)
                self.lbl_status.configure(text=f"Готово: {succeeded}, ошибок: {failed}")
                if not self._history_open:
                    self._toggle_history()
            else:
                self.progress_bar.set(1.0)
                self.lbl_status.configure(text=f"Готово — обработано файлов: {succeeded}")
            if succeeded > 0 and self.last_output_folder and self.last_output_folder.exists():
                self.btn_open_result.grid()

        self.after(0, finish_ui)

    def _open_result_folder(self) -> None:
        if self.last_output_folder and self.last_output_folder.exists():
            os.startfile(str(self.last_output_folder))

    def _on_close(self) -> None:
        self._cancel_event.set()
        self._release_video_preview()
        self.destroy()


def main() -> None:
    app = FaceCensorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
