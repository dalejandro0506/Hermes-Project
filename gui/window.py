"""Main application window built with CustomTkinter.

The window offers two operation modes selected via a segmented control:

* **Archivo individual** - the original single-file workflow (select a file,
  transcribe, view and export).
* **Procesamiento por lotes** - pick a source and destination folder and
  process every media file sequentially, reusing the loaded models, with a
  visible queue, a global progress bar, a batch summary card and a
  history-based time estimate broken down by stage.
"""

from __future__ import annotations

import functools
import threading
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable, Dict, List, Optional

import customtkinter as ctk

from batch.batch_processor import BatchFile, BatchProcessor, FileStatus
from export.docx_export import export_docx
from export.excel_export import export_xlsx
from export.txt_export import export_txt
from pipeline import AlignedSegment, TranscriptionPipeline
from transcription.whisper_engine import AVAILABLE_MODELS, DEFAULT_MODEL, WhisperEngine
from utils import run_stats
from utils.config_manager import load_config, save_config
from utils.logger import get_logger
from utils.media_utils import probe_duration_seconds
from utils.time_utils import format_duration_human, format_mmss

logger = get_logger(__name__)

SUPPORTED_FILETYPES = [
    ("Audio y video", "*.mp3 *.wav *.m4a *.mp4 *.aac *.flac *.ogg *.mov *.mkv"),
    ("Todos los archivos", "*.*"),
]

MODE_INDIVIDUAL = "Archivo individual"
MODE_BATCH = "Procesamiento por lotes"

# ---------------------------------------------------------------------------
# Palette — "E30": elegant and restrained. Every value is a (light, dark) pair
# so colors adapt to the Windows/system theme. Color is used like trim, not
# bodywork: surfaces stay neutral gray, accents are precise.
#   Individual mode = navy + emerald.   Batch mode = gold + rust (reddish).
# ---------------------------------------------------------------------------
# Names kept for stability, but the values are the deepened "E30" tones:
#   Individual = navy + emerald.  Batch = coñac (COLOR_YELLOW) + ruby (COLOR_BROWN).
COLOR_BLUE = ("#173158", "#3E6DB5")        # navy (deep)
COLOR_BLUE_HOVER = ("#101F3A", "#33598F")
COLOR_GREEN = ("#0C6E4F", "#13A074")       # emerald (deep)
COLOR_GREEN_HOVER = ("#08533C", "#0F855F")
COLOR_YELLOW = ("#6B3A1B", "#9C5A2E")      # coñac (deep warm brown)
COLOR_YELLOW_HOVER = ("#522C14", "#824A26")
COLOR_BROWN = ("#8C1D2C", "#B23347")       # ruby red (deep)
COLOR_BROWN_HOVER = ("#6E1622", "#94293A")
COLOR_GRAY = ("#E6E4DE", "#2B2D30")        # card surface, adapts to theme
COLOR_GRAY_DARK = ("#D7D4CC", "#212327")
COLOR_RED = ("#A6132A", "#E0685C")         # error status
COLOR_MUTED = ("#7A7A76", "#9AA0A6")       # pending / muted

# All button labels stay white for strong contrast against the deep fills.
WHITE_TEXT = ("#FFFFFF", "#FFFFFF")
ON_GOLD_TEXT = WHITE_TEXT
ON_ACCENT_TEXT = WHITE_TEXT

# (symbol, color) per queue status. Status colors are semantic and identical
# in both modes (completed=green, error=red, ...), independent of mode accent.
STATUS_STYLE: Dict[FileStatus, tuple] = {
    FileStatus.PENDING: ("○", COLOR_MUTED),
    FileStatus.PROCESSING: ("⟳", COLOR_BLUE),
    FileStatus.COMPLETED: ("✓", COLOR_GREEN),
    FileStatus.ERROR: ("✗", COLOR_RED),
    FileStatus.SKIPPED: ("⊘", COLOR_YELLOW),
}

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")


def _device_label(device: str) -> str:
    """Human-friendly device label (``cpu`` -> ``CPU``, ``cuda`` -> ``GPU``)."""
    return "GPU" if device == "cuda" else device.upper()


class App(ctk.CTk):
    """Main application window for the audio/video transcription tool."""

    def __init__(self) -> None:
        """Initialize the main window, load configuration and build widgets."""
        super().__init__()

        self.title("Hermes — Transcripción y Diarización Local")
        self.geometry("1040x780")
        self.minsize(900, 680)

        self.config_data = load_config()
        self.device = WhisperEngine.detect_device()

        # Individual-mode state.
        self.selected_file: Optional[Path] = None
        self.selected_file_duration: Optional[float] = None
        self.segments: List[AlignedSegment] = []
        self.is_processing = False

        # Batch-mode state.
        self.batch_source: Optional[Path] = None
        self.batch_dest: Optional[Path] = None
        self.batch_processor: Optional[BatchProcessor] = None
        self.batch_is_processing = False
        self.batch_rows: List[Dict[str, ctk.CTkBaseClass]] = []

        self._build_layout()

    # ------------------------------------------------------------------
    # Top-level layout
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        """Construct the shared header, the mode selector and both panels."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=20, pady=(18, 8), sticky="ew")

        title_label = ctk.CTkLabel(
            header,
            text="Hermes",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        title_label.grid(row=0, column=0, sticky="w")

        subtitle = ctk.CTkLabel(
            header,
            text="Transcripción y diarización local",
            text_color=COLOR_MUTED,
        )
        subtitle.grid(row=0, column=1, sticky="sw", padx=(12, 0), pady=(0, 3))

        # Thin accent line under the title; its color follows the active mode.
        self.title_accent = ctk.CTkFrame(header, height=3, width=200, fg_color=COLOR_BLUE)
        self.title_accent.grid(row=1, column=0, sticky="w", pady=(5, 0))

        # ---- Shared controls: Whisper model + detected device ---------------
        shared_frame = ctk.CTkFrame(self, fg_color=COLOR_GRAY)
        shared_frame.grid(row=1, column=0, padx=20, pady=6, sticky="ew")

        model_label = ctk.CTkLabel(shared_frame, text="Modelo Whisper:")
        model_label.grid(row=0, column=0, padx=(15, 10), pady=10)

        default_model = self.config_data.get("whisper_model", DEFAULT_MODEL)
        if default_model not in AVAILABLE_MODELS:
            default_model = DEFAULT_MODEL

        self.model_var = ctk.StringVar(value=default_model)
        self.model_menu = ctk.CTkOptionMenu(
            shared_frame,
            values=AVAILABLE_MODELS,
            variable=self.model_var,
            command=self._on_model_change,
        )
        self.model_menu.grid(row=0, column=1, padx=(0, 25), pady=10)

        self.device_label = ctk.CTkLabel(
            shared_frame,
            text=f"Dispositivo detectado: {_device_label(self.device)}",
        )
        self.device_label.grid(row=0, column=2, padx=(0, 15), pady=10)

        # ---- Mode selector ---------------------------------------------------
        self.mode_var = ctk.StringVar(value=MODE_INDIVIDUAL)
        self.mode_selector = ctk.CTkSegmentedButton(
            self,
            values=[MODE_INDIVIDUAL, MODE_BATCH],
            variable=self.mode_var,
            command=self._on_mode_change,
            selected_color=COLOR_BLUE,
            selected_hover_color=COLOR_BLUE_HOVER,
            unselected_color=COLOR_GRAY,
            unselected_hover_color=COLOR_GRAY_DARK,
        )
        self.mode_selector.grid(row=2, column=0, padx=20, pady=(4, 8), sticky="w")

        # ---- Content area: the two panels share this cell -------------------
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.grid(row=3, column=0, padx=0, pady=0, sticky="nsew")
        self.content_frame.grid_columnconfigure(0, weight=1)
        self.content_frame.grid_rowconfigure(0, weight=1)

        self.individual_frame = self._build_individual_panel(self.content_frame)
        self.batch_frame = self._build_batch_panel(self.content_frame)

        self._show_mode(MODE_INDIVIDUAL)
        self._refresh_individual_estimate()

    def _on_mode_change(self, value: str) -> None:
        """Switch the visible panel; ignored while a job is running."""
        if self.is_processing or self.batch_is_processing:
            # Revert the selector and warn instead of switching mid-job.
            current = MODE_BATCH if self.batch_is_processing else MODE_INDIVIDUAL
            self.mode_var.set(current)
            messagebox.showinfo(
                "Procesamiento en curso",
                "Espera a que termine el proceso actual antes de cambiar de modo.",
            )
            return
        self._show_mode(value)

    def _show_mode(self, value: str) -> None:
        """Show the panel for ``value`` and hide the other."""
        if value == MODE_BATCH:
            self.individual_frame.grid_remove()
            self.batch_frame.grid(row=0, column=0, sticky="nsew")
        else:
            self.batch_frame.grid_remove()
            self.individual_frame.grid(row=0, column=0, sticky="nsew")
        self._apply_mode_theme(value)

    def _apply_mode_theme(self, mode: str) -> None:
        """Tint the shared chrome with the active mode's identity color.

        Individual mode is navy; batch mode is coñac. The *inactive* segment of
        the mode selector previews the other side: green when individual is
        active, ruby red when batch is active.
        """
        if mode == MODE_BATCH:
            primary, hover = COLOR_YELLOW, COLOR_YELLOW_HOVER      # coñac
            other, other_hover = COLOR_BROWN, COLOR_BROWN_HOVER    # ruby (individual segment)
        else:
            primary, hover = COLOR_BLUE, COLOR_BLUE_HOVER          # navy
            other, other_hover = COLOR_GREEN, COLOR_GREEN_HOVER    # emerald (batch segment)

        self.title_accent.configure(fg_color=primary)
        self.mode_selector.configure(
            selected_color=primary,
            selected_hover_color=hover,
            unselected_color=other,
            unselected_hover_color=other_hover,
            text_color=WHITE_TEXT,
        )
        self.model_menu.configure(
            fg_color=primary, button_color=hover, text_color=WHITE_TEXT
        )

    # ==================================================================
    # Individual panel
    # ==================================================================
    def _build_individual_panel(self, parent: ctk.CTkBaseClass) -> ctk.CTkFrame:
        """Build the single-file panel (original workflow)."""
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(3, weight=1)

        # File selection.
        file_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        file_frame.grid(row=0, column=0, padx=20, pady=10, sticky="ew")
        file_frame.grid_columnconfigure(0, weight=1)

        self.file_entry = ctk.CTkEntry(
            file_frame, placeholder_text="Ningún archivo seleccionado"
        )
        self.file_entry.grid(row=0, column=0, padx=(10, 10), pady=10, sticky="ew")
        self.file_entry.configure(state="disabled")

        self.browse_button = ctk.CTkButton(
            file_frame, text="Seleccionar archivo", command=self._on_browse,
            fg_color=COLOR_BLUE, hover_color=COLOR_BLUE_HOVER, text_color=WHITE_TEXT,
        )
        self.browse_button.grid(row=0, column=1, padx=(0, 10), pady=10)

        # Transcribe button.
        controls_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        controls_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.transcribe_button = ctk.CTkButton(
            controls_frame,
            text="Transcribir",
            command=self._on_transcribe,
            fg_color=COLOR_BLUE,
            hover_color=COLOR_BLUE_HOVER,
            text_color=WHITE_TEXT,
            width=160,
        )
        self.transcribe_button.grid(row=0, column=0, padx=15, pady=10)

        # Progress.
        progress_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        progress_frame.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        progress_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(progress_frame, text="Listo.")
        self.status_label.grid(row=0, column=0, padx=15, pady=(10, 0), sticky="w")

        self.progress_bar = ctk.CTkProgressBar(
            progress_frame, mode="indeterminate", progress_color=COLOR_GREEN
        )
        self.progress_bar.grid(row=1, column=0, padx=15, pady=(5, 10), sticky="ew")
        self.progress_bar.set(0)

        # Transcript display (left) + estimate card (right).
        body = ctk.CTkFrame(frame, fg_color="transparent")
        body.grid(row=3, column=0, padx=20, pady=10, sticky="nsew")
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        self.transcript_box = ctk.CTkTextbox(body, wrap="word", font=ctk.CTkFont(size=13))
        self.transcript_box.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        self.transcript_box.configure(state="disabled")

        individual_cards = ctk.CTkFrame(body, fg_color="transparent")
        individual_cards.grid(row=0, column=1, padx=0, pady=0, sticky="new")
        individual_cards.grid_columnconfigure(0, weight=1)
        self.individual_estimate = self._create_estimate_card(
            individual_cards, row=0, show_finish=True, show_duration=True
        )

        # Export buttons.
        export_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        export_frame.grid(row=4, column=0, padx=20, pady=(0, 20), sticky="ew")

        self.export_txt_button = ctk.CTkButton(
            export_frame, text="Exportar TXT", command=self._on_export_txt, state="disabled",
            fg_color=COLOR_GREEN, hover_color=COLOR_GREEN_HOVER,
        )
        self.export_txt_button.grid(row=0, column=0, padx=10, pady=10)

        self.export_docx_button = ctk.CTkButton(
            export_frame, text="Exportar DOCX", command=self._on_export_docx, state="disabled",
            fg_color=COLOR_GREEN, hover_color=COLOR_GREEN_HOVER,
        )
        self.export_docx_button.grid(row=0, column=1, padx=10, pady=10)

        self.export_xlsx_button = ctk.CTkButton(
            export_frame, text="Exportar XLSX", command=self._on_export_xlsx, state="disabled",
            fg_color=COLOR_GREEN, hover_color=COLOR_GREEN_HOVER,
        )
        self.export_xlsx_button.grid(row=0, column=2, padx=10, pady=10)

        return frame

    def _on_browse(self) -> None:
        """Open a file dialog so the user can select an audio/video file."""
        file_path = filedialog.askopenfilename(
            title="Selecciona un archivo de audio o video",
            filetypes=SUPPORTED_FILETYPES,
        )
        if not file_path:
            return

        self.selected_file = Path(file_path)
        self.file_entry.configure(state="normal")
        self.file_entry.delete(0, "end")
        self.file_entry.insert(0, str(self.selected_file))
        self.file_entry.configure(state="disabled")
        logger.info("Selected file: %s", self.selected_file)

        # Probe duration and refresh the estimate card.
        self.selected_file_duration = probe_duration_seconds(self.selected_file)
        self._refresh_individual_estimate()

    def _refresh_individual_estimate(self) -> None:
        """Update the individual-mode estimate card for the selected file."""
        widgets = self.individual_estimate
        duration_label = widgets.get("duration")
        if self.selected_file is None or not self.selected_file_duration:
            if duration_label is not None:
                duration_label.configure(text="—")  # type: ignore[union-attr]
            self._update_estimate_card(widgets, None, empty_text="Selecciona un archivo")
            return

        if duration_label is not None:
            duration_label.configure(  # type: ignore[union-attr]
                text=format_duration_human(self.selected_file_duration)
            )
        est = run_stats.estimate(
            self.model_var.get(), self.device, self.selected_file_duration
        )
        self._update_estimate_card(widgets, est)

    def _on_model_change(self, value: str) -> None:
        """Persist the selected Whisper model and refresh batch estimates."""
        self.config_data["whisper_model"] = value
        try:
            save_config(self.config_data)
        except OSError:
            logger.warning("No se pudo guardar la selección de modelo en config.json")
        # Estimates depend on the model: refresh whichever cards exist.
        self._refresh_individual_estimate()
        if self.batch_source is not None:
            self._refresh_batch_estimate()

    def _on_transcribe(self) -> None:
        """Validate input and start the transcription pipeline in a thread."""
        if self.is_processing:
            return

        if self.selected_file is None or not self.selected_file.exists():
            messagebox.showwarning(
                "Archivo no seleccionado",
                "Por favor selecciona un archivo de audio o video válido.",
            )
            return

        if not self._confirm_without_token():
            return

        self.is_processing = True
        self._set_controls_enabled(False)
        self._clear_transcript()
        self.progress_bar.configure(mode="indeterminate")
        self.progress_bar.start()
        self._set_status("Cargando modelo...")

        thread = threading.Thread(target=self._run_pipeline, daemon=True)
        thread.start()

    def _confirm_without_token(self) -> bool:
        """Warn (once) if no Hugging Face token is configured. Returns proceed."""
        if self.config_data.get("huggingface_token", ""):
            return True
        return messagebox.askyesno(
            "Token de Hugging Face no configurado",
            "No se encontró un token de Hugging Face en config.json.\n"
            "La diarización de hablantes no estará disponible y todo el "
            "texto se asignará a un único hablante (Speaker 1).\n\n"
            "¿Deseas continuar solo con la transcripción?",
        )

    def _run_pipeline(self) -> None:
        """Run the single-file pipeline on a background thread."""
        try:
            pipeline = TranscriptionPipeline(
                whisper_model=self.model_var.get(),
                huggingface_token=self.config_data.get("huggingface_token", ""),
                device=self.device,
            )
            segments = pipeline.run(self.selected_file, progress_callback=self._on_progress)
            self.after(0, lambda: self._on_pipeline_success(segments))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Pipeline execution failed")
            error_message = str(exc)
            self.after(0, lambda: self._on_pipeline_error(error_message))

    def _on_progress(self, status: str) -> None:
        """Thread-safe progress callback for the single-file pipeline."""
        self.after(0, lambda: self._set_status(status))

    def _on_pipeline_success(self, segments: List[AlignedSegment]) -> None:
        """Handle a successfully completed single-file run."""
        self.segments = segments
        self._render_transcript(segments)
        self._set_status("Finalizado.")
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate")
        self.progress_bar.set(1)
        self._set_controls_enabled(True)
        self._set_export_buttons_enabled(bool(segments))
        self.is_processing = False

    def _on_pipeline_error(self, message: str) -> None:
        """Handle a failed single-file run."""
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate")
        self.progress_bar.set(0)
        self._set_status("Error.")
        self._set_controls_enabled(True)
        self.is_processing = False
        messagebox.showerror("Error de procesamiento", message)

    # ---- Export handlers (individual) ------------------------------------
    def _on_export_txt(self) -> None:
        self._export(export_txt, [("Archivo de texto", "*.txt")], ".txt", "Exportación TXT")

    def _on_export_docx(self) -> None:
        self._export(export_docx, [("Documento Word", "*.docx")], ".docx", "Exportación DOCX")

    def _on_export_xlsx(self) -> None:
        self._export(export_xlsx, [("Libro de Excel", "*.xlsx")], ".xlsx", "Exportación XLSX")

    def _export(
        self,
        export_func: Callable[[List[AlignedSegment], str], None],
        filetypes: List[tuple[str, str]],
        default_ext: str,
        title: str,
    ) -> None:
        """Run a generic export using a save-file dialog."""
        if not self.segments:
            messagebox.showwarning(title, "No hay una transcripción para exportar.")
            return

        output_path = filedialog.asksaveasfilename(
            title=title,
            defaultextension=default_ext,
            filetypes=filetypes,
        )
        if not output_path:
            return

        try:
            export_func(self.segments, output_path)
            messagebox.showinfo(title, f"Archivo guardado correctamente:\n{output_path}")
        except OSError as exc:
            messagebox.showerror(title, str(exc))

    # ---- Individual helpers ----------------------------------------------
    def _render_transcript(self, segments: List[AlignedSegment]) -> None:
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        for segment in segments:
            self.transcript_box.insert("end", f"{segment.speaker}:\n")
            self.transcript_box.insert("end", f"{segment.text.strip()}\n\n")
        self.transcript_box.configure(state="disabled")

    def _clear_transcript(self) -> None:
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        self.transcript_box.configure(state="disabled")
        self.segments = []
        self._set_export_buttons_enabled(False)

    def _set_status(self, status: str) -> None:
        self.status_label.configure(text=status)

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.browse_button.configure(state=state)
        self.model_menu.configure(state=state)
        self.transcribe_button.configure(state=state)

    def _set_export_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.export_txt_button.configure(state=state)
        self.export_docx_button.configure(state=state)
        self.export_xlsx_button.configure(state=state)

    # ==================================================================
    # Batch panel
    # ==================================================================
    def _build_batch_panel(self, parent: ctk.CTkBaseClass) -> ctk.CTkFrame:
        """Build the batch (folder) processing panel."""
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(5, weight=1)

        # ---- Source folder ---------------------------------------------------
        source_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        source_frame.grid(row=0, column=0, padx=20, pady=(10, 6), sticky="ew")
        source_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(source_frame, text="Carpeta origen:", width=120, anchor="w").grid(
            row=0, column=0, padx=(12, 8), pady=10
        )
        self.source_entry = ctk.CTkEntry(source_frame, placeholder_text="Sin seleccionar")
        self.source_entry.grid(row=0, column=1, padx=(0, 8), pady=10, sticky="ew")
        self.source_entry.configure(state="disabled")
        self.source_button = ctk.CTkButton(
            source_frame, text="Seleccionar", width=120, command=self._on_batch_browse_source,
            fg_color=COLOR_YELLOW, hover_color=COLOR_YELLOW_HOVER, text_color=WHITE_TEXT,
        )
        self.source_button.grid(row=0, column=2, padx=(0, 12), pady=10)

        # ---- Destination folder ---------------------------------------------
        dest_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        dest_frame.grid(row=1, column=0, padx=20, pady=6, sticky="ew")
        dest_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(dest_frame, text="Carpeta destino:", width=120, anchor="w").grid(
            row=0, column=0, padx=(12, 8), pady=10
        )
        self.dest_entry = ctk.CTkEntry(dest_frame, placeholder_text="Sin seleccionar")
        self.dest_entry.grid(row=0, column=1, padx=(0, 8), pady=10, sticky="ew")
        self.dest_entry.configure(state="disabled")
        self.dest_button = ctk.CTkButton(
            dest_frame, text="Seleccionar", width=120, command=self._on_batch_browse_dest,
            fg_color=COLOR_YELLOW, hover_color=COLOR_YELLOW_HOVER, text_color=WHITE_TEXT,
        )
        self.dest_button.grid(row=0, column=2, padx=(0, 12), pady=10)

        # ---- Output formats --------------------------------------------------
        formats_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        formats_frame.grid(row=2, column=0, padx=20, pady=6, sticky="ew")

        ctk.CTkLabel(formats_frame, text="Formatos de salida:").grid(
            row=0, column=0, padx=(14, 12), pady=10, sticky="w"
        )
        self.fmt_txt_var = ctk.BooleanVar(value=False)
        self.fmt_docx_var = ctk.BooleanVar(value=True)
        self.fmt_xlsx_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            formats_frame, text="TXT", variable=self.fmt_txt_var,
            command=self._on_formats_change,
            fg_color=COLOR_YELLOW, hover_color=COLOR_YELLOW_HOVER,
        ).grid(row=0, column=1, padx=10, pady=10)
        ctk.CTkCheckBox(
            formats_frame, text="DOCX", variable=self.fmt_docx_var,
            command=self._on_formats_change,
            fg_color=COLOR_YELLOW, hover_color=COLOR_YELLOW_HOVER,
        ).grid(row=0, column=2, padx=10, pady=10)
        ctk.CTkCheckBox(
            formats_frame, text="XLSX", variable=self.fmt_xlsx_var,
            command=self._on_formats_change,
            fg_color=COLOR_YELLOW, hover_color=COLOR_YELLOW_HOVER,
        ).grid(row=0, column=3, padx=10, pady=10)

        # ---- Action buttons --------------------------------------------------
        action_frame = ctk.CTkFrame(frame, fg_color="transparent")
        action_frame.grid(row=3, column=0, padx=20, pady=6, sticky="ew")

        self.process_button = ctk.CTkButton(
            action_frame,
            text="Procesar carpeta",
            command=self._on_process_folder,
            fg_color=COLOR_YELLOW,
            hover_color=COLOR_YELLOW_HOVER,
            text_color=ON_GOLD_TEXT,
            width=180,
            state="disabled",
        )
        self.process_button.grid(row=0, column=0, padx=(0, 10), pady=6)

        self.stop_button = ctk.CTkButton(
            action_frame,
            text="Detener",
            command=self._on_stop_batch,
            fg_color=COLOR_BROWN,
            hover_color=COLOR_BROWN_HOVER,
            text_color=WHITE_TEXT,
            width=120,
            state="disabled",
        )
        self.stop_button.grid(row=0, column=1, padx=(0, 10), pady=6)

        self.batch_status_label = ctk.CTkLabel(action_frame, text="Listo.", anchor="w")
        self.batch_status_label.grid(row=0, column=2, padx=(10, 0), pady=6, sticky="w")

        # ---- Global progress -------------------------------------------------
        global_frame = ctk.CTkFrame(frame, fg_color=COLOR_GRAY)
        global_frame.grid(row=4, column=0, padx=20, pady=6, sticky="ew")
        global_frame.grid_columnconfigure(0, weight=1)

        self.global_progress_label = ctk.CTkLabel(
            global_frame, text="Progreso general: 0 de 0 archivos", anchor="w"
        )
        self.global_progress_label.grid(row=0, column=0, padx=15, pady=(10, 0), sticky="w")

        self.global_progress = ctk.CTkProgressBar(
            global_frame, mode="determinate", progress_color=COLOR_YELLOW
        )
        self.global_progress.grid(row=1, column=0, padx=15, pady=(5, 10), sticky="ew")
        self.global_progress.set(0)

        # ---- Queue (left) + info cards (right) ------------------------------
        body_frame = ctk.CTkFrame(frame, fg_color="transparent")
        body_frame.grid(row=5, column=0, padx=20, pady=(6, 16), sticky="nsew")
        body_frame.grid_columnconfigure(0, weight=3)
        body_frame.grid_columnconfigure(1, weight=2)
        body_frame.grid_rowconfigure(0, weight=1)

        self.queue_frame = ctk.CTkScrollableFrame(
            body_frame,
            label_text="Cola de procesamiento",
            border_width=1,
            border_color=COLOR_YELLOW,
            label_fg_color=COLOR_GRAY,
        )
        self.queue_frame.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        self.queue_frame.grid_columnconfigure(0, weight=1)

        cards_frame = ctk.CTkFrame(body_frame, fg_color="transparent")
        cards_frame.grid(row=0, column=1, padx=0, pady=0, sticky="nsew")
        cards_frame.grid_columnconfigure(0, weight=1)

        self._build_summary_card(cards_frame)
        self.batch_estimate = self._create_estimate_card(
            cards_frame, row=1, show_finish=True, accent=COLOR_YELLOW, border=COLOR_BROWN
        )

        return frame

    def _build_summary_card(self, parent: ctk.CTkBaseClass) -> None:
        """Build the 'Lote actual' summary card."""
        card = ctk.CTkFrame(
            parent, fg_color=COLOR_GRAY, border_width=1, border_color=COLOR_YELLOW
        )
        card.grid(row=0, column=0, padx=0, pady=(0, 10), sticky="ew")
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card, text="Lote actual", font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, columnspan=2, padx=14, pady=(12, 8), sticky="w")

        self.summary_values: Dict[str, ctk.CTkLabel] = {}
        rows = [
            ("Archivos:", "files"),
            ("Duración total:", "duration"),
            ("Modelo:", "model"),
            ("Dispositivo:", "device"),
        ]
        for i, (label_text, key) in enumerate(rows, start=1):
            ctk.CTkLabel(card, text=label_text, anchor="w").grid(
                row=i, column=0, padx=(14, 8), pady=4, sticky="w"
            )
            value = ctk.CTkLabel(card, text="—", anchor="e")
            value.grid(row=i, column=1, padx=(8, 14), pady=4, sticky="e")
            self.summary_values[key] = value

        # Pad bottom.
        ctk.CTkLabel(card, text="").grid(row=len(rows) + 1, column=0, pady=(0, 6))

    def _create_estimate_card(
        self,
        parent: ctk.CTkBaseClass,
        row: int = 0,
        show_finish: bool = True,
        show_duration: bool = False,
        accent=COLOR_GREEN,
        border=COLOR_BLUE,
    ) -> Dict[str, object]:
        """Build a reusable 'Tiempo estimado' card with per-stage breakdown.

        Returns a dict of label references so the card can be updated later by
        :meth:`_update_estimate_card`. Used by both the batch panel and the
        individual panel. ``accent`` colors the headline time; ``border`` is
        the thin identity trim for the card.
        """
        widgets: Dict[str, object] = {}

        card = ctk.CTkFrame(
            parent, fg_color=COLOR_GRAY, border_width=1, border_color=border
        )
        card.grid(row=row, column=0, padx=0, pady=(0, 10), sticky="ew")
        card.grid_columnconfigure(1, weight=1)
        widgets["frame"] = card

        r = 0
        ctk.CTkLabel(
            card, text="Tiempo estimado", font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=r, column=0, columnspan=2, padx=14, pady=(12, 4), sticky="w")
        r += 1

        if show_duration:
            ctk.CTkLabel(card, text="Duración del archivo:", anchor="w").grid(
                row=r, column=0, padx=(14, 8), pady=2, sticky="w"
            )
            duration = ctk.CTkLabel(card, text="—", anchor="e")
            duration.grid(row=r, column=1, padx=(8, 14), pady=2, sticky="e")
            widgets["duration"] = duration
            r += 1

        total = ctk.CTkLabel(
            card, text="≈ —", font=ctk.CTkFont(size=20, weight="bold"),
            text_color=accent,
        )
        total.grid(row=r, column=0, columnspan=2, padx=14, pady=(2, 2), sticky="w")
        widgets["total"] = total
        r += 1

        basis = ctk.CTkLabel(
            card, text="Sin datos suficientes", text_color="gray60", anchor="w", justify="left"
        )
        basis.grid(row=r, column=0, columnspan=2, padx=14, pady=(0, 8), sticky="w")
        widgets["basis"] = basis
        r += 1

        if show_finish:
            finish = ctk.CTkLabel(card, text="Finalización estimada: —", anchor="w")
            finish.grid(row=r, column=0, columnspan=2, padx=14, pady=(0, 8), sticky="w")
            widgets["finish"] = finish
            r += 1

        ctk.CTkLabel(
            card, text="Desglose por etapa", font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_MUTED,
        ).grid(row=r, column=0, columnspan=2, padx=14, pady=(2, 4), sticky="w")
        r += 1

        stages: Dict[str, ctk.CTkLabel] = {}
        for label_text, key in [
            ("Extracción:", "extraccion"),
            ("Diarización:", "diarizacion"),
            ("Transcripción:", "transcripcion"),
            ("Exportación:", "exportacion"),
        ]:
            ctk.CTkLabel(card, text=label_text, anchor="w").grid(
                row=r, column=0, padx=(14, 8), pady=2, sticky="w"
            )
            value = ctk.CTkLabel(card, text="—", anchor="e")
            value.grid(row=r, column=1, padx=(8, 14), pady=2, sticky="e")
            stages[key] = value
            r += 1
        widgets["stages"] = stages

        ctk.CTkLabel(card, text="").grid(row=r, column=0, pady=(0, 6))
        return widgets

    def _update_estimate_card(
        self,
        widgets: Dict[str, object],
        est: Optional[object],
        empty_text: str = "Sin datos suficientes",
    ) -> None:
        """Update an estimate card (built by :meth:`_create_estimate_card`)."""
        stages = widgets["stages"]  # type: ignore[index]

        if est is None or est.total_seconds <= 0:
            widgets["total"].configure(text="≈ —")  # type: ignore[union-attr]
            if "finish" in widgets:
                widgets["finish"].configure(text="Finalización estimada: —")  # type: ignore[union-attr]
            widgets["basis"].configure(text=empty_text)  # type: ignore[union-attr]
            for label in stages.values():  # type: ignore[union-attr]
                label.configure(text="—")
            return

        widgets["total"].configure(  # type: ignore[union-attr]
            text=f"≈ {format_duration_human(est.total_seconds)}"
        )
        if "finish" in widgets:
            finish_time = datetime.now() + timedelta(seconds=est.total_seconds)
            widgets["finish"].configure(  # type: ignore[union-attr]
                text=f"Finalización estimada: {finish_time.strftime('%H:%M')}"
            )

        model = self.model_var.get()
        if est.source == "history":
            widgets["basis"].configure(  # type: ignore[union-attr]
                text=f"Basado en {est.n_runs} ejecuciones previas\n"
                f"({model} + {_device_label(self.device)})"
            )
        else:
            widgets["basis"].configure(  # type: ignore[union-attr]
                text=f"Estimación base (sin histórico)\n"
                f"({model} + {_device_label(self.device)})"
            )

        for key, label in stages.items():  # type: ignore[union-attr]
            seconds = est.stages.get(key, 0.0)
            label.configure(text=format_mmss(seconds) if seconds > 0 else "—")

    # ---- Batch folder selection ------------------------------------------
    def _on_batch_browse_source(self) -> None:
        folder = filedialog.askdirectory(title="Selecciona la carpeta de origen")
        if not folder:
            return
        self.batch_source = Path(folder)
        self._set_entry_text(self.source_entry, str(self.batch_source))
        logger.info("Batch source folder: %s", self.batch_source)
        self._scan_batch()

    def _on_batch_browse_dest(self) -> None:
        folder = filedialog.askdirectory(title="Selecciona la carpeta de destino")
        if not folder:
            return
        self.batch_dest = Path(folder)
        self._set_entry_text(self.dest_entry, str(self.batch_dest))
        logger.info("Batch dest folder: %s", self.batch_dest)
        # Re-scan so resume (skipped) detection reflects the destination.
        if self.batch_source is not None:
            self._scan_batch()
        self._update_process_button_state()

    def _set_entry_text(self, entry: ctk.CTkEntry, text: str) -> None:
        entry.configure(state="normal")
        entry.delete(0, "end")
        entry.insert(0, text)
        entry.configure(state="disabled")

    def _update_process_button_state(self) -> None:
        ready = (
            self.batch_source is not None
            and self.batch_dest is not None
            and not self.batch_is_processing
            and len(self._selected_formats()) > 0
            and any(f.status != FileStatus.SKIPPED for f in self._scanned_files())
        )
        self.process_button.configure(state="normal" if ready else "disabled")

    def _scanned_files(self) -> List[BatchFile]:
        return self.batch_processor.files if self.batch_processor else []

    def _scan_batch(self) -> None:
        """Discover files in the source folder and render the queue + estimate."""
        if self.batch_source is None:
            return

        dest = self.batch_dest if self.batch_dest is not None else self.batch_source
        self.batch_processor = BatchProcessor(
            source_dir=self.batch_source,
            dest_dir=dest,
            whisper_model=self.model_var.get(),
            huggingface_token=self.config_data.get("huggingface_token", ""),
            device=self.device,
            formats=self._selected_formats(),
        )
        files = self.batch_processor.scan()
        self._render_queue(files)
        self._update_summary_card()
        self._refresh_batch_estimate()
        self._update_process_button_state()

        total = len(files)
        self.global_progress.set(0)
        skipped = sum(1 for f in files if f.status == FileStatus.SKIPPED)
        self.global_progress_label.configure(
            text=f"Progreso general: 0 de {total} archivos"
        )
        if total == 0:
            self.batch_status_label.configure(
                text="No se encontraron archivos de audio/video en la carpeta."
            )
        elif skipped:
            self.batch_status_label.configure(
                text=f"{total} archivos ({skipped} ya procesados, se omitirán)."
            )
        else:
            self.batch_status_label.configure(text=f"{total} archivos listos.")

    def _render_queue(self, files: List[BatchFile]) -> None:
        """Build one row per file in the scrollable queue."""
        for child in self.queue_frame.winfo_children():
            child.destroy()
        self.batch_rows = []

        for index, batch_file in enumerate(files):
            row = ctk.CTkFrame(self.queue_frame, fg_color="transparent")
            row.grid(row=index, column=0, padx=4, pady=2, sticky="ew")
            row.grid_columnconfigure(1, weight=1)

            symbol, color = STATUS_STYLE[batch_file.status]
            icon = ctk.CTkLabel(row, text=symbol, text_color=color, width=22,
                                font=ctk.CTkFont(size=15))
            icon.grid(row=0, column=0, padx=(4, 8), sticky="w")

            name = ctk.CTkLabel(row, text=batch_file.name, anchor="w")
            name.grid(row=0, column=1, sticky="w")

            detail = ctk.CTkLabel(row, text=self._row_detail(batch_file),
                                  text_color="gray60", anchor="e")
            detail.grid(row=0, column=2, padx=(8, 6), sticky="e")

            self.batch_rows.append({"icon": icon, "name": name, "detail": detail})

    def _row_detail(self, batch_file: BatchFile) -> str:
        """Right-aligned detail text for a queue row."""
        if batch_file.status == FileStatus.SKIPPED:
            return "ya procesado"
        if batch_file.status == FileStatus.ERROR:
            err = (batch_file.error or "error")
            return err if len(err) <= 30 else err[:27] + "..."
        if batch_file.status == FileStatus.COMPLETED and batch_file.elapsed_seconds:
            return format_duration_human(batch_file.elapsed_seconds)
        if batch_file.duration_seconds:
            return format_duration_human(batch_file.duration_seconds)
        return ""

    def _update_summary_card(self) -> None:
        files = self._scanned_files()
        total = len(files)
        total_duration = sum(f.duration_seconds or 0.0 for f in files)
        self.summary_values["files"].configure(text=str(total))
        self.summary_values["duration"].configure(
            text=format_duration_human(total_duration) if total_duration else "—"
        )
        self.summary_values["model"].configure(text=self.model_var.get())
        self.summary_values["device"].configure(text=_device_label(self.device))

    def _refresh_batch_estimate(self) -> None:
        """Recompute and display the history-based batch time estimate."""
        if self.batch_processor is None:
            self._update_estimate_card(self.batch_estimate, None)
            return

        durations = self.batch_processor.remaining_durations()
        est = run_stats.estimate_batch(self.model_var.get(), self.device, durations)
        self._update_estimate_card(self.batch_estimate, est)

    # ---- Output formats ---------------------------------------------------
    def _selected_formats(self) -> set:
        """Return the set of currently selected output formats."""
        formats: set = set()
        if self.fmt_txt_var.get():
            formats.add("txt")
        if self.fmt_docx_var.get():
            formats.add("docx")
        if self.fmt_xlsx_var.get():
            formats.add("xlsx")
        return formats

    def _on_formats_change(self) -> None:
        """Re-scan when formats change (resume detection depends on them)."""
        if self.batch_is_processing:
            return
        if self.batch_source is not None:
            self._scan_batch()
        self._update_process_button_state()

    # ---- Batch run --------------------------------------------------------
    def _on_process_folder(self) -> None:
        """Validate and start sequential batch processing in a thread."""
        if self.batch_is_processing:
            return
        if self.batch_source is None or self.batch_dest is None:
            messagebox.showwarning(
                "Carpetas no seleccionadas",
                "Selecciona la carpeta de origen y la carpeta de destino.",
            )
            return

        files = self._scanned_files()
        formats = self._selected_formats()
        if not formats:
            messagebox.showwarning(
                "Sin formato de salida",
                "Selecciona al menos un formato de salida (TXT, DOCX o XLSX).",
            )
            return

        if not any(f.status != FileStatus.SKIPPED for f in files):
            messagebox.showinfo(
                "Nada que procesar",
                "Todos los archivos ya tienen salida en la carpeta de destino.",
            )
            return

        if not self._confirm_without_token():
            return

        # Rebuild the processor with the current folders/model and wire callbacks.
        self.batch_processor = BatchProcessor(
            source_dir=self.batch_source,
            dest_dir=self.batch_dest,
            whisper_model=self.model_var.get(),
            huggingface_token=self.config_data.get("huggingface_token", ""),
            device=self.device,
            formats=formats,
            on_file_update=self._batch_file_update,
            on_progress=self._batch_progress,
            on_status=self._batch_status,
            on_finished=self._batch_finished,
        )
        self.batch_processor.scan()
        self._render_queue(self.batch_processor.files)
        self._update_summary_card()
        self._refresh_batch_estimate()

        self.batch_is_processing = True
        self._set_batch_controls_enabled(False)
        self.stop_button.configure(state="normal")

        thread = threading.Thread(target=self.batch_processor.run, daemon=True)
        thread.start()

    def _on_stop_batch(self) -> None:
        if self.batch_processor and self.batch_is_processing:
            self.batch_processor.cancel()
            self.batch_status_label.configure(text="Deteniendo tras el archivo actual...")
            self.stop_button.configure(state="disabled")

    # ---- Batch callbacks (invoked from worker thread -> marshalled) -------
    def _batch_file_update(self, index: int, batch_file: BatchFile) -> None:
        self.after(0, functools.partial(self._apply_file_update, index, batch_file))

    def _apply_file_update(self, index: int, batch_file: BatchFile) -> None:
        if index >= len(self.batch_rows):
            return
        symbol, color = STATUS_STYLE[batch_file.status]
        row = self.batch_rows[index]
        row["icon"].configure(text=symbol, text_color=color)
        row["detail"].configure(text=self._row_detail(batch_file))

    def _batch_progress(self, done: int, total: int) -> None:
        self.after(0, functools.partial(self._apply_progress, done, total))

    def _apply_progress(self, done: int, total: int) -> None:
        self.global_progress.set((done / total) if total else 0)
        self.global_progress_label.configure(
            text=f"Progreso general: {done} de {total} archivos"
        )
        self._refresh_batch_estimate()

    def _batch_status(self, message: str) -> None:
        self.after(0, lambda: self.batch_status_label.configure(text=message))

    def _batch_finished(self) -> None:
        self.after(0, self._apply_batch_finished)

    def _apply_batch_finished(self) -> None:
        self.batch_is_processing = False
        self._set_batch_controls_enabled(True)
        self.stop_button.configure(state="disabled")
        files = self._scanned_files()
        completed = sum(1 for f in files if f.status == FileStatus.COMPLETED)
        errors = sum(1 for f in files if f.status == FileStatus.ERROR)
        skipped = sum(1 for f in files if f.status == FileStatus.SKIPPED)
        summary = f"Lote finalizado: {completed} completados"
        if skipped:
            summary += f", {skipped} omitidos"
        if errors:
            summary += f", {errors} con error"
        self.batch_status_label.configure(text=summary + ".")
        self._refresh_batch_estimate()

    def _set_batch_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.source_button.configure(state=state)
        self.dest_button.configure(state=state)
        self.model_menu.configure(state=state)
        self._update_process_button_state()
        if not enabled:
            self.process_button.configure(state="disabled")
