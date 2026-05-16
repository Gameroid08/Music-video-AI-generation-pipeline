#!/usr/bin/env python3
"""
Music Video AI — Desktop Application
PyQt6 GUI for the AI-assisted music video generation pipeline.

Run:  python app.py
Deps: pip install PyQt6
"""

import sys
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, List

try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QTabWidget, QWidget,
        QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
        QLabel, QLineEdit, QPushButton, QFileDialog,
        QProgressBar, QPlainTextEdit, QTableWidget, QTableWidgetItem,
        QSlider, QScrollArea, QGroupBox, QCheckBox, QSpinBox,
        QDoubleSpinBox, QSplitter, QFrame, QMessageBox,
        QHeaderView, QTextEdit, QComboBox, QAbstractItemView,
        QSizePolicy,
    )
    from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSettings, QTimer
    from PyQt6.QtGui import QColor, QPixmap, QFont, QTextCursor
except ImportError:
    print("PyQt6 is required.  Run:  pip install PyQt6")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))

from analysis.lyric_segmenter import segment_lyrics_file
from analysis.lyric_analyser import analyse_segments
from analysis.state_builder import build_global_video_state
from analysis.prompt_builder import build_prompt_packages
from analysis.continuity_manager import (
    build_continuity_plans,
    apply_continuity_to_prompt_packages,
)
from analysis.llama_refiner import try_refine_prompt_package_with_llama
from core.schemas import GenerationConfig, SongMetadata
from generation.image_generator import HFInferenceImageGenerator, StableHordeImageGenerator, ReplicateImageGenerator
from core.prompt_logger import write_run_header, log_prompt
from postprocessing.style_editor import StyleEditConfig, apply_style_edits
from postprocessing.video_assembler import assemble_video_from_segment_images

# Constants

APP_NAME = "Music Video AI"
APP_VERSION = "2.0"

PIPELINE_STAGES = [
    ("segmentation", "Segment"),
    ("analysis",     "Analyse"),
    ("global_state", "State"),
    ("prompts",      "Prompts"),
    ("continuity",   "Continuity"),
    ("llama",        "Llama"),
    ("generation",   "Generate"),
    ("assembly",     "Assemble"),
]

STAGE_COLORS = {
    "pending": ("#6c7086", "#cdd6f4"),
    "running": ("#fab387", "#1e1e2e"),
    "done":    ("#a6e3a1", "#1e1e2e"),
    "failed":  ("#f38ba8", "#1e1e2e"),
}

STYLESHEET = """
QMainWindow, QDialog { background: #1e1e2e; color: #cdd6f4; }
QWidget { background: #1e1e2e; color: #cdd6f4; font-family: "Segoe UI", Arial, sans-serif; font-size: 13px; }

QTabWidget::pane { border: 1px solid #313244; border-radius: 4px; background: #1e1e2e; }
QTabBar::tab { background: #181825; color: #a6adc8; padding: 8px 22px; border: 1px solid #313244; border-bottom: none; border-radius: 4px 4px 0 0; min-width: 95px; }
QTabBar::tab:selected { background: #313244; color: #cdd6f4; border-bottom: 2px solid #89b4fa; }
QTabBar::tab:hover:!selected { background: #24273a; color: #cdd6f4; }

QGroupBox { border: 1px solid #313244; border-radius: 6px; margin-top: 12px; padding: 10px 8px 8px 8px; font-weight: bold; color: #89b4fa; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 5px; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
    background: #313244; border: 1px solid #45475a; border-radius: 4px;
    padding: 4px 8px; color: #cdd6f4; selection-background-color: #89b4fa;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QTextEdit:focus { border: 1px solid #89b4fa; }
QLineEdit[readOnly="true"] { color: #a6adc8; background: #24273a; }
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView { background: #313244; color: #cdd6f4; selection-background-color: #45475a; border: 1px solid #45475a; }

QPushButton {
    background: #313244; border: 1px solid #45475a; border-radius: 6px;
    padding: 6px 18px; color: #cdd6f4; font-weight: bold; min-width: 80px;
}
QPushButton:hover { background: #45475a; border-color: #89b4fa; }
QPushButton:pressed { background: #585b70; }
QPushButton:disabled { background: #181825; color: #585b70; border-color: #313244; }
QPushButton#run_btn { background: #89b4fa; color: #1e1e2e; border: none; font-size: 14px; padding: 8px 28px; }
QPushButton#run_btn:hover { background: #b4d0fb; }
QPushButton#run_btn:disabled { background: #313244; color: #585b70; border: 1px solid #45475a; }
QPushButton#cancel_btn { background: #f38ba8; color: #1e1e2e; border: none; padding: 8px 18px; }
QPushButton#cancel_btn:hover { background: #f7b8c7; }
QPushButton#cancel_btn:disabled { background: #313244; color: #585b70; border: 1px solid #45475a; }
QPushButton#export_btn { background: #a6e3a1; color: #1e1e2e; border: none; font-size: 13px; padding: 7px 22px; }
QPushButton#export_btn:hover { background: #c4efc1; }
QPushButton#export_btn:disabled { background: #313244; color: #585b70; border: 1px solid #45475a; }
QPushButton#open_btn { background: #cba6f7; color: #1e1e2e; border: none; padding: 7px 22px; }
QPushButton#open_btn:hover { background: #dcc0fb; }

QProgressBar { border: 1px solid #45475a; border-radius: 4px; background: #181825; height: 20px; text-align: center; color: #cdd6f4; font-weight: bold; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #89b4fa, stop:1 #74c7ec); border-radius: 3px; }

QPlainTextEdit { background: #181825; border: 1px solid #313244; border-radius: 4px; color: #a6e3a1; font-family: "Consolas", "Courier New", monospace; font-size: 12px; }

QTableWidget { background: #181825; border: 1px solid #313244; border-radius: 4px; gridline-color: #313244; color: #cdd6f4; alternate-background-color: #1e1e2e; }
QTableWidget::item { padding: 4px 6px; }
QTableWidget::item:selected { background: #45475a; color: #cdd6f4; }
QHeaderView::section { background: #313244; color: #89b4fa; padding: 6px 8px; border: none; border-right: 1px solid #45475a; border-bottom: 1px solid #45475a; font-weight: bold; }

QScrollBar:vertical { background: #181825; width: 10px; border-radius: 5px; }
QScrollBar::handle:vertical { background: #45475a; border-radius: 5px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #585b70; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #181825; height: 10px; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #45475a; border-radius: 5px; min-width: 20px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QCheckBox { color: #cdd6f4; spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 2px solid #45475a; border-radius: 3px; background: #313244; }
QCheckBox::indicator:checked { background: #89b4fa; border-color: #89b4fa; image: none; }

QSlider::groove:horizontal { height: 4px; background: #313244; border-radius: 2px; }
QSlider::handle:horizontal { background: #89b4fa; width: 16px; height: 16px; border-radius: 8px; margin: -6px 0; }
QSlider::sub-page:horizontal { background: #89b4fa; border-radius: 2px; }

QSplitter::handle { background: #313244; width: 2px; height: 2px; }

QLabel#header { font-size: 15px; font-weight: bold; color: #89b4fa; }
QLabel#hint { color: #6c7086; font-size: 11px; }
QLabel#status_ok { color: #a6e3a1; font-weight: bold; }
QLabel#status_err { color: #f38ba8; font-weight: bold; }
"""


# Worker Threads


def _compute_budget_plan(segments, max_clips: int, analyses_map: Optional[dict] = None):
    """
    Decide which segments to generate vs. fill with slow-motion copies.

    Generation selection
    --------------------
    ``max_clips`` slots are spread evenly through the song (temporal coverage).
    Even spacing ensures the video has freshly generated imagery distributed
    throughout rather than all clustered at the start.

    Source assignment
    -----------------
    When ``analyses_map`` is supplied (``{segment_id: LyricAnalysis}``), each
    non-generated segment is assigned to the *emotionally closest* generated
    clip — the one whose (valence, arousal) profile best matches its own.
    Valence is weighted 1.5× because it drives colour palette and mood; a sad
    segment should never borrow from a joyful clip just because it is adjacent.

    Without ``analyses_map`` the function falls back to positional assignment:
    the nearest preceding generated clip (original behaviour).

    Returns
    -------
    generate_set : set[str]
        Segment IDs that need a fresh API generation call.
    source_map   : dict[str, str]
        Non-generated segment_id → source segment_id to slow-copy from.
    """
    total = len(segments)
    if max_clips <= 0:
        return set(), {s.segment_id: segments[0].segment_id for s in segments}
    if max_clips >= total:
        return {s.segment_id for s in segments}, {}

    # Evenly spaced generation indices (temporal coverage)
    step = total / max_clips
    generate_indices: set[int] = set()
    pos = 0.0
    while len(generate_indices) < max_clips:
        generate_indices.add(min(int(pos), total - 1))
        pos += step

    generate_set = {segments[i].segment_id for i in generate_indices}

    # Source assignment
    source_map: dict[str, str] = {}

    if analyses_map:
        # Emotion-weighted: assign each non-generated segment to the generated
        # clip with the smallest emotional distance in (valence, arousal) space.
        # Distance = 1.5 * |Δvalence| + |Δarousal|  (valence weighted higher).
        gen_emotions: dict[str, tuple] = {
            sid: (
                analyses_map[sid].emotion.valence if sid in analyses_map else 0.0,
                analyses_map[sid].emotion.arousal if sid in analyses_map else 0.5,
            )
            for sid in generate_set
        }
        for seg in segments:
            if seg.segment_id in generate_set:
                continue
            v0, a0 = (
                (analyses_map[seg.segment_id].emotion.valence,
                 analyses_map[seg.segment_id].emotion.arousal)
                if seg.segment_id in analyses_map
                else (0.0, 0.5)
            )
            best_id: Optional[str] = None
            best_dist = float("inf")
            for gen_id, (v1, a1) in gen_emotions.items():
                dist = 1.5 * abs(v0 - v1) + abs(a0 - a1)
                if dist < best_dist:
                    best_dist = dist
                    best_id = gen_id
            if best_id:
                source_map[seg.segment_id] = best_id
    else:
        # Positional fallback: nearest preceding generated clip.
        last_gen: Optional[str] = None
        for idx, seg in enumerate(segments):
            if seg.segment_id in generate_set:
                last_gen = seg.segment_id
            else:
                if last_gen is not None:
                    source_map[seg.segment_id] = last_gen
                else:
                    for fwd in range(idx + 1, total):
                        if segments[fwd].segment_id in generate_set:
                            source_map[seg.segment_id] = segments[fwd].segment_id
                            break

    return generate_set, source_map


def _build_repeat_map(segments) -> dict:
    """
    Build a mapping from every *repeated* segment_id to the segment_id of its
    first occurrence (using the same normalisation the segmenter uses).

    Returns {repeated_segment_id: first_occurrence_segment_id}.
    First-occurrence segments are NOT in the returned dict.
    """
    import re

    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()

    seen: dict[str, str] = {}  # normalised_text → first segment_id
    result: dict[str, str] = {}
    for seg in segments:
        key = _norm(seg.text)
        if key in seen:
            result[seg.segment_id] = seen[key]
        else:
            seen[key] = seg.segment_id
    return result


def _maybe_make_title_card(cfg: dict, output_dir, log_fn) -> tuple:
    """
    If audio_start_offset > 2 s, generate a title card PNG and return
    (image_path, duration).  Otherwise return (None, 0.0).

    When a title card is returned the caller should pass audio_start_offset=0
    to the assembler so the full audio (including intro) plays over the card.
    """
    offset = cfg.get("audio_start_offset", 0.0)
    if offset < 2.0:
        return None, 0.0

    title  = cfg.get("title")  or "Untitled"
    artist = cfg.get("artist") or ""
    aesthetic = cfg.get("aesthetic_override") or None

    card_path = Path(output_dir) / "title_card.png"
    try:
        from postprocessing.title_card import make_title_card
        make_title_card(
            output_path=card_path,
            title=title,
            artist=artist,
            width=cfg.get("width", 1024),
            height=cfg.get("height", 576),
            aesthetic=aesthetic,
        )
        log_fn(
            f"  Title card generated ({offset:.1f} s intro) — "
            f"saved to {card_path.name}"
        )
        return str(card_path), offset
    except Exception as exc:
        log_fn(f"  ⚠ Title card generation failed ({exc}) — intro will be silent gap.")
        return None, 0.0


class PipelineWorker(QThread):
    stage_started          = pyqtSignal(str)
    stage_done             = pyqtSignal(str)
    stage_failed           = pyqtSignal(str, str)   # stage_key, error
    log                    = pyqtSignal(str)
    progress               = pyqtSignal(int, int)   # current, total
    segment_status_update  = pyqtSignal(str, str)   # segment_id, status
    segments_ready         = pyqtSignal(object)     # list[LyricSegment]
    analyses_ready         = pyqtSignal(object)     # list[LyricAnalysis]
    prompts_ready          = pyqtSignal(object)     # list[PromptPackage]
    finished_ok            = pyqtSignal(dict)

    def __init__(self, config: dict, prebuilt_data: Optional[list] = None, parent=None):
        super().__init__(parent)
        self.config = config
        # prebuilt_data: list of row dicts from PromptBuildWorker / PromptReviewTab.
        # When provided, analysis/prompt stages are skipped and the (possibly
        # user-edited) condensed prompts are used directly for generation.
        self.prebuilt_data = prebuilt_data
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            self._run_pipeline()
        except Exception as exc:
            self.stage_failed.emit("pipeline", str(exc))

    def _ts(self):
        return datetime.now().strftime("%H:%M:%S")

    def _log(self, msg: str):
        self.log.emit(f"[{self._ts()}] {msg}")

    def _run_pipeline(self):
        cfg = self.config

        # Fast-path: prebuilt prompts from Prompt Review tab
        # When the user built and (optionally) edited prompts in the review tab,
        # skip all analysis/prompt stages and jump straight to generation.
        if self.prebuilt_data:
            rows = self.prebuilt_data
            segments       = [r["segment"]    for r in rows]
            analyses       = [r["analysis"]   for r in rows]
            global_state   = rows[0]["global_state"]
            refined_packages = []
            for r in rows:
                pkg = r["package"]
                # Prefer the user's manual edit; fall back to the condensed/enhanced
                # prompt stored by PromptBuildWorker (which may include LLM rewrites).
                edited = r.get("edited_prompt", "").strip()
                effective = edited or r.get("condensed_prompt", "").strip()
                if effective:
                    from dataclasses import replace as dc_replace
                    pkg = dc_replace(pkg, user_edited_prompt=effective)
                refined_packages.append(pkg)

            for stage in ("segmentation", "analysis", "global_state", "prompts", "continuity", "llama"):
                self.stage_started.emit(stage)
                self.stage_done.emit(stage)
            self._log(f"Using {len(rows)} pre-built prompts from Prompt Review tab.")
            self.segments_ready.emit(segments)
            self.analyses_ready.emit(analyses)
            self.prompts_ready.emit(refined_packages)
            # Jump straight to generation
            self._run_generation(cfg, segments, analyses, global_state, refined_packages)
            return

        # Segmentation
        self.stage_started.emit("segmentation")
        self._log("Loading and segmenting lyrics...")
        segments = segment_lyrics_file(
            Path(cfg["lyrics_file"]),
            input_format=cfg["input_format"],
        )
        self._log(f"Loaded {len(segments)} lyric segments.")
        self.segments_ready.emit(segments)
        self.stage_done.emit("segmentation")

        if self._cancelled:
            return

        # Analysis
        self.stage_started.emit("analysis")
        self._log("Analysing lyric segments...")
        metadata = SongMetadata(
            title=cfg["title"] or "Untitled",
            artist=cfg["artist"] or None,
            genre=cfg["genre"] or None,
            language=cfg["language"] or None,
        )
        analyses = analyse_segments(segments)
        self._log(f"Analysis complete ({len(analyses)} segments).")
        # Report TF-IDF bigrams injected into themes (if any were found)
        tfidf_hits = set()
        for ana in analyses:
            for theme in ana.themes:
                if " " in theme:  # bigrams contain a space
                    tfidf_hits.add(theme)
        if tfidf_hits:
            self._log(f"  TF-IDF bigrams detected: {', '.join(sorted(tfidf_hits)[:8])}.")
        self.analyses_ready.emit(analyses)
        self.stage_done.emit("analysis")

        if self._cancelled:
            return

        # Global state
        self.stage_started.emit("global_state")
        self._log("Building global video state...")
        global_state = build_global_video_state(
            metadata, segments, analyses,
            singer_gender=cfg.get("singer_gender", ""),
            you_gender=cfg.get("you_gender", ""),
            singer_appearance=cfg.get("singer_appearance", ""),
            you_appearance=cfg.get("you_appearance", ""),
            audio_path=cfg.get("audio_file", ""),
        )
        motifs = ", ".join(global_state.recurring_motifs[:5]) or "none"
        song_ctx = global_state.song_context
        arc_info = (
            f"  Sentiment arc: {song_ctx.sentiment_arc}, dominant mood: {song_ctx.dominant_mood}."
            if song_ctx else ""
        )
        self._log(f"Global state built. Style: {global_state.style_profile.visual_style.value}, motifs: {motifs}.{arc_info}")
        # Log acoustic context when audio was analysed
        _ac = global_state.acoustic_context
        if _ac:
            self._log(
                f"  Acoustic analysis: {_ac.tempo_bpm} BPM, {_ac.mode}, "
                f"{_ac.energy_level} energy ({_ac.energy_dynamic}), "
                f"{_ac.brightness} timbre, {_ac.onset_density} rhythm."
            )
        _chars = global_state.characters
        _singer_c = next((c for c in _chars if c.character_id == "singer"), None)
        _you_c    = next((c for c in _chars if c.character_id == "you"),    None)
        _singer_label = (_singer_c.appearance_tokens[0] if _singer_c and _singer_c.appearance_tokens else "unknown gender")
        _you_label    = (_you_c.appearance_tokens[0]    if _you_c    and _you_c.appearance_tokens    else "not detected")
        _singer_look  = f" ({', '.join(_singer_c.wardrobe_tokens[:2])})" if _singer_c and _singer_c.wardrobe_tokens else ""
        _you_look     = f" ({', '.join(_you_c.wardrobe_tokens[:2])})"    if _you_c    and _you_c.wardrobe_tokens    else ""
        self._log(f"  Characters: singer={_singer_label}{_singer_look}, 'you'={_you_label}{_you_look}.")
        # Log section structure
        from collections import Counter as _SecCounter
        from core.schemas import SectionType as _ST
        sec_counts = _SecCounter(s.section_type.value for s in segments if s.section_type != _ST.UNKNOWN)
        if sec_counts:
            sec_summary = ", ".join(f"{k}: {v}" for k, v in sorted(sec_counts.items()))
            self._log(f"  Sections detected: {sec_summary}.")
        # Log act distribution
        from collections import Counter as _Counter
        act_counts = _Counter(a.dramatic_act.value for a in analyses)
        act_summary = ", ".join(f"{k}: {v}" for k, v in sorted(act_counts.items()))
        self._log(f"  Dramatic acts — {act_summary}.")
        self.stage_done.emit("global_state")

        if self._cancelled:
            return

        # Storyboard planning
        # One API call reads ALL the lyrics and returns a per-segment director's
        # brief: setting, characters, visual motif, and — critically — whether
        # each lyric is literal or metaphorical.  Metaphorical segments get a
        # concrete camera substitute so the video generator never tries to render
        # physically-impossible scenes (e.g. "fly away" → "car speeding on open
        # highway, wind through open windows").
        _storyboard = None   # SongStoryboard instance, or None if disabled/failed
        if cfg.get("storyboard_enabled") and cfg.get("prompt_enhance_api_key"):
            self._log("Planning song storyboard with LLM (one API call)…")
            from analysis.storyboard_planner import plan_storyboard
            _storyboard = plan_storyboard(
                segments=segments,
                metadata=metadata,
                global_state=global_state,
                api_key=cfg["prompt_enhance_api_key"],
                model=cfg.get("prompt_enhance_model", "gpt-4o-mini"),
                base_url=cfg.get("prompt_enhance_base_url") or None,
            )
            n_planned = len(_storyboard.segments) if _storyboard else 0
            if n_planned:
                self._log(
                    f"  ✓ Storyboard ready — {n_planned}/{len(segments)} segments planned."
                )
                if _storyboard.visual_concept:
                    self._log(f"  Vision: {_storyboard.visual_concept[:100]}")
                if _storyboard.anchor_motif:
                    self._log(f"  Anchor motif: {_storyboard.anchor_motif}")
                _metaphorical = [
                    sid for sid, b in _storyboard.segments.items()
                    if not b.interpret_literally
                ]
                if _metaphorical:
                    self._log(
                        f"  Metaphorical segments flagged ({len(_metaphorical)}): "
                        + ", ".join(_metaphorical[:8])
                        + ("…" if len(_metaphorical) > 8 else "")
                    )
            else:
                self._log("  ⚠ Storyboard returned no data — continuing without it.")
                _storyboard = None

        if self._cancelled:
            return

        # Prompt packages
        self.stage_started.emit("prompts")
        self._log("Generating hierarchical prompt packages...")
        prompt_packages = build_prompt_packages(segments, analyses, global_state)
        self._log(f"Built {len(prompt_packages)} prompt packages.")
        self.stage_done.emit("prompts")

        # Beat sync pre-check
        # Run now so the user knows before image generation whether beat-synced
        # cuts will work. Results are cached on self to avoid a second decode
        # at assembly time.
        self._beat_times: list | None = None
        self._beat_tempo: float | None = None
        if cfg.get("beat_sync") and audio_path:
            try:
                from analysis.beat_detector import detect_beats, get_audio_duration
                self._log("Checking beat sync...")
                tempo, beat_times = detect_beats(audio_path)
                audio_dur = get_audio_duration(audio_path)
                self._beat_tempo = tempo
                self._beat_times = beat_times
                self._log(
                    f"  ✓ Beat sync ready — {tempo:.1f} BPM, "
                    f"{len(beat_times)} beats detected over {audio_dur:.1f}s."
                )
            except Exception as exc:
                exc_desc = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                self._log(
                    f"  ⚠ Beat sync unavailable ({exc_desc}) — clips will use fixed durations."
                )
        elif cfg.get("beat_sync") and not audio_path:
            self._log("  ⚠ Beat sync is enabled but no audio file was provided — clips will use fixed durations.")

        if self._cancelled:
            return

        # Continuity
        self.stage_started.emit("continuity")
        self._log("Building continuity plans...")
        generation_config = GenerationConfig(
            model_name=cfg["model_name"],
            width=cfg["width"],
            height=cfg["height"],
            fps=cfg["fps"],
            steps=cfg["steps"],
            guidance_scale=cfg["guidance_scale"],
            seed=cfg["seed"] if cfg["seed"] else None,
            clip_duration_seconds=cfg["clip_duration"],
        )
        continuity_plans = build_continuity_plans(
            segments=segments,
            analyses=analyses,
            global_state=global_state,
            generation_config=generation_config,
        )
        prompt_packages = apply_continuity_to_prompt_packages(
            prompt_packages=prompt_packages,
            continuity_plans=continuity_plans,
            global_state=global_state,
        )
        self._log(f"Applied {len(continuity_plans)} continuity plans.")
        self.stage_done.emit("continuity")

        if self._cancelled:
            return

        # Llama refinement
        self.stage_started.emit("llama")
        refined_packages = []
        if cfg["use_llama"]:
            self._log("Selectively refining prompts with Llama...")
            llama_calls = 0
            max_calls = cfg["max_llama_refinements"]
            for segment, package, analysis in zip(segments, prompt_packages, analyses):
                if self._cancelled:
                    return
                should = (
                    llama_calls < max_calls
                    and self._should_refine(segment, analysis)
                )
                if should:
                    self._log(f"  Refining {segment.segment_id}...")
                    refined = try_refine_prompt_package_with_llama(
                        prompt_package=package,
                        analysis=analysis,
                        global_state=global_state,
                        model_name=cfg["llama_model"],
                    )
                    if refined.final_prompt != package.final_prompt:
                        llama_calls += 1
                    refined_packages.append(refined)
                else:
                    refined_packages.append(package)
            self._log(f"Llama refinements applied: {llama_calls}.")
        else:
            refined_packages = prompt_packages
            self._log("Llama refinement disabled — using baseline prompts.")
        self.prompts_ready.emit(refined_packages)
        self.stage_done.emit("llama")

        if self._cancelled:
            return

        # Optional LLM prompt enhancement (non-prebuilt path)
        if cfg.get("prompt_enhance_enabled") and cfg.get("prompt_enhance_api_key"):
            self._log("Enhancing prompts with LLM…")
            from analysis.prompt_enhancer import enhance_prompt
            is_video = cfg.get("generation_pipeline") == "direct_video"
            aesthetic_override = cfg.get("aesthetic_override") or None
            lighting_override  = cfg.get("lighting_override")  or None
            if is_video:
                from analysis.prompt_condenser import condense_for_video_generation as _condense_fn
            else:
                from analysis.prompt_condenser import condense_for_image_generation as _condense_fn

            enhanced_pkgs = []
            enhanced_count = 0
            for seg, pkg, ana in zip(segments, refined_packages, analyses):
                if is_video:
                    draft = _condense_fn(
                        pkg, ana, global_state,
                        aesthetic_override=aesthetic_override,
                        lighting_override=lighting_override,
                        segment=seg,
                    )
                else:
                    draft = _condense_fn(pkg, ana, global_state, segment=seg)

                # Inject storyboard director's brief when available
                _sb_ctx = ""
                if _storyboard:
                    _sb_brief = _storyboard.get(seg.segment_id)
                    if _sb_brief:
                        _sb_ctx = _sb_brief.as_context_string()

                enhanced = enhance_prompt(
                    draft_prompt=draft,
                    lyric_text=seg.text,
                    api_key=cfg["prompt_enhance_api_key"],
                    model=cfg.get("prompt_enhance_model", "gpt-4o-mini"),
                    mode=cfg.get("prompt_enhance_mode", "master"),
                    base_url=cfg.get("prompt_enhance_base_url") or None,
                    for_video=is_video,
                    storyboard_context=_sb_ctx,
                )
                if enhanced != draft:
                    from dataclasses import replace as dc_replace
                    pkg = dc_replace(pkg, user_edited_prompt=enhanced)
                    enhanced_count += 1
                enhanced_pkgs.append(pkg)
                if self._cancelled:
                    return

            refined_packages = enhanced_pkgs
            self._log(f"  LLM enhanced {enhanced_count}/{len(refined_packages)} prompts.")

        elif _storyboard and _storyboard.segments:
            # Storyboard-only injection (no per-prompt enhancement)
            # When the user enables storyboard but not per-prompt enhancement,
            # the director's brief is appended as a compact suffix to each
            # condensed prompt.  This keeps setting/character consistency and
            # substitutes literal camera images for metaphorical lyrics without
            # spending per-segment API tokens.
            self._log("Applying storyboard director's notes to condensed prompts…")
            from analysis.prompt_condenser import (
                condense_for_video_generation as _sb_condense_video,
                condense_for_image_generation as _sb_condense_image,
            )
            from dataclasses import replace as _sb_dc_replace
            _sb_is_video = cfg.get("generation_pipeline") == "direct_video"
            _sb_aesthetic = cfg.get("aesthetic_override") or None
            _sb_lighting  = cfg.get("lighting_override")  or None
            _sb_injected  = 0
            _sb_pkgs: list = []
            for seg, pkg, ana in zip(segments, refined_packages, analyses):
                brief = _storyboard.get(seg.segment_id)
                if brief:
                    if _sb_is_video:
                        base = _sb_condense_video(
                            pkg, ana, global_state,
                            aesthetic_override=_sb_aesthetic,
                            lighting_override=_sb_lighting,
                            segment=seg,
                        )
                    else:
                        base = _sb_condense_image(pkg, ana, global_state, segment=seg)
                    # Append compact director context using pipe separator
                    # (diffusion models parse pipe-separated clauses cleanly)
                    suffix_parts = []
                    if brief.setting:
                        suffix_parts.append(brief.setting)
                    if not brief.interpret_literally and brief.director_note:
                        suffix_parts.append(brief.director_note)
                    elif brief.visual_action:
                        suffix_parts.append(brief.visual_action)
                    if suffix_parts:
                        base = base + " | " + ", ".join(suffix_parts)
                    pkg = _sb_dc_replace(pkg, user_edited_prompt=base)
                    _sb_injected += 1
                _sb_pkgs.append(pkg)
            refined_packages = _sb_pkgs
            self._log(f"  Storyboard applied to {_sb_injected}/{len(segments)} prompts.")

        self._run_generation(cfg, segments, analyses, global_state, refined_packages)

    def _run_generation(self, cfg, segments, analyses, global_state, refined_packages):
        """Image generation, SVD/Kling pass, and video assembly."""
        if self._cancelled:
            return

        # Partial generation limit
        max_segs = cfg.get("max_segments")
        if max_segs and max_segs < len(segments):
            self._log(
                f"Partial generation: limiting to first {max_segs} of "
                f"{len(segments)} segments."
            )
            segments         = segments[:max_segs]
            analyses         = analyses[:max_segs]
            refined_packages = refined_packages[:max_segs]

        # Build GenerationConfig here so it is always defined, regardless of
        # whether we arrived via the prebuilt fast-path (which skips the
        # continuity stage where it was previously constructed) or the full
        # analysis pipeline.
        generation_config = GenerationConfig(
            model_name=cfg.get("model_name", ""),
            width=cfg.get("width", 1024),
            height=cfg.get("height", 576),
            fps=cfg.get("fps", 24),
            steps=cfg.get("steps", 30),
            guidance_scale=cfg.get("guidance_scale", 7.5),
            seed=cfg.get("seed") or None,
            clip_duration_seconds=cfg.get("clip_duration", 5.0),
        )

        # Direct to Video fast-path
        if cfg.get("generation_pipeline") == "direct_video":
            self._run_direct_video(cfg, segments, analyses, global_state, refined_packages)
            return

        # Image generation
        self.stage_started.emit("generation")
        self._log("Starting image generation via Hugging Face API...")
        output_dir = Path(cfg["output_dir"]) / "images"
        output_dir.mkdir(parents=True, exist_ok=True)

        backend = cfg.get("backend", "replicate")
        if backend == "replicate":
            generator = ReplicateImageGenerator(
                api_token=cfg["replicate_token"],
                model=cfg.get("replicate_model", "black-forest-labs/flux-schnell"),
            )
        elif backend == "horde":
            generator = StableHordeImageGenerator(
                api_key=cfg.get("horde_key", ""),
                model=cfg.get("horde_model", "stable_diffusion"),
            )
        else:
            generator = HFInferenceImageGenerator(
                hf_token=cfg["hf_token"],
                model_name=generation_config.model_name,
            )

        total = len(segments)

        # Write a run header to the prompt log so this pipeline run is clearly
        # demarcated from any previous runs in the same file.
        _model_label = cfg.get("replicate_model", cfg.get("horde_model", cfg.get("backend", "unknown")))
        log_path = write_run_header(
            output_dir=output_dir,
            title=cfg.get("title", ""),
            artist=cfg.get("artist", ""),
            genre=cfg.get("genre", ""),
            model=_model_label,
            num_segments=total,
        )
        self._log(f"Prompt log: {log_path}")

        # Track normalised lyric text → generated image path so that chorus /
        # repeated sections reuse the existing image instead of triggering a
        # second (identical) API call.
        def _norm_text(t: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()

        seen_text_images: dict[str, Path] = {}

        for i, (segment, package, analysis) in enumerate(
            zip(segments, refined_packages, analyses)
        ):
            if self._cancelled:
                return
            self.progress.emit(i, total)

            img_path = output_dir / f"{segment.segment_id}.png"
            key = _norm_text(segment.text)

            if key in seen_text_images:
                # Repeat detected: copy existing image, skip API call
                existing = seen_text_images[key]
                shutil.copy2(existing, img_path)
                self._log(
                    f"  {segment.segment_id} ({i + 1}/{total}) — "
                    f"repeated lyric, reusing {existing.stem}"
                )
                self.segment_status_update.emit(segment.segment_id, "reused")
                # Still log the reuse so the file shows the full picture
                log_prompt(
                    output_dir=output_dir,
                    segment_id=segment.segment_id,
                    lyric_text=segment.text,
                    positive_prompt="(reused — see " + existing.stem + ")",
                    negative_prompt="",
                    model=_model_label,
                    reused=True,
                )
                continue

            # New lyric: generate and record
            self._log(f"  Generating {segment.segment_id} ({i + 1}/{total})...")
            self.segment_status_update.emit(segment.segment_id, "generating")
            try:
                result = generator.generate_image(
                    prompt_package=package,
                    generation_config=generation_config,
                    output_dir=output_dir,
                    analysis=analysis,
                    global_state=global_state,
                )
                self._log(f"    → {Path(result.output_path).name}  seed={result.seed_used}")
                seen_text_images[key] = Path(result.output_path)
                self.segment_status_update.emit(segment.segment_id, "done")
            except Exception as gen_exc:
                self._log(f"    ✗ {segment.segment_id} failed: {gen_exc}")
                self.segment_status_update.emit(segment.segment_id, "failed")
                raise

        self.progress.emit(total, total)
        self._log("Image generation complete.")
        self.stage_done.emit("generation")

        if self._cancelled:
            return

        # Video assembly
        self.stage_started.emit("assembly")
        self._log("Assembling final video...")
        video_path = Path(cfg["output_dir"]) / "video" / "final_video.mp4"
        audio_path = cfg.get("audio_file") or None

        style_config = StyleEditConfig(
            brightness=cfg["brightness"],
            contrast=cfg["contrast"],
            saturation=cfg["saturation"],
            warmth=cfg["warmth"],
        )

        # Beat sync
        beat_durations = None
        if cfg.get("beat_sync") and audio_path:
            try:
                from analysis.beat_detector import (
                    detect_beats,
                    get_audio_duration,
                    compute_beat_synced_durations,
                )
                # Use cached result from the prompt stage pre-check if available.
                cached_times = getattr(self, "_beat_times", None)
                cached_tempo = getattr(self, "_beat_tempo", None)
                if cached_times is not None and cached_tempo is not None:
                    beat_times = cached_times
                    tempo = cached_tempo
                else:
                    self._log("Detecting beats from audio...")
                    tempo, beat_times = detect_beats(audio_path)
                audio_dur = get_audio_duration(audio_path)
                # Shift beat grid so t=0 is when lyrics start (not start of file)
                offset = cfg.get("audio_start_offset", 0.0)
                if offset > 0:
                    beat_times = [t - offset for t in beat_times if t >= offset]
                    audio_dur  = max(0.0, audio_dur - offset)
                _breaks_str = cfg.get("instrumental_breaks", "").strip()
                if _breaks_str:
                    _adj_breaks = [
                        (max(0.0, s - offset), max(0.0, e - offset))
                        for s, e in _parse_breaks(_breaks_str) if e > offset
                    ]
                    if _adj_breaks:
                        beat_times = [t for t in beat_times if not any(s <= t < e for s, e in _adj_breaks)]
                        self._log(f"  Breaks applied — beats removed inside: {_breaks_str}")
                beat_durations = compute_beat_synced_durations(
                    num_segments=len(segments),
                    beat_times=beat_times,
                    audio_duration=audio_dur,
                    beats_per_image=cfg.get("beats_per_image", 4),
                )
                self._log(
                    f"  Beat sync: {tempo:.1f} BPM, {len(beat_times)} beats, "
                    f"{cfg['beats_per_image']} beats/image — "
                    f"clip lengths from {min(beat_durations):.2f}s to {max(beat_durations):.2f}s."
                )
            except ImportError:
                self._log(
                    "  ⚠ librosa not installed — beat sync skipped.  "
                    "Run:  pip install librosa"
                )
            except Exception as exc:
                exc_desc = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                self._log(f"  ⚠ Beat detection failed ({exc_desc}) — using fixed clip durations.")
        elif cfg.get("beat_sync") and not audio_path:
            self._log("  ⚠ Beat sync requires an audio file — using fixed clip durations.")

        # SVD clip generation (optional pre-pass)
        svd_clip_paths: dict = {}
        motion_mode = cfg.get("motion_mode", "static")

        # When beat detection is unavailable and SVD/Kling is active, compute
        # per-segment clip durations based on the verse/section structure so each
        # clip covers the full verse length rather than a fixed dummy value.
        # Priority:
        #   1. beat_durations (if beat detection succeeded)
        #   2. Audio-derived average (total_audio / n_segments)
        #   3. Section-grouped durations (section_total / n_in_section)
        svd_durations: Optional[List[float]] = beat_durations
        if motion_mode in ("svd", "kling", "wan") and svd_durations is None:
            if audio_path:
                try:
                    from analysis.beat_detector import get_audio_duration
                    total_audio = get_audio_duration(audio_path)
                    avg = total_audio / max(len(segments), 1)
                    svd_durations = [avg] * len(segments)
                    self._log(
                        f"  SVD: beat sync unavailable — distributing {total_audio:.1f}s "
                        f"audio across {len(segments)} clips ({avg:.1f}s each)."
                    )
                except Exception:
                    pass
            if svd_durations is None:
                # No audio — group by section_label and distribute section total evenly
                section_groups_svd: dict = {}
                for idx_s, seg_s in enumerate(segments):
                    lbl = seg_s.section_label or "unknown"
                    section_groups_svd.setdefault(lbl, []).append(idx_s)
                svd_durations = [seg.time.duration for seg in segments]
                for lbl, idxs in section_groups_svd.items():
                    sec_total = sum(segments[i].time.duration for i in idxs)
                    per_clip  = sec_total / max(len(idxs), 1)
                    for i in idxs:
                        svd_durations[i] = per_clip
                self._log(
                    "  SVD: no audio — using section-grouped durations "
                    f"(range {min(svd_durations):.1f}s – {max(svd_durations):.1f}s)."
                )

        if motion_mode in ("svd", "kling", "wan"):
            replicate_token = cfg.get("replicate_token", "")
            if not replicate_token:
                self._log(f"  ⚠ {motion_mode.upper()} requires a Replicate token — falling back to Ken Burns.")
                motion_mode = "ken_burns"
            else:
                try:
                    from generation.video_generator import (
                        StableVideoDiffusionGenerator,
                        KlingVideoGenerator,
                        Wan21VideoGenerator,
                    )
                    use_rife = cfg.get("rife_enabled", True)
                    clip_dir = Path(cfg["output_dir"]) / "svd_clips"
                    clip_dir.mkdir(parents=True, exist_ok=True)
                    total_clips = len(segments)

                    if motion_mode == "kling":
                        kling_model = cfg.get("kling_model", "kwaivgi/kling-v1.6-standard")
                        clip_gen = KlingVideoGenerator(api_token=replicate_token, model=kling_model)
                        self._log(f"Generating {total_clips} Kling video clips ({kling_model})…")
                    elif motion_mode == "wan":
                        wan_model = cfg.get("wan_model", "")
                        clip_gen = Wan21VideoGenerator(api_token=replicate_token, model=wan_model)
                        self._log(f"Generating {total_clips} Wan 2.1 video clips ({clip_gen.model})…")
                    else:
                        clip_gen = StableVideoDiffusionGenerator(api_token=replicate_token)
                        self._log(f"Generating {total_clips} SVD video clips…")

                    # Per-segment image prompts → used as Kling/Wan motion prompts
                    # The image prompts vary per segment (scene content, mood, imagery).
                    # Using them for the video motion prompt gives Kling the right context
                    # for each clip instead of the same arc_hint for every segment.
                    _seg_image_prompts: dict[str, str] = {
                        pkg.segment_id: (pkg.user_edited_prompt or pkg.final_prompt).strip()
                        for pkg in refined_packages
                    }

                    # Repeat strategy for I2V
                    repeat_map_i2v = _build_repeat_map(segments)
                    if self.prebuilt_data:
                        clip_strats_i2v = {
                            r["segment_id"]: r.get("clip_strategy", "generate")
                            for r in self.prebuilt_data
                        }
                    else:
                        _gs_i2v = cfg.get("repeat_strategy", "generate")
                        clip_strats_i2v = {
                            seg.segment_id: (_gs_i2v if seg.segment_id in repeat_map_i2v else "generate")
                            for seg in segments
                        }

                    # Segments to stretch after generation (shorter_slow)
                    i2v_slow_segments: list = []

                    _saved_clips_dir = Path(cfg["saved_clips_dir"]) if cfg.get("saved_clips_dir") else None

                    # Clip chaining: last frame of clip N becomes seed for clip N+1
                    _chain_enabled = cfg.get("chain_clips", False)
                    _chain_seed_dir = clip_dir / "chain_seeds"
                    if _chain_enabled:
                        _chain_seed_dir.mkdir(parents=True, exist_ok=True)
                    _chain_seeds: dict[str, Path] = {}  # segment_id → last-frame PNG

                    for idx, segment in enumerate(segments):
                        if self._cancelled:
                            return
                        dur = svd_durations[idx] if svd_durations else segment.time.duration
                        # Use chain seed (last frame of previous clip) when available
                        if _chain_enabled and idx > 0:
                            _prev_id = segments[idx - 1].segment_id
                            src_img = _chain_seeds.get(_prev_id,
                                          output_dir / f"{segment.segment_id}.png")
                        else:
                            src_img = output_dir / f"{segment.segment_id}.png"
                        out_mp4 = clip_dir / f"{segment.segment_id}.mp4"
                        strat = clip_strats_i2v.get(segment.segment_id, "generate")
                        first_id = repeat_map_i2v.get(segment.segment_id)

                        # Reuse from saved clips folder (previous run)
                        if _saved_clips_dir:
                            _saved_clip = _saved_clips_dir / f"{segment.segment_id}.mp4"
                            if _saved_clip.exists():
                                import shutil as _shutil
                                _shutil.copy2(str(_saved_clip), str(out_mp4))
                                svd_clip_paths[segment.segment_id] = str(out_mp4)
                                self._log(
                                    f"  ♻ {segment.segment_id} ({idx + 1}/{total_clips})"
                                    f" — reused from saved folder"
                                )
                                continue

                        # Reuse: copy clip from first occurrence
                        if strat == "reuse" and first_id and first_id in svd_clip_paths:
                            import shutil as _shutil
                            _shutil.copy2(svd_clip_paths[first_id], str(out_mp4))
                            svd_clip_paths[segment.segment_id] = str(out_mp4)
                            self._log(
                                f"  ↩ {motion_mode.upper()} {segment.segment_id} "
                                f"({idx + 1}/{total_clips}) — reused from {first_id}"
                            )
                            continue

                        # Shorter + slow: generate at reduced duration
                        slowmo_factor = cfg.get("slowmo_factor", 1.0)
                        _global_slowmo = (
                            slowmo_factor > 1.0
                            and motion_mode in ("kling", "wan", "svd")
                        )
                        if strat == "shorter_slow" and first_id is not None:
                            gen_dur = max(5.0, dur * 0.5)
                            i2v_slow_segments.append((idx, segment, dur, None))
                        elif _global_slowmo:
                            gen_dur = max(5.0, dur / slowmo_factor)
                            i2v_slow_segments.append((idx, segment, dur, slowmo_factor))
                        else:
                            gen_dur = dur

                        self._log(
                            f"  {motion_mode.upper()} {segment.segment_id} ({idx + 1}/{total_clips})"
                            + (" [shorter+slow]" if strat == "shorter_slow" and first_id else "")
                            + (f" [slowmo {slowmo_factor:.1f}×]" if _global_slowmo else "")
                            + "…"
                        )

                        verse_ctx = (
                            global_state.verse_contexts.get(segment.segment_id)
                            if hasattr(global_state, 'verse_contexts') and global_state.verse_contexts
                            else None
                        )
                        if motion_mode in ("kling", "wan"):
                            # Use the actual per-segment image prompt so each clip
                            # gets a unique, scene-specific motion description.
                            seg_prompt = _seg_image_prompts.get(segment.segment_id, "")
                            motion_prompt = (
                                f"cinematic motion, smooth camera movement, {seg_prompt}"
                                if seg_prompt
                                else "gentle cinematic motion, smooth camera movement"
                            )
                            clip_gen.generate_clip(
                                image_path=src_img,
                                output_path=out_mp4,
                                desired_duration=gen_dur,
                                motion_prompt=motion_prompt,
                                use_rife=use_rife,
                            )
                        else:
                            motion_id = verse_ctx.svd_motion_hint if verse_ctx and verse_ctx.arc_type != "none" else cfg.get("svd_motion_amount", 80)
                            clip_gen.generate_clip(
                                image_path=src_img,
                                output_path=out_mp4,
                                motion_bucket_id=motion_id,
                                desired_duration=gen_dur,
                                use_rife=use_rife,
                            )

                        svd_clip_paths[segment.segment_id] = str(out_mp4)

                        # Extract last frame for clip chaining
                        if _chain_enabled and out_mp4.exists():
                            try:
                                from moviepy import VideoFileClip as _VFC_chain
                                _cv = _VFC_chain(str(out_mp4))
                                _last_t = max(0.0, _cv.duration - 1.0 / max(_cv.fps, 1))
                                _frame  = _cv.get_frame(_last_t)
                                _cv.close()
                                from PIL import Image as _PilChain
                                _seed_path = _chain_seed_dir / f"{segment.segment_id}_last.png"
                                _PilChain.fromarray(_frame.astype("uint8")).save(_seed_path)
                                _chain_seeds[segment.segment_id] = _seed_path
                            except Exception as _ce:
                                self._log(
                                    f"  ⚠ Chain frame extraction failed for "
                                    f"{segment.segment_id}: {_ce}"
                                )

                    # Slow-motion stretch for shorter_slow / global-slowmo segments
                    if i2v_slow_segments:
                        from moviepy import VideoFileClip as _VFC_i2v
                        slow_dir_i2v = clip_dir / "slowed"
                        slow_dir_i2v.mkdir(parents=True, exist_ok=True)
                        self._log(f"  Stretching {len(i2v_slow_segments)} shorter clips to full duration…")
                        for slow_entry in i2v_slow_segments:
                            # Unpack — 4th element is explicit slowmo_factor or None (ratio mode)
                            s_idx, s_seg, s_required = slow_entry[0], slow_entry[1], slow_entry[2]
                            s_slowmo = slow_entry[3] if len(slow_entry) == 4 else None
                            src_path = svd_clip_paths.get(s_seg.segment_id)
                            if not src_path:
                                continue
                            out_slowed = slow_dir_i2v / f"{s_seg.segment_id}_slow.mp4"
                            try:
                                src = _VFC_i2v(src_path)
                                if s_slowmo is not None:
                                    # Global slowmo mode: stretch by the fixed factor, trim to target
                                    stretched = src.with_speed_scaled(1.0 / s_slowmo)
                                    stretched = stretched.subclipped(0, min(s_required, stretched.duration))
                                    label = f"{src.duration:.1f}s →slowmo {s_slowmo:.1f}× → {s_required:.1f}s"
                                else:
                                    # shorter_slow ratio mode: match exact target duration
                                    speed_factor = src.duration / s_required
                                    stretched = src.with_speed_scaled(speed_factor)
                                    label = f"{src.duration:.1f}s → {s_required:.1f}s ({speed_factor:.2f}× speed)"
                                stretched.write_videofile(
                                    str(out_slowed), fps=cfg["fps"],
                                    codec="libx264", audio=False, logger=None,
                                )
                                src.close(); stretched.close()
                                svd_clip_paths[s_seg.segment_id] = str(out_slowed)
                                self._log(f"    {s_seg.segment_id}: {label}")
                            except Exception as slow_exc:
                                self._log(f"    ⚠ Stretch failed for {s_seg.segment_id}: {slow_exc}")

                    self._log(f"{motion_mode.upper()} clip generation complete.")
                except Exception as exc:
                    self._log(f"  ⚠ {motion_mode.upper()} generation failed ({exc}) — falling back to Ken Burns.")
                    motion_mode = "ken_burns"

        # Use beat_durations if available; for SVD without beat sync fall back to
        # svd_durations so the assembler clips match what was sent to the generator.
        final_override_durations = beat_durations or (
            svd_durations if motion_mode in ("svd", "kling", "wan") and svd_durations is not None else None
        )

        fx_effects   = cfg.get("fx_effects_list", []) if cfg.get("fx_enabled") else []
        fx_frequency = cfg.get("fx_frequency", 0.0)   if cfg.get("fx_enabled") else 0.0

        intro_image_path, intro_duration = _maybe_make_title_card(cfg, output_dir, self._log)

        result = assemble_video_from_segment_images(
            segments=segments,
            image_dir=output_dir,
            output_path=video_path,
            audio_path=audio_path if audio_path else None,
            style_config=style_config,
            fps=cfg["fps"],
            override_durations=final_override_durations,
            motion_mode=motion_mode,
            motion_style=cfg.get("motion_style", "auto"),
            analyses=analyses,
            svd_clip_paths=svd_clip_paths if svd_clip_paths else None,
            effects_enabled=fx_effects or None,
            effects_frequency=fx_frequency,
            audio_start_offset=0.0 if intro_image_path else cfg.get("audio_start_offset", 0.0),
            intro_image_path=intro_image_path,
            intro_duration=intro_duration,
            crossfade_duration=cfg.get("crossfade_duration", 0.0),
        )
        self._log(
            f"Video assembled: {result.num_clips} clips, "
            f"{result.total_duration:.1f}s, audio={'yes' if result.audio_attached else 'no'}."
        )
        self.stage_done.emit("assembly")

        self.finished_ok.emit({
            "output_path":    str(video_path),
            "image_dir":      str(output_dir),
            "num_clips":      result.num_clips,
            "duration":       result.total_duration,
            "audio":          result.audio_attached,
            "beat_durations": beat_durations,
            "svd_clip_paths": svd_clip_paths if svd_clip_paths else None,
        })

    def _run_direct_video(self, cfg, segments, analyses, global_state, refined_packages):
        """
        Direct-to-video path: skip image generation entirely.

        For each lyric segment, a text-to-video prompt is built with
        condense_for_video_generation() (subject-first, verbs kept, motion cue
        added), then sent to KlingTextToVideoGenerator.  The resulting MP4 clips
        are assembled exactly like the image-to-video path — the same assembler
        handles them via the svd_clip_paths dict.
        """
        from analysis.prompt_condenser import condense_for_video_generation
        from generation.video_generator import KlingTextToVideoGenerator

        self.stage_started.emit("generation")

        replicate_token = cfg.get("replicate_token", "")
        if not replicate_token:
            self.stage_failed.emit(
                "generation",
                "Replicate API token is required for Direct to Video generation.",
            )
            return

        kling_model        = cfg.get("kling_text_model", "kwaivgi/kling-v2.5-turbo-pro")
        use_rife           = cfg.get("rife_enabled", True)
        aesthetic_override = cfg.get("aesthetic_override") or None
        lighting_override  = cfg.get("lighting_override")  or None
        clip_dir    = Path(cfg["output_dir"]) / "direct_clips"
        clip_dir.mkdir(parents=True, exist_ok=True)

        # Placeholder image dir so assembler has a valid path to reference
        output_dir = Path(cfg["output_dir"]) / "images"
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_path = cfg.get("audio_file") or None

        # Duration computation (same logic as SVD/Kling image-to-video path)
        beat_durations: Optional[List[float]] = None
        if cfg.get("beat_sync") and audio_path:
            try:
                from analysis.beat_detector import (
                    detect_beats, get_audio_duration, compute_beat_synced_durations,
                )
                tempo, beat_times = detect_beats(audio_path)
                audio_dur = get_audio_duration(audio_path)
                offset = cfg.get("audio_start_offset", 0.0)
                if offset > 0:
                    beat_times = [t - offset for t in beat_times if t >= offset]
                    audio_dur  = max(0.0, audio_dur - offset)
                _breaks_str = cfg.get("instrumental_breaks", "").strip()
                if _breaks_str:
                    _adj_breaks = [
                        (max(0.0, s - offset), max(0.0, e - offset))
                        for s, e in _parse_breaks(_breaks_str) if e > offset
                    ]
                    if _adj_breaks:
                        beat_times = [t for t in beat_times if not any(s <= t < e for s, e in _adj_breaks)]
                        self._log(f"  Breaks applied — beats removed inside: {_breaks_str}")
                beat_durations = compute_beat_synced_durations(
                    num_segments=len(segments),
                    beat_times=beat_times,
                    audio_duration=audio_dur,
                    beats_per_image=cfg.get("beats_per_image", 4),
                )
                self._log(
                    f"  Beat sync: {tempo:.1f} BPM — "
                    f"clip lengths {min(beat_durations):.2f}s – {max(beat_durations):.2f}s."
                )
            except Exception as exc:
                self._log(f"  ⚠ Beat detection failed ({exc}) — using audio-average durations.")

        clip_durations: List[float] = beat_durations or []
        if not clip_durations:
            if audio_path:
                try:
                    from analysis.beat_detector import get_audio_duration
                    total_audio = get_audio_duration(audio_path)
                    avg = total_audio / max(len(segments), 1)
                    clip_durations = [avg] * len(segments)
                    self._log(
                        f"  Distributing {total_audio:.1f}s audio across "
                        f"{len(segments)} clips ({avg:.1f}s each)."
                    )
                except Exception:
                    pass
            if not clip_durations:
                clip_durations = [cfg.get("clip_duration", 5.0)] * len(segments)

        # Repeat strategy
        # Build a map of repeated segment_id → first-occurrence segment_id.
        repeat_map_dv = _build_repeat_map(segments)
        if self.prebuilt_data:
            clip_strategies_dv = {
                r["segment_id"]: r.get("clip_strategy", "generate")
                for r in self.prebuilt_data
            }
        else:
            _global_rs = cfg.get("repeat_strategy", "generate")
            clip_strategies_dv = {
                seg.segment_id: (_global_rs if seg.segment_id in repeat_map_dv else "generate")
                for seg in segments
            }

        # Segments the user wants to reuse verbatim → no generation needed.
        reuse_set_dv: set[str] = {
            sid for sid, strat in clip_strategies_dv.items()
            if strat == "reuse" and sid in repeat_map_dv
        }
        # Segments to generate at reduced duration then slow-motion to fill.
        shorter_slow_set_dv: set[str] = {
            sid for sid, strat in clip_strategies_dv.items()
            if strat == "shorter_slow" and sid in repeat_map_dv
        }
        total = len(segments)

        if reuse_set_dv or shorter_slow_set_dv:
            self._log(
                f"  Repeat strategy: {len(reuse_set_dv)} reuse, "
                f"{len(shorter_slow_set_dv)} shorter+slow, "
                f"{total - len(reuse_set_dv) - len(shorter_slow_set_dv)} new."
            )

        # Budget plan
        budget_enabled = cfg.get("budget_enabled", False)
        generation_budget = cfg.get("generation_budget", 0.0)
        cost_per_clip   = cfg.get("cost_per_clip", 0.10)

        # Segments that must be generated (everything except pure-reuse segments)
        segments_needing_gen = [s for s in segments if s.segment_id not in reuse_set_dv]

        if budget_enabled and cost_per_clip > 0:
            max_affordable = int(generation_budget / cost_per_clip)
            self._log(
                f"  Budget: ${generation_budget:.2f} / ${cost_per_clip:.3f} per clip "
                f"→ max {max_affordable} of {len(segments_needing_gen)} clip(s)."
            )
        else:
            max_affordable = len(segments_needing_gen)  # no limit

        analyses_map_dv = {a.segment_id: a for a in analyses}
        gen_subset, source_map = _compute_budget_plan(
            segments_needing_gen, max_affordable, analyses_map_dv
        )
        budget_active = len(gen_subset) < len(segments_needing_gen)
        if budget_active:
            self._log(
                f"  Budget shortfall: {len(gen_subset)} generated, "
                f"{len(segments_needing_gen) - len(gen_subset)} budget-slowed."
            )

        # Final generate set: gen_subset ∪ shorter_slow segments (need fresh clips)
        generate_set = gen_subset | shorter_slow_set_dv

        # Pass 1: generate clips for selected segments
        clip_gen = KlingTextToVideoGenerator(api_token=replicate_token, model=kling_model)
        svd_clip_paths: dict = {}

        # Pre-populate svd_clip_paths from saved clips folder so that the reuse
        # and budget passes in Pass 2 can also reference them.
        _saved_clips_dir_dv = Path(cfg["saved_clips_dir"]) if cfg.get("saved_clips_dir") else None
        if _saved_clips_dir_dv:
            import shutil as _shutil_dv
            for _seg in segments:
                _saved = _saved_clips_dir_dv / f"{_seg.segment_id}.mp4"
                if _saved.exists():
                    _out = clip_dir / f"{_seg.segment_id}.mp4"
                    _shutil_dv.copy2(str(_saved), str(_out))
                    svd_clip_paths[_seg.segment_id] = str(_out)
            if svd_clip_paths:
                self._log(
                    f"  ♻ Reused {len(svd_clip_paths)} clip(s) from saved folder — "
                    f"skipping their generation."
                )
            # Remove pre-loaded segments from the generate set so we don't call the API
            generate_set = generate_set - set(svd_clip_paths.keys())

        gen_count = len(generate_set)
        done_count = 0
        self._log(f"Direct to Video: generating {gen_count} of {total} Kling clips ({kling_model})…")

        for idx, (segment, package, analysis) in enumerate(
            zip(segments, refined_packages, analyses)
        ):
            if segment.segment_id not in generate_set:
                continue
            if self._cancelled:
                return
            done_count += 1
            self.progress.emit(done_count, gen_count)

            # Use user-edited prompt if present, else condense from analysis
            if hasattr(package, "user_edited_prompt") and package.user_edited_prompt:
                video_prompt = package.user_edited_prompt.strip()
            else:
                video_prompt = condense_for_video_generation(
                    package, analysis, global_state,
                    aesthetic_override=aesthetic_override,
                    lighting_override=lighting_override,
                    segment=segment,
                )

            out_mp4 = clip_dir / f"{segment.segment_id}.mp4"
            required_dur = clip_durations[idx]

            # "Shorter + slow": generate at ≈ half duration to save cost, then
            # slow-motion it in the post-pass to fill the required slot.
            if segment.segment_id in shorter_slow_set_dv:
                gen_dur = max(5.0, required_dur * 0.5)
            else:
                gen_dur = required_dur

            self._log(
                f"  {segment.segment_id} ({done_count}/{gen_count})"
                + (" [shorter+slow]" if segment.segment_id in shorter_slow_set_dv else "")
                + f": {video_prompt[:80]}{'…' if len(video_prompt) > 80 else ''}"
            )

            self.segment_status_update.emit(segment.segment_id, "generating")
            try:
                clip_gen.generate_clip(
                    prompt=video_prompt,
                    output_path=out_mp4,
                    desired_duration=gen_dur,
                    use_rife=use_rife,
                )
                svd_clip_paths[segment.segment_id] = str(out_mp4)
                self.segment_status_update.emit(segment.segment_id, "done")
            except Exception as exc:
                self._log(f"  ⚠ {segment.segment_id} clip failed: {exc}")
                self.segment_status_update.emit(segment.segment_id, "failed")

        # Pass 2: reuse copies, budget slow-motion, and shorter+slow stretching
        has_pass2 = (
            reuse_set_dv
            or budget_active
            or (shorter_slow_set_dv & set(svd_clip_paths))
        )
        if has_pass2:
            self._log("Post-processing: reuse copies and slow-motion stretching…")
            slowed_dir = clip_dir / "slowed"
            slowed_dir.mkdir(parents=True, exist_ok=True)

            from moviepy import VideoFileClip as _VFC

            for idx, segment in enumerate(segments):
                if segment.segment_id in generate_set and segment.segment_id not in shorter_slow_set_dv:
                    # Already generated at full duration — nothing to do
                    continue

                # Determine the source clip and target duration
                required_dur = clip_durations[idx]
                strat = clip_strategies_dv.get(segment.segment_id, "generate")

                if strat == "reuse" and segment.segment_id in reuse_set_dv:
                    # Copy from first occurrence — instant, free
                    first_id = repeat_map_dv.get(segment.segment_id)
                    if first_id and first_id in svd_clip_paths:
                        out_copy = slowed_dir / f"{segment.segment_id}_reuse.mp4"
                        import shutil as _shutil
                        _shutil.copy2(svd_clip_paths[first_id], str(out_copy))
                        svd_clip_paths[segment.segment_id] = str(out_copy)
                        self._log(f"  ↩ {segment.segment_id}: reused from {first_id}")
                        self.segment_status_update.emit(segment.segment_id, "reused")
                    else:
                        self._log(f"  ⚠ {segment.segment_id}: source clip not ready — skipping reuse.")
                        self.segment_status_update.emit(segment.segment_id, "failed")
                    continue

                # Shorter+slow or budget slow-motion: stretch a shorter clip
                source_id = (
                    segment.segment_id          # self-stretch (shorter_slow generated its own clip)
                    if segment.segment_id in shorter_slow_set_dv and segment.segment_id in svd_clip_paths
                    else source_map.get(segment.segment_id)  # budget fallback to nearest
                )
                if not source_id or source_id not in svd_clip_paths:
                    self._log(f"  ⚠ No source clip for {segment.segment_id} — skipping.")
                    self.segment_status_update.emit(segment.segment_id, "failed")
                    continue

                out_slowed = slowed_dir / f"{segment.segment_id}_slow.mp4"
                required_dur = clip_durations[idx]

                if out_slowed.exists():
                    # Already created in a previous run — reuse
                    svd_clip_paths[segment.segment_id] = str(out_slowed)
                    self.segment_status_update.emit(segment.segment_id, "reused")
                    continue

                self.segment_status_update.emit(segment.segment_id, "generating")
                try:
                    src = _VFC(svd_clip_paths[source_id])
                    native_dur = src.duration

                    if required_dur <= native_dur:
                        # Required time fits within native clip — just subclip
                        processed = src.subclipped(0, required_dur)
                        speed_label = "subclipped"
                    else:
                        # Slow down to fill the required duration
                        speed_factor = native_dur / required_dur  # < 1 → slow motion
                        processed = src.with_speed_scaled(speed_factor)
                        speed_label = f"{speed_factor:.2f}× speed"

                    processed.write_videofile(
                        str(out_slowed),
                        fps=cfg["fps"],
                        codec="libx264",
                        audio=False,
                        logger=None,
                    )
                    src.close()
                    processed.close()
                    svd_clip_paths[segment.segment_id] = str(out_slowed)
                    self._log(
                        f"  ↩ {segment.segment_id}: slowed copy from {source_id} "
                        f"({speed_label}, {required_dur:.1f}s)"
                    )
                    self.segment_status_update.emit(segment.segment_id, "done")
                except Exception as exc:
                    self._log(f"  ⚠ Slow-motion copy failed for {segment.segment_id}: {exc}")
                    self.segment_status_update.emit(segment.segment_id, "failed")

        self.progress.emit(total, total)
        self._log("Direct video generation complete.")
        self.stage_done.emit("generation")

        if self._cancelled:
            return

        # Video assembly
        self.stage_started.emit("assembly")
        self._log("Assembling final video…")
        video_path = Path(cfg["output_dir"]) / "video" / "final_video.mp4"

        style_config = StyleEditConfig(
            brightness=cfg["brightness"],
            contrast=cfg["contrast"],
            saturation=cfg["saturation"],
            warmth=cfg["warmth"],
        )

        fx_effects = cfg.get("fx_effects_list", []) if cfg.get("fx_enabled") else []
        fx_frequency = cfg.get("fx_frequency", 0.0) if cfg.get("fx_enabled") else 0.0

        intro_image_path, intro_duration = _maybe_make_title_card(cfg, output_dir, self._log)

        result = assemble_video_from_segment_images(
            segments=segments,
            image_dir=output_dir,
            output_path=video_path,
            audio_path=audio_path,
            style_config=style_config,
            fps=cfg["fps"],
            override_durations=beat_durations or clip_durations,
            motion_mode="kling",
            motion_style="auto",
            analyses=analyses,
            svd_clip_paths=svd_clip_paths,
            effects_enabled=fx_effects or None,
            effects_frequency=fx_frequency,
            audio_start_offset=0.0 if intro_image_path else cfg.get("audio_start_offset", 0.0),
            intro_image_path=intro_image_path,
            intro_duration=intro_duration,
            crossfade_duration=cfg.get("crossfade_duration", 0.0),
        )
        self._log(
            f"Video assembled: {result.num_clips} clips, "
            f"{result.total_duration:.1f}s, audio={'yes' if result.audio_attached else 'no'}."
        )
        self.stage_done.emit("assembly")

        self.finished_ok.emit({
            "output_path":    str(video_path),
            "image_dir":      str(output_dir),
            "num_clips":      result.num_clips,
            "duration":       result.total_duration,
            "audio":          result.audio_attached,
            "beat_durations": beat_durations,
            "svd_clip_paths": svd_clip_paths,
        })

    @staticmethod
    def _should_refine(segment, analysis) -> bool:
        if segment.repeat_index > 0:
            return True
        if segment.section_type.value == "chorus":
            return True
        if analysis.literal_vs_abstract >= 0.5:
            return True
        return False


# Prompt Build Worker  — runs analysis+prompt stages only, no image generation

def _parse_breaks(breaks_str: str) -> list:
    """Parse "45-58, 120-135" → [(45.0, 58.0), (120.0, 135.0)]."""
    result = []
    for part in breaks_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            try:
                s, e = part.split("-", 1)
                result.append((float(s.strip()), float(e.strip())))
            except ValueError:
                pass
    return result


class PromptBuildWorker(QThread):
    """
    Runs the pipeline up to and including prompt condensing, then emits the
    results so the user can review and edit prompts before generation.

    Emits ``prompts_ready`` with a list of dicts:
        {segment_id, section_label, lyric_text, condensed_prompt,
         package, segment, analysis}
    """
    log              = pyqtSignal(str)
    prompts_ready    = pyqtSignal(list)   # list[dict]
    failed           = pyqtSignal(str)
    breaks_detected  = pyqtSignal(str)    # suggested "start-end, ..." string

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = config

    def run(self):
        try:
            self._build()
        except Exception as exc:
            self.failed.emit(str(exc))

    def _log(self, msg: str):
        self.log.emit(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def _build(self):
        cfg = self.config

        self._log("Segmenting lyrics…")
        segments = segment_lyrics_file(
            Path(cfg["lyrics_file"]),
            input_format=cfg["input_format"],
        )
        self._log(f"  {len(segments)} segments.")

        self._log("Analysing segments…")
        analyses = analyse_segments(segments)

        self._log("Building global state…")
        metadata = SongMetadata(
            title=cfg["title"] or "Untitled",
            artist=cfg["artist"] or None,
            genre=cfg["genre"] or None,
            language=cfg["language"] or None,
        )
        global_state = build_global_video_state(
            metadata, segments, analyses,
            singer_gender=cfg.get("singer_gender", ""),
            you_gender=cfg.get("you_gender", ""),
            singer_appearance=cfg.get("singer_appearance", ""),
            you_appearance=cfg.get("you_appearance", ""),
            audio_path=cfg.get("audio_file", ""),
        )

        self._log("Building prompt packages…")
        prompt_packages = build_prompt_packages(segments, analyses, global_state)

        self._log("Applying continuity…")
        generation_config = GenerationConfig(
            model_name=cfg["model_name"],
            width=cfg["width"], height=cfg["height"],
            fps=cfg["fps"], steps=cfg["steps"],
            guidance_scale=cfg["guidance_scale"],
            seed=cfg["seed"] if cfg["seed"] else None,
            clip_duration_seconds=cfg["clip_duration"],
        )
        continuity_plans = build_continuity_plans(
            segments=segments, analyses=analyses,
            global_state=global_state, generation_config=generation_config,
        )
        prompt_packages = apply_continuity_to_prompt_packages(
            prompt_packages=prompt_packages,
            continuity_plans=continuity_plans,
            global_state=global_state,
        )

        if cfg.get("use_llama"):
            self._log("Applying Llama refinements…")
            refined = []
            calls = 0
            for seg, pkg, ana in zip(segments, prompt_packages, analyses):
                if calls < cfg.get("max_llama_refinements", 3) and PipelineWorker._should_refine(seg, ana):
                    r = try_refine_prompt_package_with_llama(
                        prompt_package=pkg, analysis=ana,
                        global_state=global_state, model_name=cfg["llama_model"],
                    )
                    if r.final_prompt != pkg.final_prompt:
                        calls += 1
                    refined.append(r)
                else:
                    refined.append(pkg)
            prompt_packages = refined
            self._log(f"  {calls} refinements applied.")

        # Build repeat map so the review tab can show per-segment strategy pickers.
        _repeat_map_build = _build_repeat_map(segments)
        _global_repeat_strategy = cfg.get("repeat_strategy", "generate")

        # Pre-compute condensed prompts so the user sees exactly what will be sent.
        # In Direct to Video mode, use condense_for_video_generation so the review
        # tab shows the actual Kling prompts (with motion cues, verbs kept, etc.)
        # rather than still-image prompts.
        is_direct_video = cfg.get("generation_pipeline") == "direct_video"
        if is_direct_video:
            self._log("Condensing prompts (video mode — motion verbs included)…")
            from analysis.prompt_condenser import condense_for_video_generation as _condense
        else:
            self._log("Condensing prompts…")
            from analysis.prompt_condenser import condense_for_image_generation as _condense

        aesthetic_override = cfg.get("aesthetic_override") or None
        lighting_override  = cfg.get("lighting_override")  or None

        rows = []
        for seg, pkg, ana in zip(segments, prompt_packages, analyses):
            if is_direct_video:
                condensed = _condense(
                    pkg, ana, global_state,
                    aesthetic_override=aesthetic_override,
                    lighting_override=lighting_override,
                    segment=seg,
                )
            else:
                condensed = _condense(pkg, ana, global_state, segment=seg)
            first_id = _repeat_map_build.get(seg.segment_id)  # None if first occurrence
            rows.append({
                "segment_id":            seg.segment_id,
                "section_label":         seg.section_label or "",
                "lyric_text":            seg.text,
                "condensed_prompt":      condensed,
                "package":               pkg,
                "segment":               seg,
                "analysis":              ana,
                "global_state":          global_state,
                # Repeat handling fields
                "repeat_first_id":       first_id,   # None = first occurrence
                "default_clip_strategy": _global_repeat_strategy if first_id else "generate",
            })

        # Optional LLM prompt enhancement
        if cfg.get("prompt_enhance_enabled") and cfg.get("prompt_enhance_api_key"):
            self._log("Enhancing prompts with LLM…")
            from analysis.prompt_enhancer import enhance_prompt
            enhanced_count = 0
            for row in rows:
                enhanced = enhance_prompt(
                    draft_prompt=row["condensed_prompt"],
                    lyric_text=row["lyric_text"],
                    api_key=cfg["prompt_enhance_api_key"],
                    model=cfg.get("prompt_enhance_model", "gpt-4o-mini"),
                    mode=cfg.get("prompt_enhance_mode", "master"),
                    base_url=cfg.get("prompt_enhance_base_url") or None,
                    for_video=is_direct_video,
                )
                if enhanced != row["condensed_prompt"]:
                    row["condensed_prompt"] = enhanced
                    enhanced_count += 1
            self._log(f"  LLM enhanced {enhanced_count}/{len(rows)} prompts.")

        # Beat sync pre-check
        audio_path = cfg.get("audio_file") or None
        if cfg.get("beat_sync") and audio_path:
            try:
                from analysis.beat_detector import detect_beats, get_audio_duration
                self._log("Checking beat sync…")
                tempo, beat_times = detect_beats(audio_path)
                audio_dur = get_audio_duration(audio_path)
                self._log(
                    f"  ✓ Beat sync ready — {tempo:.1f} BPM, "
                    f"{len(beat_times)} beats detected over {audio_dur:.1f}s."
                )
            except Exception as exc:
                exc_desc = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                self._log(
                    f"  ⚠ Beat sync unavailable ({exc_desc}) — clips will use fixed durations."
                )
        elif cfg.get("beat_sync") and not audio_path:
            self._log("  ⚠ Beat sync is enabled but no audio file was provided — clips will use fixed durations.")

        # Intro delay detection
        if audio_path:
            try:
                from analysis.beat_detector import detect_audio_start_offset, _load_audio_mono
                from pathlib import Path as _Path
                import numpy as _np

                # Verify audio is decodable and measure early energy
                _y0 = None
                try:
                    _y0, _sr0 = _load_audio_mono(_Path(audio_path))
                    _audio_decodable = True
                except Exception as _dec_exc:
                    _audio_decodable = False
                    self._log(
                        f"  ⚠ Intro delay check skipped — audio could not be decoded "
                        f"({str(_dec_exc).splitlines()[0]})"
                    )

                configured_offset = cfg.get("audio_start_offset", 0.0)

                if _audio_decodable:
                    detected, method = detect_audio_start_offset(audio_path)
                    method_label = "VAD" if method == "vad" else "energy"

                    # Check whether audio (any sound) is present right from t=0.
                    # If it is and detection found nothing, an instrumental intro
                    # may be present that the detector cannot distinguish from vocals.
                    _early_rms = 0.0
                    if _y0 is not None and len(_y0) > 0:
                        _early_frames = _y0[: int(0.5 * _sr0)]
                        _early_rms = float(_np.sqrt(_np.mean(_early_frames ** 2)))
                    _instrument_intro_likely = _early_rms > 10 ** (-40 / 20)  # above -40 dBFS

                if _audio_decodable and detected > 0.5:
                    if configured_offset > 0:
                        if abs(detected - configured_offset) <= 0.5:
                            self._log(
                                f"  ✓ Intro delay: ~{detected:.1f} s detected ({method_label}) — "
                                f"matches your configured offset of {configured_offset:.1f} s."
                            )
                        else:
                            self._log(
                                f"  ⚠ Intro delay: ~{detected:.1f} s detected ({method_label}), "
                                f"but Lyrics start is set to {configured_offset:.1f} s — "
                                f"consider updating it."
                            )
                    else:
                        self._log(
                            f"  ⚠ Intro delay: ~{detected:.1f} s before vocals ({method_label}). "
                            f"Set 'Lyrics start' to {detected:.1f} s — a title card will be "
                            f"generated automatically for the intro."
                        )
                elif _audio_decodable:
                    if configured_offset > 0:
                        self._log(
                            f"  Intro delay: no vocals detected before {configured_offset:.1f} s "
                            f"({method_label}) — Lyrics start configured manually."
                        )
                    elif _instrument_intro_likely:
                        self._log(
                            f"  ⚠ Intro delay: instrument audio starts at t=0 — automatic "
                            f"vocal detection cannot distinguish singing from instruments. "
                            f"If your song has an instrumental intro, set 'Lyrics start (s)' "
                            f"manually (e.g. to 9 s for a 9-second intro)."
                        )
                    else:
                        self._log(
                            f"  Intro delay: none — audio starts immediately ({method_label})."
                        )
            except Exception:
                pass  # non-critical; silently skip if detection fails

        # Instrumental break detection
        if audio_path:
            try:
                from analysis.beat_detector import detect_instrumental_breaks as _dib
                _existing_breaks = cfg.get("instrumental_breaks", "").strip()
                _breaks, _bmethod = _dib(audio_path, min_break_seconds=4.0)
                if _breaks:
                    _bstr = ", ".join(f"{s:.0f}-{e:.0f}" for s, e in _breaks)
                    self._log(
                        f"  Instrumental breaks ({_bmethod}): {_bstr} — "
                        f"verify in 'Breaks (s)' field and adjust if needed."
                    )
                    if not _existing_breaks:
                        self.breaks_detected.emit(_bstr)
                else:
                    self._log(
                        f"  Instrumental breaks: none detected ({_bmethod}). "
                        f"Add manually to 'Breaks (s)' if needed (e.g. 45-58)."
                    )
            except Exception:
                pass  # non-critical

        # Write prompts.txt
        output_dir = cfg.get("output_dir")
        if output_dir:
            try:
                prompts_path = Path(output_dir) / "prompts.txt"
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                lines = [
                    f"{'─' * 72}",
                    f"Prompts build — {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
                    f"Title: {cfg.get('title') or '(untitled)'}  |  Artist: {cfg.get('artist') or '(unknown)'}",
                    f"Mode: {'video' if is_direct_video else 'image'}  |  {len(rows)} segments",
                    f"{'─' * 72}",
                    "",
                ]
                for i, row in enumerate(rows, 1):
                    lines.append(f"[{i:03d}]  {row['section_label'] or ''}  —  {row['lyric_text']}")
                    lines.append(f"  {row['condensed_prompt']}")
                    lines.append("")
                prompts_path.write_text("\n".join(lines), encoding="utf-8")
                self._log(f"  Prompts written to {prompts_path}")
            except Exception as exc:
                self._log(f"  ⚠ Could not write prompts.txt: {exc}")

        mode_label = "video" if is_direct_video else "image"
        self._log(f"Done — {len(rows)} {mode_label} prompts ready for review.")
        self.prompts_ready.emit(rows)


class VideoExportWorker(QThread):
    log        = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed     = pyqtSignal(str)

    def __init__(self, segments, image_dir, output_path, audio_path,
                 style_config, fps, beat_durations=None,
                 motion_mode="static", motion_style="auto",
                 analyses=None, svd_clip_paths=None,
                 audio_start_offset=0.0,
                 parent=None):
        super().__init__(parent)
        self.segments           = segments
        self.image_dir          = image_dir
        self.output_path        = output_path
        self.audio_path         = audio_path
        self.style_config       = style_config
        self.fps                = fps
        self.beat_durations     = beat_durations
        self.motion_mode        = motion_mode
        self.motion_style       = motion_style
        self.analyses           = analyses
        self.svd_clip_paths     = svd_clip_paths
        self.audio_start_offset = audio_start_offset

    def run(self):
        try:
            ts = lambda: datetime.now().strftime("%H:%M:%S")
            self.log.emit(f"[{ts()}] Assembling video with updated style settings...")
            result = assemble_video_from_segment_images(
                segments=self.segments,
                image_dir=self.image_dir,
                output_path=self.output_path,
                audio_path=self.audio_path,
                style_config=self.style_config,
                fps=self.fps,
                override_durations=self.beat_durations,
                motion_mode=self.motion_mode,
                motion_style=self.motion_style,
                analyses=self.analyses,
                svd_clip_paths=self.svd_clip_paths,
                audio_start_offset=self.audio_start_offset,
            )
            self.log.emit(
                f"[{ts()}] Done — {result.num_clips} clips, "
                f"{result.total_duration:.1f}s, audio={'yes' if result.audio_attached else 'no'}."
            )
            self.finished_ok.emit({
                "output_path": result.output_path,
                "num_clips":   result.num_clips,
                "duration":    result.total_duration,
                "audio":       result.audio_attached,
            })
        except Exception as exc:
            self.failed.emit(str(exc))


# Stage Indicator Widget

class StageIndicator(QWidget):
    def __init__(self, stage_key: str, label: str, parent=None):
        super().__init__(parent)
        self.stage_key = stage_key
        self.setFixedWidth(88)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.dot = QLabel("●")
        self.dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = QFont()
        f.setPointSize(18)
        self.dot.setFont(f)

        self.name_lbl = QLabel(label)
        self.name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nf = QFont()
        nf.setPointSize(9)
        self.name_lbl.setFont(nf)

        layout.addWidget(self.dot)
        layout.addWidget(self.name_lbl)
        self.set_status("pending")

    def set_status(self, status: str):
        color, _ = STAGE_COLORS[status]
        self.dot.setStyleSheet(f"color: {color};")
        self.name_lbl.setStyleSheet(f"color: {color};")


# Setup Tab

class SetupTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = QSettings("MusicVideoAI", "DesktopApp")
        self._setup_ui()
        self._load_settings()

    def _setup_ui(self):
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        main = QVBoxLayout(container)
        main.setSpacing(12)
        main.setContentsMargins(16, 16, 16, 16)

        # Song Metadata
        meta_grp = QGroupBox("Song Metadata")
        meta_form = QFormLayout(meta_grp)
        meta_form.setSpacing(8)

        self.title_edit   = QLineEdit(); self.title_edit.setPlaceholderText("Song title")
        self.artist_edit  = QLineEdit(); self.artist_edit.setPlaceholderText("Artist name (optional)")
        self.genre_edit   = QLineEdit(); self.genre_edit.setPlaceholderText("e.g. electronic, rock (optional)")
        self.lang_edit    = QLineEdit(); self.lang_edit.setPlaceholderText("e.g. english (optional)")

        self.singer_gender_combo = QComboBox()
        self.singer_gender_combo.addItems(["Unknown", "Female", "Male", "Non-binary"])
        self.singer_gender_combo.setToolTip(
            "Singer's gender — used to generate consistent gendered shots "
            "when the lyrics use 'I/me/my'."
        )

        self.you_gender_combo = QComboBox()
        self.you_gender_combo.addItems(["Unknown", "Female", "Male", "Non-binary"])
        self.you_gender_combo.setToolTip(
            "Gender of the person addressed as 'you' in the lyrics — "
            "kept visually consistent across all 'you'-perspective segments."
        )

        meta_form.addRow("Title *", self.title_edit)
        meta_form.addRow("Artist", self.artist_edit)
        meta_form.addRow("Genre", self.genre_edit)
        meta_form.addRow("Language", self.lang_edit)
        self.singer_appearance_edit = QLineEdit()
        self.singer_appearance_edit.setPlaceholderText(
            "e.g. white linen shirt, dark jeans, short brown hair"
        )
        self.singer_appearance_edit.setToolTip(
            "Singer's clothing and appearance — injected into every shot where "
            "the singer is visible so their look stays consistent."
        )

        self.you_appearance_edit = QLineEdit()
        self.you_appearance_edit.setPlaceholderText(
            "e.g. red dress, long dark hair"
        )
        self.you_appearance_edit.setToolTip(
            "Appearance of the 'you' character — injected into shots where "
            "that person is present to maintain visual continuity."
        )

        meta_form.addRow("Singer gender", self.singer_gender_combo)
        meta_form.addRow("Singer look", self.singer_appearance_edit)
        meta_form.addRow("'You' in lyrics is", self.you_gender_combo)
        meta_form.addRow("'You' look", self.you_appearance_edit)
        main.addWidget(meta_grp)

        # Files
        files_grp = QGroupBox("Files")
        files_layout = QGridLayout(files_grp)
        files_layout.setSpacing(8)

        self.lyrics_edit = QLineEdit(); self.lyrics_edit.setPlaceholderText("Path to lyrics .txt file")
        lyrics_btn = QPushButton("Browse…")
        lyrics_btn.clicked.connect(self._browse_lyrics)

        self.audio_edit = QLineEdit(); self.audio_edit.setPlaceholderText("Path to audio .mp3 (optional)")
        audio_btn = QPushButton("Browse…")
        audio_btn.clicked.connect(self._browse_audio)

        self.output_edit = QLineEdit(); self.output_edit.setPlaceholderText("Output directory")
        output_btn = QPushButton("Browse…")
        output_btn.clicked.connect(self._browse_output)

        self.saved_clips_edit = QLineEdit()
        self.saved_clips_edit.setPlaceholderText("Folder of saved seg_NNN.mp4 clips to reuse (optional)")
        saved_clips_btn = QPushButton("Browse…")
        saved_clips_btn.clicked.connect(self._browse_saved_clips)

        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems([
            "auto  (recommended — detect automatically)",
            "sectioned  (e.g. [Verse 1])",
            "timestamped  (MM:SS.xx --> MM:SS.xx | section | text)",
        ])
        hint = QLabel("Auto-detect works for most lyrics files copied from Genius or LRC.")
        hint.setObjectName("hint")

        files_layout.addWidget(QLabel("Lyrics *"), 0, 0)
        files_layout.addWidget(self.lyrics_edit,   0, 1)
        files_layout.addWidget(lyrics_btn,          0, 2)
        files_layout.addWidget(QLabel("Audio"),    1, 0)
        files_layout.addWidget(self.audio_edit,    1, 1)
        files_layout.addWidget(audio_btn,          1, 2)
        files_layout.addWidget(QLabel("Output dir *"), 2, 0)
        files_layout.addWidget(self.output_edit,   2, 1)
        files_layout.addWidget(output_btn,         2, 2)
        files_layout.addWidget(QLabel("Saved clips"), 3, 0)
        files_layout.addWidget(self.saved_clips_edit, 3, 1)
        files_layout.addWidget(saved_clips_btn,     3, 2)
        files_layout.addWidget(QLabel("Lyrics format"), 4, 0)
        files_layout.addWidget(self.fmt_combo,     4, 1, 1, 2)
        files_layout.addWidget(hint,               5, 1, 1, 2)
        files_layout.setColumnStretch(1, 1)
        main.addWidget(files_grp)

        # API Settings
        api_grp = QGroupBox("API Settings")
        api_form = QFormLayout(api_grp)
        api_form.setSpacing(8)

        self.backend_combo = QComboBox()
        self.backend_combo.addItems([
            "Replicate  (~10p/song, SDXL — recommended)",
            "Stable Horde  (free, crowdsourced GPUs)",
            "Hugging Face Inference API  (requires token + credits)",
        ])
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)

        # Replicate token row
        replicate_row = QWidget()
        replicate_layout = QHBoxLayout(replicate_row)
        replicate_layout.setContentsMargins(0, 0, 0, 0)
        self.replicate_token_edit = QLineEdit()
        self.replicate_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.replicate_token_edit.setPlaceholderText("r8_…  Get yours at replicate.com/account/api-tokens")
        rep_show_btn = QPushButton("Show")
        rep_show_btn.setFixedWidth(55)
        rep_show_btn.setCheckable(True)
        rep_show_btn.toggled.connect(
            lambda checked: (
                self.replicate_token_edit.setEchoMode(
                    QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
                ),
                rep_show_btn.setText("Hide" if checked else "Show"),
            )
        )
        replicate_layout.addWidget(self.replicate_token_edit)
        replicate_layout.addWidget(rep_show_btn)

        # HF token row
        token_row = QWidget()
        token_layout = QHBoxLayout(token_row)
        token_layout.setContentsMargins(0, 0, 0, 0)
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setPlaceholderText("hf_…")
        show_btn = QPushButton("Show")
        show_btn.setFixedWidth(55)
        show_btn.setCheckable(True)
        show_btn.toggled.connect(
            lambda checked: (
                self.token_edit.setEchoMode(
                    QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
                ),
                show_btn.setText("Hide" if checked else "Show"),
            )
        )
        token_layout.addWidget(self.token_edit)
        token_layout.addWidget(show_btn)

        self.model_edit = QLineEdit()
        self.model_edit.setText("stabilityai/stable-diffusion-xl-base-1.0")

        # Replicate model selector
        self.replicate_model_combo = QComboBox()
        self.replicate_model_combo.addItem(
            "FLUX Schnell  (fast, ~£0.003/img)",
            userData="black-forest-labs/flux-schnell",
        )
        self.replicate_model_combo.addItem(
            "FLUX Dev  (high quality, ~£0.03/img — recommended)",
            userData="black-forest-labs/flux-dev",
        )
        self.replicate_model_combo.addItem(
            "FLUX 1.1 Pro  (highest quality, ~£0.05/img)",
            userData="black-forest-labs/flux-1.1-pro",
        )
        self.replicate_model_combo.addItem(
            "SDXL  (original, ~£0.002/img)",
            userData="stability-ai/sdxl",
        )

        self.horde_key_edit = QLineEdit()
        self.horde_key_edit.setPlaceholderText("Optional — leave blank for anonymous (slower queue)")

        self.horde_model_combo = QComboBox()
        self.horde_model_combo.addItems(["stable_diffusion", "Deliberate", "SDXL_beta::stability.ai#6901"])

        api_form.addRow("Backend", self.backend_combo)
        api_form.addRow("Replicate token", replicate_row)
        api_form.addRow("Replicate model", self.replicate_model_combo)
        api_form.addRow("Horde API key", self.horde_key_edit)
        api_form.addRow("Horde model", self.horde_model_combo)
        api_form.addRow("HF Token", token_row)
        api_form.addRow("HF Model", self.model_edit)

        # Show/hide relevant fields based on backend
        self._on_backend_changed(0)
        main.addWidget(api_grp)

        # Generation Settings
        gen_grp = QGroupBox("Generation Settings")
        gen_grid = QGridLayout(gen_grp)
        gen_grid.setSpacing(8)

        self.width_spin   = QSpinBox(); self.width_spin.setRange(256, 2048); self.width_spin.setSingleStep(64); self.width_spin.setValue(1024)
        self.height_spin  = QSpinBox(); self.height_spin.setRange(256, 2048); self.height_spin.setSingleStep(64); self.height_spin.setValue(576)
        self.fps_spin     = QSpinBox(); self.fps_spin.setRange(1, 60); self.fps_spin.setValue(24)
        self.steps_spin   = QSpinBox(); self.steps_spin.setRange(1, 100); self.steps_spin.setValue(30)
        self.guidance_spin = QDoubleSpinBox(); self.guidance_spin.setRange(1.0, 20.0); self.guidance_spin.setSingleStep(0.5); self.guidance_spin.setValue(7.5)
        self.seed_spin    = QSpinBox(); self.seed_spin.setRange(-1, 2**31 - 1); self.seed_spin.setValue(42); self.seed_spin.setSpecialValueText("random")
        self.seed_spin.setMinimum(0)
        self.clip_dur_spin = QDoubleSpinBox(); self.clip_dur_spin.setRange(0.5, 30.0); self.clip_dur_spin.setSingleStep(0.5); self.clip_dur_spin.setValue(4.0)
        self.clip_dur_spin.setToolTip("Fixed clip duration when beat sync is off")

        # Beat sync controls
        self.beat_sync_check = QCheckBox("Sync cuts to beat")
        self.beat_sync_check.setToolTip(
            "Automatically snap every image cut to the nearest beat in the audio.\n"
            "Requires an audio file and librosa (pip install librosa)."
        )
        self.beats_per_image_spin = QSpinBox()
        self.beats_per_image_spin.setRange(1, 16)
        self.beats_per_image_spin.setValue(4)
        self.beats_per_image_spin.setEnabled(False)
        self.beats_per_image_spin.setToolTip(
            "How many beats each image lasts (4 = one bar at 4/4 time).\n"
            "At 120 BPM: 1 beat ≈ 0.5 s,  2 beats ≈ 1 s,  4 beats ≈ 2 s."
        )
        self.beat_sync_check.toggled.connect(self._on_beat_sync_toggled)

        self.audio_offset_spin = QDoubleSpinBox()
        self.audio_offset_spin.setRange(0.0, 120.0)
        self.audio_offset_spin.setSingleStep(0.5)
        self.audio_offset_spin.setDecimals(1)
        self.audio_offset_spin.setValue(0.0)
        self.audio_offset_spin.setSuffix(" s")
        self.audio_offset_spin.setToolTip(
            "How many seconds into the audio file the lyrics begin.\n"
            "Set this when the song has a musical intro before singing starts.\n"
            "The audio will be trimmed by this amount when assembling the video,\n"
            "and the beat grid will be shifted so cuts land on the correct beats."
        )

        gen_grid.addWidget(QLabel("Width (px)"),     0, 0); gen_grid.addWidget(self.width_spin,    0, 1)
        gen_grid.addWidget(QLabel("Height (px)"),    0, 2); gen_grid.addWidget(self.height_spin,   0, 3)
        gen_grid.addWidget(QLabel("FPS"),            1, 0); gen_grid.addWidget(self.fps_spin,      1, 1)
        gen_grid.addWidget(QLabel("Steps"),          1, 2); gen_grid.addWidget(self.steps_spin,    1, 3)
        gen_grid.addWidget(QLabel("Guidance scale"), 2, 0); gen_grid.addWidget(self.guidance_spin, 2, 1)
        gen_grid.addWidget(QLabel("Seed"),           2, 2); gen_grid.addWidget(self.seed_spin,     2, 3)
        gen_grid.addWidget(QLabel("Clip duration (s)"), 3, 0); gen_grid.addWidget(self.clip_dur_spin, 3, 1)
        gen_grid.addWidget(self.beat_sync_check,     4, 0, 1, 2)
        gen_grid.addWidget(QLabel("Beats per image"), 4, 2); gen_grid.addWidget(self.beats_per_image_spin, 4, 3)
        self.breaks_edit = QLineEdit()
        self.breaks_edit.setPlaceholderText("e.g. 45-58, 120-135  (auto-suggested after Build Prompts)")
        self.breaks_edit.setToolTip(
            "Instrumental break periods in seconds (start-end pairs).\n"
            "During these periods the preceding lyric image holds on screen.\n"
            "Auto-detected after 'Build Prompts' — verify and adjust if needed.\n"
            "Times are relative to the audio file start (not the lyrics-start offset)."
        )

        gen_grid.addWidget(QLabel("Lyrics start (s)"), 5, 0); gen_grid.addWidget(self.audio_offset_spin, 5, 1)
        gen_grid.addWidget(QLabel("Breaks (s)"), 6, 0); gen_grid.addWidget(self.breaks_edit, 6, 1, 1, 3)
        main.addWidget(gen_grp)

        # Llama Refinement
        llama_grp = QGroupBox("Llama Prompt Refinement")
        llama_form = QFormLayout(llama_grp)
        llama_form.setSpacing(8)

        self.llama_check = QCheckBox("Enable Llama refinement (requires Ollama running locally)")
        self.llama_check.setChecked(True)
        self.llama_max_spin = QSpinBox(); self.llama_max_spin.setRange(0, 50); self.llama_max_spin.setValue(4)
        self.llama_model_edit = QLineEdit(); self.llama_model_edit.setText("llama3:latest")

        llama_form.addRow("", self.llama_check)
        llama_form.addRow("Max refinements", self.llama_max_spin)
        llama_form.addRow("Model name", self.llama_model_edit)

        note = QLabel("Llama is used selectively on chorus, repeated, and abstract lines only.")
        note.setObjectName("hint")
        llama_form.addRow("", note)
        main.addWidget(llama_grp)

        # LLM Prompt Enhancement
        enhance_grp  = QGroupBox("LLM Prompt Enhancement  (optional, ~$0.0001/segment)")
        enhance_form = QFormLayout(enhance_grp)
        enhance_form.setSpacing(8)

        self.enhance_check = QCheckBox(
            "Rewrite condensed prompts with an LLM before generation"
        )
        self.enhance_check.setChecked(False)
        self.enhance_check.setToolTip(
            "After the rule-based condenser builds each prompt, an LLM\n"
            "(default: gpt-4o-mini) rewrites it for richer cinematic detail.\n"
            "Requires an OpenAI API key or any compatible endpoint.\n"
            "Cost: ~$0.0001/segment — 30 segments ≈ $0.003 total."
        )

        self.enhance_api_key_edit = QLineEdit()
        self.enhance_api_key_edit.setPlaceholderText("sk-…   (OpenAI key or compatible)")
        self.enhance_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)

        self.enhance_model_combo = QComboBox()
        self.enhance_model_combo.setEditable(True)
        self.enhance_model_combo.addItems([
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
        ])
        self.enhance_model_combo.setToolTip(
            "Any OpenAI-compatible model ID.  gpt-4o-mini gives excellent\n"
            "results at negligible cost.  Type a custom ID for Groq / Together\n"
            "/ local endpoints."
        )

        self.enhance_mode_combo = QComboBox()
        self.enhance_mode_combo.addItems([
            "Master  (5-dimension cinematic rewrite — recommended)",
            "Normal  (general cinematic polish)",
        ])
        self.enhance_mode_combo.setToolTip(
            "Master: structures the prompt around theme, subjects, actions,\n"
            "atmosphere, and camera style — modelled on Hunyuan's template.\n"
            "Normal: a lighter rewrite that adds detail without restructuring."
        )

        self.enhance_base_url_edit = QLineEdit()
        self.enhance_base_url_edit.setPlaceholderText(
            "https://api.groq.com/openai/v1  (leave blank for OpenAI)"
        )
        self.enhance_base_url_edit.setToolTip(
            "Optional: override the API base URL for Groq, Together, Ollama,\n"
            "or any other OpenAI-compatible server.  Leave blank for OpenAI."
        )

        enhance_form.addRow("", self.enhance_check)
        enhance_form.addRow("API key",    self.enhance_api_key_edit)
        enhance_form.addRow("Model",      self.enhance_model_combo)
        enhance_form.addRow("Mode",       self.enhance_mode_combo)
        enhance_form.addRow("Base URL",   self.enhance_base_url_edit)

        enhance_hint = QLabel(
            "Works with both Image and Direct-to-Video modes.\n"
            "Prompts are enhanced after condensing and before generation.\n"
            "If the API call fails, the original condensed prompt is used."
        )
        enhance_hint.setObjectName("hint")
        enhance_hint.setWordWrap(True)
        enhance_form.addRow("", enhance_hint)

        # Storyboard planner
        self.storyboard_check = QCheckBox("Generate song storyboard before prompts")
        self.storyboard_check.setChecked(False)
        self.storyboard_check.setToolTip(
            "Before generating any prompts, sends all the lyrics to the LLM\n"
            "in a single call to create a director's visual storyboard.\n\n"
            "The storyboard gives each segment:\n"
            "  • A consistent setting and character description\n"
            "  • A recurring visual motif that ties the video together\n"
            "  • A literal-vs-metaphorical flag — segments like 'fly away'\n"
            "    get a concrete camera substitute instead of impossible imagery\n\n"
            "Uses the same API key and model as prompt enhancement.\n"
            "Cost: ~$0.002 for a typical song (one API call total).\n"
            "Can be used with or without per-prompt enhancement."
        )
        enhance_form.addRow("", self.storyboard_check)

        storyboard_hint = QLabel(
            "One API call reads the whole song and builds a coherent visual plan.\n"
            "Each segment's prompt is then generated with the director's brief as context.\n"
            "Figurative lyrics get a concrete visual substitute automatically."
        )
        storyboard_hint.setObjectName("hint")
        storyboard_hint.setWordWrap(True)
        enhance_form.addRow("", storyboard_hint)

        self.enhance_check.toggled.connect(self._on_enhance_toggled)
        self._on_enhance_toggled(False)
        main.addWidget(enhance_grp)

        # Style Overrides
        override_grp  = QGroupBox("Style Overrides  (optional)")
        override_form = QFormLayout(override_grp)
        override_form.setSpacing(8)

        self.aesthetic_override_edit = QLineEdit()
        self.aesthetic_override_edit.setPlaceholderText(
            "e.g. warm golden hour, 70s funk, laid-back groovy  "
            "(leave blank to use AI-detected aesthetic)"
        )
        self.lighting_override_edit = QLineEdit()
        self.lighting_override_edit.setPlaceholderText(
            "e.g. warm soft sunlight  (leave blank to use AI-detected lighting)"
        )

        override_form.addRow("Aesthetic", self.aesthetic_override_edit)
        override_form.addRow("Lighting",  self.lighting_override_edit)

        override_note = QLabel(
            "These override the AI-detected song aesthetic and lighting for every prompt.\n"
            "Useful when the analyser picks the wrong mood (e.g. dark/gritty for a warm song).\n"
            "Affects both Image and Direct to Video modes."
        )
        override_note.setObjectName("hint")
        override_note.setWordWrap(True)
        override_form.addRow("", override_note)
        main.addWidget(override_grp)

        # Generation Pipeline
        pipeline_grp  = QGroupBox("Generation Pipeline")
        pipeline_form = QFormLayout(pipeline_grp)
        pipeline_form.setSpacing(8)

        self.pipeline_combo = QComboBox()
        self.pipeline_combo.addItems([
            "Image \u2192 Video  (recommended)",
            "Direct to Video  (Kling, no still images)",
        ])

        self.pipeline_info_lbl = QLabel()
        self.pipeline_info_lbl.setObjectName("hint")
        self.pipeline_info_lbl.setWordWrap(True)

        pipeline_form.addRow("Mode", self.pipeline_combo)
        pipeline_form.addRow("", self.pipeline_info_lbl)
        main.addWidget(pipeline_grp)

        # Motion / Animation
        motion_grp  = QGroupBox("Motion / Animation")
        motion_form = QFormLayout(motion_grp)
        motion_form.setSpacing(8)

        self.motion_mode_combo = QComboBox()
        self.motion_mode_combo.addItems([
            "Static — plain images (no motion)",
            "Ken Burns — zoom & pan  (free, CPU only)",
            "Kling — AI motion, 5–10 s real clips  (Replicate, ~$0.10/clip)",
            "Stable Video Diffusion — AI motion, 3 s  (Replicate, ~$0.05/clip)",
            "Wan 2.1 — AI motion, 5 s clips  (Replicate, ~$0.05/clip)",
        ])
        self.motion_mode_combo.setToolTip(
            "Ken Burns: slow zoom/pan applied to each generated image.\n"
            "Kling: generates 5–10 s of real motion per image.\n"
            "SVD: 3 s of motion, ping-pong extended + RIFE interpolated.\n"
            "Wan 2.1: open-source I2V model — 5 s clips, good quality.\n\n"
            "Kling, SVD, and Wan 2.1 all use your Replicate token."
        )

        self.kling_model_combo = QComboBox()
        self.kling_model_combo.addItem(
            "Kling v1.6 Standard  (recommended — ~$0.08/clip)",
            userData="kwaivgi/kling-v1.6-standard",
        )
        self.kling_model_combo.addItem(
            "Kling v1.6 Pro  (~$0.10/clip, slightly higher quality)",
            userData="kwaivgi/kling-v1.6-pro",
        )
        self.kling_model_combo.addItem(
            "Kling v2.1  (~$0.30/clip, v2 quality)",
            userData="kwaivgi/kling-v2.1",
        )
        self.kling_model_combo.addItem(
            "Kling v2.1 Master  (~$0.40/clip, high quality)",
            userData="kwaivgi/kling-v2.1-master",
        )
        self.kling_model_combo.addItem(
            "Kling v2.6  (~$0.70/clip, newest)",
            userData="kwaivgi/kling-v2.6",
        )
        self.kling_model_combo.setEnabled(False)

        # Text-to-video model ID — free-text so the user can paste the exact
        # Replicate model ID they find at replicate.com (owner/model-name).
        self.kling_t2v_model_edit = QLineEdit()
        self.kling_t2v_model_edit.setPlaceholderText("e.g. kwaivgi/kling-v2.6")
        self.kling_t2v_model_edit.setText("kwaivgi/kling-v2.6")
        self.kling_t2v_model_edit.setEnabled(False)
        self.kling_t2v_model_edit.setVisible(False)
        # Keep a compat alias so existing code that references the combo still works
        self.kling_t2v_model_combo = self.kling_t2v_model_edit

        self.wan_model_edit = QLineEdit()
        self.wan_model_edit.setPlaceholderText("leave blank to auto-detect (wavespeedai/wan-2.1-i2v-480p)")
        self.wan_model_edit.setEnabled(False)
        self.wan_model_edit.setVisible(False)
        self.wan_model_edit.setToolTip(
            "Replicate model ID for Wan 2.1 image-to-video.\n"
            "Leave blank to auto-detect the first available slug.\n"
            "Example: wavespeedai/wan-2.1-i2v-480p"
        )

        self.motion_style_combo = QComboBox()
        self.motion_style_combo.addItems([
            "Auto  (emotion-driven)",
            "Zoom in",
            "Zoom out",
            "Pan right",
            "Pan left",
            "Tilt up",
            "Tilt down",
            "Drift right  (zoom + pan)",
            "Drift left   (zoom + pan)",
            "Random",
        ])
        self.motion_style_combo.setToolTip(
            "Auto picks a motion that reinforces each line's emotion:\n"
            "• Hope / high-energy → zoom in or drift\n"
            "• Sadness            → zoom out or retreat\n"
            "• Neutral            → gentle pan or tilt"
        )

        self.svd_motion_spin = QSpinBox()
        self.svd_motion_spin.setRange(1, 255)
        self.svd_motion_spin.setValue(80)
        self.svd_motion_spin.setToolTip(
            "SVD motion_bucket_id: 1 = minimal motion, 255 = very strong motion.\n"
            "80 is recommended — higher values cause warping on AI-generated images.\n"
            "Keep ≤ 100 for portraits; ≤ 60 for very subtle camera drift."
        )
        self.svd_motion_spin.setEnabled(False)

        self.rife_check = QCheckBox("RIFE frame interpolation  (smoother motion, Twixtor-style)")
        self.rife_check.setChecked(True)
        self.rife_check.setToolTip(
            "Uses ffmpeg's motion-compensated frame interpolation to upsample\n"
            "AI video clips to 24 fps — fills in intermediate frames optically\n"
            "like Twixtor. Requires ffmpeg in PATH. Adds ~5–15 s per clip."
        )

        motion_form.addRow("Mode", self.motion_mode_combo)
        motion_form.addRow("Kling I2V model", self.kling_model_combo)
        motion_form.addRow("Kling T2V model ID", self.kling_t2v_model_edit)
        motion_form.addRow("Wan 2.1 model ID", self.wan_model_edit)
        motion_form.addRow("Ken Burns style", self.motion_style_combo)
        motion_form.addRow("SVD motion amount", self.svd_motion_spin)
        motion_form.addRow("", self.rife_check)

        # Clip chaining
        self.chain_clips_check = QCheckBox(
            "Chain clips — seed each clip from the last frame of the previous"
        )
        self.chain_clips_check.setChecked(False)
        self.chain_clips_check.setToolTip(
            "After generating each clip, extracts its final frame and uses it\n"
            "as the seed image for the next clip's generation.\n\n"
            "Effect: the video feels like one continuous shot — characters and\n"
            "settings evolve naturally instead of jumping between unrelated scenes.\n\n"
            "Best with: Kling / SVD image-to-video mode.\n"
            "Not applicable to: Direct-to-Video (T2V) mode."
        )
        motion_form.addRow("", self.chain_clips_check)

        chain_hint = QLabel(
            "Works only with Kling / SVD — ignored in Direct-to-Video mode.\n"
            "Clip N+1 starts where clip N ended, giving visual continuity across cuts."
        )
        chain_hint.setObjectName("hint")
        chain_hint.setWordWrap(True)
        motion_form.addRow("", chain_hint)

        # Cross-dissolve transitions
        self.crossfade_spin = QDoubleSpinBox()
        self.crossfade_spin.setRange(0.0, 1.0)
        self.crossfade_spin.setSingleStep(0.05)
        self.crossfade_spin.setDecimals(2)
        self.crossfade_spin.setValue(0.0)
        self.crossfade_spin.setSuffix(" s")
        self.crossfade_spin.setSpecialValueText("Off  (hard cuts)")
        self.crossfade_spin.setToolTip(
            "Overlap adjacent clips by this many seconds with a cross-dissolve.\n"
            "0.0 = hard cuts (original behaviour).\n"
            "Typical values: 0.20–0.40 s.\n\n"
            "The transition shortens the total video by (N-1) × dissolve_length."
        )
        motion_form.addRow("Cross-dissolve", self.crossfade_spin)

        # Slow-motion factor
        self.slowmo_spin = QDoubleSpinBox()
        self.slowmo_spin.setRange(1.0, 4.0)
        self.slowmo_spin.setSingleStep(0.5)
        self.slowmo_spin.setDecimals(1)
        self.slowmo_spin.setValue(1.0)
        self.slowmo_spin.setSpecialValueText("Off  (normal speed)")
        self.slowmo_spin.setToolTip(
            "Generate a shorter clip and stretch it to fill the segment duration.\n"
            "e.g. 2× generates a 2 s clip then stretches it to 4 s — dreamlike slow motion.\n"
            "1.0 = off (default behaviour).\n"
            "Typical values: 1.5–2.0×."
        )
        motion_form.addRow("Slow-motion factor", self.slowmo_spin)

        slowmo_hint = QLabel(
            "Applies to Kling / SVD / Wan 2.1 only.  Generates a shorter clip then\n"
            "time-stretches it — no extra API cost, gives a cinematic slow-motion look."
        )
        slowmo_hint.setObjectName("hint")
        slowmo_hint.setWordWrap(True)
        motion_form.addRow("", slowmo_hint)

        xfade_hint = QLabel(
            "Applies to all motion modes.  0.20–0.30 s is a good starting point.\n"
            "Longer dissolves soften abrupt scene changes; short clips need short dissolves."
        )
        xfade_hint.setObjectName("hint")
        xfade_hint.setWordWrap(True)
        motion_form.addRow("", xfade_hint)

        kb_hint = QLabel(
            "Kling / SVD / Wan 2.1 use your Replicate token (same key as image generation).\n"
            "Ken Burns renders on CPU — no API cost."
        )
        kb_hint.setObjectName("hint")
        motion_form.addRow("", kb_hint)

        self.pipeline_combo.currentIndexChanged.connect(self._on_pipeline_mode_changed)
        self.motion_mode_combo.currentIndexChanged.connect(self._on_motion_mode_changed)
        main.addWidget(motion_grp)

        # Subtle Video Effects
        fx_grp  = QGroupBox("Subtle Video Effects")
        fx_main = QVBoxLayout(fx_grp)
        fx_main.setSpacing(8)

        self.fx_enabled_check = QCheckBox("Apply subtle effects during assembly")
        self.fx_enabled_check.setChecked(False)
        self.fx_enabled_check.setToolTip(
            "Adds gentle post-processing motion (zoom, pan, rotate) to clips.\n"
            "Works with static images and Kling/SVD video clips.\n"
            "Ken Burns clips are excluded — they already have motion."
        )
        fx_main.addWidget(self.fx_enabled_check)

        # Frequency slider
        freq_row = QHBoxLayout()
        freq_lbl = QLabel("Frequency:")
        freq_row.addWidget(freq_lbl)
        self.fx_frequency_slider = QSlider(Qt.Orientation.Horizontal)
        self.fx_frequency_slider.setRange(0, 100)
        self.fx_frequency_slider.setValue(40)
        self.fx_frequency_slider.setTickInterval(25)
        self.fx_frequency_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.fx_frequency_val_lbl = QLabel("40 % of clips")
        self.fx_frequency_val_lbl.setFixedWidth(100)
        self.fx_frequency_slider.valueChanged.connect(
            lambda v: self.fx_frequency_val_lbl.setText(f"{v} % of clips")
        )
        freq_row.addWidget(self.fx_frequency_slider)
        freq_row.addWidget(self.fx_frequency_val_lbl)
        fx_main.addLayout(freq_row)

        # Effect type checkboxes (two rows)
        fx_type_lbl = QLabel("Effect types:")
        fx_main.addWidget(fx_type_lbl)
        fx_checks_row1 = QHBoxLayout()
        fx_checks_row2 = QHBoxLayout()

        self.fx_checks: dict[str, QCheckBox] = {}
        from postprocessing.subtle_effects import EFFECT_LABELS
        effect_items = list(EFFECT_LABELS.items())
        for idx_e, (name, label) in enumerate(effect_items):
            cb = QCheckBox(label)
            cb.setChecked(name in ("zoom_in", "zoom_out", "pan_lr", "pan_rl"))
            self.fx_checks[name] = cb
            if idx_e < 4:
                fx_checks_row1.addWidget(cb)
            else:
                fx_checks_row2.addWidget(cb)
        fx_checks_row1.addStretch()
        fx_checks_row2.addStretch()
        fx_main.addLayout(fx_checks_row1)
        fx_main.addLayout(fx_checks_row2)

        fx_hint = QLabel(
            "Effects are randomly assigned per clip using a fixed seed — re-runs produce\n"
            "the same assignment. Frequency 0 % = no effects; 100 % = every clip gets one."
        )
        fx_hint.setObjectName("hint")
        fx_main.addWidget(fx_hint)

        self.fx_enabled_check.toggled.connect(self._on_fx_enabled_toggled)
        self._on_fx_enabled_toggled(False)   # initialise disabled state
        main.addWidget(fx_grp)

        # Budget / Cost Control
        budget_grp  = QGroupBox("Generation Budget (Direct to Video)")
        budget_form = QFormLayout(budget_grp)
        budget_form.setSpacing(8)

        self.budget_enabled_check = QCheckBox("Limit generation by budget")
        self.budget_enabled_check.setChecked(False)
        self.budget_enabled_check.setToolTip(
            "When enabled, the pipeline calculates how many clips it can afford\n"
            "within your budget.  Segments beyond the budget receive a slow-motion\n"
            "copy of the nearest generated clip instead of a new generation."
        )
        budget_form.addRow("", self.budget_enabled_check)

        self.budget_spin = QDoubleSpinBox()
        self.budget_spin.setRange(0.01, 999.99)
        self.budget_spin.setDecimals(2)
        self.budget_spin.setSingleStep(1.00)
        self.budget_spin.setValue(5.00)
        self.budget_spin.setPrefix("$")
        self.budget_spin.setToolTip("Maximum total spend on clip generation for this run.")

        self.cost_per_clip_spin = QDoubleSpinBox()
        self.cost_per_clip_spin.setRange(0.001, 99.99)
        self.cost_per_clip_spin.setDecimals(3)
        self.cost_per_clip_spin.setSingleStep(0.01)
        self.cost_per_clip_spin.setValue(0.100)
        self.cost_per_clip_spin.setPrefix("$")
        self.cost_per_clip_spin.setToolTip(
            "Estimated Replicate cost per clip.  Check replicate.com/pricing\n"
            "for the current rate — Kling v2.5 turbo is ~$0.08–0.12 per clip."
        )

        budget_form.addRow("Max budget",       self.budget_spin)
        budget_form.addRow("Est. cost/clip",   self.cost_per_clip_spin)

        self.budget_info_lbl = QLabel("—")
        self.budget_info_lbl.setObjectName("hint")
        self.budget_info_lbl.setWordWrap(True)
        budget_form.addRow("", self.budget_info_lbl)

        budget_note = QLabel(
            "Segments beyond the budget use slow-motion copies of the nearest\n"
            "generated clip.  Prioritises even distribution across the song."
        )
        budget_note.setObjectName("hint")
        budget_form.addRow("", budget_note)

        # Repeat verse strategy
        self.repeat_strategy_combo = QComboBox()
        self.repeat_strategy_combo.addItems([
            "Always generate new clips",
            "Reuse first-occurrence clip  (cheapest — same look each chorus)",
            "Generate shorter + slow down  (new motion, half the API calls)",
        ])
        self.repeat_strategy_combo.setToolTip(
            "Controls what happens when a lyric line appears more than once\n"
            "(e.g. a chorus that repeats three times).\n\n"
            "Reuse: copies the clip from the first occurrence — zero extra cost\n"
            "  for every repeated verse. Best with budget mode on.\n\n"
            "Shorter + slow: generates a fresh clip at ≈ half the required\n"
            "  duration and stretches it to fill the slot.  Gives visual variety\n"
            "  at roughly half the per-repeat clip cost."
        )
        budget_form.addRow("Repeated verses", self.repeat_strategy_combo)

        repeat_note = QLabel(
            "Applied to any lyric segment whose text matches an earlier segment.\n"
            "Per-segment overrides are available in the Prompt Review tab."
        )
        repeat_note.setObjectName("hint")
        repeat_note.setWordWrap(True)
        budget_form.addRow("", repeat_note)

        # Partial generation
        self.partial_gen_check = QCheckBox("Generate first N segments only")
        self.partial_gen_check.setToolTip(
            "Limit generation to the first N segments of the song.\n"
            "Useful for testing expensive models (e.g. Kling v2.6) on part\n"
            "of a track before committing to a full run."
        )
        budget_form.addRow("", self.partial_gen_check)

        self.partial_gen_spin = QSpinBox()
        self.partial_gen_spin.setRange(1, 999)
        self.partial_gen_spin.setValue(10)
        self.partial_gen_spin.setSuffix(" segments")
        self.partial_gen_spin.setEnabled(False)
        self.partial_gen_spin.setToolTip(
            "Only the first N segments will be generated.  "
            "The rest of the song is skipped entirely for this run."
        )
        budget_form.addRow("Segment limit", self.partial_gen_spin)

        partial_gen_note = QLabel(
            "Segments beyond the limit are skipped — the output video will be\n"
            "shorter than the full song."
        )
        partial_gen_note.setObjectName("hint")
        partial_gen_note.setWordWrap(True)
        budget_form.addRow("", partial_gen_note)

        self.partial_gen_check.toggled.connect(self.partial_gen_spin.setEnabled)

        self.budget_enabled_check.toggled.connect(self._on_budget_toggled)
        self.budget_spin.valueChanged.connect(self._update_budget_info)
        self.cost_per_clip_spin.valueChanged.connect(self._update_budget_info)
        self._on_budget_toggled(False)
        main.addWidget(budget_grp)

        main.addStretch()
        scroll.setWidget(container)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _on_fx_enabled_toggled(self, checked: bool):
        """Enable/disable the effects frequency slider and checkboxes."""
        self.fx_frequency_slider.setEnabled(checked)
        self.fx_frequency_val_lbl.setEnabled(checked)
        for cb in self.fx_checks.values():
            cb.setEnabled(checked)

    def _on_budget_toggled(self, checked: bool):
        """Enable/disable budget controls."""
        self.budget_spin.setEnabled(checked)
        self.cost_per_clip_spin.setEnabled(checked)
        if checked:
            self._update_budget_info()
            # When the user enables a budget cap for the first time, auto-suggest
            # the cheapest repeat strategy if they haven't already changed it.
            if self.repeat_strategy_combo.currentIndex() == 0:
                self.repeat_strategy_combo.setCurrentIndex(1)  # → Reuse
        else:
            self.budget_info_lbl.setText(
                "Budget limit disabled — all segments will be generated."
            )

    def _update_budget_info(self):
        """Recompute and display the budget estimate."""
        if not self.budget_enabled_check.isChecked():
            return
        budget      = self.budget_spin.value()
        cost        = self.cost_per_clip_spin.value()
        max_clips   = int(budget / cost) if cost > 0 else 0
        self.budget_info_lbl.setText(
            f"${budget:.2f} ÷ ${cost:.3f}/clip  ≈  {max_clips} clip(s) affordable.\n"
            "Remaining segments will be filled with slow-motion copies of\n"
            "the nearest generated clip."
        )

    def _on_enhance_toggled(self, checked: bool):
        """Enable/disable LLM enhancement controls."""
        self.enhance_api_key_edit.setEnabled(checked)
        self.enhance_model_combo.setEnabled(checked)
        self.enhance_mode_combo.setEnabled(checked)
        self.enhance_base_url_edit.setEnabled(checked)

    def _on_backend_changed(self, index: int):
        # 0 = Replicate, 1 = Stable Horde, 2 = HF
        self.replicate_token_edit.setEnabled(index == 0)
        self.replicate_model_combo.setEnabled(index == 0)
        self.horde_key_edit.setEnabled(index == 1)
        self.horde_model_combo.setEnabled(index == 1)
        self.token_edit.setEnabled(index == 2)
        self.model_edit.setEnabled(index == 2)

    def _on_beat_sync_toggled(self, checked: bool):
        self.beats_per_image_spin.setEnabled(checked)
        self.clip_dur_spin.setEnabled(not checked)

    def _on_pipeline_mode_changed(self, index: int):
        """
        index 0 = Image → Video (default)
        index 1 = Direct to Video (Kling text-to-video)
        """
        is_direct = (index == 1)

        if is_direct:
            self.pipeline_info_lbl.setText(
                "Kling generates video clips directly from the verse description — "
                "no still images are created. Motion and content come entirely from "
                "the text prompt, so action words and scene context matter more.\n"
                "Cost: ~$0.10/clip (Replicate). The Prompt Review tab will show "
                "the video prompts before generation."
            )
        else:
            self.pipeline_info_lbl.setText(
                "A still image is generated per verse using FLUX / SDXL. "
                "You can review and edit each image prompt in the Prompts tab "
                "before generation starts. Afterwards, optionally animate each "
                "image with Kling (image-to-video) or Ken Burns."
            )

        # Image generation is skipped in direct mode — disable irrelevant motion controls
        self.motion_mode_combo.setEnabled(not is_direct)
        self.motion_style_combo.setEnabled(not is_direct)
        self.svd_motion_spin.setEnabled(False)

        # I2V model fields: only visible in image_first mode
        self.kling_model_combo.setVisible(not is_direct)
        self.wan_model_edit.setVisible(not is_direct and self.motion_mode_combo.currentIndex() == 4)
        self.kling_t2v_model_combo.setVisible(is_direct)

        if is_direct:
            self.kling_t2v_model_combo.setEnabled(True)
            self.rife_check.setEnabled(True)
        else:
            # Let the existing motion mode handler re-evaluate
            self._on_motion_mode_changed(self.motion_mode_combo.currentIndex())

    def _on_motion_mode_changed(self, index: int):
        # Only relevant in Image → Video mode; skip when Direct to Video is active
        if self.pipeline_combo.currentIndex() == 1:
            return
        # 0 = static, 1 = ken_burns, 2 = kling, 3 = svd, 4 = wan
        self.motion_style_combo.setEnabled(index == 1)
        self.kling_model_combo.setEnabled(index == 2)
        self.svd_motion_spin.setEnabled(index == 3)
        self.wan_model_edit.setEnabled(index == 4)
        self.wan_model_edit.setVisible(index == 4)
        self.rife_check.setEnabled(index in (2, 3, 4))

    # File dialogs

    def _browse_lyrics(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Lyrics File", "", "Text files (*.txt)")
        if path:
            self.lyrics_edit.setText(path)

    def _browse_audio(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Audio File", "", "Audio files (*.mp3 *.wav *.flac *.aac)")
        if path:
            self.audio_edit.setText(path)

    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.output_edit.setText(path)

    def _browse_saved_clips(self):
        path = QFileDialog.getExistingDirectory(self, "Select Saved Clips Folder")
        if path:
            self.saved_clips_edit.setText(path)

    # Settings persistence

    def _load_settings(self):
        s = self._settings
        self.title_edit.setText(s.value("title", ""))
        self.artist_edit.setText(s.value("artist", ""))
        self.genre_edit.setText(s.value("genre", ""))
        self.lang_edit.setText(s.value("language", ""))
        self.singer_gender_combo.setCurrentIndex(int(s.value("singer_gender", 0)))
        self.you_gender_combo.setCurrentIndex(int(s.value("you_gender", 0)))
        self.singer_appearance_edit.setText(s.value("singer_appearance", ""))
        self.you_appearance_edit.setText(s.value("you_appearance", ""))
        self.lyrics_edit.setText(s.value("lyrics_file", ""))
        self.audio_edit.setText(s.value("audio_file", ""))
        self.output_edit.setText(s.value("output_dir", str(Path.cwd() / "outputs")))
        self.saved_clips_edit.setText(s.value("saved_clips_dir", ""))
        self.backend_combo.setCurrentIndex(int(s.value("backend_idx", 0)))
        self.replicate_token_edit.setText(s.value("replicate_token", ""))
        saved_rep_model = s.value("replicate_model", "black-forest-labs/flux-dev")
        for i in range(self.replicate_model_combo.count()):
            if self.replicate_model_combo.itemData(i) == saved_rep_model:
                self.replicate_model_combo.setCurrentIndex(i)
                break
        self.horde_key_edit.setText(s.value("horde_key", ""))
        self.horde_model_combo.setCurrentText(s.value("horde_model", "stable_diffusion"))
        self.token_edit.setText(s.value("hf_token", ""))
        self.model_edit.setText(s.value("model_name", "stabilityai/stable-diffusion-xl-base-1.0"))
        self.width_spin.setValue(int(s.value("width", 1024)))
        self.height_spin.setValue(int(s.value("height", 576)))
        self.fps_spin.setValue(int(s.value("fps", 24)))
        self.steps_spin.setValue(int(s.value("steps", 30)))
        self.guidance_spin.setValue(float(s.value("guidance", 7.5)))
        self.seed_spin.setValue(int(s.value("seed", 42)))
        self.clip_dur_spin.setValue(float(s.value("clip_dur", 4.0)))
        self.llama_check.setChecked(s.value("use_llama", True, type=bool))
        self.llama_max_spin.setValue(int(s.value("llama_max", 4)))
        self.llama_model_edit.setText(s.value("llama_model", "llama3:latest"))
        idx = int(s.value("fmt_idx", 0))
        self.fmt_combo.setCurrentIndex(idx)
        beat_sync = s.value("beat_sync", False, type=bool)
        self.beat_sync_check.setChecked(beat_sync)
        self.beats_per_image_spin.setValue(int(s.value("beats_per_image", 4)))
        self.audio_offset_spin.setValue(float(s.value("audio_start_offset", 0.0)))
        self.breaks_edit.setText(s.value("instrumental_breaks", ""))
        self._on_beat_sync_toggled(beat_sync)
        motion_idx = int(s.value("motion_mode_idx", 0))
        self.motion_mode_combo.setCurrentIndex(motion_idx)
        self.motion_style_combo.setCurrentIndex(int(s.value("motion_style_idx", 0)))
        self.svd_motion_spin.setValue(int(s.value("svd_motion", 80)))
        self.rife_check.setChecked(s.value("rife_enabled", True, type=bool))
        self.chain_clips_check.setChecked(s.value("chain_clips", False, type=bool))
        self.crossfade_spin.setValue(float(s.value("crossfade_duration", 0.0)))
        self.slowmo_spin.setValue(float(s.value("slowmo_factor", 1.0)))
        self.aesthetic_override_edit.setText(s.value("aesthetic_override", ""))
        self.lighting_override_edit.setText(s.value("lighting_override", ""))
        saved_kling = s.value("kling_model", "kwaivgi/kling-v1.6-standard")
        # Migration: old cached slugs with "-image-to-video" suffix or v2.6 default
        _kling_migration = {
            "kwaivgi/kling-v1.6-pro-image-to-video":      "kwaivgi/kling-v1.6-pro",
            "kwaivgi/kling-v1.6-standard-image-to-video": "kwaivgi/kling-v1.6-standard",
            "kwaivgi/kling-v2-master-image-to-video":     "kwaivgi/kling-v2.1-master",
            "kwaivgi/kling-v2.5-master-image-to-video":   "kwaivgi/kling-v2.5-turbo-pro",
            "kwaivgi/kling-v2.5-turbo-pro-image-to-video": "kwaivgi/kling-v2.5-turbo-pro",
            "klingai/kling-v2-master-image-to-video":     "kwaivgi/kling-v2.1-master",
            "klingai/kling-v1-6-pro-image-to-video":      "kwaivgi/kling-v1.6-pro",
            "klingai/kling-v1.6-pro-image-to-video":      "kwaivgi/kling-v1.6-pro",
            # v2.6 was previously the default — downgrade to affordable v1.6-standard
            "kwaivgi/kling-v2.6":                         "kwaivgi/kling-v1.6-standard",
        }
        saved_kling = _kling_migration.get(saved_kling, saved_kling)
        for i in range(self.kling_model_combo.count()):
            if self.kling_model_combo.itemData(i) == saved_kling:
                self.kling_model_combo.setCurrentIndex(i)
                break
        saved_kling_t2v = s.value("kling_t2v_model", "kwaivgi/kling-v2.5-turbo-pro")
        # Migration: old cached values used wrong namespace/name — reset them
        if saved_kling_t2v in ("kwaivgi/kling-v2.5-master", "klingai/kling-v2.5-master",
                                "klingai/kling-v2.5-master-text-to-video"):
            saved_kling_t2v = "kwaivgi/kling-v2.5-turbo-pro"
        self.kling_t2v_model_edit.setText(saved_kling_t2v)
        self.wan_model_edit.setText(s.value("wan_model", ""))
        pipeline_idx = int(s.value("pipeline_mode_idx", 0))
        self.pipeline_combo.setCurrentIndex(pipeline_idx)
        self._on_pipeline_mode_changed(pipeline_idx)
        self._on_motion_mode_changed(motion_idx)
        # Effects
        fx_on = s.value("fx_enabled", False, type=bool)
        self.fx_enabled_check.setChecked(fx_on)
        self.fx_frequency_slider.setValue(int(s.value("fx_frequency_pct", 40)))
        from postprocessing.subtle_effects import AVAILABLE_EFFECTS
        enabled_set = set(s.value("fx_enabled_effects", ",".join(
            [e for e in AVAILABLE_EFFECTS if e in ("zoom_in","zoom_out","pan_lr","pan_rl")]
        )).split(","))
        for name, cb in self.fx_checks.items():
            cb.setChecked(name in enabled_set)
        self._on_fx_enabled_toggled(fx_on)
        # Budget
        budget_on = s.value("budget_enabled", False, type=bool)
        self.budget_enabled_check.setChecked(budget_on)
        self.budget_spin.setValue(float(s.value("generation_budget", 5.00)))
        self.cost_per_clip_spin.setValue(float(s.value("cost_per_clip", 0.100)))
        self.repeat_strategy_combo.setCurrentIndex(int(s.value("repeat_strategy_idx", 0)))
        self._on_budget_toggled(budget_on)
        # Partial generation
        partial_on = s.value("partial_gen_enabled", False, type=bool)
        self.partial_gen_check.setChecked(partial_on)
        self.partial_gen_spin.setValue(int(s.value("partial_gen_count", 10)))
        self.partial_gen_spin.setEnabled(partial_on)
        # LLM Prompt Enhancement
        enhance_on = s.value("enhance_enabled", False, type=bool)
        self.enhance_check.setChecked(enhance_on)
        self.enhance_api_key_edit.setText(s.value("enhance_api_key", ""))
        self.enhance_model_combo.setCurrentText(s.value("enhance_model", "gpt-4o-mini"))
        self.enhance_mode_combo.setCurrentIndex(int(s.value("enhance_mode_idx", 0)))
        self.enhance_base_url_edit.setText(s.value("enhance_base_url", ""))
        self.storyboard_check.setChecked(s.value("storyboard_enabled", False, type=bool))
        self._on_enhance_toggled(enhance_on)

    def save_settings(self):
        s = self._settings
        s.setValue("title",       self.title_edit.text())
        s.setValue("artist",      self.artist_edit.text())
        s.setValue("genre",       self.genre_edit.text())
        s.setValue("language",    self.lang_edit.text())
        s.setValue("singer_gender",      self.singer_gender_combo.currentIndex())
        s.setValue("you_gender",         self.you_gender_combo.currentIndex())
        s.setValue("singer_appearance",  self.singer_appearance_edit.text())
        s.setValue("you_appearance",     self.you_appearance_edit.text())
        s.setValue("lyrics_file", self.lyrics_edit.text())
        s.setValue("audio_file",  self.audio_edit.text())
        s.setValue("output_dir",  self.output_edit.text())
        s.setValue("saved_clips_dir", self.saved_clips_edit.text())
        s.setValue("backend_idx",      self.backend_combo.currentIndex())
        s.setValue("replicate_token",  self.replicate_token_edit.text())
        s.setValue("replicate_model",  self.replicate_model_combo.currentData())
        s.setValue("horde_key",        self.horde_key_edit.text())
        s.setValue("horde_model",      self.horde_model_combo.currentText())
        s.setValue("hf_token",         self.token_edit.text())
        s.setValue("model_name",       self.model_edit.text())
        s.setValue("width",       self.width_spin.value())
        s.setValue("height",      self.height_spin.value())
        s.setValue("fps",         self.fps_spin.value())
        s.setValue("steps",       self.steps_spin.value())
        s.setValue("guidance",    self.guidance_spin.value())
        s.setValue("seed",        self.seed_spin.value())
        s.setValue("clip_dur",    self.clip_dur_spin.value())
        s.setValue("use_llama",       self.llama_check.isChecked())
        s.setValue("llama_max",       self.llama_max_spin.value())
        s.setValue("llama_model",     self.llama_model_edit.text())
        s.setValue("fmt_idx",         self.fmt_combo.currentIndex())
        s.setValue("beat_sync",         self.beat_sync_check.isChecked())
        s.setValue("beats_per_image",   self.beats_per_image_spin.value())
        s.setValue("audio_start_offset", self.audio_offset_spin.value())
        s.setValue("instrumental_breaks", self.breaks_edit.text())
        s.setValue("motion_mode_idx",   self.motion_mode_combo.currentIndex())
        s.setValue("motion_style_idx",  self.motion_style_combo.currentIndex())
        s.setValue("svd_motion",        self.svd_motion_spin.value())
        s.setValue("rife_enabled",       self.rife_check.isChecked())
        s.setValue("chain_clips",        self.chain_clips_check.isChecked())
        s.setValue("crossfade_duration", self.crossfade_spin.value())
        s.setValue("slowmo_factor",      self.slowmo_spin.value())
        s.setValue("aesthetic_override", self.aesthetic_override_edit.text().strip())
        s.setValue("lighting_override",  self.lighting_override_edit.text().strip())
        s.setValue("kling_model",       self.kling_model_combo.currentData())
        s.setValue("kling_t2v_model",   self.kling_t2v_model_edit.text().strip())
        s.setValue("wan_model",         self.wan_model_edit.text().strip())
        s.setValue("pipeline_mode_idx", self.pipeline_combo.currentIndex())
        # Effects
        s.setValue("fx_enabled",         self.fx_enabled_check.isChecked())
        s.setValue("fx_frequency_pct",   self.fx_frequency_slider.value())
        enabled_fx = [name for name, cb in self.fx_checks.items() if cb.isChecked()]
        s.setValue("fx_enabled_effects", ",".join(enabled_fx))
        # Budget
        s.setValue("budget_enabled",     self.budget_enabled_check.isChecked())
        s.setValue("generation_budget",  self.budget_spin.value())
        s.setValue("cost_per_clip",      self.cost_per_clip_spin.value())
        s.setValue("repeat_strategy_idx", self.repeat_strategy_combo.currentIndex())
        # Partial generation
        s.setValue("partial_gen_enabled", self.partial_gen_check.isChecked())
        s.setValue("partial_gen_count",   self.partial_gen_spin.value())
        # LLM Prompt Enhancement
        s.setValue("enhance_enabled",    self.enhance_check.isChecked())
        s.setValue("enhance_api_key",    self.enhance_api_key_edit.text().strip())
        s.setValue("enhance_model",      self.enhance_model_combo.currentText().strip())
        s.setValue("enhance_mode_idx",   self.enhance_mode_combo.currentIndex())
        s.setValue("enhance_base_url",   self.enhance_base_url_edit.text().strip())
        s.setValue("storyboard_enabled", self.storyboard_check.isChecked())

    def get_config(self) -> dict:
        fmt_text = self.fmt_combo.currentText()
        if "timestamped" in fmt_text:
            input_format = "timestamped"
        elif "sectioned" in fmt_text:
            input_format = "sectioned"
        else:
            input_format = "auto"
        return {
            "title":             self.title_edit.text().strip(),
            "artist":            self.artist_edit.text().strip(),
            "genre":             self.genre_edit.text().strip(),
            "language":          self.lang_edit.text().strip(),
            "singer_gender":      ["", "female", "male", "non-binary"][self.singer_gender_combo.currentIndex()],
            "you_gender":         ["", "female", "male", "non-binary"][self.you_gender_combo.currentIndex()],
            "singer_appearance":  self.singer_appearance_edit.text().strip(),
            "you_appearance":     self.you_appearance_edit.text().strip(),
            "lyrics_file":       self.lyrics_edit.text().strip(),
            "audio_file":        self.audio_edit.text().strip() or None,
            "output_dir":        self.output_edit.text().strip(),
            "saved_clips_dir":   self.saved_clips_edit.text().strip() or None,
            "input_format":      input_format,
            "backend":           ["replicate", "horde", "hf"][self.backend_combo.currentIndex()],
            "replicate_token":   self.replicate_token_edit.text().strip(),
            "replicate_model":   self.replicate_model_combo.currentData() or "black-forest-labs/flux-dev",
            "horde_key":        self.horde_key_edit.text().strip(),
            "horde_model":      self.horde_model_combo.currentText(),
            "hf_token":         self.token_edit.text().strip(),
            "model_name":       self.model_edit.text().strip(),
            "width":             self.width_spin.value(),
            "height":            self.height_spin.value(),
            "fps":               self.fps_spin.value(),
            "steps":             self.steps_spin.value(),
            "guidance_scale":    self.guidance_spin.value(),
            "seed":              self.seed_spin.value(),
            "clip_duration":     self.clip_dur_spin.value(),
            "use_llama":         self.llama_check.isChecked(),
            "max_llama_refinements": self.llama_max_spin.value(),
            "llama_model":       self.llama_model_edit.text().strip(),
            "beat_sync":         self.beat_sync_check.isChecked(),
            "beats_per_image":   self.beats_per_image_spin.value(),
            "audio_start_offset": self.audio_offset_spin.value(),
            "instrumental_breaks": self.breaks_edit.text().strip(),
            "generation_pipeline": ["image_first", "direct_video"][
                                      self.pipeline_combo.currentIndex()],
            "kling_text_model":  self.kling_t2v_model_edit.text().strip()
                                     or "kwaivgi/kling-v2.5-turbo-pro",
            "motion_mode":       ["static", "ken_burns", "kling", "svd", "wan"][
                                     self.motion_mode_combo.currentIndex()],
            "wan_model":         self.wan_model_edit.text().strip(),
            "motion_style":      [
                                     "auto", "zoom_in", "zoom_out",
                                     "pan_right", "pan_left",
                                     "tilt_up", "tilt_down",
                                     "drift_right", "drift_left", "random",
                                 ][self.motion_style_combo.currentIndex()],
            "svd_motion_amount": self.svd_motion_spin.value(),
            "kling_model":       self.kling_model_combo.currentData()
                                     or "kwaivgi/kling-v1.6-standard",
            "rife_enabled":      self.rife_check.isChecked(),
            "chain_clips":       self.chain_clips_check.isChecked(),
            "crossfade_duration": self.crossfade_spin.value(),
            "slowmo_factor":     self.slowmo_spin.value(),
            "aesthetic_override": self.aesthetic_override_edit.text().strip() or None,
            "lighting_override":  self.lighting_override_edit.text().strip() or None,
            # Subtle effects
            "fx_enabled":         self.fx_enabled_check.isChecked(),
            "fx_frequency":       self.fx_frequency_slider.value() / 100.0,
            "fx_effects_list":    [n for n, cb in self.fx_checks.items() if cb.isChecked()],
            # Budget control
            "budget_enabled":     self.budget_enabled_check.isChecked(),
            "generation_budget":  self.budget_spin.value(),
            "cost_per_clip":      self.cost_per_clip_spin.value(),
            "repeat_strategy":    ["generate", "reuse", "shorter_slow"][
                                      self.repeat_strategy_combo.currentIndex()],
            # Partial generation
            "max_segments":       self.partial_gen_spin.value()
                                      if self.partial_gen_check.isChecked() else None,
            # LLM Prompt Enhancement
            "prompt_enhance_enabled":  self.enhance_check.isChecked(),
            "prompt_enhance_api_key":  self.enhance_api_key_edit.text().strip(),
            "prompt_enhance_model":    self.enhance_model_combo.currentText().strip() or "gpt-4o-mini",
            "prompt_enhance_mode":     ["master", "normal"][self.enhance_mode_combo.currentIndex()],
            "prompt_enhance_base_url": self.enhance_base_url_edit.text().strip() or None,
            "storyboard_enabled":      self.storyboard_check.isChecked(),
            # Style defaults (overridden by StyleEditorTab at export time)
            "brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "warmth": 0.0,
        }

    def validate(self) -> Optional[str]:
        cfg = self.get_config()
        if not cfg["lyrics_file"]:
            return "Lyrics file path is required."
        if not Path(cfg["lyrics_file"]).exists():
            return f"Lyrics file not found:\n{cfg['lyrics_file']}"
        if not cfg["output_dir"]:
            return "Output directory is required."
        if cfg["backend"] == "replicate" and not cfg["replicate_token"]:
            return "Replicate API token is required.\nGet yours at: replicate.com/account/api-tokens"
        if cfg.get("generation_pipeline") == "direct_video" and not cfg["replicate_token"]:
            return "A Replicate API token is required for Direct to Video generation."
        if cfg["backend"] == "hf" and not cfg["hf_token"]:
            return "Hugging Face API token is required when using the HF backend."
        if not cfg["title"]:
            return "Song title is required."
        if cfg["audio_file"] and not Path(cfg["audio_file"]).exists():
            return f"Audio file not found:\n{cfg['audio_file']}"
        return None


# Pipeline Tab

class PipelineTab(QWidget):
    run_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        # Stage indicators row
        stages_grp = QGroupBox("Pipeline Stages")
        stages_row = QHBoxLayout(stages_grp)
        stages_row.setSpacing(0)

        self._stage_indicators: dict[str, StageIndicator] = {}
        for i, (key, label) in enumerate(PIPELINE_STAGES):
            ind = StageIndicator(key, label)
            self._stage_indicators[key] = ind
            stages_row.addWidget(ind)
            if i < len(PIPELINE_STAGES) - 1:
                arrow = QLabel("›")
                arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
                arrow.setStyleSheet("color: #45475a; font-size: 20px;")
                arrow.setFixedWidth(18)
                stages_row.addWidget(arrow)
        stages_row.addStretch()
        layout.addWidget(stages_grp)

        # Progress bar
        prog_grp = QGroupBox("Progress")
        prog_layout = QVBoxLayout(prog_grp)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Ready")
        self.status_lbl = QLabel("Configure settings in the Setup tab, then click Run Pipeline.")
        self.status_lbl.setObjectName("hint")
        prog_layout.addWidget(self.progress_bar)
        prog_layout.addWidget(self.status_lbl)
        layout.addWidget(prog_grp)

        # Per-segment generation status table
        seg_grp = QGroupBox("Segment Generation Status")
        seg_layout = QVBoxLayout(seg_grp)
        self.seg_table = QTableWidget(0, 4)
        self.seg_table.setHorizontalHeaderLabels(["ID", "Dramatic Act", "Lyric", "Status"])
        self.seg_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.seg_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.seg_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.seg_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.seg_table.setAlternatingRowColors(True)
        self.seg_table.verticalHeader().setVisible(False)
        self.seg_table.setMaximumHeight(220)
        self.seg_table.setMinimumHeight(100)
        self._seg_id_to_row: dict = {}
        seg_layout.addWidget(self.seg_table)
        layout.addWidget(seg_grp)

        # Log output
        log_grp = QGroupBox("Log")
        log_layout = QVBoxLayout(log_grp)
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMinimumHeight(200)
        log_layout.addWidget(self.log_output)
        layout.addWidget(log_grp, 1)

        # Buttons
        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("▶  Run Pipeline")
        self.run_btn.setObjectName("run_btn")
        self.run_btn.clicked.connect(self.run_requested)

        self.cancel_btn = QPushButton("■  Cancel")
        self.cancel_btn.setObjectName("cancel_btn")
        self.cancel_btn.setEnabled(False)

        clear_btn = QPushButton("Clear Log")
        clear_btn.clicked.connect(self.log_output.clear)

        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch()
        btn_row.addWidget(clear_btn)
        layout.addLayout(btn_row)

    # Public API

    def set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def reset_stages(self):
        for ind in self._stage_indicators.values():
            ind.set_status("pending")
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Ready")

    def set_stage(self, key: str, status: str):
        if key in self._stage_indicators:
            self._stage_indicators[key].set_status(status)

    def set_progress(self, current: int, total: int):
        if total > 0:
            pct = int(current / total * 100)
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"Generating: {current}/{total}")

    def append_log(self, msg: str):
        self.log_output.appendPlainText(msg)
        self.log_output.moveCursor(QTextCursor.MoveOperation.End)

    def set_status(self, msg: str):
        self.status_lbl.setText(msg)

    def setup_segment_table(self, segments, analyses=None):
        """Populate the segment status table when segments become available."""
        self.seg_table.setRowCount(0)
        self._seg_id_to_row.clear()

        act_labels = {
            "beginning":  "① Beginning",
            "rising":     "② Rising",
            "climax":     "③ Climax",
            "resolution": "④ Resolution",
        }

        for i, seg in enumerate(segments):
            self.seg_table.insertRow(i)
            self._seg_id_to_row[seg.segment_id] = i

            id_item = QTableWidgetItem(seg.segment_id)
            self.seg_table.setItem(i, 0, id_item)

            # Dramatic act (if analyses already available)
            act_text = "—"
            if analyses and i < len(analyses):
                act_val = getattr(analyses[i].dramatic_act, "value", "")
                act_text = act_labels.get(act_val, act_val.title())
            act_item = QTableWidgetItem(act_text)
            act_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.seg_table.setItem(i, 1, act_item)

            lyric_snippet = seg.text[:55] + ("…" if len(seg.text) > 55 else "")
            lyric_item = QTableWidgetItem(lyric_snippet)
            self.seg_table.setItem(i, 2, lyric_item)

            status_item = QTableWidgetItem("⏳ pending")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(QColor("#6c7086"))
            self.seg_table.setItem(i, 3, status_item)

    def update_segment_status(self, segment_id: str, status: str):
        """Update a single row's status cell with colour coding."""
        row = self._seg_id_to_row.get(segment_id)
        if row is None:
            return

        _STATUS_MAP = {
            "pending":    ("⏳ pending",    "#6c7086"),
            "generating": ("⚙ generating…", "#fab387"),
            "done":       ("✓ done",        "#a6e3a1"),
            "reused":     ("↩ reused",      "#89dceb"),
            "failed":     ("✗ failed",      "#f38ba8"),
        }
        label, colour = _STATUS_MAP.get(status, (status, "#cdd6f4"))
        item = self.seg_table.item(row, 3)
        if item:
            item.setText(label)
            item.setForeground(QColor(colour))
        # Scroll to keep the current segment visible
        self.seg_table.scrollToItem(
            self.seg_table.item(row, 0),
            QAbstractItemView.ScrollHint.EnsureVisible,
        )


# Segments & Prompts Tab

class SegmentsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._packages = []
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self.placeholder = QLabel(
            "Run the pipeline to populate this view.\n"
            "Each lyric segment's analysis and generated prompt will appear here."
        )
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setObjectName("hint")

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Lyric Text", "Section", "Emotion", "Themes", "Abstract", "Status"]
        )
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.currentItemChanged.connect(lambda cur, _: self._on_row_changed(self.table.row(cur) if cur else -1))

        splitter.addWidget(self.table)

        # Detail panel
        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)

        detail_grp = QGroupBox("Segment Detail — Final Prompt")
        dg_layout = QVBoxLayout(detail_grp)

        self.detail_id = QLabel("—")
        self.detail_id.setObjectName("header")
        dg_layout.addWidget(self.detail_id)

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setReadOnly(True)
        self.prompt_edit.setMaximumHeight(130)
        dg_layout.addWidget(self.prompt_edit)

        layers_row = QHBoxLayout()
        for attr, title in [("song_lbl", "Song Level"), ("sec_lbl", "Section Level"), ("line_lbl", "Line Level")]:
            grp = QGroupBox(title)
            gl = QVBoxLayout(grp)
            lbl = QTextEdit()
            lbl.setReadOnly(True)
            lbl.setMaximumHeight(80)
            gl.addWidget(lbl)
            setattr(self, attr, lbl)
            layers_row.addWidget(grp)

        dg_layout.addLayout(layers_row)
        detail_layout.addWidget(detail_grp)
        splitter.addWidget(detail)

        splitter.setSizes([350, 300])
        layout.addWidget(self.placeholder)
        layout.addWidget(splitter, 1)
        splitter.setVisible(False)
        self._splitter = splitter

    def populate(self, segments, analyses, packages):
        self._packages = packages
        self.table.setRowCount(0)
        self.placeholder.setVisible(False)
        self._splitter.setVisible(True)

        for i, (seg, ana, pkg) in enumerate(zip(segments, analyses, packages)):
            self.table.insertRow(i)
            items = [
                seg.segment_id,
                seg.text[:80] + ("…" if len(seg.text) > 80 else ""),
                seg.section_type.value,
                ana.emotion.primary_emotion,
                ", ".join(ana.themes[:3]),
                f"{ana.literal_vs_abstract:.2f}",
                "✓ image" if self._image_exists(seg.segment_id) else "pending",
            ]
            for col, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if col == 6 and text.startswith("✓"):
                    item.setForeground(QColor("#a6e3a1"))
                self.table.setItem(i, col, item)

        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(1, 250)
        self.table.setColumnWidth(4, 180)

    def refresh_status(self, image_dir: str):
        """Refresh the 'Status' column for already-populated rows."""
        for row in range(self.table.rowCount()):
            seg_id = self.table.item(row, 0).text()
            if (Path(image_dir) / f"{seg_id}.png").exists():
                item = QTableWidgetItem("✓ image")
                item.setForeground(QColor("#a6e3a1"))
            else:
                item = QTableWidgetItem("pending")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.table.setItem(row, 6, item)

    def _on_row_changed(self, row: int):
        if row < 0 or row >= len(self._packages):
            return
        pkg = self._packages[row]
        self.detail_id.setText(f"Segment: {pkg.segment_id}")
        self.prompt_edit.setPlainText(pkg.final_prompt)
        self.song_lbl.setPlainText(pkg.song_level.summary)
        self.sec_lbl.setPlainText(pkg.section_level.summary)
        self.line_lbl.setPlainText(pkg.line_level.summary)

    @staticmethod
    def _image_exists(seg_id: str) -> bool:
        return False  # updated by refresh_status()


# Prompt Review Tab

class PromptReviewTab(QWidget):
    """
    Lets the user inspect and edit every condensed prompt before generation.

    Workflow:
      1. Fill in Setup tab as normal.
      2. Switch to this tab and click "Build Prompts".
      3. The pipeline runs analysis + prompt condensing (no image generation).
      4. Each prompt appears in an editable table — click any cell in the
         "Prompt" column to edit it directly.
      5. Click "Generate with These Prompts" (or use the Pipeline tab Run button)
         to run generation using the (possibly edited) prompts.

    The table has a "Reset" button per row (right-click context menu) to
    restore the original auto-generated prompt.
    """

    breaks_detected = pyqtSignal(str)   # bubbles up auto-detected break string

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list = []          # list[dict] from PromptBuildWorker
        self._worker: Optional[PromptBuildWorker] = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        # Header
        hdr = QLabel("Prompt Review")
        hdr.setObjectName("header")
        layout.addWidget(hdr)

        self.mode_hint = QLabel()
        self.mode_hint.setObjectName("hint")
        self.mode_hint.setWordWrap(True)
        self._set_mode_hint(direct_video=False)
        layout.addWidget(self.mode_hint)

        # Toolbar
        toolbar = QHBoxLayout()
        self.build_btn = QPushButton("⚙  Build Prompts")
        self.build_btn.setFixedWidth(180)
        self.build_btn.clicked.connect(self._build_prompts)

        self.status_lbl = QLabel("No prompts built yet.")
        self.status_lbl.setObjectName("hint")

        toolbar.addWidget(self.build_btn)
        toolbar.addWidget(self.status_lbl)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        # Log output (collapsible)
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(80)
        self.log_output.setPlaceholderText("Build log appears here…")
        layout.addWidget(self.log_output)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["Segment", "Section", "Lyric", "Prompt (editable)", "Clip"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.table.setWordWrap(True)
        self.table.setStyleSheet(
            "QTableWidget { alternate-background-color: #24273a; }"
        )
        layout.addWidget(self.table, 1)

        # Bottom hint
        gen_hint = QLabel(
            "After editing, click  ▶ Run Pipeline  in the Pipeline tab — "
            "it will use these prompts and skip re-analysis."
        )
        gen_hint.setObjectName("hint")
        layout.addWidget(gen_hint)

    # Build

    def _set_mode_hint(self, direct_video: bool):
        if direct_video:
            self.mode_hint.setText(
                "Direct to Video mode — prompts below will be sent directly to Kling "
                "to generate video clips. They include action verbs and a motion cue. "
                "Edit any cell to change what Kling generates.\n"
                "Right-click a row to reset to the auto-generated version."
            )
        else:
            self.mode_hint.setText(
                "Image \u2192 Video mode — prompts below will be sent to FLUX/SDXL for "
                "still-image generation. Edit any cell before running the pipeline.\n"
                "Right-click a row to reset to the auto-generated version."
            )

    def build_prompts(self, config: dict):
        """Called by MainWindow with the current config to start building."""
        self.log_output.clear()
        self.status_lbl.setText("Building prompts…")
        self.build_btn.setEnabled(False)
        self.table.setRowCount(0)
        self._rows = []

        is_direct = config.get("generation_pipeline") == "direct_video"
        self._set_mode_hint(direct_video=is_direct)

        self._worker = PromptBuildWorker(config)
        self._worker.log.connect(self.log_output.appendPlainText)
        self._worker.prompts_ready.connect(self._on_prompts_ready)
        self._worker.failed.connect(self._on_build_failed)
        self._worker.finished.connect(lambda: self.build_btn.setEnabled(True))
        self._worker.breaks_detected.connect(self.breaks_detected)
        self._worker.start()

    def _build_prompts(self):
        """Button clicked — ask parent window to trigger a build."""
        # Bubble up to MainWindow which has access to the config
        window = self.window()
        if hasattr(window, "_build_prompts_for_review"):
            window._build_prompts_for_review()

    def _on_prompts_ready(self, rows: list):
        self._rows = rows
        self._populate_table(rows)
        self.status_lbl.setText(
            f"{len(rows)} prompts built.  Edit the Prompt column, then run the pipeline."
        )

    def _on_build_failed(self, error: str):
        self.status_lbl.setText(f"Build failed: {error}")
        self.log_output.appendPlainText(f"[ERROR] {error}")

    # Table

    # Strategy index ↔ key mapping (must match QComboBox order in _populate_table)
    _STRATEGY_KEYS  = ["reuse", "shorter_slow", "generate"]
    _STRATEGY_LABELS = ["Reuse ↺", "Shorter + slow ⏱", "New clip"]

    def _populate_table(self, rows: list):
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            first_id  = row.get("repeat_first_id")   # None → first occurrence
            is_repeat = first_id is not None

            seg_item = QTableWidgetItem(row["segment_id"])
            seg_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

            sec_item = QTableWidgetItem(row["section_label"])
            sec_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

            lyric_item = QTableWidgetItem(row["lyric_text"])
            lyric_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            lyric_item.setForeground(QColor("#a6adc8"))

            prompt_item = QTableWidgetItem(row["condensed_prompt"])
            prompt_item.setData(Qt.ItemDataRole.UserRole, row["condensed_prompt"])

            self.table.setItem(r, 0, seg_item)
            self.table.setItem(r, 1, sec_item)
            self.table.setItem(r, 2, lyric_item)
            self.table.setItem(r, 3, prompt_item)

            # Column 4: Clip strategy
            if is_repeat:
                combo = QComboBox()
                combo.addItems(self._STRATEGY_LABELS)
                combo.setToolTip(
                    f"This lyric repeats {first_id}.\n"
                    "Reuse ↺         — copy clip from first occurrence (free)\n"
                    "Shorter + slow ⏱ — generate at half duration, stretch to fit\n"
                    "New clip        — always generate a fresh clip (full cost)"
                )
                default = row.get("default_clip_strategy", "reuse")
                idx = self._STRATEGY_KEYS.index(default) if default in self._STRATEGY_KEYS else 0
                combo.setCurrentIndex(idx)
                self.table.setCellWidget(r, 4, combo)
                # Dim the row slightly to visually distinguish repeats
                for col in range(4):
                    item = self.table.item(r, col)
                    if item:
                        item.setForeground(QColor("#7f849c"))
            else:
                gen_item = QTableWidgetItem("Generate")
                gen_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                gen_item.setForeground(QColor("#a6e3a1"))
                self.table.setItem(r, 4, gen_item)

            self.table.setRowHeight(r, 56)

        self.table.resizeRowsToContents()

    def _context_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        reset_act = menu.addAction("Reset to auto-generated prompt")
        action = menu.exec(self.table.viewport().mapToGlobal(pos))
        if action == reset_act:
            original = self.table.item(row, 3).data(Qt.ItemDataRole.UserRole)
            self.table.item(row, 3).setText(original)

    # Data access

    def has_prompts(self) -> bool:
        return len(self._rows) > 0

    def get_rows_with_edits(self) -> list:
        """
        Return the row dicts with ``edited_prompt`` and ``clip_strategy`` keys added.

        ``edited_prompt``  — user's manual edit, or the original condensed prompt.
        ``clip_strategy``  — one of "generate" | "reuse" | "shorter_slow", read
                             from the strategy combo (column 4) for repeated rows,
                             or "generate" for first-occurrence rows.
        """
        result = []
        for i, row in enumerate(self._rows):
            item = self.table.item(i, 3)
            edited = item.text().strip() if item else row["condensed_prompt"]

            widget = self.table.cellWidget(i, 4)
            if isinstance(widget, QComboBox):
                idx = widget.currentIndex()
                strategy = self._STRATEGY_KEYS[idx] if 0 <= idx < len(self._STRATEGY_KEYS) else "generate"
            else:
                strategy = "generate"

            result.append({**row, "edited_prompt": edited, "clip_strategy": strategy})
        return result


# Style Editor Tab

class StyleEditorTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._preview_path: Optional[str] = None
        self._preview_timer = QTimer()
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._update_preview)
        self._setup_ui()

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(16, 16, 16, 16)

        # Left: Controls
        left = QWidget()
        left.setFixedWidth(320)
        left_layout = QVBoxLayout(left)
        left_layout.setSpacing(12)
        left_layout.setContentsMargins(0, 0, 0, 0)

        style_grp = QGroupBox("Style Controls")
        style_grid = QGridLayout(style_grp)
        style_grid.setSpacing(10)

        # (name, min×100, max×100, default×100, display_divisor)
        params = [
            ("brightness", "Brightness",  50, 200, 100),
            ("contrast",   "Contrast",    50, 200, 100),
            ("saturation", "Saturation",  50, 200, 100),
            ("warmth",     "Warmth",    -100, 100,   0),
        ]
        self._sliders: dict[str, QSlider] = {}
        self._val_labels: dict[str, QLabel] = {}

        for row, (key, lbl_text, mn, mx, default) in enumerate(params):
            lbl = QLabel(lbl_text)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(mn, mx)
            slider.setValue(default)
            val_lbl = QLabel(self._fmt(key, default))
            val_lbl.setMinimumWidth(40)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            slider.valueChanged.connect(
                lambda v, k=key, vl=val_lbl: self._on_slider(k, v, vl)
            )

            style_grid.addWidget(lbl,     row, 0)
            style_grid.addWidget(slider,  row, 1)
            style_grid.addWidget(val_lbl, row, 2)
            self._sliders[key] = slider
            self._val_labels[key] = val_lbl

        style_grid.setColumnStretch(1, 1)
        left_layout.addWidget(style_grp)

        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset)
        left_layout.addWidget(reset_btn)

        # Export section
        export_grp = QGroupBox("Export Video")
        export_layout = QVBoxLayout(export_grp)
        export_layout.setSpacing(8)

        self.export_btn = QPushButton("▶  Export Video")
        self.export_btn.setObjectName("export_btn")
        self.export_btn.setEnabled(False)
        export_layout.addWidget(self.export_btn)

        self.export_log = QPlainTextEdit()
        self.export_log.setReadOnly(True)
        self.export_log.setMaximumHeight(110)
        self.export_log.setPlaceholderText("Export log will appear here...")
        export_layout.addWidget(self.export_log)

        self.open_video_btn = QPushButton("🎬  Open Video")
        self.open_video_btn.setObjectName("open_btn")
        self.open_video_btn.setEnabled(False)
        export_layout.addWidget(self.open_video_btn)

        left_layout.addWidget(export_grp)
        left_layout.addStretch()

        # Right: Preview
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setSpacing(8)
        right_layout.setContentsMargins(0, 0, 0, 0)

        preview_hdr = QLabel("Preview")
        preview_hdr.setObjectName("header")
        right_layout.addWidget(preview_hdr)

        self.preview_lbl = QLabel("No images generated yet.\nRun the pipeline first.")
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setMinimumSize(512, 288)
        self.preview_lbl.setStyleSheet(
            "border: 1px solid #313244; border-radius: 4px; color: #6c7086;"
        )
        right_layout.addWidget(self.preview_lbl, 1)

        self.preview_hint = QLabel("Adjust sliders to see a live-updated preview.")
        self.preview_hint.setObjectName("hint")
        self.preview_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.preview_hint)

        layout.addWidget(left)
        layout.addWidget(right, 1)

    @staticmethod
    def _fmt(key: str, raw: int) -> str:
        val = raw / 100
        return f"{val:+.2f}" if key == "warmth" else f"{val:.2f}"

    def _on_slider(self, key: str, value: int, val_lbl: QLabel):
        val_lbl.setText(self._fmt(key, value))
        self._preview_timer.start(350)

    def _reset(self):
        for key, default in [("brightness", 100), ("contrast", 100), ("saturation", 100), ("warmth", 0)]:
            self._sliders[key].setValue(default)

    def get_style_config(self) -> StyleEditConfig:
        return StyleEditConfig(
            brightness=self._sliders["brightness"].value() / 100,
            contrast=self._sliders["contrast"].value() / 100,
            saturation=self._sliders["saturation"].value() / 100,
            warmth=self._sliders["warmth"].value() / 100,
        )

    def set_preview_image(self, path: str):
        self._preview_path = path
        self._update_preview()

    def _update_preview(self):
        if not self._preview_path or not Path(self._preview_path).exists():
            return
        try:
            from PIL import Image
            style = self.get_style_config()
            img = Image.open(self._preview_path).convert("RGB")
            # Scale down for fast preview rendering
            img.thumbnail((512, 288), Image.Resampling.LANCZOS)
            img = apply_style_edits(img, style)

            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            img.save(tmp.name)
            tmp.close()

            pixmap = QPixmap(tmp.name)
            os.unlink(tmp.name)

            scaled = pixmap.scaled(
                self.preview_lbl.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_lbl.setPixmap(scaled)
            self.preview_hint.setText(
                f"Preview: {Path(self._preview_path).name}  "
                f"(brightness={style.brightness:.2f}, contrast={style.contrast:.2f}, "
                f"sat={style.saturation:.2f}, warmth={style.warmth:+.2f})"
            )
        except Exception as exc:
            self.preview_hint.setText(f"Preview error: {exc}")

    def append_export_log(self, msg: str):
        self.export_log.appendPlainText(msg)
        self.export_log.moveCursor(QTextCursor.MoveOperation.End)

    def set_export_enabled(self, enabled: bool):
        self.export_btn.setEnabled(enabled)

    def set_open_enabled(self, enabled: bool, path: str = ""):
        self.open_video_btn.setEnabled(enabled)
        if path:
            self.open_video_btn.setToolTip(path)


# Output Tab

class OutputTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_dir: Optional[str] = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        # Header row
        hdr_row = QHBoxLayout()
        self.img_count_lbl = QLabel("Generated Images")
        self.img_count_lbl.setObjectName("header")
        refresh_btn = QPushButton("↻  Refresh")
        refresh_btn.setFixedWidth(100)
        refresh_btn.clicked.connect(self.refresh)
        hdr_row.addWidget(self.img_count_lbl)
        hdr_row.addStretch()
        hdr_row.addWidget(refresh_btn)
        layout.addLayout(hdr_row)

        # Image grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_widget = QWidget()
        self._grid_layout = QGridLayout(self._grid_widget)
        self._grid_layout.setSpacing(8)
        self.scroll.setWidget(self._grid_widget)
        layout.addWidget(self.scroll, 1)

        # Video info
        video_grp = QGroupBox("Video Output")
        video_layout = QHBoxLayout(video_grp)

        info_col = QWidget()
        info_layout = QFormLayout(info_col)
        self.clips_lbl    = QLabel("—")
        self.duration_lbl = QLabel("—")
        self.audio_lbl    = QLabel("—")
        self.path_lbl     = QLineEdit(); self.path_lbl.setReadOnly(True); self.path_lbl.setPlaceholderText("No video exported yet")
        info_layout.addRow("Clips:",    self.clips_lbl)
        info_layout.addRow("Duration:", self.duration_lbl)
        info_layout.addRow("Audio:",    self.audio_lbl)
        info_layout.addRow("Path:",     self.path_lbl)

        self.open_btn = QPushButton("🎬  Open Video in Player")
        self.open_btn.setObjectName("open_btn")
        self.open_btn.setEnabled(False)
        self.open_btn.setFixedWidth(220)

        video_layout.addWidget(info_col, 1)
        video_layout.addWidget(self.open_btn)
        layout.addWidget(video_grp)

    def refresh(self):
        if self._image_dir:
            self.populate_images(self._image_dir)

    def populate_images(self, image_dir: str):
        self._image_dir = image_dir

        # Clear existing grid
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        images = sorted(Path(image_dir).glob("*.png"))
        self.img_count_lbl.setText(f"Generated Images  ({len(images)} found)")

        cols = 5
        for idx, img_path in enumerate(images):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setSpacing(3)
            cell_layout.setContentsMargins(4, 4, 4, 4)

            thumb_lbl = QLabel()
            thumb_lbl.setFixedSize(160, 90)
            thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb_lbl.setStyleSheet("border: 1px solid #45475a; border-radius: 3px; background: #181825;")

            pixmap = QPixmap(str(img_path))
            if not pixmap.isNull():
                scaled = pixmap.scaled(
                    160, 90,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                thumb_lbl.setPixmap(scaled)
            else:
                thumb_lbl.setText("?")

            name_lbl = QLabel(img_path.stem)
            name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name_lbl.setObjectName("hint")

            cell_layout.addWidget(thumb_lbl)
            cell_layout.addWidget(name_lbl)

            self._grid_layout.addWidget(cell, idx // cols, idx % cols)

        # Fill last row with spacers
        if images:
            remaining = cols - (len(images) % cols)
            if remaining < cols:
                last_row = (len(images) - 1) // cols
                for i in range(remaining):
                    self._grid_layout.addWidget(
                        QWidget(), last_row, (len(images) % cols) + i
                    )

    def set_video_info(self, info: dict):
        self.clips_lbl.setText(str(info.get("num_clips", "—")))
        duration = info.get("duration", 0)
        minutes = int(duration // 60)
        secs = duration % 60
        self.duration_lbl.setText(f"{minutes}m {secs:.1f}s")
        self.audio_lbl.setText("Yes" if info.get("audio") else "No")
        path = info.get("output_path", "")
        self.path_lbl.setText(path)
        self.open_btn.setEnabled(bool(path) and Path(path).exists())
        self.open_btn.clicked.connect(lambda: self._open_file(path))

    @staticmethod
    def _open_file(path: str):
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.call(["open", path])
        else:
            subprocess.call(["xdg-open", path])


# Main Window

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")
        self.setMinimumSize(1100, 750)
        self.resize(1280, 820)

        # Pipeline state
        self._segments   = []
        self._analyses   = []
        self._packages   = []
        self._worker: Optional[PipelineWorker]     = None
        self._export_worker: Optional[VideoExportWorker] = None
        self._last_output_dir: Optional[str]        = None
        self._last_video_path: Optional[str]        = None
        self._last_beat_durations: Optional[List[float]] = None
        self._last_svd_clip_paths: Optional[dict]   = None

        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.tabs = QTabWidget()
        self.setup_tab         = SetupTab()
        self.prompt_review_tab = PromptReviewTab()
        self.pipeline_tab      = PipelineTab()
        self.segments_tab      = SegmentsTab()
        self.style_tab         = StyleEditorTab()
        self.output_tab        = OutputTab()

        self.tabs.addTab(self.setup_tab,         "⚙  Setup")
        self.tabs.addTab(self.prompt_review_tab, "✏  Prompts")
        self.tabs.addTab(self.pipeline_tab,      "▶  Pipeline")
        self.tabs.addTab(self.segments_tab,      "📄  Segments")
        self.tabs.addTab(self.style_tab,         "🎨  Style Editor")
        self.tabs.addTab(self.output_tab,        "🎬  Output")

        root.addWidget(self.tabs)

        # Status bar
        self.statusBar().showMessage("Ready")
        self.statusBar().setStyleSheet(
            "QStatusBar { background: #181825; color: #6c7086; border-top: 1px solid #313244; }"
        )

    def _connect_signals(self):
        self.pipeline_tab.run_requested.connect(self._run_pipeline)
        self.pipeline_tab.cancel_btn.clicked.connect(self._cancel_pipeline)
        self.style_tab.export_btn.clicked.connect(self._export_video)
        self.style_tab.open_video_btn.clicked.connect(
            lambda: self.output_tab._open_file(self._last_video_path or "")
        )
        self.prompt_review_tab.breaks_detected.connect(self.setup_tab.breaks_edit.setText)

    # Pipeline orchestration

    def _build_prompts_for_review(self):
        """Triggered by the Build Prompts button in the Prompt Review tab."""
        err = self.setup_tab.validate()
        if err:
            QMessageBox.warning(self, "Validation Error", err)
            return
        self.setup_tab.save_settings()
        cfg = self.setup_tab.get_config()
        self.tabs.setCurrentWidget(self.prompt_review_tab)
        self.prompt_review_tab.build_prompts(cfg)

    def _run_pipeline(self):
        err = self.setup_tab.validate()
        if err:
            QMessageBox.warning(self, "Validation Error", err)
            return

        self.setup_tab.save_settings()
        cfg = self.setup_tab.get_config()

        # Inject current style settings from style editor
        style = self.style_tab.get_style_config()
        cfg.update({
            "brightness": style.brightness,
            "contrast":   style.contrast,
            "saturation": style.saturation,
            "warmth":     style.warmth,
        })

        # Use pre-built/edited prompts if the user went through the review tab
        prebuilt = None
        if self.prompt_review_tab.has_prompts():
            prebuilt = self.prompt_review_tab.get_rows_with_edits()
            self.pipeline_tab.append_log(
                f"Using {len(prebuilt)} prompts from Prompt Review tab "
                f"(skipping re-analysis)."
            )

        self.pipeline_tab.reset_stages()
        self.pipeline_tab.set_running(True)
        self.pipeline_tab.append_log("=" * 60)
        self.pipeline_tab.append_log(f"Pipeline started for: {cfg['title']}")
        self.tabs.setCurrentWidget(self.pipeline_tab)

        self._worker = PipelineWorker(cfg, prebuilt_data=prebuilt, parent=self)
        self._worker.stage_started.connect(self._on_stage_started)
        self._worker.stage_done.connect(self._on_stage_done)
        self._worker.stage_failed.connect(self._on_stage_failed)
        self._worker.log.connect(self.pipeline_tab.append_log)
        self._worker.progress.connect(self.pipeline_tab.set_progress)
        self._worker.segment_status_update.connect(self.pipeline_tab.update_segment_status)
        self._worker.segments_ready.connect(self._on_segments_ready)
        self._worker.analyses_ready.connect(self._on_analyses_ready)
        self._worker.prompts_ready.connect(self._on_prompts_ready)
        self._worker.finished_ok.connect(self._on_pipeline_done)
        self._worker.finished.connect(lambda: self.pipeline_tab.set_running(False))
        self._worker.start()
        self.statusBar().showMessage("Pipeline running…")

    def _cancel_pipeline(self):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.pipeline_tab.append_log("[!] Cancellation requested — stopping after current step.")
            self.statusBar().showMessage("Cancelling…")

    def _on_stage_started(self, key: str):
        self.pipeline_tab.set_stage(key, "running")
        label = dict(PIPELINE_STAGES).get(key, key)
        self.pipeline_tab.set_status(f"Running: {label}…")
        self.statusBar().showMessage(f"Stage: {label}")

    def _on_stage_done(self, key: str):
        self.pipeline_tab.set_stage(key, "done")

    def _on_stage_failed(self, key: str, error: str):
        self.pipeline_tab.set_stage(key, "failed")
        self.pipeline_tab.append_log(f"[ERROR] {key}: {error}")
        self.pipeline_tab.set_status(f"Failed at stage: {key}")
        self.statusBar().showMessage(f"Error in {key}")
        QMessageBox.critical(
            self, "Pipeline Error",
            f"The pipeline failed at stage: {key}\n\n{error}"
        )

    def _on_segments_ready(self, segments):
        self._segments = segments
        # Populate the segment status table with basic info; acts filled when analyses arrive
        self.pipeline_tab.setup_segment_table(segments, analyses=self._analyses or [])

    def _on_analyses_ready(self, analyses):
        self._analyses = analyses
        # Refresh table with dramatic act info now that analyses are available
        if self._segments:
            self.pipeline_tab.setup_segment_table(self._segments, analyses=analyses)

    def _on_prompts_ready(self, packages):
        self._packages = packages
        if self._segments and self._analyses:
            self.segments_tab.populate(self._segments, self._analyses, self._packages)

    def _on_pipeline_done(self, info: dict):
        self._last_output_dir     = info["image_dir"]
        self._last_video_path     = info["output_path"]
        self._last_beat_durations = info.get("beat_durations")   # None when beat sync off
        self._last_svd_clip_paths = info.get("svd_clip_paths")   # None unless SVD mode

        self.pipeline_tab.set_status("Pipeline complete!")
        self.pipeline_tab.progress_bar.setValue(100)
        self.pipeline_tab.progress_bar.setFormat("Complete")
        self.pipeline_tab.append_log("=" * 60)
        self.pipeline_tab.append_log("Pipeline finished successfully.")
        self.statusBar().showMessage("Pipeline complete")

        # Update output tab
        self.output_tab.populate_images(info["image_dir"])
        self.output_tab.set_video_info(info)

        # Update style editor preview with first generated image
        images = sorted(Path(info["image_dir"]).glob("*.png"))
        if images:
            self.style_tab.set_preview_image(str(images[0]))
        self.style_tab.set_export_enabled(True)
        self.style_tab.set_open_enabled(True, info["output_path"])

        # Refresh segments status
        self.segments_tab.refresh_status(info["image_dir"])

        # Switch to output tab
        QTimer.singleShot(800, lambda: self.tabs.setCurrentWidget(self.output_tab))

    # Video export (Style Editor)

    def _export_video(self):
        if not self._segments:
            # Try re-segmenting from file
            cfg = self.setup_tab.get_config()
            if not cfg["lyrics_file"] or not Path(cfg["lyrics_file"]).exists():
                QMessageBox.warning(self, "Export Error", "No segments loaded. Run the pipeline first or select a lyrics file.")
                return
            self._segments = segment_lyrics_file(
                Path(cfg["lyrics_file"]),
                input_format=cfg["input_format"],
            )

        cfg = self.setup_tab.get_config()
        image_dir = self._last_output_dir or str(Path(cfg["output_dir"]) / "images")
        output_path = str(Path(cfg["output_dir"]) / "video" / "final_video.mp4")
        audio_path  = cfg.get("audio_file") or None

        style = self.style_tab.get_style_config()

        self.style_tab.set_export_enabled(False)
        self.style_tab.export_log.clear()
        self.style_tab.append_export_log(f"[{datetime.now().strftime('%H:%M:%S')}] Starting export…")

        self._export_worker = VideoExportWorker(
            segments=self._segments,
            image_dir=image_dir,
            output_path=output_path,
            audio_path=audio_path if audio_path else None,
            style_config=style,
            fps=cfg["fps"],
            beat_durations=self._last_beat_durations,
            motion_mode=cfg.get("motion_mode", "static"),
            motion_style=cfg.get("motion_style", "auto"),
            analyses=self._analyses if self._analyses else None,
            svd_clip_paths=self._last_svd_clip_paths,
            audio_start_offset=cfg.get("audio_start_offset", 0.0),
            parent=self,
        )
        self._export_worker.log.connect(self.style_tab.append_export_log)
        self._export_worker.finished_ok.connect(self._on_export_done)
        self._export_worker.failed.connect(self._on_export_failed)
        self._export_worker.finished.connect(
            lambda: self.style_tab.set_export_enabled(True)
        )
        self._export_worker.start()
        self.statusBar().showMessage("Exporting video…")

    def _on_export_done(self, info: dict):
        self._last_video_path = info["output_path"]
        self.output_tab.set_video_info(info)
        self.style_tab.set_open_enabled(True, info["output_path"])
        self.statusBar().showMessage("Export complete")

    def _on_export_failed(self, error: str):
        self.style_tab.append_export_log(f"[ERROR] {error}")
        self.statusBar().showMessage("Export failed")
        QMessageBox.critical(self, "Export Error", f"Video export failed:\n\n{error}")

    def closeEvent(self, event):
        self.setup_tab.save_settings()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        if self._export_worker and self._export_worker.isRunning():
            self._export_worker.wait(3000)
        event.accept()


# Entry point

def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLESHEET)

    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
