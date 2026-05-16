from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from moviepy import AudioFileClip, CompositeVideoClip, ImageClip, concatenate_videoclips
from moviepy.video.fx import CrossFadeIn

from core.schemas import LyricSegment
from postprocessing.style_editor import StyleEditConfig, apply_style_edits


def _crossfade_concat(clips: list, crossfade_dur: float):
    """
    Concatenate clips with a cross-dissolve (overlap-fade) transition.

    Each clip overlaps its neighbour by ``crossfade_dur`` seconds.  The
    overlapping frames are blended linearly so the outgoing clip fades out
    while the incoming clip fades in — no flash-to-black.

    ``crossfade_dur`` is clamped to at most 40 % of the shortest clip so we
    never try to cross-fade longer than the clip itself.
    """
    if not clips:
        return None
    if len(clips) == 1 or crossfade_dur <= 0:
        return concatenate_videoclips(clips, method="compose")

    # Safety clamp
    min_dur = min(c.duration for c in clips)
    xd = min(crossfade_dur, min_dur * 0.4)

    # Place each clip so it starts xd seconds before the previous one ends
    starts = [0.0]
    for clip in clips[:-1]:
        starts.append(starts[-1] + clip.duration - xd)

    placed = [clips[0].with_start(0.0)]
    for i in range(1, len(clips)):
        placed.append(
            clips[i]
            .with_start(starts[i])
            .with_effects([CrossFadeIn(xd)])
        )

    total_dur = starts[-1] + clips[-1].duration
    return CompositeVideoClip(placed, size=clips[0].size).with_duration(total_dur)


@dataclass
class VideoAssemblyResult:
    output_path: str
    num_clips: int
    total_duration: float
    audio_attached: bool


def build_segment_image_path(image_dir: str | Path, segment_id: str) -> Path:
    return Path(image_dir) / f"{segment_id}.png"


def prepare_styled_image(
    input_path: str | Path,
    output_path: str | Path,
    style_config: Optional[StyleEditConfig] = None,
) -> None:
    from PIL import Image

    image = Image.open(input_path).convert("RGB")
    if style_config is not None:
        image = apply_style_edits(image, style_config)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def assemble_video_from_segment_images(
    segments: List[LyricSegment],
    image_dir: str | Path,
    output_path: str | Path,
    audio_path: Optional[str | Path] = None,
    style_config: Optional[StyleEditConfig] = None,
    fps: int = 24,
    styled_image_dir: Optional[str | Path] = None,
    override_durations: Optional[List[float]] = None,
    motion_mode: str = "static",
    motion_style: str = "auto",
    analyses: Optional[List] = None,
    svd_clip_paths: Optional[Dict[str, str]] = None,
    effects_enabled: Optional[List[str]] = None,
    effects_frequency: float = 0.0,
    audio_start_offset: float = 0.0,
    intro_image_path: Optional[str | Path] = None,
    intro_duration: float = 0.0,
    crossfade_duration: float = 0.0,
) -> VideoAssemblyResult:
    """
    Assemble a video from per-segment still images.

    Parameters
    ----------
    segments          : LyricSegment list — one per generated image.
    image_dir         : directory containing ``{segment_id}.png`` files.
    output_path       : where to write the final MP4.
    audio_path        : optional audio file to attach to the video.
    style_config      : colour / brightness adjustments (StyleEditConfig).
    fps               : frames per second for the output video.
    styled_image_dir  : where to cache style-adjusted frames (auto if None).
    override_durations: per-segment durations in seconds.  When supplied
                        (e.g. from beat-sync), these replace segment.time.duration.
    motion_mode       : ``"static"``  — plain ImageClip (original behaviour).
                        ``"ken_burns"`` — slow zoom / pan via Ken Burns effect.
                        ``"svd"``     — use pre-generated SVD video clips.
    motion_style      : Ken Burns style.  ``"auto"`` picks based on emotion;
                        otherwise one of the strings in ken_burns.ALL_MOTIONS.
    analyses          : LyricAnalysis list (parallel to segments) used by
                        ``motion_style="auto"`` to drive emotion-aware motion.
    svd_clip_paths    : dict mapping segment_id → MP4 path.  Required when
                        ``motion_mode="svd"``.
    effects_enabled   : list of subtle effect names to randomly apply (from
                        ``postprocessing.subtle_effects.AVAILABLE_EFFECTS``).
                        Pass an empty list or ``None`` to disable.
    effects_frequency : float 0.0–1.0.  Probability that an enabled effect is
                        applied to any given clip.  0 = never, 1 = always.
    crossfade_duration: seconds of overlap cross-dissolve between adjacent clips.
                        0.0 (default) = hard cuts.  Typical values: 0.2–0.5 s.
    """
    if not segments:
        raise ValueError("No segments provided.")

    image_dir   = Path(image_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if styled_image_dir is None:
        styled_image_dir = output_path.parent / "styled_frames"
    styled_image_dir = Path(styled_image_dir)
    styled_image_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import of Ken Burns helper (only needed for that mode)
    if motion_mode == "ken_burns":
        from postprocessing.ken_burns import make_ken_burns_clip, pick_motion, ALL_MOTIONS

    # Subtle effects helper (only imported when effects are enabled)
    _apply_effect = None
    _select_effect = None
    if effects_enabled and effects_frequency > 0.0:
        from postprocessing.subtle_effects import apply_subtle_effect, select_effect_for_segment
        _apply_effect  = apply_subtle_effect
        _select_effect = select_effect_for_segment

    clips         = []
    total_duration = 0.0

    for i, segment in enumerate(segments):
        # Duration
        if override_durations is not None and i < len(override_durations):
            duration = override_durations[i]
        else:
            duration = segment.time.duration
        total_duration += duration

        # Pre-rendered video clip (SVD / Kling image-to-video / direct video)
        has_video_clip = (
            motion_mode in ("svd", "kling")
            and svd_clip_paths
            and segment.segment_id in svd_clip_paths
            and Path(svd_clip_paths[segment.segment_id]).exists()
        )

        if has_video_clip:
            from moviepy import VideoFileClip
            raw = VideoFileClip(svd_clip_paths[segment.segment_id])
            clip = raw.subclipped(0, min(duration, raw.duration))
            # Apply subtle secondary effect to pre-rendered clips when enabled
            if _select_effect and _apply_effect:
                effect = _select_effect(effects_enabled, effects_frequency, i)
                if effect:
                    clip = _apply_effect(clip, effect)
            clips.append(clip)
            continue

        # Source image (required for all non-video-clip paths)
        source_path = build_segment_image_path(image_dir, segment.segment_id)
        if not source_path.exists():
            raise FileNotFoundError(
                f"Missing image for segment {segment.segment_id}: {source_path}"
            )

        styled_path = styled_image_dir / f"{segment.segment_id}.png"
        prepare_styled_image(
            input_path=source_path,
            output_path=styled_path,
            style_config=style_config,
        )

        # Clip construction
        if motion_mode == "ken_burns":
            # Pick the motion type for this segment
            if motion_style == "auto" and analyses and i < len(analyses):
                ana    = analyses[i]
                motion = pick_motion(
                    emotion=ana.emotion.primary_emotion,
                    energy=ana.visual_attributes.energy.value,
                    segment_index=i,
                )
            elif motion_style == "random":
                import random
                motion = random.choice(ALL_MOTIONS)
            elif motion_style in ALL_MOTIONS:
                motion = motion_style
            else:
                motion = "zoom_in"

            clip = make_ken_burns_clip(
                image_path=styled_path,
                duration=duration,
                fps=fps,
                motion=motion,
                output_size=(
                    Image_size_from(styled_path)
                ),
            )
        else:
            # Static (default / fallback)
            clip = ImageClip(str(styled_path), duration=duration)

        # Apply subtle effect to static / static-only clips.
        # Ken Burns already provides motion — skip to avoid double application.
        if motion_mode != "ken_burns" and _select_effect and _apply_effect:
            effect = _select_effect(effects_enabled, effects_frequency, i)
            if effect:
                clip = _apply_effect(clip, effect)

        clips.append(clip)

    # Prepend intro title card (if provided)
    if intro_image_path and intro_duration > 0:
        intro_clip = ImageClip(str(intro_image_path), duration=intro_duration)
        clips = [intro_clip] + clips

    # Concatenate (with optional cross-dissolve)
    if crossfade_duration > 0 and len(clips) > 1:
        final_video = _crossfade_concat(clips, crossfade_duration)
    else:
        final_video = concatenate_videoclips(clips, method="compose")

    # Audio
    audio_attached = False
    if audio_path is not None:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        audio_clip    = AudioFileClip(str(audio_path))
        start         = max(0.0, audio_start_offset)
        audio_dur     = min(audio_clip.duration - start, final_video.duration)
        final_video   = final_video.with_audio(audio_clip.subclipped(start, start + audio_dur))
        audio_attached = True

    final_video.write_videofile(
        str(output_path),
        fps=fps,
        codec="libx264",
        audio_codec="aac" if audio_attached else None,
    )
    final_video.close()

    return VideoAssemblyResult(
        output_path=str(output_path),
        num_clips=len(clips),
        total_duration=round(total_duration, 3),
        audio_attached=audio_attached,
    )


def Image_size_from(image_path: Path):
    """Return (width, height) tuple from an image file without loading all pixels."""
    from PIL import Image
    with Image.open(image_path) as img:
        return img.size  # (width, height)
