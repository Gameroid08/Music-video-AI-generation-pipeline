from __future__ import annotations

from pathlib import Path
from typing import List, Tuple


# Audio loading helpers

def _load_audio_mono(path: Path):
    """
    Load an audio file as a mono float32 numpy array.

    Tries backends in order:
      1. soundfile  — no ffmpeg needed; works for WAV, FLAC, OGG, AIFF
      2. librosa    — uses audioread which needs ffmpeg; works for MP3

    If the file is MP3 and ffmpeg is missing, raises RuntimeError with
    clear installation instructions rather than a cryptic NoBackendError.
    """
    import numpy as np

    # Attempt 1: soundfile (fast, no ffmpeg)
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = data.mean(axis=1)   # stereo → mono
        return y, sr
    except Exception:
        pass  # soundfile can't read this format (e.g. MP3) — try audioread

    # Attempt 2: librosa / audioread (needs ffmpeg for MP3)
    try:
        import librosa
        y, sr = librosa.load(str(path), mono=True)
        return y, sr
    except Exception as exc:
        suffix = path.suffix.lower()
        if suffix == ".mp3":
            raise RuntimeError(
                f"Beat detection failed: MP3 files require ffmpeg to decode.\n"
                f"Option A — install ffmpeg and add it to PATH:\n"
                f"  https://www.gyan.dev/ffmpeg/builds/  (Windows builds)\n"
                f"  Then restart the app so PATH is updated.\n"
                f"Option B — convert '{path.name}' to WAV/FLAC and use that file instead."
            ) from exc
        raise RuntimeError(
            f"Could not decode audio file '{path.name}' ({type(exc).__name__}: {exc}).\n"
            f"Supported formats without ffmpeg: WAV, FLAC, OGG, AIFF.\n"
            f"For MP3 support, install ffmpeg (see https://www.gyan.dev/ffmpeg/builds/)."
        ) from exc


# Public API

def detect_beats(audio_path: str | Path) -> Tuple[float, List[float]]:
    """
    Detect beat positions in an audio file.

    Uses librosa's beat tracker (onset-strength envelope + dynamic programming).

    Returns:
        (tempo_bpm, beat_times_seconds)

    Raises:
        ImportError       if librosa is not installed
        FileNotFoundError if the audio file does not exist
        RuntimeError      if no audio backend can decode the file
    """
    try:
        import librosa
        import numpy as np
    except ImportError:
        raise ImportError(
            "librosa is required for beat detection.  "
            "Install it with:  pip install librosa"
        )

    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    y, sr = _load_audio_mono(path)

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times: List[float] = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    # librosa ≥ 0.10 returns tempo as a 1-element ndarray
    tempo_val = float(np.atleast_1d(tempo)[0])

    return tempo_val, beat_times


def detect_audio_start_offset(
    audio_path: str | Path,
    scan_seconds: float = 60.0,
    threshold_db: float = -40.0,
    frame_duration: float = 0.05,
) -> Tuple[float, str]:
    """
    Estimate how many seconds of non-vocal intro precede the singing.

    Tries Silero VAD (detects actual voice/vocal activity) first, then falls
    back to a simple RMS energy threshold (detects any audio, including
    instruments) if torch is unavailable.

    Returns:
        (onset_seconds, method) where method is "vad" or "rms".
        onset_seconds is 0.0 if no intro found or audio cannot be decoded.
    """
    path = Path(audio_path)
    if not path.exists():
        return 0.0, "rms"

    # Attempt 1: Silero VAD (voice-specific)
    try:
        return _detect_offset_silero(path, scan_seconds), "vad"
    except Exception:
        pass

    # Attempt 2: RMS energy fallback (any audio)
    return _detect_offset_rms(path, scan_seconds, threshold_db, frame_duration), "rms"


def _detect_offset_silero(path: Path, scan_seconds: float) -> float:
    """
    Use Silero VAD to find when vocal/voice activity first appears.
    Raises on any failure so the caller can fall back to RMS.
    """
    import torch

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        verbose=False,
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]

    y, sr = _load_audio_for_vad(path)
    y = y[: int(scan_seconds * sr)]
    wav = torch.from_numpy(y).float()

    timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=0.45,
        min_speech_duration_ms=300,
        min_silence_duration_ms=200,
    )

    if not timestamps:
        return 0.0

    onset = timestamps[0]["start"] / sr
    return round(onset, 1)


def _detect_offset_rms(
    path: Path,
    scan_seconds: float,
    threshold_db: float,
    frame_duration: float,
) -> float:
    """
    Fallback: return timestamp of first audio frame above an energy threshold.
    Detects any sound (instruments, noise) — not voice-specific.
    """
    import numpy as np

    try:
        y, sr = _load_audio_mono(path)
    except Exception:
        return 0.0

    y = y[: int(scan_seconds * sr)]
    frame_len = max(1, int(frame_duration * sr))
    threshold_linear = 10 ** (threshold_db / 20.0)

    for i in range(0, len(y) - frame_len, frame_len):
        chunk = y[i : i + frame_len]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms >= threshold_linear:
            return round(i / sr, 1)

    return 0.0


def detect_instrumental_breaks(
    audio_path: str | Path,
    min_break_seconds: float = 4.0,
    scan_seconds: float = 600.0,
) -> Tuple[List[float], str]:
    """
    Detect instrumental breaks (long gaps in vocal activity) across the audio.

    Uses Silero VAD with a long minimum-silence window so that only genuine
    pauses (instrumental sections) split the speech stream, not natural gaps
    between lyric lines.

    Returns:
        ([(start_s, end_s), ...], method)  — method is "vad" or "none".
        Times are in raw audio-file seconds (not offset-adjusted).
        The intro gap (before first vocal) is NOT returned; use
        detect_audio_start_offset() for that.
    """
    path = Path(audio_path)
    if not path.exists():
        return [], "none"

    try:
        breaks = _detect_breaks_silero(path, min_break_seconds, scan_seconds)
        return breaks, "vad"
    except Exception:
        return [], "none"


def _load_audio_for_vad(path: Path, target_sr: int = 16000):
    """
    Load audio for Silero VAD, transcoding compressed formats via imageio_ffmpeg.
    Returns (y_float32, sample_rate).
    """
    load_path = path
    _tmp_wav = None

    if path.suffix.lower() in (".mp3", ".m4a", ".aac", ".ogg"):
        try:
            import imageio_ffmpeg, subprocess, tempfile
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            _tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(path),
                 "-ac", "1", "-ar", str(target_sr), str(_tmp_wav)],
                capture_output=True, check=True,
            )
            load_path = _tmp_wav
        except Exception:
            pass

    try:
        import soundfile as sf
        data, sr = sf.read(str(load_path), dtype="float32", always_2d=True)
        y = data.mean(axis=1)
    except Exception:
        y, sr = _load_audio_mono(load_path)
    finally:
        if _tmp_wav is not None and _tmp_wav.exists():
            try:
                _tmp_wav.unlink()
            except Exception:
                pass

    if sr != target_sr:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return y, sr


def _detect_breaks_silero(
    path: Path,
    min_break_seconds: float,
    scan_seconds: float,
) -> List[Tuple[float, float]]:
    """
    Find instrumental breaks using Silero VAD.
    Raises on any failure so the caller can return "none".
    """
    import torch

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        verbose=False,
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]

    TARGET_SR = 16000
    y, sr = _load_audio_for_vad(path, TARGET_SR)

    # Limit scan window
    y = y[: int(scan_seconds * sr)]
    total_duration = len(y) / sr
    wav = torch.from_numpy(y).float()

    # Permissive threshold + long min_silence so only genuine instrumental
    # breaks (not inter-line pauses) split the speech stream.
    timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=0.30,
        min_speech_duration_ms=500,
        min_silence_duration_ms=int(min_break_seconds * 1000),
    )

    if not timestamps:
        return []

    breaks: List[Tuple[float, float]] = []

    # Gaps BETWEEN consecutive speech blocks are instrumental breaks.
    # The gap BEFORE the first block is the intro — skip it (handled
    # separately by detect_audio_start_offset / audio_start_offset).
    for i in range(len(timestamps) - 1):
        gap_start = round(timestamps[i]["end"] / sr, 1)
        gap_end   = round(timestamps[i + 1]["start"] / sr, 1)
        if gap_end - gap_start >= min_break_seconds:
            breaks.append((gap_start, gap_end))

    return breaks


def get_audio_duration(audio_path: str | Path) -> float:
    """
    Return the total duration of an audio file in seconds.

    Tries backends in order (fastest/most robust first):
      1. mutagen  — reads file metadata; no audio decoding, no ffmpeg needed
      2. soundfile — reads header; no ffmpeg needed; WAV/FLAC/OGG/AIFF only
      3. librosa  — full decode; needs ffmpeg for MP3
    """
    path = Path(audio_path)

    # mutagen: metadata only, fastest, no decoding
    try:
        import mutagen
        audio = mutagen.File(str(path))
        if audio is not None and hasattr(audio, "info") and audio.info is not None:
            return float(audio.info.length)
    except Exception:
        pass

    # soundfile: header parse, no ffmpeg
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        pass

    # librosa fallback (needs ffmpeg for MP3)
    try:
        import librosa
        try:
            return float(librosa.get_duration(path=str(audio_path)))
        except TypeError:
            y, sr = librosa.load(str(audio_path), mono=True)
            return float(len(y) / sr)
    except Exception:
        pass

    raise RuntimeError(
        f"Could not determine duration of '{Path(audio_path).name}'.\n"
        f"Install mutagen (pip install mutagen) for universal format support."
    )


def compute_beat_synced_durations(
    num_segments: int,
    beat_times: List[float],
    audio_duration: float,
    beats_per_image: int = 4,
) -> List[float]:
    """
    Compute per-segment display durations so every image cut lands on a beat.

    Strategy
    --------
    1. Step through the beat grid at ``beats_per_image`` intervals to build a
       list of candidate cut points.
    2. If the candidate list has fewer entries than there are segments, reduce
       the step to 1 beat per image.
    3. Pick exactly ``num_segments`` cut points spread evenly across the
       candidate list.
    4. Each segment's duration = time from its cut point to the next cut point
       (the last segment runs to ``audio_duration``).

    Args:
        num_segments:    number of images / lyric segments
        beat_times:      list of beat onset times in seconds
        audio_duration:  total audio length in seconds
        beats_per_image: how many beats each image lasts (default 4 = one bar)

    Returns:
        List of float durations (one per segment, ≥ 0.1 s each).
    """
    if not beat_times or num_segments <= 0:
        dur = audio_duration / max(1, num_segments)
        return [dur] * num_segments

    step = max(1, beats_per_image)

    cut_indices: List[int] = list(range(0, len(beat_times), step))

    if len(cut_indices) < num_segments:
        cut_indices = list(range(len(beat_times)))

    if len(cut_indices) < num_segments:
        extra = num_segments - len(cut_indices)
        last = beat_times[-1] if beat_times else 0.0
        gap = (audio_duration - last) / (extra + 1)
        for k in range(1, extra + 1):
            beat_times = list(beat_times) + [last + k * gap]
        cut_indices = list(range(num_segments))

    if num_segments == 1:
        sampled = [cut_indices[0]]
    else:
        sampled = [
            cut_indices[round(i * (len(cut_indices) - 1) / (num_segments - 1))]
            for i in range(num_segments)
        ]

    durations: List[float] = []
    for i, idx in enumerate(sampled):
        start_t = beat_times[idx]
        if i + 1 < len(sampled):
            end_t = beat_times[sampled[i + 1]]
        else:
            end_t = audio_duration
        durations.append(max(0.1, end_t - start_t))

    return durations
