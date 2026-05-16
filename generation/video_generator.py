from __future__ import annotations

"""
Image-to-video generators for the Music Video AI pipeline.

Two backends are supported:

  StableVideoDiffusionGenerator
      stability-ai/stable-video-diffusion via Replicate.
      Generates ~3.1 s of real motion (25 frames @ 8 fps).
      Short clips are extended with *ping-pong* looping (forward → reverse →
      forward …) rather than freeze-frame hold, giving seamless oscillating
      motion.  RIFE frame interpolation then upsamples 8 fps → 24 fps via
      ffmpeg's minterpolate filter (Twixtor-style motion blur between frames).

  KlingVideoGenerator
      klingai/kling-* image-to-video models via Replicate.
      Generates 5–10 s of *real* motion from a single image — no freeze-frame
      limitation.  Model ID is configurable so newer Kling versions can be
      selected without code changes.  Recommended over SVD for best results.

Cost notes (Replicate, approximate):
  SVD  : ~$0.05 per clip
  Kling: ~$0.08–0.14 per clip depending on duration and model tier
"""

import base64
import re
import subprocess
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

import requests
from PIL import Image


REPLICATE_BASE = "https://api.replicate.com/v1"

# SVD constants
SVD_MODEL      = "stability-ai/stable-video-diffusion"
_SVD_NUM_FRAMES = 25
_SVD_FPS        = 8
_OUTPUT_FPS     = 24   # output fps after RIFE upsampling

# Kling defaults
# Model IDs on Replicate — can be overridden via KlingVideoGenerator(model=…).
# Check https://replicate.com/kwaivgi for the latest version names.
#
# IMPORTANT — API parameter differences by model generation:
#   v1.x  (kling-v1.6-*)  : image input key = "start_image"   (~$0.08–0.10/clip)
#   v2.x+ (kling-v2.*)    : image input key = "image"          (~$0.50–0.70/clip)
#
# v1.6-standard is the recommended default — same quality as v1.6-pro at lower cost.
# Fallback list is tried in order when the primary model returns 404.
KLING_DEFAULT_MODEL     = "kwaivgi/kling-v1.6-standard"  # cheapest I2V, ~$0.08/clip
KLING_T2V_DEFAULT_MODEL = "kwaivgi/kling-v2.5-turbo-pro"  # text-to-video (no image input)

# Tried in order when the configured model slug returns 404.
# All under kwaivgi — the official Kling publisher namespace on Replicate.
_KLING_I2V_FALLBACKS = [
    "kwaivgi/kling-v1.6-standard",   # cheapest — recommended for cost-sensitive use
    "kwaivgi/kling-v1.6-pro",        # slightly higher quality, still v1.6 pricing
    "kwaivgi/kling-v2.1",            # v2 quality, higher cost
    "kwaivgi/kling-v2.1-master",
    "kwaivgi/kling-v2.5-turbo-pro",
    "kwaivgi/kling-v2.6",            # newest but most expensive (~$0.70/clip)
]
_KLING_T2V_FALLBACKS = [
    "kwaivgi/kling-v2.5-turbo-pro",
    "kwaivgi/kling-v2.6",
    "kwaivgi/kling-v2.1-master",
    "kwaivgi/kling-v1.6-pro",
]

_POLL_INTERVAL = 5    # seconds between status checks
_MAX_WAIT      = 600  # seconds before giving up (Kling can take longer than SVD)



# Shared helpers

def _to_data_uri(image_path: str | Path) -> str:
    """Encode a local image file as a base64 PNG data URI."""
    img = Image.open(str(image_path)).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _poll_replicate(pred_id: str, headers: dict, max_wait: int = _MAX_WAIT) -> str:
    """
    Poll a Replicate prediction until done. Returns the output video URL.

    Each individual HTTP request is retried up to 3 times on transient network
    errors (NameResolutionError, ConnectionError, Timeout) before the error is
    re-raised.  This handles the occasional DNS/CDN blip without abandoning a
    prediction that may already be running successfully on Replicate's side.
    """
    import socket
    from requests.exceptions import ConnectionError as _ConnErr, Timeout as _Timeout

    elapsed = 0
    while elapsed < max_wait:
        time.sleep(_POLL_INTERVAL)
        elapsed += _POLL_INTERVAL

        # Retry individual poll requests on transient network errors
        chk = None
        for _attempt in range(3):
            try:
                chk = requests.get(
                    f"{REPLICATE_BASE}/predictions/{pred_id}",
                    headers=headers, timeout=20,
                )
                break  # success — stop retrying
            except (_ConnErr, _Timeout, OSError) as net_err:
                print(f"[video_generator]   poll network error (attempt {_attempt+1}/3): {net_err}")
                if _attempt < 2:
                    time.sleep(3)
                else:
                    raise  # exhausted retries — let caller handle

        if chk is None or chk.status_code != 200:
            continue
        data   = chk.json()
        status = data.get("status", "")
        print(f"[video_generator]   status={status} elapsed={elapsed}s")
        if status == "succeeded":
            raw = data.get("output")
            url = raw[0] if isinstance(raw, list) else raw
            if not url:
                raise RuntimeError("Prediction succeeded but returned no output URL.")
            return url
        if status in ("failed", "canceled"):
            raise RuntimeError(
                f"Prediction {status}: {data.get('error', 'unknown error')}"
            )
    raise RuntimeError(f"Prediction timed out after {max_wait}s (id={pred_id})")


def _rife_interpolate(src: Path, dst: Path, target_fps: int = _OUTPUT_FPS) -> bool:
    """
    Upsample a video from its native frame rate to target_fps using ffmpeg's
    motion-compensated frame interpolation (minterpolate filter — equivalent
    to Twixtor's optical-flow approach).

    Returns True on success, False if ffmpeg is unavailable or the filter fails
    (in which case the caller should fall back to simple fps conversion).
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(src),
                "-vf",
                (
                    f"minterpolate=fps={target_fps}:mi_mode=mci:"
                    "mc_mode=aobmc:me_algo=epzs:vsbmc=1"
                ),
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-an",
                str(dst),
            ],
            capture_output=True,
            timeout=120,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _fit_to_duration(
    src: Path,
    dst: Path,
    duration: float,
    use_rife: bool = True,
) -> None:
    """
    Write a new video file at ``dst`` that is exactly ``duration`` seconds long.

    Strategy
    --------
    1. If the raw clip is *longer* than needed → trim.
    2. If shorter → extend using **ping-pong looping** (forward → reverse →
       forward …) until we have enough footage, then trim to exact duration.
       This is seamless because the last frame of the forward pass is the
       first frame of the reverse pass — no jump or stutter.
    3. Optionally apply RIFE motion-compensated frame interpolation to upsample
       from SVD's native 8 fps to 24 fps (smoother, Twixtor-like motion).

    Ping-pong is used instead of freeze-frame hold because freeze leaves a
    clearly visible still-image section at the end of each clip.
    """
    from moviepy import VideoFileClip, concatenate_videoclips

    clip = VideoFileClip(str(src))

    if clip.duration >= duration:
        result = clip.subclipped(0, duration)
        needs_interpolation = use_rife
    else:
        # Build ping-pong cycles: forward, reverse, forward, reverse …
        # until total footage ≥ desired duration, then trim.
        segments = [clip]
        total    = clip.duration
        going_forward = False
        while total < duration:
            going_forward = not going_forward
            seg = clip if going_forward else clip.with_effects(
                [__import__("moviepy.video.fx", fromlist=["TimeMirror"]).TimeMirror()]
            )
            segments.append(seg)
            total += clip.duration
        combined = concatenate_videoclips(segments)
        result   = combined.subclipped(0, duration)
        needs_interpolation = use_rife

    # Write the ping-ponged clip first (at the source fps so RIFE gets clean input)
    intermediate = dst.with_stem(dst.stem + "_raw24")
    result.write_videofile(
        str(intermediate),
        fps=_OUTPUT_FPS,
        codec="libx264",
        audio=False,
        logger=None,
    )
    clip.close()

    if needs_interpolation:
        # RIFE upsample the intermediate clip.  Fall back to the plain output if
        # ffmpeg's minterpolate filter is unavailable.
        rife_ok = _rife_interpolate(intermediate, dst)
        if rife_ok:
            intermediate.unlink(missing_ok=True)
            return
        # RIFE failed — just rename the plain output
        intermediate.replace(dst)
    else:
        intermediate.replace(dst)



# Stable Video Diffusion

class StableVideoDiffusionGenerator:
    """
    Wraps the Stable Video Diffusion Replicate endpoint.

    Generates ~3.1 s of motion (25 frames @ 8 fps).  Clips shorter than
    desired_duration are extended via ping-pong looping, then RIFE-interpolated
    to 24 fps.

    SVD is best used when Kling is unavailable or for very short segments.
    For segments > 4 s, Kling is strongly recommended.
    """

    def __init__(self, api_token: str) -> None:
        self.token = api_token.strip()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type":  "application/json",
        }
        self._version_id: str | None = None
        owner, name = SVD_MODEL.split("/")
        self._model_predict_url   = f"{REPLICATE_BASE}/models/{owner}/{name}/predictions"
        self._version_predict_url = f"{REPLICATE_BASE}/predictions"
        self._use_model_endpoint  = self._probe_endpoint(owner, name)
        print(
            f"[video_generator] SVD ready — "
            f"{'model endpoint' if self._use_model_endpoint else f'version endpoint id={self._version_id[:12]}…'}"
        )

    def _probe_endpoint(self, owner: str, name: str) -> bool:
        info = requests.get(
            f"{REPLICATE_BASE}/models/{owner}/{name}",
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=15,
        )
        if info.status_code == 401:
            raise RuntimeError("Replicate API token is invalid or not authorised.")
        if info.status_code == 200:
            latest = (info.json().get("latest_version") or {}).get("id")
            if latest:
                self._version_id = latest
                return False
        versions_r = requests.get(
            f"{REPLICATE_BASE}/models/{owner}/{name}/versions",
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=15,
        )
        if versions_r.status_code == 200:
            results = versions_r.json().get("results", [])
            if results:
                self._version_id = results[0]["id"]
                return False
        return True

    def _post_prediction(self, inp: dict) -> str:
        if self._use_model_endpoint:
            url, payload = self._model_predict_url, {"input": inp}
        else:
            url, payload = self._version_predict_url, {"version": self._version_id, "input": inp}
        for attempt in range(3):
            r = requests.post(url, headers=self.headers, json=payload, timeout=30)
            if r.status_code == 429:
                wait = int(r.json().get("retry_after", 10)) + 2
                print(f"[video_generator] Rate limited — waiting {wait}s")
                time.sleep(wait)
                continue
            if r.status_code not in (200, 201):
                raise RuntimeError(f"SVD submit failed ({r.status_code}): {r.text[:300]}")
            return r.json()["id"]
        raise RuntimeError("SVD: still rate-limited after 3 attempts.")

    def generate_clip(
        self,
        image_path: str | Path,
        output_path: str | Path,
        motion_bucket_id: int = 80,
        desired_duration: Optional[float] = None,
        use_rife: bool = True,
    ) -> str:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        inp = {
            "input_image":      _to_data_uri(image_path),
            "motion_bucket_id": motion_bucket_id,
            "fps_id":           _SVD_FPS,
            "num_frames":       _SVD_NUM_FRAMES,
            "cond_aug":         0.05,
            "output_format":    "mp4",
        }

        pred_id   = self._post_prediction(inp)
        print(f"[video_generator] SVD prediction: {pred_id}")
        video_url = _poll_replicate(pred_id, self.headers)

        raw_path = output_path.with_stem(output_path.stem + "_svd_raw")
        resp = requests.get(video_url, timeout=120)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)

        if desired_duration is not None:
            _fit_to_duration(raw_path, output_path, desired_duration, use_rife=use_rife)
            raw_path.unlink(missing_ok=True)
        else:
            raw_path.replace(output_path)

        print(f"[video_generator] SVD saved: {output_path}")
        return str(output_path)



# Wan 2.1 image-to-video

# Candidate slugs tried in order.  The probe at __init__ time finds the first
# one that returns 200 from the Replicate models API.
_WAN_I2V_CANDIDATES = [
    "wavespeedai/wan-2.1-i2v-480p",
    "wan-video/wan-2.1-i2v-480p",
    "wavespeedai/wan2.1-i2v-480p",
    "lightricks/ltx-video",           # LTX Video — also accepts image+prompt
]

_WAN_FPS       = 16
_WAN_FRAMES    = 81   # 81 / 16 fps ≈ 5.0 s
_WAN_DURATION  = _WAN_FRAMES / _WAN_FPS   # ≈ 5.06 s


class Wan21VideoGenerator:
    """
    Wraps Wan 2.1 image-to-video (or LTX Video) via Replicate.

    Generates ~5 s clips conditioned on both an input image and a text prompt,
    making it significantly better than SVD for music video use.

    The constructor probes the ``_WAN_I2V_CANDIDATES`` list at startup and
    picks the first model that responds 200 from the Replicate models API.

    API inputs (common across supported models):
        image            : base-64 data URI of the source frame
        prompt           : cinematic motion description
        negative_prompt  : optional quality / style negatives
        num_frames       : 81 (≈ 5 s at 16 fps)
        fps              : 16
        num_inference_steps : 30
    """

    def __init__(self, api_token: str, model: str = "") -> None:
        self.token = api_token.strip()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type":  "application/json",
        }
        self.model = self._resolve_model(model)
        owner, name = self.model.split("/")
        self._predict_url = f"{REPLICATE_BASE}/models/{owner}/{name}/predictions"
        print(f"[video_generator] Wan I2V ready — model: {self.model}")

    def _resolve_model(self, preferred: str) -> str:
        candidates = ([preferred] if preferred else []) + [
            c for c in _WAN_I2V_CANDIDATES if c != preferred
        ]
        for slug in candidates:
            owner, name = slug.split("/")
            r = requests.get(
                f"{REPLICATE_BASE}/models/{owner}/{name}",
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=10,
            )
            if r.status_code == 401:
                raise RuntimeError(
                    "Replicate API token is invalid — check Settings > Replicate token."
                )
            if r.status_code == 200:
                if preferred and slug != preferred:
                    print(f"[video_generator] ⚠ Wan model '{preferred}' not found — using '{slug}'")
                return slug
        raise RuntimeError(
            f"No working Wan 2.1 / LTX Video model found on Replicate.\n"
            f"Tried: {candidates}\n"
            f"Check https://replicate.com for a current image-to-video model slug "
            f"and paste it into Settings."
        )

    def generate_clip(
        self,
        image_path: str | Path,
        output_path: str | Path,
        prompt: str = "cinematic motion, smooth camera movement",
        negative_prompt: str = "blurry, low quality, distorted",
        desired_duration: Optional[float] = None,
        use_rife: bool = True,
    ) -> str:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        inp: dict = {
            "image":               _to_data_uri(image_path),
            "prompt":              prompt,
            "negative_prompt":     negative_prompt,
            "num_frames":          _WAN_FRAMES,
            "fps":                 _WAN_FPS,
            "num_inference_steps": 30,
        }

        for attempt in range(3):
            r = requests.post(
                self._predict_url,
                headers=self.headers,
                json={"input": inp},
                timeout=30,
            )
            if r.status_code == 429:
                wait = int(r.json().get("retry_after", 10)) + 2
                print(f"[video_generator] Wan rate-limited — waiting {wait}s")
                time.sleep(wait)
                continue
            if r.status_code not in (200, 201):
                raise RuntimeError(
                    f"Wan I2V submit failed ({r.status_code}): {r.text[:300]}"
                )
            pred_id = r.json()["id"]
            break
        else:
            raise RuntimeError("Wan I2V: still rate-limited after 3 attempts.")

        print(f"[video_generator] Wan I2V prediction: {pred_id}")
        video_url = _poll_replicate(pred_id, self.headers, max_wait=300)

        # Replicate may return a list or a single string
        if isinstance(video_url, list):
            video_url = video_url[0]

        raw_path = output_path.with_stem(output_path.stem + "_wan_raw")
        resp = requests.get(video_url, timeout=180)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)

        if desired_duration is not None and desired_duration < _WAN_DURATION:
            _fit_to_duration(raw_path, output_path, desired_duration, use_rife=use_rife)
            raw_path.unlink(missing_ok=True)
        elif use_rife:
            rife_dst = output_path.with_stem(output_path.stem + "_rife")
            if _rife_interpolate(raw_path, rife_dst):
                rife_dst.replace(output_path)
                raw_path.unlink(missing_ok=True)
            else:
                raw_path.replace(output_path)
        else:
            raw_path.replace(output_path)

        print(f"[video_generator] Wan I2V saved: {output_path}")
        return str(output_path)



# Kling image-to-video

class KlingVideoGenerator:
    """
    Wraps Kling image-to-video models via Replicate.

    Kling generates 5 or 10 seconds of *real* motion from a single image —
    no freeze-frame extension is required.  This makes it far superior to SVD
    for segments longer than ~3 s.

    Supported models (set via the model= parameter or the UI dropdown):
        kwaivgi/kling-v2.6          ← newest, highest quality (default)
        kwaivgi/kling-v2.5-turbo-pro ← faster / cheaper
        kwaivgi/kling-v2.1-master
        kwaivgi/kling-v1.6-pro

    NOTE: Kling models no longer use an "-image-to-video" suffix on Replicate.
    Pass `image` in the input dict to trigger image-to-video mode.

    API inputs:
        image       : base-64 data URI of the source frame
        prompt      : optional text describing desired motion/scene
        duration    : 5 or 10  (seconds)
        cfg_scale   : 0.0–1.0, prompt adherence (0.5 is a good default)
        aspect_ratio: e.g. "16:9"

    Cost: ~$0.08–0.14 per clip on Replicate (varies by model tier + duration).
    """

    def __init__(
        self,
        api_token: str,
        model: str = KLING_DEFAULT_MODEL,
    ) -> None:
        self.token  = api_token.strip()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type":  "application/json",
        }
        self.model = self._resolve_model(model, _KLING_I2V_FALLBACKS)
        owner, name = self.model.split("/")
        self._predict_url = f"{REPLICATE_BASE}/models/{owner}/{name}/predictions"
        print(f"[video_generator] Kling ready — model: {self.model}")

    def _resolve_model(self, preferred: str, fallbacks: list[str]) -> str:
        """
        Verify the preferred model exists on Replicate.  If it returns 404,
        walk the fallback list until one responds 200.  Raises RuntimeError
        with clear instructions if nothing resolves.
        """
        candidates = [preferred] + [m for m in fallbacks if m != preferred]
        for slug in candidates:
            owner, name = slug.split("/")
            r = requests.get(
                f"{REPLICATE_BASE}/models/{owner}/{name}",
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=10,
            )
            if r.status_code == 401:
                raise RuntimeError(
                    "Replicate API token is invalid — check Settings > Replicate token."
                )
            if r.status_code == 200:
                if slug != preferred:
                    print(
                        f"[video_generator] ⚠ Model '{preferred}' not found on Replicate "
                        f"— using '{slug}' instead."
                    )
                return slug
        raise RuntimeError(
            f"No working Kling model found on Replicate.\n"
            f"Tried: {candidates}\n"
            f"Go to https://replicate.com/kwaivgi to find the current model name "
            f"and paste it into the Kling model field in Settings."
        )

    def _closest_kling_duration(self, desired: float) -> int:
        """Kling only supports 5 s or 10 s clips. Pick the nearest."""
        return 10 if desired >= 7.5 else 5

    def generate_clip(
        self,
        image_path: str | Path,
        output_path: str | Path,
        desired_duration: Optional[float] = None,
        motion_prompt: str = "gentle cinematic motion, smooth camera movement",
        cfg_scale: float = 0.5,
        aspect_ratio: str = "16:9",
        use_rife: bool = True,
    ) -> str:
        """
        Generate an animated clip from a still image using Kling.

        Args:
            image_path:      source PNG / JPEG
            output_path:     where to save the final MP4
            desired_duration: target clip length — rounded to nearest Kling
                              duration (5 or 10 s) for generation, then trimmed
            motion_prompt:   text hint describing the motion style
            cfg_scale:       0.0–1.0, how closely Kling follows the prompt
            aspect_ratio:    "16:9", "9:16", "1:1", etc.
            use_rife:        apply RIFE frame interpolation for smoother motion

        Returns:
            Absolute path to the saved MP4.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        kling_duration = self._closest_kling_duration(desired_duration or 5.0)

        # v1.x models use "start_image"; v2.x+ models use "image".
        # Detect by checking whether the model slug contains "v1." or "v1-".
        _is_v1 = bool(re.search(r"[/-]v1[.\-]", self.model, re.IGNORECASE))
        image_key = "start_image" if _is_v1 else "image"

        inp = {
            image_key:      _to_data_uri(image_path),
            "prompt":       motion_prompt,
            "duration":     kling_duration,
            "cfg_scale":    cfg_scale,
            "aspect_ratio": aspect_ratio,
        }

        for attempt in range(3):
            r = requests.post(
                self._predict_url,
                headers=self.headers,
                json={"input": inp},
                timeout=30,
            )
            if r.status_code == 429:
                wait = int(r.json().get("retry_after", 10)) + 2
                print(f"[video_generator] Kling rate limited — waiting {wait}s")
                time.sleep(wait)
                continue
            if r.status_code not in (200, 201):
                raise RuntimeError(
                    f"Kling submit failed ({r.status_code}): {r.text[:300]}"
                )
            pred_id = r.json()["id"]
            break
        else:
            raise RuntimeError("Kling: still rate-limited after 3 attempts.")

        print(f"[video_generator] Kling prediction: {pred_id}")
        video_url = _poll_replicate(pred_id, self.headers, max_wait=_MAX_WAIT)

        raw_path = output_path.with_stem(output_path.stem + "_kling_raw")
        resp = requests.get(video_url, timeout=180)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)

        # Trim to exact desired duration if needed (Kling always returns exactly
        # kling_duration seconds, which may be longer than desired).
        if desired_duration is not None and desired_duration < kling_duration:
            _fit_to_duration(raw_path, output_path, desired_duration, use_rife=use_rife)
            raw_path.unlink(missing_ok=True)
        elif use_rife:
            # Apply RIFE interpolation even if no trimming is needed
            rife_dst = output_path.with_stem(output_path.stem + "_rife")
            if _rife_interpolate(raw_path, rife_dst):
                rife_dst.replace(output_path)
                raw_path.unlink(missing_ok=True)
            else:
                raw_path.replace(output_path)
        else:
            raw_path.replace(output_path)

        print(f"[video_generator] Kling saved: {output_path}")
        return str(output_path)



# Kling text-to-video  (no source image — pure text prompt)

class KlingTextToVideoGenerator:
    """
    Wraps Kling text-to-video models via Replicate.

    Unlike KlingVideoGenerator (which animates a still image), this class
    generates a video clip directly from a text prompt — no source image is
    required or accepted.  This gives Kling full creative freedom over both
    the visual content AND the motion, typically producing richer, more
    cinematic clips than animating a pre-rendered still.

    Recommended models (set via the model= parameter):
        klingai/kling-v2.5-master        ← highest quality
        klingai/kling-v2.5-turbo-pro     ← faster / cheaper
        klingai/kling-v1.6-pro           ← stable fallback

    API inputs:
        prompt      : text describing the scene and motion
        duration    : 5 or 10  (seconds)
        cfg_scale   : 0.0–1.0, how closely Kling follows the prompt
        aspect_ratio: e.g. "16:9"

    Cost: same as image-to-video (~$0.08–0.14/clip on Replicate).
    """

    def __init__(
        self,
        api_token: str,
        model: str = KLING_T2V_DEFAULT_MODEL,
    ) -> None:
        self.token  = api_token.strip()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type":  "application/json",
        }
        self.model = self._resolve_model(model, _KLING_T2V_FALLBACKS)
        owner, name = self.model.split("/")
        self._predict_url = f"{REPLICATE_BASE}/models/{owner}/{name}/predictions"
        print(f"[video_generator] Kling text-to-video ready — model: {self.model}")
        print(f"[video_generator] Kling t2v endpoint: {self._predict_url}")

    def _resolve_model(self, preferred: str, fallbacks: list[str]) -> str:
        candidates = [preferred] + [m for m in fallbacks if m != preferred]
        for slug in candidates:
            owner, name = slug.split("/")
            r = requests.get(
                f"{REPLICATE_BASE}/models/{owner}/{name}",
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=10,
            )
            if r.status_code == 401:
                raise RuntimeError(
                    "Replicate API token is invalid — check Settings > Replicate token."
                )
            if r.status_code == 200:
                if slug != preferred:
                    print(
                        f"[video_generator] ⚠ Model '{preferred}' not found on Replicate "
                        f"— using '{slug}' instead."
                    )
                return slug
        raise RuntimeError(
            f"No working Kling text-to-video model found on Replicate.\n"
            f"Tried: {candidates}\n"
            f"Go to https://replicate.com/kwaivgi and paste the current model ID "
            f"into the 'Kling T2V model ID' field in Settings."
        )

    def _closest_kling_duration(self, desired: float) -> int:
        """Kling only supports 5 s or 10 s clips. Pick the nearest."""
        return 10 if desired >= 7.5 else 5

    def generate_clip(
        self,
        prompt: str,
        output_path: str | Path,
        desired_duration: Optional[float] = None,
        cfg_scale: float = 0.5,
        aspect_ratio: str = "16:9",
        use_rife: bool = True,
    ) -> str:
        """
        Generate a video clip from a text prompt using Kling text-to-video.

        Args:
            prompt:          Full text description of scene and motion
            output_path:     Where to save the final MP4
            desired_duration: Target clip length — rounded to nearest Kling
                              duration (5 or 10 s), then trimmed
            cfg_scale:       0.0–1.0, prompt adherence
            aspect_ratio:    "16:9", "9:16", "1:1", etc.
            use_rife:        Apply RIFE frame interpolation for smoother motion

        Returns:
            Absolute path to the saved MP4.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        kling_duration = self._closest_kling_duration(desired_duration or 5.0)

        inp = {
            "prompt":          prompt,
            "negative_prompt": "blurry, low quality, distorted, watermark, text, logo",
            "duration":        kling_duration,
            "aspect_ratio":    aspect_ratio,
        }

        for attempt in range(3):
            r = requests.post(
                self._predict_url,
                headers=self.headers,
                json={"input": inp},
                timeout=30,
            )
            if r.status_code == 429:
                wait = int(r.json().get("retry_after", 10)) + 2
                print(f"[video_generator] Kling t2v rate limited — waiting {wait}s")
                time.sleep(wait)
                continue
            if r.status_code not in (200, 201):
                raise RuntimeError(
                    f"Kling t2v submit failed ({r.status_code}) "
                    f"url={self._predict_url}: {r.text[:500]}"
                )
            pred_id = r.json()["id"]
            break
        else:
            raise RuntimeError("Kling t2v: still rate-limited after 3 attempts.")

        print(f"[video_generator] Kling t2v prediction: {pred_id}")
        video_url = _poll_replicate(pred_id, self.headers, max_wait=_MAX_WAIT)

        raw_path = output_path.with_stem(output_path.stem + "_kling_t2v_raw")
        resp = requests.get(video_url, timeout=180)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)

        if desired_duration is not None and desired_duration < kling_duration:
            _fit_to_duration(raw_path, output_path, desired_duration, use_rife=use_rife)
            raw_path.unlink(missing_ok=True)
        elif use_rife:
            rife_dst = output_path.with_stem(output_path.stem + "_rife")
            if _rife_interpolate(raw_path, rife_dst):
                rife_dst.replace(output_path)
                raw_path.unlink(missing_ok=True)
            else:
                raw_path.replace(output_path)
        else:
            raw_path.replace(output_path)

        print(f"[video_generator] Kling t2v saved: {output_path}")
        return str(output_path)
