from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import requests
from huggingface_hub import InferenceClient
from PIL import Image

from core.schemas import GenerationConfig, GlobalVideoState, LyricAnalysis, PromptPackage
from analysis.prompt_condenser import condense_for_image_generation, build_negative_prompt_for_image
from core.prompt_logger import log_prompt


DEFAULT_HF_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
HORDE_BASE = "https://stablehorde.net/api/v2"

# NSFW safety layer
# Maps words that commonly trip NSFW classifiers in song-lyric context to
# visually equivalent safe alternatives.  The intent is to preserve the scene
# meaning while removing the surface tokens that trigger the filter.

_NSFW_WORD_MAP: dict[str, str] = {
    # Body / appearance words used in emotional metaphors.
    # Violence/weapon words (gun, knife, kill, blood, dead, death, dying,
    # bleed, crime) are intentionally absent — prompt_condenser._CONTENT_SAFE_SUBS
    # already handles them on every prompt, so duplicating them here would be
    # dead code (condenser always runs before this retry layer).
    "body":     "figure",     "bodies":   "figures",
    "lips":     "face",       "lip":      "face",
    "skin":     "surface",    "flesh":    "form",
    "naked":    "bare",       "nude":     "bare",
    "breast":   "form",       "breasts":  "form",
    "chest":    "torso",      "throat":   "neck",
    # Verbs / adjectives that sound suggestive out of lyric context
    "blew":     "swept",      "blow":     "sweep",      "blowing":  "sweeping",
    "burning":  "glowing",    "burns":    "glows",
    "burn":     "glow",       "burnt":    "glowing",
    "struck":   "lit",
    "heat":     "warmth",     "hot":      "intense",
    "desire":   "longing",    "sweat":    "mist",       "sweating": "misty",
}


def _is_nsfw_error(msg: str) -> bool:
    """Return True when an error message indicates an NSFW content rejection."""
    lower = msg.lower()
    return any(kw in lower for kw in (
        "nsfw", "unsafe", "content policy", "safety filter", "safety system",
    ))


def _sanitise_prompt(prompt: str) -> str:
    """
    Replace trigger words in a prompt while keeping visual meaning intact.

    Pass 1: exact word-boundary substitutions from _NSFW_WORD_MAP.
    The replacements are chosen to keep the scene coherent — e.g.
    'burning down' → 'glowing down', 'blew your mind' → 'swept your mind'.
    """
    result = prompt
    for word, replacement in _NSFW_WORD_MAP.items():
        result = re.sub(
            rf"\b{re.escape(word)}\b", replacement, result, flags=re.IGNORECASE
        )
    return result


def _safe_fallback_prompt() -> str:
    """
    Last-resort prompt that contains nothing a classifier could object to.
    Used when even the sanitised prompt is rejected a second time.
    """
    return (
        "wide cinematic landscape, soft atmospheric lighting, "
        "muted tones, peaceful mood, photorealistic, no people"
    )


@dataclass
class ImageGenerationResult:
    segment_id: str
    output_path: str
    prompt_used: str
    negative_prompt_used: str
    seed_used: Optional[int]


class StableHordeImageGenerator:
    """
    Image generator using the Stable Horde crowdsourced API.
    Completely free — uses volunteer GPUs. No API key required for anonymous use.
    Register a free key at https://stablehorde.net/register for higher priority.
    """

    ANON_KEY     = "0000000000"
    POLL_INTERVAL = 8    # seconds between status checks
    MAX_WAIT      = 360  # seconds before timeout

    def __init__(self, api_key: str = "", model: str = "stable_diffusion") -> None:
        self.api_key = api_key.strip() or self.ANON_KEY
        self.model   = model
        print(
            f"[image_generator] Using Stable Horde — model: {model}, "
            f"key: {'custom' if api_key.strip() else 'anonymous'}"
        )

    def _submit_and_retrieve(
        self,
        full_prompt: str,
        params: dict,
        headers: dict,
    ) -> bytes:
        """Submit one Stable Horde job and return the raw image bytes."""
        payload = {
            "prompt": full_prompt,
            "params": params,
            "models": [self.model],
            "r2":     False,
        }

        r = requests.post(f"{HORDE_BASE}/generate/async", headers=headers, json=payload, timeout=30)
        if r.status_code != 202:
            raise RuntimeError(f"Stable Horde submit failed ({r.status_code}): {r.text[:300]}")
        job_id = r.json()["id"]
        print(f"[image_generator] Job submitted: {job_id}")

        elapsed = 0
        while elapsed < self.MAX_WAIT:
            time.sleep(self.POLL_INTERVAL)
            elapsed += self.POLL_INTERVAL
            chk = requests.get(f"{HORDE_BASE}/generate/check/{job_id}", headers=headers, timeout=15)
            if chk.status_code != 200:
                continue
            data = chk.json()
            print(
                f"[image_generator]   queue={data.get('queue_position','?')} "
                f"wait≈{data.get('wait_time','?')}s done={data.get('done')}"
            )
            if data.get("done"):
                break
        else:
            raise RuntimeError(f"Stable Horde timed out after {self.MAX_WAIT}s (job {job_id})")

        status_r = requests.get(f"{HORDE_BASE}/generate/status/{job_id}", headers=headers, timeout=30)
        if status_r.status_code != 200:
            raise RuntimeError(f"Stable Horde status failed ({status_r.status_code})")

        generations = status_r.json().get("generations", [])
        if not generations:
            raise RuntimeError("Stable Horde returned no generations")

        gen = generations[0]
        if gen.get("censored"):
            raise RuntimeError("NSFW content detected by Stable Horde safety filter")

        return base64.b64decode(gen["img"])

    def generate_image(
        self,
        prompt_package: PromptPackage,
        generation_config: GenerationConfig,
        output_dir: str | Path,
        analysis: Optional[LyricAnalysis] = None,
        global_state: Optional[GlobalVideoState] = None,
    ) -> ImageGenerationResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if analysis is not None and global_state is not None:
            prompt = condense_for_image_generation(prompt_package, analysis, global_state)
            negative = build_negative_prompt_for_image(global_state)
        else:
            prompt = prompt_package.final_prompt
            negative = prompt_package.negative_prompt or ""

        seed = generation_config.seed
        if prompt_package.seed_reference is not None:
            seed = prompt_package.seed_reference

        # Anonymous Stable Horde limit: neither dimension may exceed 633px.
        ANON_MAX = 576
        width  = min(self._snap64(generation_config.width),  ANON_MAX)
        height = min(self._snap64(generation_config.height), ANON_MAX)
        if width != generation_config.width or height != generation_config.height:
            print(
                f"[image_generator] Stable Horde: dimensions capped from "
                f"{generation_config.width}×{generation_config.height} → {width}×{height} "
                f"(anonymous limit: 633px per side)"
            )

        headers = {"apikey": self.api_key, "Content-Type": "application/json"}
        params: dict = {
            "width":          width,
            "height":         height,
            "steps":          min(generation_config.steps, 50),
            "cfg_scale":      generation_config.guidance_scale,
            "n":              1,
            "sampler_name":   "k_euler_a",
        }
        if seed is not None:
            params["seed"] = str(seed)

        # NSFW retry loop — up to 3 attempts with progressively safer prompts
        current_prompt = prompt
        img_bytes: Optional[bytes] = None
        for nsfw_attempt in range(3):
            full_prompt = f"{current_prompt} ### {negative}" if negative else current_prompt
            try:
                img_bytes = self._submit_and_retrieve(full_prompt, params, headers)
                # Log the prompt that succeeded
                log_prompt(
                    output_dir=output_dir,
                    segment_id=prompt_package.segment_id,
                    lyric_text=analysis.cleaned_text if analysis is not None else "",
                    positive_prompt=current_prompt,
                    negative_prompt=negative,
                    model=self.model,
                    nsfw_attempt=nsfw_attempt,
                )
                break
            except RuntimeError as exc:
                if _is_nsfw_error(str(exc)):
                    if nsfw_attempt == 0:
                        sanitised = _sanitise_prompt(current_prompt)
                        print(
                            f"[image_generator] NSFW flag on {prompt_package.segment_id} "
                            f"— retrying with sanitised prompt\n"
                            f"  was: {current_prompt}\n"
                            f"  now: {sanitised}"
                        )
                        current_prompt = sanitised
                    elif nsfw_attempt == 1:
                        fallback = _safe_fallback_prompt()
                        print(
                            f"[image_generator] NSFW flag again on {prompt_package.segment_id} "
                            f"— using safe atmospheric fallback prompt"
                        )
                        current_prompt = fallback
                        negative = ""
                    else:
                        raise RuntimeError(
                            f"NSFW filter triggered on all 3 attempts for "
                            f"{prompt_package.segment_id}. Segment skipped."
                        ) from exc
                else:
                    raise

        image = Image.open(BytesIO(img_bytes)).convert("RGB")

        output_path = output_dir / f"{prompt_package.segment_id}.png"
        image.save(output_path)
        print(f"[image_generator] Saved: {output_path}")

        return ImageGenerationResult(
            segment_id=prompt_package.segment_id,
            output_path=str(output_path),
            prompt_used=prompt,
            negative_prompt_used=negative,
            seed_used=seed,
        )

    @staticmethod
    def _snap64(n: int) -> int:
        return max(64, round(n / 64) * 64)


class ReplicateImageGenerator:
    """
    Image generator using the Replicate API.

    Supports two model families:

    FLUX  (black-forest-labs/flux-schnell | flux-dev | flux-1.1-pro)
        - Far superior human anatomy: proper finger counts, coherent faces
        - Uses the model-based prediction endpoint (no version hash needed)
        - No negative_prompt support — FLUX ignores it; omitted automatically
        - flux-schnell: 4-step distilled, fastest, ~£0.003/img
        - flux-dev:     28-step full model, much richer detail, ~£0.03/img ← recommended
        - flux-1.1-pro: highest quality, ~£0.05/img

    SDXL  (stability-ai/sdxl)
        - Cheaper (~£0.002/img vs £0.003–0.04 for FLUX)
        - Supports negative_prompt
        - Uses the version-based predictions endpoint

    Costs: see https://replicate.com/pricing
    Get a token: https://replicate.com/account/api-tokens
    """

    BASE_URL      = "https://api.replicate.com/v1"
    POLL_INTERVAL = 3    # seconds
    MAX_WAIT      = 300  # seconds

    def __init__(self, api_token: str, model: str = "black-forest-labs/flux-dev") -> None:
        self.token   = api_token.strip()
        self.model   = model
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        self._is_flux      = "flux" in model.lower()
        # Schnell is a distilled 4-step model — it ignores steps/guidance params.
        # Dev and Pro accept them and produce significantly better results when tuned.
        self._is_flux_fast = "schnell" in model.lower()

        if self._is_flux:
            # FLUX: use model-based endpoint — no version ID required
            owner, name = model.split("/")
            self._predict_url = f"{self.BASE_URL}/models/{owner}/{name}/predictions"
            print(f"[image_generator] Using Replicate API — model: {model}  (FLUX)")
        else:
            # SDXL: resolve the latest version hash at startup
            self._version_id  = self._fetch_sdxl_version()
            self._predict_url = f"{self.BASE_URL}/predictions"
            print(
                f"[image_generator] Using Replicate API — model: {model} "
                f"version: {self._version_id[:12]}…  (SDXL)"
            )

    # Initialisation helpers

    def _fetch_sdxl_version(self) -> str:
        """Resolve the latest version hash for the SDXL model."""
        owner, name = self.model.split("/")
        r = requests.get(
            f"{self.BASE_URL}/models/{owner}/{name}",
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=15,
        )
        if r.status_code != 200:
            raise RuntimeError(
                f"Could not fetch Replicate model info ({r.status_code}): {r.text[:200]}\n"
                "Check your Replicate token."
            )
        version = (r.json().get("latest_version") or {}).get("id")
        if not version:
            raise RuntimeError(
                f"No latest_version found for {self.model}. "
                "Try switching to a FLUX model in settings."
            )
        return version

    # HTTP helpers

    def _post_with_retry(self, url: str, payload: dict, max_retries: int = 8) -> requests.Response:
        """POST with automatic back-off on 429 rate-limit responses."""
        for attempt in range(max_retries):
            r = requests.post(url, headers=self.headers, json=payload, timeout=30)
            if r.status_code == 429:
                wait = int(r.json().get("retry_after", 10)) + 2
                print(f"[image_generator] Rate limited — waiting {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            if r.status_code not in (200, 201):
                raise RuntimeError(f"Replicate submit failed ({r.status_code}): {r.text[:300]}")
            return r
        raise RuntimeError(f"Replicate still rate-limited after {max_retries} retries.")

    def _poll_prediction(self, prediction_id: str) -> List[str]:
        """Poll a prediction until done. Returns output URL list."""
        elapsed = 0
        while elapsed < self.MAX_WAIT:
            time.sleep(self.POLL_INTERVAL)
            elapsed += self.POLL_INTERVAL
            chk = requests.get(
                f"{self.BASE_URL}/predictions/{prediction_id}",
                headers=self.headers, timeout=15,
            )
            if chk.status_code != 200:
                continue
            data   = chk.json()
            status = data.get("status", "")
            print(f"[image_generator]   status={status} elapsed={elapsed}s")
            if status == "succeeded":
                raw = data.get("output", [])
                # FLUX returns a single URL string; SDXL returns a list
                return raw if isinstance(raw, list) else [raw]
            if status in ("failed", "canceled"):
                raise RuntimeError(
                    f"Replicate prediction {status}: {data.get('error', 'unknown error')}"
                )
        raise RuntimeError(f"Replicate timed out after {self.MAX_WAIT}s")

    def _run_prediction(self, inp: dict) -> List[str]:
        """Build the right payload for the selected model, submit, and poll."""
        if self._is_flux:
            payload = {"input": inp}
        else:
            payload = {"version": self._version_id, "input": inp}

        r = self._post_with_retry(self._predict_url, payload)
        prediction = r.json()
        pred_id = prediction["id"]
        print(f"[image_generator] Replicate prediction: {pred_id}")

        if prediction.get("status") == "succeeded":
            raw = prediction.get("output", [])
            return raw if isinstance(raw, list) else [raw]

        return self._poll_prediction(pred_id)

    # Public API

    def generate_image(
        self,
        prompt_package: PromptPackage,
        generation_config: GenerationConfig,
        output_dir: str | Path,
        analysis: Optional[LyricAnalysis] = None,
        global_state: Optional[GlobalVideoState] = None,
    ) -> ImageGenerationResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if prompt_package.user_edited_prompt:
            # User reviewed and edited this prompt in the Prompt Review tab — use verbatim.
            prompt   = prompt_package.user_edited_prompt.strip()
            negative = (
                build_negative_prompt_for_image(global_state)
                if global_state is not None
                else prompt_package.negative_prompt or ""
            )
        elif analysis is not None and global_state is not None:
            prompt   = condense_for_image_generation(prompt_package, analysis, global_state)
            negative = build_negative_prompt_for_image(global_state)
        else:
            prompt   = prompt_package.final_prompt
            negative = prompt_package.negative_prompt or ""

        seed = generation_config.seed
        if prompt_package.seed_reference is not None:
            seed = prompt_package.seed_reference

        # Snap dimensions to multiples of 8 (required by both SDXL and FLUX)
        width  = max(8, round(generation_config.width  / 8) * 8)
        height = max(8, round(generation_config.height / 8) * 8)

        # Log the prompt so the user can see what's being generated
        word_count = len(prompt.split())
        print(f"[image_generator] {prompt_package.segment_id} prompt ({word_count}w): {prompt}")

        # NSFW retry loop — up to 3 attempts with progressively safer prompts
        current_prompt   = prompt
        current_negative = negative
        output_urls: List[str] = []

        for nsfw_attempt in range(3):
            if self._is_flux:
                # FLUX family — no negative_prompt support.
                # Schnell: distilled 4-step model, ignores steps/guidance.
                # Dev/Pro: full diffusion — steps and guidance improve quality.
                inp: dict = {
                    "prompt":        current_prompt,
                    "num_outputs":   1,
                    "width":         width,
                    "height":        height,
                    "output_format": "png",
                }
                if not self._is_flux_fast:
                    # Dev and Pro benefit from explicit step/guidance tuning.
                    # 28 steps at guidance 3.5 gives sharp, well-composed results.
                    # FLUX Dev/Pro cap guidance at 10 (unlike SDXL which goes to 20+).
                    inp["num_inference_steps"] = min(
                        generation_config.steps if generation_config.steps > 4 else 28,
                        50,
                    )
                    raw_guidance = generation_config.guidance_scale or 3.5
                    inp["guidance"] = min(float(raw_guidance), 10.0)
                if seed is not None:
                    inp["seed"] = seed
            else:
                # SDXL: full parameter set
                inp = {
                    "prompt":               current_prompt,
                    "width":                width,
                    "height":               height,
                    "num_inference_steps":  min(generation_config.steps, 50),
                    "guidance_scale":       generation_config.guidance_scale,
                    "num_outputs":          1,
                }
                if current_negative:
                    inp["negative_prompt"] = current_negative
                if seed is not None:
                    inp["seed"] = seed

            try:
                output_urls = self._run_prediction(inp)
                # Log the prompt that succeeded
                log_prompt(
                    output_dir=output_dir,
                    segment_id=prompt_package.segment_id,
                    lyric_text=analysis.cleaned_text if analysis is not None else "",
                    positive_prompt=current_prompt,
                    negative_prompt=current_negative,
                    model=self.model,
                    nsfw_attempt=nsfw_attempt,
                )
                break
            except RuntimeError as exc:
                if _is_nsfw_error(str(exc)):
                    if nsfw_attempt == 0:
                        sanitised = _sanitise_prompt(current_prompt)
                        print(
                            f"[image_generator] NSFW flag on {prompt_package.segment_id} "
                            f"— retrying with sanitised prompt\n"
                            f"  was: {current_prompt}\n"
                            f"  now: {sanitised}"
                        )
                        current_prompt = sanitised
                    elif nsfw_attempt == 1:
                        fallback = _safe_fallback_prompt()
                        print(
                            f"[image_generator] NSFW flag again on {prompt_package.segment_id} "
                            f"— using safe atmospheric fallback prompt"
                        )
                        current_prompt   = fallback
                        current_negative = ""
                    else:
                        raise RuntimeError(
                            f"NSFW filter triggered on all 3 attempts for "
                            f"{prompt_package.segment_id}. Segment skipped."
                        ) from exc
                else:
                    raise

        if not output_urls:
            raise RuntimeError("Replicate returned no output URLs")

        # Download the image
        img_resp = requests.get(output_urls[0], timeout=60)
        img_resp.raise_for_status()
        image = Image.open(BytesIO(img_resp.content)).convert("RGB")

        output_path = output_dir / f"{prompt_package.segment_id}.png"
        image.save(output_path)
        print(f"[image_generator] Saved: {output_path}")

        return ImageGenerationResult(
            segment_id=prompt_package.segment_id,
            output_path=str(output_path),
            prompt_used=current_prompt,
            negative_prompt_used=current_negative,
            seed_used=seed,
        )


class HFInferenceImageGenerator:
    """
    Image generator using the HuggingFace Inference API.
    Requires a free HF account token — no local GPU needed.
    """

    def __init__(
        self,
        hf_token: str,
        model_name: str = DEFAULT_HF_MODEL,
    ) -> None:
        self.model_name = model_name
        self.client = InferenceClient(
            model=model_name,
            token=hf_token,
        )
        print(f"[image_generator] Using HF Inference API — model: {model_name}")

    def generate_image(
        self,
        prompt_package: PromptPackage,
        generation_config: GenerationConfig,
        output_dir: str | Path,
        analysis: Optional[LyricAnalysis] = None,
        global_state: Optional[GlobalVideoState] = None,
    ) -> ImageGenerationResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Use condensed prompt if analysis + global_state are provided
        if analysis is not None and global_state is not None:
            prompt = condense_for_image_generation(prompt_package, analysis, global_state)
            negative_prompt = build_negative_prompt_for_image(global_state)
        else:
            prompt = prompt_package.final_prompt
            negative_prompt = prompt_package.negative_prompt or ""

        seed = generation_config.seed
        if prompt_package.seed_reference is not None:
            seed = prompt_package.seed_reference

        # NSFW retry loop — up to 3 attempts with progressively safer prompts
        current_prompt   = prompt
        current_negative = negative_prompt
        image: Optional[Image.Image] = None

        for nsfw_attempt in range(3):
            try:
                image = self.client.text_to_image(
                    prompt=current_prompt,
                    negative_prompt=current_negative if current_negative else None,
                    width=generation_config.width,
                    height=generation_config.height,
                    guidance_scale=generation_config.guidance_scale,
                    num_inference_steps=generation_config.steps,
                )
                log_prompt(
                    output_dir=output_dir,
                    segment_id=prompt_package.segment_id,
                    lyric_text=analysis.cleaned_text if analysis is not None else "",
                    positive_prompt=current_prompt,
                    negative_prompt=current_negative,
                    model=self.model_name,
                    nsfw_attempt=nsfw_attempt,
                )
                break
            except Exception as exc:
                if _is_nsfw_error(str(exc)):
                    if nsfw_attempt == 0:
                        sanitised = _sanitise_prompt(current_prompt)
                        print(
                            f"[image_generator] NSFW flag on {prompt_package.segment_id} "
                            f"— retrying with sanitised prompt\n"
                            f"  was: {current_prompt}\n"
                            f"  now: {sanitised}"
                        )
                        current_prompt = sanitised
                    elif nsfw_attempt == 1:
                        fallback = _safe_fallback_prompt()
                        print(
                            f"[image_generator] NSFW flag again on {prompt_package.segment_id} "
                            f"— using safe atmospheric fallback prompt"
                        )
                        current_prompt   = fallback
                        current_negative = ""
                    else:
                        raise RuntimeError(
                            f"NSFW filter triggered on all 3 attempts for "
                            f"{prompt_package.segment_id}. Segment skipped."
                        ) from exc
                else:
                    raise

        output_path = output_dir / f"{prompt_package.segment_id}.png"
        image.save(output_path)

        word_count = len(current_prompt.split())
        print(f"[image_generator] Saved: {output_path}")
        print(f"[image_generator] Prompt ({word_count} words): {current_prompt}")

        return ImageGenerationResult(
            segment_id=prompt_package.segment_id,
            output_path=str(output_path),
            prompt_used=current_prompt,
            negative_prompt_used=current_negative,
            seed_used=seed,
        )