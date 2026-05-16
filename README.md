# Music Video AI

A desktop application that generates a full music video from an audio file and a lyrics file. It analyses the song's structure, emotion, and acoustics, then builds image prompts for each lyric segment and assembles the final video with audio.

Built with Python 3.12 and PyQt6 as a third-year dissertation project.

---

## What it does

The pipeline runs in eight stages:

1. **Segmentation** — splits the lyrics file into segments, one per line or section block, and labels each as verse, chorus, bridge, etc.
2. **Analysis** — scores each segment for emotion (valence, arousal), themes, and visual attributes using VADER, NRCLex, and word-set heuristics
3. **Global state** — derives a song-level visual aesthetic from the genre and aggregate mood (palette, lighting, setting)
4. **Prompts** — builds a condensed image prompt for each segment, optimised for SDXL's 77-token CLIP limit
5. **Storyboard** *(optional)* — sends the full lyric set to GPT-4o for a director's storyboard that resolves metaphors and maintains character/setting consistency across all segments
6. **LLM enhancement** *(optional)* — rewrites each prompt via GPT-4o-mini for richer cinematic language
7. **Generation** — generates one still image per segment (FLUX, SDXL, or Stable Horde), then animates each with Kling image-to-video or SVD
8. **Assembly** — concatenates clips, adds audio, and exports an MP4

---

## Requirements

- Python 3.12+
- FFmpeg on PATH (required for MP3 decoding and video output)

Install Python dependencies:

```
pip install -r requirements.txt
```

PyTorch is included as a CPU build for Silero VAD. If you have a CUDA GPU, swap the index URL in `requirements.txt` for a CUDA build.

---

## API keys

The app works without any API keys if you use Stable Horde (free, anonymous, slower). For full quality you need:

| Key | Used for |
|-----|----------|
| Replicate token | FLUX / SDXL image generation; Kling / Wan video generation |
| OpenAI key | GPT-4o storyboard planner; GPT-4o-mini prompt enhancement |
| HuggingFace token | HF Inference API image generation (optional alternative) |
| Stable Horde key | Higher queue priority on the free tier (optional) |

Keys are entered in the Settings tab and saved locally via QSettings.

---

## Running

```
python app.py
```

---

## Project structure

```
app.py                          main desktop application

analysis/
    lyric_segmenter.py          splits lyrics file into segments
    section_detector.py         labels verse / chorus / bridge via Jaccard similarity
    lyric_analyser.py           emotion scoring, keyword extraction, VISUAL_WORDS matching
    song_analyser.py            song-level aesthetic (genre → palette / lighting / setting)
    acoustic_analyser.py        tempo, key, energy via librosa + Krumhansl-Schmuckler
    beat_detector.py            beat tracking and audio start offset (Silero VAD / RMS)
    storyboard_planner.py       GPT-4o song-level visual storyboard
    prompt_condenser.py         builds the final CLIP-optimised image/video prompt
    prompt_enhancer.py          GPT-4o-mini cinematic rewrite
    prompt_builder.py           layered prompt assembly (song / section / line)
    scene_expander.py           phrase → rich visual scene expansion database
    verse_analyser.py           verse narrative arc detection (dream, memory, journey…)
    word_sense.py               disambiguates endearment vs literal uses of baby/honey/angel
    state_builder.py            assembles GlobalVideoState from all analyses
    continuity_manager.py       cross-segment character / setting continuity rules
    llama_refiner.py            optional local Llama refinement pass

generation/
    image_generator.py          FLUX / SDXL via Replicate; Stable Horde; HF Inference API
    video_generator.py          Kling I2V and T2V, Wan 2.1, SVD via Replicate

postprocessing/
    video_assembler.py          clip concatenation, audio attachment, MP4 export
    ken_burns.py                slow zoom / pan / drift effect for static images
    style_editor.py             brightness / contrast / saturation / warmth adjustments
    subtle_effects.py           optional per-clip secondary effects
    title_card.py               intro title card generation

core/
    schemas.py                  all dataclasses and enums used across the pipeline
    prompt_logger.py            per-segment prompt log written alongside images
```

---

## Evaluation scripts

```
python ablation_study.py          component ablation study (10 songs, 6 genres)
python prompt_quality_eval.py     automated prompt quality scoring
python run_pipeline_eval.py       full pipeline evaluation run
```

---

## Image generation backends

| Backend | Quality | Cost | Requires |
|---------|---------|------|----------|
| FLUX Dev | Best anatomy, rich detail | ~£0.03/image | Replicate token |
| FLUX Schnell | Faster, slightly less detail | ~£0.003/image | Replicate token |
| SDXL | Good, supports negative prompt | ~£0.002/image | Replicate token |
| Stable Horde | Free, variable quality, slower | Free | None (optional key for priority) |
| HF Inference API | Moderate | Free tier available | HuggingFace token |

## Video generation backends

| Backend | Duration | Cost | Notes |
|---------|----------|------|-------|
| Kling v1.6 | 5 or 10 s | ~$0.08–0.10/clip | Recommended default |
| Kling v2.x | 5 or 10 s | ~$0.50–0.70/clip | Higher quality, higher cost |
| Wan 2.1 | ~5 s | — | Image + prompt conditioned |
| SVD | ~3 s | ~$0.05/clip | Extended via ping-pong looping |

---

## Lyrics file format

Plain text with optional section headers in square brackets:

```
[Verse 1]
Take me to church
I'll worship like a dog at the shrine of your lies

[Chorus]
We were born sick, you heard them say it
My church offers no absolutes
```

Without headers the section detector infers structure automatically from lyric repetition.

---

## Notes

- Long songs (60+ segments) are split into chunks for the storyboard planner to avoid token limits. Context is passed between chunks to maintain consistency.
- The content safety layer automatically substitutes words that commonly trip AI generation filters (weapons, graphic violence vocabulary) with visually equivalent alternatives before any API call.
- Silero VAD is loaded at runtime via `torch.hub.load` — no separate install needed, but requires an internet connection on first use.
- Kling model slugs on Replicate change periodically. If the configured model returns 404, the app walks a fallback list automatically.
