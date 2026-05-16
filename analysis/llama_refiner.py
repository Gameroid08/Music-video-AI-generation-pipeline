from __future__ import annotations

import json
from dataclasses import replace

import requests

from core.schemas import GlobalVideoState, LyricAnalysis, PromptPackage


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL_NAME = "llama3:latest"


def build_refinement_instruction(
    prompt_package: PromptPackage,
    analysis: LyricAnalysis,
    global_state: GlobalVideoState,
) -> str:
    style = global_state.style_profile.visual_style.value
    ambience = global_state.style_profile.ambience.value
    motifs = ", ".join(global_state.recurring_motifs[:4])

    return f"""
Rewrite the following music-video generation prompt so it is more cinematic, vivid, and natural.

Strict rules:
- Keep the same meaning, mood, motifs, and continuity constraints.
- Do not add major new story events or new important objects.
- Do not add any introduction, explanation, label, or commentary.
- Do not write phrases like "Here is the rewritten prompt".
- Return only the rewritten prompt.
- Keep it to one paragraph.
- Keep it under 90 words.

Style: {style}
Ambience: {ambience}
Motifs: {motifs}
Narrative role: {analysis.narrative_role.value}
Emotion: {analysis.emotion.primary_emotion}
Imagery: {", ".join(analysis.visual_attributes.imagery[:4])}

Prompt:
{prompt_package.final_prompt}
""".strip()


def clean_llama_output(text: str) -> str:
    cleaned = text.strip()

    prefixes = [
        "Here is the rewritten prompt:",
        "Rewritten prompt:",
        "Here is your rewritten prompt:",
        "Prompt:",
    ]

    for prefix in prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()

    cleaned = cleaned.strip(' "\n\t')
    return cleaned


def call_ollama(
    instruction: str,
    model_name: str = DEFAULT_MODEL_NAME,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
) -> str:
    payload = {
        "model": model_name,
        "prompt": instruction,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 120,
        },
    }

    response = requests.post(ollama_url, json=payload, timeout=timeout)
    response.raise_for_status()

    data = response.json()
    if "response" not in data:
        raise ValueError(f"Unexpected Ollama response format: {json.dumps(data, indent=2)}")

    return clean_llama_output(data["response"])


def refine_prompt_package_with_llama(
    prompt_package: PromptPackage,
    analysis: LyricAnalysis,
    global_state: GlobalVideoState,
    model_name: str = DEFAULT_MODEL_NAME,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> PromptPackage:
    instruction = build_refinement_instruction(
        prompt_package=prompt_package,
        analysis=analysis,
        global_state=global_state,
    )

    refined_prompt = call_ollama(
        instruction=instruction,
        model_name=model_name,
        ollama_url=ollama_url,
    )

    if not refined_prompt:
        raise ValueError("Llama refinement returned an empty prompt.")

    return replace(prompt_package, final_prompt=refined_prompt)


def try_refine_prompt_package_with_llama(
    prompt_package: PromptPackage,
    analysis: LyricAnalysis,
    global_state: GlobalVideoState,
    model_name: str = DEFAULT_MODEL_NAME,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> PromptPackage:
    try:
        return refine_prompt_package_with_llama(
            prompt_package=prompt_package,
            analysis=analysis,
            global_state=global_state,
            model_name=model_name,
            ollama_url=ollama_url,
        )
    except Exception as exc:
        print(f"[llama_refiner] Refinement skipped: {exc}")
        return prompt_package