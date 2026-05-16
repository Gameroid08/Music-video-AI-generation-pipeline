from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from core.schemas import (
    GlobalVideoState,
    LyricAnalysis,
    LyricSegment,
    PromptLayer,
    PromptPackage,
)


def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    output = []

    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        if cleaned not in seen:
            output.append(cleaned)
            seen.add(cleaned)

    return output


def format_list(items: List[str], max_items: int | None = None, use_and: bool = False) -> str:
    cleaned = dedupe_preserve_order(items)
    if max_items is not None:
        cleaned = cleaned[:max_items]

    if not cleaned:
        return ""

    if not use_and or len(cleaned) == 1:
        return ", ".join(cleaned)

    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"

    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def normalise_description_for_phrase(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""

    cleaned = cleaned.rstrip(".")
    if cleaned[0].isupper():
        cleaned = cleaned[0].lower() + cleaned[1:]

    if cleaned.startswith(("a ", "an ", "the ")):
        return cleaned

    return f"a {cleaned}"


def build_song_level_prompt(global_state: GlobalVideoState) -> PromptLayer:
    style = global_state.style_profile.visual_style.value
    ambience = global_state.style_profile.ambience.value
    palette = format_list(global_state.style_profile.palette, max_items=4, use_and=True)
    lighting = global_state.style_profile.lighting or "balanced"

    motifs = format_list(global_state.recurring_motifs, max_items=4, use_and=True)
    environments = format_list([env.name for env in global_state.environments], max_items=3, use_and=True)

    character_desc = ""
    if global_state.characters:
        main_character = global_state.characters[0]
        if main_character.description:
            character_desc = normalise_description_for_phrase(main_character.description)

    clause_parts = [
        f"A {ambience} {style} music video",
        f"with {lighting} lighting",
    ]

    if palette:
        clause_parts.append(f"a palette of {palette}")
    if character_desc:
        clause_parts.append(f"featuring {character_desc}")
    if environments:
        clause_parts.append(f"set across {environments}")
    if motifs:
        clause_parts.append(f"with recurring motifs of {motifs}")

    summary = ", ".join(clause_parts) + "."

    tokens = dedupe_preserve_order([
        style,
        ambience,
        lighting,
        *global_state.style_profile.palette[:4],
        *global_state.recurring_motifs[:4],
    ])

    return PromptLayer(summary=summary, tokens=tokens)


def build_section_prompt(
    segment: LyricSegment,
    section_analyses: List[LyricAnalysis],
) -> PromptLayer:
    section_name = segment.section_label or segment.section_type.value

    ambience_counts = defaultdict(int)
    energy_counts = defaultdict(int)
    theme_counts = defaultdict(int)

    for analysis in section_analyses:
        ambience_counts[analysis.visual_attributes.ambience.value] += 1
        energy_counts[analysis.visual_attributes.energy.value] += 1
        for theme in analysis.themes:
            theme_counts[theme] += 1

    dominant_ambience = max(ambience_counts, key=ambience_counts.get) if ambience_counts else "neutral"
    dominant_energy = max(energy_counts, key=energy_counts.get) if energy_counts else "medium"
    dominant_themes = [
        theme for theme, _ in sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    ]
    dominant_themes = dedupe_preserve_order(dominant_themes)

    repeat_note = ""
    if segment.repeat_index > 0:
        repeat_note = (
            " This is a repeated lyrical moment, so character, environment, and motif continuity "
            "should be reinforced rather than reimagined."
        )

    theme_phrase = format_list(dominant_themes, use_and=True) if dominant_themes else "continuity"

    summary = (
        f"The {section_name} section should feel {dominant_ambience} with {dominant_energy} energy, "
        f"emphasising themes of {theme_phrase}."
        f"{repeat_note}"
    )

    tokens = dedupe_preserve_order([
        section_name,
        dominant_ambience,
        dominant_energy,
        *dominant_themes,
    ])

    return PromptLayer(summary=summary, tokens=tokens)


def build_line_prompt(
    segment: LyricSegment,
    analysis: LyricAnalysis,
) -> PromptLayer:
    imagery_items = dedupe_preserve_order(analysis.visual_attributes.imagery[:4])
    motif_items = dedupe_preserve_order(analysis.visual_attributes.motifs[:4])
    theme_items = dedupe_preserve_order(analysis.themes[:3])

    imagery = format_list(imagery_items, use_and=True)
    motifs = format_list(motif_items, use_and=True)
    themes = format_list(theme_items, use_and=True)

    emotion = analysis.emotion.primary_emotion
    camera = analysis.visual_attributes.camera_style or "steady cinematic framing"

    if imagery:
        depict_phrase = f"This line should depict {imagery}"
    else:
        depict_phrase = "This line should use symbolic or atmospheric imagery"

    summary_parts = [
        depict_phrase,
        f"with a mood of {emotion}",
        f"reflecting themes of {themes if themes else 'emotional ambiguity'}",
        f"using {camera}",
    ]

    if motifs:
        summary_parts.append(f"while reinforcing motifs such as {motifs}")

    if segment.repeat_index > 0:
        summary_parts.append(
            "and should visually echo its earlier occurrence with stronger continuity"
        )

    summary = ", ".join(summary_parts) + "."

    # analysis.keywords are raw lyric tokens and may include non-visual words.
    # imagery_items and motif_items are already visually filtered, so they
    # capture the same content without the noise.
    tokens = dedupe_preserve_order([
        *imagery_items,
        *motif_items,
        emotion,
        *theme_items,
    ])

    return PromptLayer(summary=summary, tokens=tokens)


def assemble_final_prompt(
    song_level: PromptLayer,
    section_level: PromptLayer,
    line_level: PromptLayer,
    global_state: GlobalVideoState,
    analysis: LyricAnalysis,
) -> str:
    negative_terms = format_list(
        global_state.style_profile.negative_prompt_terms,
        max_items=5,
        use_and=True,
    )

    prompt_parts = [
        song_level.summary,
        section_level.summary,
        line_level.summary,
        f"Narrative role: {analysis.narrative_role.value}.",
    ]

    if global_state.continuity_rules:
        selected_rules = global_state.continuity_rules[:3]
        prompt_parts.append("Continuity requirements: " + " ".join(selected_rules))

    if negative_terms:
        prompt_parts.append(f"Avoid: {negative_terms}.")

    return " ".join(prompt_parts)


def build_prompt_packages(
    segments: List[LyricSegment],
    analyses: List[LyricAnalysis],
    global_state: GlobalVideoState,
) -> List[PromptPackage]:
    if len(segments) != len(analyses):
        raise ValueError("segments and analyses must have the same length")

    song_level = build_song_level_prompt(global_state)

    analysis_by_segment_id = {analysis.segment_id: analysis for analysis in analyses}
    section_analysis_map: Dict[str, List[LyricAnalysis]] = defaultdict(list)

    for segment in segments:
        key = segment.section_label or segment.section_type.value
        section_analysis_map[key].append(analysis_by_segment_id[segment.segment_id])

    packages: List[PromptPackage] = []

    for segment, analysis in zip(segments, analyses):
        section_key = segment.section_label or segment.section_type.value

        section_level = build_section_prompt(
            segment=segment,
            section_analyses=section_analysis_map[section_key],
        )
        line_level = build_line_prompt(segment, analysis)

        final_prompt = assemble_final_prompt(
            song_level=song_level,
            section_level=section_level,
            line_level=line_level,
            global_state=global_state,
            analysis=analysis,
        )

        package = PromptPackage(
            segment_id=segment.segment_id,
            song_level=song_level,
            section_level=section_level,
            line_level=line_level,
            final_prompt=final_prompt,
            negative_prompt=format_list(
                global_state.style_profile.negative_prompt_terms,
                use_and=True,
            ),
            target_duration=segment.time.duration,
            seed_reference=None,
        )

        packages.append(package)

    return packages