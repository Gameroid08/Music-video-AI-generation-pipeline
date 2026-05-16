from __future__ import annotations

import re
from collections import Counter
from typing import List

from analysis.acoustic_analyser import build_acoustic_context
from analysis.section_detector import detect_sections
from analysis.song_analyser import analyse_full_song
from analysis.verse_analyser import build_verse_contexts
from core.schemas import (
    Ambience,
    CharacterState,
    EnvironmentState,
    GlobalVideoState,
    LyricAnalysis,
    LyricSegment,
    SongMetadata,
    StyleProfile,
    VisualStyle,
)


CHARACTER_HINT_WORDS = {
    "he", "she", "they", "we", "you", "lover", "stranger", "angel", "ghost", "child",
    "man", "woman", "girl", "boy", "figure", "voice"
}

ENVIRONMENT_HINTS = {
    "street": "urban street",
    "city": "cityscape",
    "road": "open road",
    "room": "interior room",
    "door": "interior threshold",
    "window": "interior room",
    "ocean": "ocean shore",
    "sky": "open sky",
    "night": "night exterior",
    "rain": "rain-soaked exterior",
    "fog": "foggy exterior",
}


def infer_visual_style(metadata: SongMetadata | None, analyses: List[LyricAnalysis]) -> VisualStyle:
    if metadata and metadata.genre:
        genre = metadata.genre.lower()

        if "electronic" in genre or "synth" in genre or "edm" in genre:
            return VisualStyle.CYBERPUNK
        if "indie" in genre or "rock" in genre or "alternative" in genre:
            return VisualStyle.CINEMATIC
        if "dream" in genre or "ambient" in genre or "shoegaze" in genre:
            return VisualStyle.DREAMLIKE
        if "experimental" in genre or "avant" in genre:
            return VisualStyle.SURREAL
        if "folk" in genre or "acoustic" in genre or "country" in genre:
            return VisualStyle.REALISTIC
        if "pop" in genre or "r&b" in genre or "soul" in genre or "hip" in genre:
            return VisualStyle.CINEMATIC
        if "metal" in genre or "punk" in genre or "hardcore" in genre:
            return VisualStyle.SURREAL

    ambience_counts = Counter(a.visual_attributes.ambience for a in analyses)
    dominant_ambience = ambience_counts.most_common(1)[0][0] if ambience_counts else Ambience.NEUTRAL

    if dominant_ambience == Ambience.ETHEREAL:
        return VisualStyle.DREAMLIKE
    if dominant_ambience == Ambience.MELANCHOLIC:
        return VisualStyle.CINEMATIC
    if dominant_ambience == Ambience.INTENSE:
        return VisualStyle.SURREAL
    return VisualStyle.CINEMATIC


def infer_style_profile(metadata: SongMetadata | None, analyses: List[LyricAnalysis]) -> StyleProfile:
    visual_style = infer_visual_style(metadata, analyses)

    ambience_counts = Counter(a.visual_attributes.ambience for a in analyses)
    dominant_ambience = ambience_counts.most_common(1)[0][0] if ambience_counts else Ambience.NEUTRAL

    palette_counter = Counter()
    lighting_counter = Counter()
    texture_words = []

    for analysis in analyses:
        palette_counter.update(analysis.visual_attributes.colour_palette)
        if analysis.visual_attributes.lighting:
            lighting_counter[analysis.visual_attributes.lighting] += 1

        if "rain" in analysis.visual_attributes.motifs:
            texture_words.append("wet surfaces")
        if "shadow" in analysis.visual_attributes.motifs:
            texture_words.append("deep contrast")
        if "light" in analysis.visual_attributes.motifs:
            texture_words.append("glow")
        if analysis.visual_attributes.ambience == Ambience.MELANCHOLIC:
            texture_words.append("atmospheric haze")

    palette = [colour for colour, _ in palette_counter.most_common(4)]
    lighting = lighting_counter.most_common(1)[0][0] if lighting_counter else "balanced"

    negative_prompt_terms = [
        # General quality
        "blurry", "low quality", "grainy", "overexposed", "ugly",
        "text", "watermark", "logo", "signature",
        # Human anatomy — most common SDXL failure modes
        "extra fingers", "too many fingers", "fused fingers", "malformed hands",
        "deformed hands", "bad hands", "extra limbs", "missing limbs",
        "distorted anatomy", "deformed", "disfigured",
        "bad face", "blurry face", "deformed face", "multiple faces",
        "crossed eyes", "asymmetric eyes",
    ]

    deduped_textures = list(dict.fromkeys(texture_words))

    return StyleProfile(
        visual_style=visual_style,
        ambience=dominant_ambience,
        palette=palette,
        lighting=lighting,
        texture_words=deduped_textures,
        negative_prompt_terms=negative_prompt_terms,
    )


def infer_recurring_motifs(analyses: List[LyricAnalysis]) -> List[str]:
    """
    Prefer visually useful motifs for continuity.
    Even single-occurrence visual cues are often more useful than abstract themes.
    """
    motif_counter = Counter()
    imagery_counter = Counter()
    theme_counter = Counter()

    for analysis in analyses:
        motif_counter.update(analysis.visual_attributes.motifs)
        imagery_counter.update(analysis.visual_attributes.imagery)
        theme_counter.update(analysis.themes)

    repeated_motifs = [motif for motif, count in motif_counter.items() if count >= 2]
    repeated_imagery = [image for image, count in imagery_counter.items() if count >= 2]

    top_visual_fallback = []
    for item, _ in motif_counter.most_common(4):
        if item not in top_visual_fallback:
            top_visual_fallback.append(item)
    for item, _ in imagery_counter.most_common(4):
        if item not in top_visual_fallback:
            top_visual_fallback.append(item)

    repeated_themes = [theme for theme, count in theme_counter.items() if count >= 2]

    combined = repeated_motifs + repeated_imagery

    if len(combined) < 4:
        for item in top_visual_fallback:
            if item not in combined:
                combined.append(item)
            if len(combined) >= 4:
                break

    if len(combined) < 4:
        for theme in repeated_themes:
            if theme not in combined:
                combined.append(theme)
            if len(combined) >= 6:
                break

    return combined[:6]


def infer_environments(analyses: List[LyricAnalysis]) -> List[EnvironmentState]:
    environment_counter = Counter()
    matched_tokens = {}

    for analysis in analyses:
        for token in analysis.visual_attributes.imagery:
            if token in ENVIRONMENT_HINTS:
                env_name = ENVIRONMENT_HINTS[token]
                environment_counter[env_name] += 1
                matched_tokens.setdefault(env_name, []).append(token)

    environments = []
    for index, (env_name, _) in enumerate(environment_counter.most_common(3), start=1):
        recurring_elements = list(dict.fromkeys(matched_tokens.get(env_name, [])))

        environments.append(
            EnvironmentState(
                environment_id=f"env_{index:02d}",
                name=env_name.title(),
                description=f"Recurring environment inferred from lyric imagery: {env_name}.",
                recurring_elements=recurring_elements,
                palette=[],
                lighting=None,
            )
        )

    return environments


_GENDER_WORD = {"female": "woman", "male": "man", "non-binary": "person"}

_YOU_TOKENS = {"you", "your", "yourself", "youre", "youve", "youll"}


def infer_characters(
    segments: List[LyricSegment],
    singer_gender: str = "",
    you_gender: str = "",
    singer_appearance: str = "",
    you_appearance: str = "",
) -> List[CharacterState]:
    """
    Build a 'singer' character and, when lyrics address 'you', a second
    'you' character.  Both receive gender tokens and optional wardrobe
    tokens when the caller supplies them.
    """
    singer_word = _GENDER_WORD.get((singer_gender or "").lower(), "")
    singer_tokens = [singer_word] if singer_word else []
    singer_wardrobe = [t.strip() for t in singer_appearance.split(",") if t.strip()] if singer_appearance else []

    singer_char = CharacterState(
        character_id="singer",
        name="singer",
        description=(
            f"The singer — {singer_word or 'person'} performing the song."
        ),
        appearance_tokens=singer_tokens,
        wardrobe_tokens=singer_wardrobe,
        consistency_notes=[
            "Maintain consistent appearance across all singer-perspective segments."
        ],
    )

    # Detect whether "you" appears anywhere in the lyrics
    you_found = False
    for seg in segments:
        cleaned_words = set(re.sub(r"[^\w\s]", " ", seg.text.lower()).split())
        if cleaned_words & _YOU_TOKENS:
            you_found = True
            break

    if not you_found:
        return [singer_char]

    you_word = _GENDER_WORD.get((you_gender or "").lower(), "")
    you_tokens: List[str] = []
    if you_word:
        you_tokens.append(you_word)
    you_tokens.append("consistent recurring figure")
    you_wardrobe = [t.strip() for t in you_appearance.split(",") if t.strip()] if you_appearance else []

    you_char = CharacterState(
        character_id="you",
        name="you",
        description="The person addressed in the lyrics.",
        appearance_tokens=you_tokens,
        wardrobe_tokens=you_wardrobe,
        consistency_notes=[
            "Maintain consistent appearance for the addressed person across all segments."
        ],
    )

    return [singer_char, you_char]


def infer_narrative_arc(analyses: List[LyricAnalysis]) -> List[str]:
    if not analyses:
        return []

    arc = []

    first = analyses[0].emotion.primary_emotion
    middle = analyses[len(analyses) // 2].emotion.primary_emotion
    last = analyses[-1].emotion.primary_emotion

    arc.append(first)
    if middle != first:
        arc.append(middle)
    if last != middle:
        arc.append(last)

    return arc


def infer_continuity_rules(
    style_profile: StyleProfile,
    motifs: List[str],
    environments: List[EnvironmentState],
    characters: List[CharacterState],
) -> List[str]:
    rules = []

    if characters:
        rules.append("Keep the main character visually consistent across all segments.")

    if environments:
        rules.append("Reuse the same core environments across repeated sections where appropriate.")

    if motifs:
        rules.append("Preserve recurring visual motifs across the video to reinforce thematic continuity.")

    if style_profile.palette:
        rules.append(
            f"Maintain the core palette of {', '.join(style_profile.palette[:3])} unless a major narrative shift occurs."
        )

    if style_profile.lighting:
        rules.append(
            f"Prefer {style_profile.lighting} lighting as the baseline visual treatment."
        )

    rules.append("Allow visual intensity to increase gradually rather than changing abruptly between adjacent segments.")

    return rules


def build_global_video_state(
    metadata: SongMetadata | None,
    segments: List[LyricSegment],
    analyses: List[LyricAnalysis],
    singer_gender: str = "",
    you_gender: str = "",
    singer_appearance: str = "",
    you_appearance: str = "",
    audio_path: str = "",
) -> GlobalVideoState:
    # Label each segment with its structural section type (verse/chorus/bridge…)
    detect_sections(segments)

    style_profile = infer_style_profile(metadata, analyses)
    recurring_motifs = infer_recurring_motifs(analyses)
    environments = infer_environments(analyses)
    characters = infer_characters(
        segments,
        singer_gender=singer_gender,
        you_gender=you_gender,
        singer_appearance=singer_appearance,
        you_appearance=you_appearance,
    )
    narrative_arc = infer_narrative_arc(analyses)
    continuity_rules = infer_continuity_rules(
        style_profile=style_profile,
        motifs=recurring_motifs,
        environments=environments,
        characters=characters,
    )

    # Holistic song-level context: read all lyrics together to derive a
    # consistent visual aesthetic (palette, lighting, style phrase) that is
    # grounded in the song's genre / overall mood rather than per-word scoring.
    song_context = analyse_full_song(analyses, metadata)

    verse_contexts = build_verse_contexts(segments, analyses)

    # Acoustic context — derived from audio signal when an audio file is
    # available.  CPU-only (librosa features), no GPU or ML model required.
    # Returns None silently if librosa is missing or the file can't be loaded.
    acoustic_context = build_acoustic_context(audio_path) if audio_path else None

    return GlobalVideoState(
        style_profile=style_profile,
        characters=characters,
        environments=environments,
        recurring_motifs=recurring_motifs,
        narrative_arc=narrative_arc,
        continuity_rules=continuity_rules,
        song_context=song_context,
        verse_contexts=verse_contexts,
        acoustic_context=acoustic_context,
    )