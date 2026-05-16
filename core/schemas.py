from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional
import json


class NarrativeRole(str, Enum):
    INTRO = "intro"
    SETUP = "setup"
    BUILD = "build"
    CHORUS = "chorus"
    CLIMAX = "climax"
    REFLECTION = "reflection"
    OUTRO = "outro"
    UNKNOWN = "unknown"


class DramaticAct(str, Enum):
    """
    Four-act dramatic structure mapped to position within the song.

    Based on the classic dramatic arc (exposition → rising action → climax →
    resolution) adapted for music video storytelling.  Position thresholds:

        0.00 – 0.25  BEGINNING   exposition, world-building, introduction
        0.25 – 0.60  RISING      rising tension, complication, development
        0.60 – 0.80  CLIMAX      peak intensity, crisis, turning point
        0.80 – 1.00  RESOLUTION  denouement, release, emotional landing
    """
    BEGINNING  = "beginning"
    RISING     = "rising"
    CLIMAX     = "climax"
    RESOLUTION = "resolution"


class EnergyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VisualStyle(str, Enum):
    CINEMATIC = "cinematic"
    DREAMLIKE = "dreamlike"
    SURREAL = "surreal"
    REALISTIC = "realistic"
    ANIMATED = "animated"
    ABSTRACT = "abstract"
    CYBERPUNK = "cyberpunk"
    VINTAGE = "vintage"


class Ambience(str, Enum):
    DARK = "dark"
    MOODY = "moody"
    HOPEFUL = "hopeful"
    WARM = "warm"
    COLD = "cold"
    ETHEREAL = "ethereal"
    MELANCHOLIC = "melancholic"
    INTENSE = "intense"
    NEUTRAL = "neutral"


class SectionType(str, Enum):
    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    CHORUS = "chorus"
    BRIDGE = "bridge"
    OUTRO = "outro"
    INSTRUMENTAL = "instrumental"
    HOOK = "hook"
    UNKNOWN = "unknown"


@dataclass
class TimeRange:
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("TimeRange.start must be >= 0")
        if self.end <= self.start:
            raise ValueError("TimeRange.end must be greater than start")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SongMetadata:
    title: str
    artist: Optional[str] = None
    genre: Optional[str] = None
    duration_seconds: Optional[float] = None
    language: Optional[str] = None
    bpm: Optional[float] = None
    lyrics_source: Optional[str] = None
    timestamps_source: Optional[str] = None
    singer_gender: Optional[str] = None   # "female" | "male" | "non-binary" | None
    you_gender: Optional[str] = None      # gender of person addressed as "you"

    def __post_init__(self) -> None:
        self.title = self.title.strip()
        if not self.title:
            raise ValueError("SongMetadata.title cannot be empty")

        if self.artist is not None:
            self.artist = self.artist.strip()
        if self.genre is not None:
            self.genre = self.genre.strip()
        if self.language is not None:
            self.language = self.language.strip()
        if self.lyrics_source is not None:
            self.lyrics_source = self.lyrics_source.strip()
        if self.timestamps_source is not None:
            self.timestamps_source = self.timestamps_source.strip()

        if self.duration_seconds is not None and self.duration_seconds <= 0:
            raise ValueError("SongMetadata.duration_seconds must be > 0")
        if self.bpm is not None and self.bpm <= 0:
            raise ValueError("SongMetadata.bpm must be > 0")


@dataclass
class LyricSegment:
    segment_id: str
    text: str
    time: TimeRange
    section_type: SectionType = SectionType.UNKNOWN
    section_label: Optional[str] = None
    line_index: Optional[int] = None
    repeat_index: int = 0

    def __post_init__(self) -> None:
        self.segment_id = self.segment_id.strip()
        self.text = self.text.strip()

        if not self.segment_id:
            raise ValueError("LyricSegment.segment_id cannot be empty")
        if not self.text:
            raise ValueError("LyricSegment.text cannot be empty")

        if self.section_label is not None:
            self.section_label = self.section_label.strip()

        if self.line_index is not None and self.line_index < 0:
            raise ValueError("LyricSegment.line_index must be >= 0")
        if self.repeat_index < 0:
            raise ValueError("LyricSegment.repeat_index must be >= 0")


@dataclass
class EmotionProfile:
    primary_emotion: str
    secondary_emotion: Optional[str] = None
    valence: float = 0.0
    arousal: float = 0.0
    intensity: float = 0.0

    def __post_init__(self) -> None:
        self.primary_emotion = self.primary_emotion.strip().lower()
        if not self.primary_emotion:
            raise ValueError("EmotionProfile.primary_emotion cannot be empty")

        if self.secondary_emotion is not None:
            self.secondary_emotion = self.secondary_emotion.strip().lower()

        if not (-1.0 <= self.valence <= 1.0):
            raise ValueError("EmotionProfile.valence must be between -1.0 and 1.0")
        if not (0.0 <= self.arousal <= 1.0):
            raise ValueError("EmotionProfile.arousal must be between 0.0 and 1.0")
        if not (0.0 <= self.intensity <= 1.0):
            raise ValueError("EmotionProfile.intensity must be between 0.0 and 1.0")


@dataclass
class VisualAttributes:
    imagery: List[str] = field(default_factory=list)
    motifs: List[str] = field(default_factory=list)
    lighting: Optional[str] = None
    colour_palette: List[str] = field(default_factory=list)
    camera_style: Optional[str] = None
    ambience: Ambience = Ambience.NEUTRAL
    energy: EnergyLevel = EnergyLevel.MEDIUM

    def __post_init__(self) -> None:
        self.imagery = [x.strip() for x in self.imagery if x.strip()]
        self.motifs = [x.strip() for x in self.motifs if x.strip()]
        self.colour_palette = [x.strip() for x in self.colour_palette if x.strip()]

        if self.lighting is not None:
            self.lighting = self.lighting.strip()
        if self.camera_style is not None:
            self.camera_style = self.camera_style.strip()


@dataclass
class LyricAnalysis:
    segment_id: str
    cleaned_text: str
    keywords: List[str]
    themes: List[str]
    emotion: EmotionProfile
    narrative_role: NarrativeRole = NarrativeRole.UNKNOWN
    visual_attributes: VisualAttributes = field(default_factory=VisualAttributes)
    literal_vs_abstract: float = 0.5
    confidence: float = 0.5
    dramatic_act: DramaticAct = DramaticAct.BEGINNING

    def __post_init__(self) -> None:
        self.segment_id = self.segment_id.strip()
        self.cleaned_text = self.cleaned_text.strip()
        self.keywords = [x.strip() for x in self.keywords if x.strip()]
        self.themes = [x.strip() for x in self.themes if x.strip()]

        if not self.segment_id:
            raise ValueError("LyricAnalysis.segment_id cannot be empty")
        if not self.cleaned_text:
            raise ValueError("LyricAnalysis.cleaned_text cannot be empty")
        if not (0.0 <= self.literal_vs_abstract <= 1.0):
            raise ValueError("LyricAnalysis.literal_vs_abstract must be between 0.0 and 1.0")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("LyricAnalysis.confidence must be between 0.0 and 1.0")


@dataclass
class CharacterState:
    character_id: str
    name: Optional[str] = None
    description: str = ""
    appearance_tokens: List[str] = field(default_factory=list)
    wardrobe_tokens: List[str] = field(default_factory=list)
    consistency_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.character_id = self.character_id.strip()
        if not self.character_id:
            raise ValueError("CharacterState.character_id cannot be empty")

        if self.name is not None:
            self.name = self.name.strip()
        self.description = self.description.strip()
        self.appearance_tokens = [x.strip() for x in self.appearance_tokens if x.strip()]
        self.wardrobe_tokens = [x.strip() for x in self.wardrobe_tokens if x.strip()]
        self.consistency_notes = [x.strip() for x in self.consistency_notes if x.strip()]


@dataclass
class EnvironmentState:
    environment_id: str
    name: str
    description: str = ""
    recurring_elements: List[str] = field(default_factory=list)
    palette: List[str] = field(default_factory=list)
    lighting: Optional[str] = None

    def __post_init__(self) -> None:
        self.environment_id = self.environment_id.strip()
        self.name = self.name.strip()

        if not self.environment_id:
            raise ValueError("EnvironmentState.environment_id cannot be empty")
        if not self.name:
            raise ValueError("EnvironmentState.name cannot be empty")

        self.description = self.description.strip()
        self.recurring_elements = [x.strip() for x in self.recurring_elements if x.strip()]
        self.palette = [x.strip() for x in self.palette if x.strip()]

        if self.lighting is not None:
            self.lighting = self.lighting.strip()


@dataclass
class StyleProfile:
    visual_style: VisualStyle = VisualStyle.CINEMATIC
    ambience: Ambience = Ambience.NEUTRAL
    palette: List[str] = field(default_factory=list)
    lighting: Optional[str] = None
    texture_words: List[str] = field(default_factory=list)
    negative_prompt_terms: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.palette = [x.strip() for x in self.palette if x.strip()]
        self.texture_words = [x.strip() for x in self.texture_words if x.strip()]
        self.negative_prompt_terms = [x.strip() for x in self.negative_prompt_terms if x.strip()]

        if self.lighting is not None:
            self.lighting = self.lighting.strip()


@dataclass
class SongContext:
    """
    Song-level visual context — the global aesthetic backdrop for every prompt.

    Computed once from all lyrics + genre before any image generation begins.
    Ensures all generated images share a consistent visual personality that
    matches what the whole song actually *feels* like (e.g. warm pastoral for
    Jack Johnson vs. neon urban for a synth-pop track) rather than deriving
    colour/mood from per-word sentiment scoring alone.
    """
    setting:       str            = ""          # e.g. "outdoor nature, gentle landscape"
    palette:       List[str]      = field(default_factory=list)   # e.g. ["warm amber", "soft green"]
    lighting:      str            = "cinematic lighting"          # e.g. "soft natural daylight"
    aesthetic:     str            = ""          # short style phrase injected into every prompt
    art_direction: str            = ""          # medium / rendering style, e.g. "warm film photography"
    dominant_mood: str            = "neutral"
    sentiment_arc: str            = "stable"    # "ascending" | "descending" | "arc_up" | "arc_down" | "stable"

    def __post_init__(self) -> None:
        self.setting       = self.setting.strip()
        self.lighting      = self.lighting.strip()
        self.aesthetic     = self.aesthetic.strip()
        self.art_direction = self.art_direction.strip()
        self.dominant_mood = self.dominant_mood.strip()
        self.palette       = [x.strip() for x in self.palette if x.strip()]


@dataclass
class AcousticContext:
    """
    Visual attributes derived from audio signal analysis alone — no lyrics needed.

    Computed once per song from five librosa features: tempo, mode (major/minor),
    RMS energy, spectral centroid (brightness), and onset density.  Used in two
    ways:

    1. **Fallback for sparse lyrics** — when a lyric line is a pure vocalisation
       ("woahhh oh oh", "na na na") or contains no extractable visual nouns,
       ``scene_hint``, ``palette_hint``, and ``lighting_hint`` substitute for
       the missing lyric-derived content.

    2. **Primary source for instrumental songs** — when there are no lyrics at
       all, every prompt is built entirely from the acoustic descriptors.

    All values are CPU-computed via librosa (no GPU, no ML model, no API call).
    """
    tempo_bpm:      float     = 0.0
    mode:           str       = "unknown"    # "major" | "minor" | "unknown"
    energy_level:   str       = "medium"     # "low" | "medium" | "high"
    brightness:     str       = "balanced"   # "warm" | "balanced" | "bright"
    onset_density:  str       = "moderate"   # "sparse" | "moderate" | "dense"
    energy_dynamic: str       = "consistent" # "consistent" | "building" | "volatile"

    # Derived visual descriptors — fed directly into the prompt condenser
    palette_hint:   List[str] = field(default_factory=list)
    lighting_hint:  str       = "cinematic lighting"
    scene_hint:     str       = ""
    motion_hint:    str       = "smooth cinematic motion"

    def __post_init__(self) -> None:
        self.palette_hint = [x.strip() for x in self.palette_hint if x.strip()]


@dataclass
class VerseContext:
    """
    Per-segment narrative context derived from the verse/section it belongs to.

    When a verse follows a recognisable narrative arc (dream→waking, memory
    surfacing, journey, etc.), each segment gets a scene_modifier phrase and
    an svd_motion_hint that together make the images tell a story across the
    verse rather than being isolated unrelated shots.
    """
    section_label:      str   = ""
    arc_type:           str   = "none"    # "dream", "waking", "memory", "journey", "romance", "longing", "none"
    narrative_position: float = 0.5       # 0.0 = opening, 1.0 = resolving
    scene_modifier:     str   = ""        # injected into prompt e.g. "ethereal dreamlike haze"
    svd_motion_hint:    int   = 80        # motion_bucket_id for this clip (50–100)


@dataclass
class GlobalVideoState:
    style_profile: StyleProfile = field(default_factory=StyleProfile)
    characters: List[CharacterState] = field(default_factory=list)
    environments: List[EnvironmentState] = field(default_factory=list)
    recurring_motifs: List[str] = field(default_factory=list)
    narrative_arc: List[str] = field(default_factory=list)
    continuity_rules: List[str] = field(default_factory=list)
    song_context: Optional[SongContext] = None       # set by build_global_video_state()
    verse_contexts: Dict[str, VerseContext] = field(default_factory=dict)
    acoustic_context: Optional[AcousticContext] = None  # set when audio_path provided

    def __post_init__(self) -> None:
        self.recurring_motifs = [x.strip() for x in self.recurring_motifs if x.strip()]
        self.narrative_arc = [x.strip() for x in self.narrative_arc if x.strip()]
        self.continuity_rules = [x.strip() for x in self.continuity_rules if x.strip()]

    def get_character(self, character_id: str) -> Optional[CharacterState]:
        for character in self.characters:
            if character.character_id == character_id:
                return character
        return None

    def get_environment(self, environment_id: str) -> Optional[EnvironmentState]:
        for environment in self.environments:
            if environment.environment_id == environment_id:
                return environment
        return None


@dataclass
class GenerationConfig:
    model_name: str
    width: int = 1024
    height: int = 576
    fps: int = 24
    steps: int = 30
    guidance_scale: float = 7.5
    seed: Optional[int] = None
    clip_duration_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        self.model_name = self.model_name.strip()
        if not self.model_name:
            raise ValueError("GenerationConfig.model_name cannot be empty")

        if self.width <= 0:
            raise ValueError("GenerationConfig.width must be > 0")
        if self.height <= 0:
            raise ValueError("GenerationConfig.height must be > 0")
        if self.fps <= 0:
            raise ValueError("GenerationConfig.fps must be > 0")
        if self.steps <= 0:
            raise ValueError("GenerationConfig.steps must be > 0")
        if self.guidance_scale <= 0:
            raise ValueError("GenerationConfig.guidance_scale must be > 0")
        if self.clip_duration_seconds is not None and self.clip_duration_seconds <= 0:
            raise ValueError("GenerationConfig.clip_duration_seconds must be > 0")


@dataclass
class PromptLayer:
    summary: str
    tokens: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.summary = self.summary.strip()
        if not self.summary:
            raise ValueError("PromptLayer.summary cannot be empty")
        self.tokens = [x.strip() for x in self.tokens if x.strip()]


@dataclass
class PromptPackage:
    segment_id: str
    song_level: PromptLayer
    section_level: PromptLayer
    line_level: PromptLayer
    final_prompt: str
    negative_prompt: str = ""
    target_duration: Optional[float] = None
    seed_reference: Optional[int] = None
    # When set by the Prompt Review tab, this overrides condense_for_image_generation
    # so the user's edited text is sent to the model verbatim.
    user_edited_prompt: Optional[str] = None

    def __post_init__(self) -> None:
        self.segment_id = self.segment_id.strip()
        self.final_prompt = self.final_prompt.strip()
        self.negative_prompt = self.negative_prompt.strip()

        if not self.segment_id:
            raise ValueError("PromptPackage.segment_id cannot be empty")
        if not self.final_prompt:
            raise ValueError("PromptPackage.final_prompt cannot be empty")
        if self.target_duration is not None and self.target_duration <= 0:
            raise ValueError("PromptPackage.target_duration must be > 0")


@dataclass
class ProjectStateBundle:
    metadata: Optional[SongMetadata] = None
    generation_config: Optional[GenerationConfig] = None
    segments: List[LyricSegment] = field(default_factory=list)
    analyses: List[LyricAnalysis] = field(default_factory=list)
    global_video_state: Optional[GlobalVideoState] = None
    prompt_packages: List[PromptPackage] = field(default_factory=list)
    continuity_plans: List[ContinuityPlan] = field(default_factory=list)

@dataclass
class ContinuityPlan:
    segment_id: str
    seed: Optional[int] = None
    reference_segment_id: Optional[str] = None
    continuity_strength: float = 0.5
    reuse_character_identity: bool = True
    reuse_environment: bool = True
    reuse_motifs: bool = True
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.segment_id.strip():
            raise ValueError("ContinuityPlan.segment_id cannot be empty")
        if not (0.0 <= self.continuity_strength <= 1.0):
            raise ValueError("ContinuityPlan.continuity_strength must be between 0.0 and 1.0")
        self.notes = [x.strip() for x in self.notes if x.strip()]


def to_dict(obj: Any) -> Dict[str, Any]:
    return asdict(obj)


def save_json(obj: Any, filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(asdict(obj), f, indent=2, ensure_ascii=False)


def song_metadata_from_dict(data: Dict[str, Any]) -> SongMetadata:
    return SongMetadata(**data)


def lyric_segment_from_dict(data: Dict[str, Any]) -> LyricSegment:
    return LyricSegment(
        segment_id=data["segment_id"],
        text=data["text"],
        time=TimeRange(**data["time"]),
        section_type=SectionType(data.get("section_type", SectionType.UNKNOWN)),
        section_label=data.get("section_label"),
        line_index=data.get("line_index"),
        repeat_index=data.get("repeat_index", 0),
    )


def emotion_profile_from_dict(data: Dict[str, Any]) -> EmotionProfile:
    return EmotionProfile(**data)


def visual_attributes_from_dict(data: Dict[str, Any]) -> VisualAttributes:
    return VisualAttributes(
        imagery=data.get("imagery", []),
        motifs=data.get("motifs", []),
        lighting=data.get("lighting"),
        colour_palette=data.get("colour_palette", []),
        camera_style=data.get("camera_style"),
        ambience=Ambience(data.get("ambience", Ambience.NEUTRAL)),
        energy=EnergyLevel(data.get("energy", EnergyLevel.MEDIUM)),
    )


def lyric_analysis_from_dict(data: Dict[str, Any]) -> LyricAnalysis:
    return LyricAnalysis(
        segment_id=data["segment_id"],
        cleaned_text=data["cleaned_text"],
        keywords=data.get("keywords", []),
        themes=data.get("themes", []),
        emotion=emotion_profile_from_dict(data["emotion"]),
        narrative_role=NarrativeRole(data.get("narrative_role", NarrativeRole.UNKNOWN)),
        visual_attributes=visual_attributes_from_dict(data.get("visual_attributes", {})),
        literal_vs_abstract=data.get("literal_vs_abstract", 0.5),
        confidence=data.get("confidence", 0.5),
        dramatic_act=DramaticAct(data.get("dramatic_act", DramaticAct.BEGINNING)),
    )


def character_state_from_dict(data: Dict[str, Any]) -> CharacterState:
    return CharacterState(**data)


def environment_state_from_dict(data: Dict[str, Any]) -> EnvironmentState:
    return EnvironmentState(**data)


def style_profile_from_dict(data: Dict[str, Any]) -> StyleProfile:
    return StyleProfile(
        visual_style=VisualStyle(data.get("visual_style", VisualStyle.CINEMATIC)),
        ambience=Ambience(data.get("ambience", Ambience.NEUTRAL)),
        palette=data.get("palette", []),
        lighting=data.get("lighting"),
        texture_words=data.get("texture_words", []),
        negative_prompt_terms=data.get("negative_prompt_terms", []),
    )


def global_video_state_from_dict(data: Dict[str, Any]) -> GlobalVideoState:
    return GlobalVideoState(
        style_profile=style_profile_from_dict(data.get("style_profile", {})),
        characters=[character_state_from_dict(x) for x in data.get("characters", [])],
        environments=[environment_state_from_dict(x) for x in data.get("environments", [])],
        recurring_motifs=data.get("recurring_motifs", []),
        narrative_arc=data.get("narrative_arc", []),
        continuity_rules=data.get("continuity_rules", []),
    )


def generation_config_from_dict(data: Dict[str, Any]) -> GenerationConfig:
    return GenerationConfig(**data)


def prompt_layer_from_dict(data: Dict[str, Any]) -> PromptLayer:
    return PromptLayer(
        summary=data["summary"],
        tokens=data.get("tokens", []),
    )


def prompt_package_from_dict(data: Dict[str, Any]) -> PromptPackage:
    return PromptPackage(
        segment_id=data["segment_id"],
        song_level=prompt_layer_from_dict(data["song_level"]),
        section_level=prompt_layer_from_dict(data["section_level"]),
        line_level=prompt_layer_from_dict(data["line_level"]),
        final_prompt=data["final_prompt"],
        negative_prompt=data.get("negative_prompt", ""),
        target_duration=data.get("target_duration"),
        seed_reference=data.get("seed_reference"),
    )


def project_state_bundle_from_dict(data: Dict[str, Any]) -> ProjectStateBundle:
    return ProjectStateBundle(
        metadata=(
            song_metadata_from_dict(data["metadata"])
            if data.get("metadata") is not None
            else None
        ),
        generation_config=(
            generation_config_from_dict(data["generation_config"])
            if data.get("generation_config") is not None
            else None
        ),
        segments=[lyric_segment_from_dict(x) for x in data.get("segments", [])],
        analyses=[lyric_analysis_from_dict(x) for x in data.get("analyses", [])],
        global_video_state=(
            global_video_state_from_dict(data["global_video_state"])
            if data.get("global_video_state") is not None
            else None
        ),
        prompt_packages=[prompt_package_from_dict(x) for x in data.get("prompt_packages", [])],
    )


def load_project_state_bundle(filepath: str) -> ProjectStateBundle:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return project_state_bundle_from_dict(data)