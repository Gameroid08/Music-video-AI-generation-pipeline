from core.schemas import (
    TimeRange,
    SongMetadata,
    LyricSegment,
    SectionType,
    EmotionProfile,
    VisualAttributes,
    LyricAnalysis,
    NarrativeRole,
    GlobalVideoState,
    StyleProfile,
    VisualStyle,
    Ambience,
    CharacterState,
    EnvironmentState,
    GenerationConfig,
    PromptLayer,
    PromptPackage,
    ProjectStateBundle,
    save_json,
    load_project_state_bundle,
)

metadata = SongMetadata(
    title="Example Song",
    artist="Example Artist",
    genre="electronic",
    duration_seconds=180.0,
    language="english",
    bpm=120,
    lyrics_source="manual input",
    timestamps_source="manual segmentation",
)

generation_config = GenerationConfig(
    model_name="sdxl",
    width=1024,
    height=576,
    fps=24,
    steps=30,
    guidance_scale=7.5,
    seed=42,
    clip_duration_seconds=4.7,
)

segment = LyricSegment(
    segment_id="seg_001",
    text="I walk alone through the empty streets",
    time=TimeRange(12.4, 17.1),
    section_type=SectionType.VERSE,
    section_label="verse_1",
    line_index=0,
)

analysis = LyricAnalysis(
    segment_id="seg_001",
    cleaned_text="i walk alone through the empty streets",
    keywords=["walk", "alone", "empty streets"],
    themes=["isolation", "urban loneliness"],
    emotion=EmotionProfile(
        primary_emotion="sadness",
        secondary_emotion="longing",
        valence=-0.6,
        arousal=0.3,
        intensity=0.5,
    ),
    narrative_role=NarrativeRole.SETUP,
    visual_attributes=VisualAttributes(
        imagery=["empty street", "night city", "solitary figure"],
        motifs=["streetlights", "rain reflections"],
        lighting="low-key neon",
        colour_palette=["blue", "black", "purple"],
        camera_style="slow tracking shot",
        ambience=Ambience.MELANCHOLIC,
    ),
    literal_vs_abstract=0.35,
    confidence=0.82,
)

global_state = GlobalVideoState(
    style_profile=StyleProfile(
        visual_style=VisualStyle.CYBERPUNK,
        ambience=Ambience.MELANCHOLIC,
        palette=["blue", "magenta", "black"],
        lighting="neon night glow",
        texture_words=["wet asphalt", "film grain", "mist"],
        negative_prompt_terms=["blurry face", "extra limbs", "low detail"],
    ),
    characters=[
        CharacterState(
            character_id="protagonist",
            name="main figure",
            description="young adult in a dark coat",
            appearance_tokens=["pale face", "dark hair"],
            wardrobe_tokens=["long dark coat", "boots"],
            consistency_notes=["keep same face shape", "same coat across scenes"],
        )
    ],
    environments=[
        EnvironmentState(
            environment_id="city_night",
            name="Rainy Neon City",
            description="empty urban streets at night with reflective roads",
            recurring_elements=["neon signs", "wet pavement", "fog"],
            palette=["blue", "pink", "black"],
            lighting="neon reflections",
        )
    ],
    recurring_motifs=["rain", "reflections", "isolation"],
    narrative_arc=["loneliness", "disorientation", "acceptance"],
    continuity_rules=[
        "Keep protagonist visually consistent across all segments",
        "Maintain cool neon palette unless climax requires shift",
    ],
)

prompt_package = PromptPackage(
    segment_id="seg_001",
    song_level=PromptLayer(
        summary="A melancholic cyberpunk music video with a lonely protagonist in a rainy neon city.",
        tokens=["cyberpunk", "rainy city", "melancholic", "consistent protagonist"],
    ),
    section_level=PromptLayer(
        summary="Verse section should feel restrained and introspective.",
        tokens=["slow pacing", "quiet emotion", "urban emptiness"],
    ),
    line_level=PromptLayer(
        summary="A solitary figure walking through empty streets at night.",
        tokens=["walking alone", "empty streets", "night", "neon reflections"],
    ),
    final_prompt=(
        "A melancholic cyberpunk music video, consistent protagonist in a dark coat, "
        "rainy neon city at night, empty streets, reflective wet pavement, slow cinematic "
        "tracking shot, subdued emotion, blue and magenta palette, film grain, atmospheric fog."
    ),
    negative_prompt="blurry face, extra limbs, distorted anatomy, low detail",
    target_duration=4.7,
    seed_reference=42,
)

bundle = ProjectStateBundle(
    metadata=metadata,
    generation_config=generation_config,
    segments=[segment],
    analyses=[analysis],
    global_video_state=global_state,
    prompt_packages=[prompt_package],
)

save_json(bundle, "example_project_state.json")
print("Saved example_project_state.json successfully.")

loaded_bundle = load_project_state_bundle("example_project_state.json")
print("Loaded bundle successfully.")
print(loaded_bundle.metadata.title)
print(loaded_bundle.generation_config.model_name)
print(loaded_bundle.segments[0].section_type)
print(loaded_bundle.global_video_state.style_profile.visual_style)
print(loaded_bundle.analyses[0].emotion.primary_emotion)