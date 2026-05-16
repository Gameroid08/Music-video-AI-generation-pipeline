from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional

from core.schemas import (
    ContinuityPlan,
    GenerationConfig,
    GlobalVideoState,
    LyricAnalysis,
    LyricSegment,
    PromptPackage,
)


def _section_key(segment: LyricSegment) -> str:
    return segment.section_label or segment.section_type.value


def _build_section_seed_map(
    segments: List[LyricSegment],
    base_seed: Optional[int],
) -> Dict[str, int]:
    """
    Assign a stable seed per section.
    Repeated occurrences of the same section reuse the same section seed.
    """
    if base_seed is None:
        base_seed = 42

    seed_map: Dict[str, int] = {}
    next_offset = 0

    for segment in segments:
        key = _section_key(segment)
        if key not in seed_map:
            seed_map[key] = base_seed + (next_offset * 101)
            next_offset += 1

    return seed_map


def build_continuity_plans(
    segments: List[LyricSegment],
    analyses: List[LyricAnalysis],
    global_state: GlobalVideoState,
    generation_config: GenerationConfig,
) -> List[ContinuityPlan]:
    if len(segments) != len(analyses):
        raise ValueError("segments and analyses must have the same length")

    section_seed_map = _build_section_seed_map(segments, generation_config.seed)

    first_occurrence_by_text: Dict[str, str] = {}
    plans: List[ContinuityPlan] = []

    for segment, analysis in zip(segments, analyses):
        text_key = analysis.cleaned_text
        section_key = _section_key(segment)

        reference_segment_id = None
        continuity_strength = 0.55
        notes: List[str] = []

        seed = section_seed_map[section_key]

        if segment.repeat_index > 0:
            reference_segment_id = first_occurrence_by_text.get(text_key)
            continuity_strength = 0.9
            notes.append("Repeated lyric line: strongly reuse earlier visual identity.")
            notes.append("Reuse the same section seed for stronger continuity.")
        else:
            if text_key not in first_occurrence_by_text:
                first_occurrence_by_text[text_key] = segment.segment_id

        if segment.section_type.value == "chorus":
            continuity_strength = max(continuity_strength, 0.8)
            notes.append("Chorus section: preserve strong visual continuity across repeats.")

        if global_state.characters:
            notes.append("Preserve main character identity.")

        if global_state.environments:
            notes.append("Preserve core environment selection.")

        if global_state.recurring_motifs:
            notes.append("Preserve recurring motifs where visually appropriate.")

        plan = ContinuityPlan(
            segment_id=segment.segment_id,
            seed=seed,
            reference_segment_id=reference_segment_id,
            continuity_strength=continuity_strength,
            reuse_character_identity=True,
            reuse_environment=True,
            reuse_motifs=True,
            notes=notes,
        )
        plans.append(plan)

    return plans


def apply_continuity_to_prompt_packages(
    prompt_packages: List[PromptPackage],
    continuity_plans: List[ContinuityPlan],
    global_state: GlobalVideoState,
) -> List[PromptPackage]:
    plan_by_segment_id = {plan.segment_id: plan for plan in continuity_plans}
    updated_packages: List[PromptPackage] = []

    for package in prompt_packages:
        plan = plan_by_segment_id.get(package.segment_id)
        if plan is None:
            updated_packages.append(package)
            continue

        continuity_additions: List[str] = []

        if plan.reuse_character_identity and global_state.characters:
            continuity_additions.append("Maintain the same main character identity and silhouette.")

        if plan.reuse_environment and global_state.environments:
            environment_names = _dedupe_preserve_order(
                [env.name for env in global_state.environments[:3]]
            )
            continuity_additions.append(
                f"Keep the environment visually consistent with {', '.join(environment_names)}."
            )

        if plan.reuse_motifs and global_state.recurring_motifs:
            motif_text = _dedupe_preserve_order(global_state.recurring_motifs[:4])
            continuity_additions.append(
                f"Retain recurring motifs such as {', '.join(motif_text)}."
            )

        if plan.reference_segment_id:
            continuity_additions.append(
                f"Visually echo the earlier appearance established in {plan.reference_segment_id}."
            )

        continuity_additions.append(
            f"Continuity strength: {plan.continuity_strength:.2f}."
        )

        extra_text = " ".join(continuity_additions)

        updated_package = replace(
            package,
            final_prompt=f"{package.final_prompt} {extra_text}".strip(),
            seed_reference=plan.seed,
        )
        updated_packages.append(updated_package)

    return updated_packages
