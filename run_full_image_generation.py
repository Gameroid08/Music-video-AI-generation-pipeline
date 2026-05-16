from pathlib import Path

from analysis.lyric_segmenter import segment_lyrics_file
from analysis.lyric_analyser import analyse_segments
from analysis.state_builder import build_global_video_state
from analysis.prompt_builder import build_prompt_packages
from analysis.continuity_manager import (
    build_continuity_plans,
    apply_continuity_to_prompt_packages,
)
from analysis.llama_refiner import try_refine_prompt_package_with_llama
from core.schemas import GenerationConfig, SongMetadata
from generation.image_generator import HFInferenceImageGenerator


# ----------------------------
# Paths
# ----------------------------
LYRICS_FILE = Path("data/lyrics/song_lyrics.txt")
OUTPUT_DIR = Path("outputs/images")

# Put your actual audio metadata here if useful for record-keeping
metadata = SongMetadata(
    title="Example Song",
    artist="Example Artist",
    genre="electronic",
    duration_seconds=180.0,
    language="english",
)

generation_config = GenerationConfig(
    model_name="stabilityai/stable-diffusion-xl-base-1.0",
    width=1024,
    height=576,
    fps=24,
    steps=30,
    guidance_scale=7.5,
    seed=42,
    clip_duration_seconds=4.0,
)

# Replace with your real Hugging Face token
HF_TOKEN = "YOUR_HF_TOKEN_HERE"

# Ollama model name confirmed on your machine
LLAMA_MODEL_NAME = "llama3:latest"

# Limit how many segments get Llama refinement in one run
MAX_LLAMA_REFINEMENTS = 4


def should_refine_with_llama(segment, analysis) -> bool:
    """
    Selective refinement policy.

    Llama is expensive locally, so only use it where it adds the most value:
    - repeated lines
    - chorus lines
    - more abstract lines
    """
    if segment.repeat_index > 0:
        return True
    if segment.section_type.value == "chorus":
        return True
    if analysis.literal_vs_abstract >= 0.5:
        return True
    return False


def main() -> None:
    if HF_TOKEN == "YOUR_HF_TOKEN_HERE":
        raise ValueError("Please set your Hugging Face token in HF_TOKEN before running.")

    print("=" * 80)
    print("FULL IMAGE GENERATION PIPELINE STARTING")

    segments = segment_lyrics_file(LYRICS_FILE, input_format="sectioned")
    print(f"[pipeline] Loaded {len(segments)} lyric segments from {LYRICS_FILE}")

    analyses = analyse_segments(segments)
    print(f"[pipeline] Analysed {len(analyses)} lyric segments")

    global_state = build_global_video_state(metadata, segments, analyses)
    print("[pipeline] Built global video state")

    prompt_packages = build_prompt_packages(segments, analyses, global_state)
    print(f"[pipeline] Built {len(prompt_packages)} baseline prompt packages")

    continuity_plans = build_continuity_plans(
        segments=segments,
        analyses=analyses,
        global_state=global_state,
        generation_config=generation_config,
    )
    print(f"[pipeline] Built {len(continuity_plans)} continuity plans")

    prompt_packages = apply_continuity_to_prompt_packages(
        prompt_packages=prompt_packages,
        continuity_plans=continuity_plans,
        global_state=global_state,
    )
    print("[pipeline] Applied continuity plans to prompt packages")

    refined_packages = []
    llama_calls_used = 0

    for segment, package, analysis in zip(segments, prompt_packages, analyses):
        use_llama = (
            llama_calls_used < MAX_LLAMA_REFINEMENTS
            and should_refine_with_llama(segment, analysis)
        )

        if use_llama:
            print(f"[llama] Refining {segment.segment_id} ...")
            refined = try_refine_prompt_package_with_llama(
                prompt_package=package,
                analysis=analysis,
                global_state=global_state,
                model_name=LLAMA_MODEL_NAME,
            )
            if refined.final_prompt != package.final_prompt:
                llama_calls_used += 1
                print(f"[llama] Refinement applied to {segment.segment_id}")
            else:
                print(f"[llama] Baseline retained for {segment.segment_id}")
        else:
            refined = package
            print(f"[llama] Skipping refinement for {segment.segment_id}")

        refined_packages.append(refined)

    print(f"[pipeline] Total Llama refinements used: {llama_calls_used}")

    generator = HFInferenceImageGenerator(
        hf_token=HF_TOKEN,
        model_name=generation_config.model_name,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for segment, package, analysis in zip(segments, refined_packages, analyses):
        print("=" * 80)
        print(f"[generation] Generating image for {segment.segment_id}")

        result = generator.generate_image(
            prompt_package=package,
            generation_config=generation_config,
            output_dir=OUTPUT_DIR,
            analysis=analysis,
            global_state=global_state,
        )

        print(f"[generation] Saved to: {result.output_path}")
        print(f"[generation] Seed used: {result.seed_used}")
        print(f"[generation] Prompt used: {result.prompt_used}")

    print("=" * 80)
    print("FULL IMAGE GENERATION COMPLETE")
    print(f"Images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()