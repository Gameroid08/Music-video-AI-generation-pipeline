from pathlib import Path

from analysis.lyric_segmenter import segment_lyrics
from postprocessing.style_editor import StyleEditConfig
from postprocessing.video_assembler import assemble_video_from_segment_images

lyrics = """
[Verse 1]
I walk alone through the empty streets
Searching for signs in the rain
"""

segments = segment_lyrics(lyrics, input_format="sectioned")

style_config = StyleEditConfig(
    brightness=0.95,
    contrast=1.10,
    saturation=0.90,
    warmth=-0.15,
)

result = assemble_video_from_segment_images(
    segments=segments,
    image_dir=Path("outputs/images"),
    output_path=Path("outputs/video/final_video.mp4"),
    audio_path=None,  # set this later if you have an audio file
    style_config=style_config,
    fps=24,
    fade_duration=0.2,
)

print("=" * 80)
print("VIDEO ASSEMBLY RESULT")
print(f"Output path: {result.output_path}")
print(f"Number of clips: {result.num_clips}")
print(f"Total duration: {result.total_duration}")
print(f"Audio attached: {result.audio_attached}")