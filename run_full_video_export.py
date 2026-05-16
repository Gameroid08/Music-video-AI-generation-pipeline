from pathlib import Path

from analysis.lyric_segmenter import segment_lyrics_file
from postprocessing.style_editor import StyleEditConfig
from postprocessing.video_assembler import assemble_video_from_segment_images

# Update these paths for your project
LYRICS_FILE = Path("data/lyrics/song_lyrics.txt")
IMAGE_DIR = Path("outputs/images")
AUDIO_FILE = Path("data/audio/song.mp3")
OUTPUT_VIDEO = Path("outputs/video/final_video.mp4")

segments = segment_lyrics_file(LYRICS_FILE, input_format="sectioned")

style_config = StyleEditConfig(
    brightness=0.97,
    contrast=1.08,
    saturation=0.92,
    warmth=-0.10,
)

result = assemble_video_from_segment_images(
    segments=segments,
    image_dir=IMAGE_DIR,
    output_path=OUTPUT_VIDEO,
    audio_path=AUDIO_FILE,
    style_config=style_config,
    fps=24,
)

print("=" * 80)
print("FINAL VIDEO EXPORT COMPLETE")
print(f"Output path: {result.output_path}")
print(f"Number of clips: {result.num_clips}")
print(f"Total duration: {result.total_duration}")
print(f"Audio attached: {result.audio_attached}")