from analysis.lyric_segmenter import segment_lyrics
from analysis.lyric_analyser import analyse_segments
from analysis.state_builder import build_global_video_state
from analysis.prompt_builder import build_prompt_packages
from core.schemas import SongMetadata

lyrics = """
[Verse 1]
I walk alone through the empty streets
Searching for signs in the rain

[Chorus]
Call my name into the night
Pull me closer to the lights

[Chorus]
Call my name into the night
Pull me closer to the lights
"""

metadata = SongMetadata(
    title="Example Song",
    artist="Example Artist",
    genre="electronic",
    duration_seconds=180.0,
    language="english",
)

segments = segment_lyrics(lyrics, input_format="sectioned")
analyses = analyse_segments(segments)
global_state = build_global_video_state(metadata, segments, analyses)
prompt_packages = build_prompt_packages(segments, analyses, global_state)

for package in prompt_packages:
    print("=" * 80)
    print(f"SEGMENT: {package.segment_id}")
    print("\nSONG LEVEL:")
    print(package.song_level.summary)
    print("\nSECTION LEVEL:")
    print(package.section_level.summary)
    print("\nLINE LEVEL:")
    print(package.line_level.summary)
    print("\nFINAL PROMPT:")
    print(package.final_prompt)
    print("\nNEGATIVE PROMPT:")
    print(package.negative_prompt)