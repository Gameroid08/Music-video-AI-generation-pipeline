"""
analysis/scene_expander.py
Converts sparse lyric-derived keywords into rich cinematic visual scene
descriptions before they reach the image / video generation model.

Problem
-------
The lyric analyser's keyword extractor is fast and interpretable but
produces tokens that are too sparse for a diffusion model to resolve into
a coherent scene:

    "I'm a hot air balloon that could go to space"
        → keyword extraction: "hot air balloon space"
        → what a model needs:  "colourful hot air balloon soaring through
                                clear blue sky, aerial view of landscape below,
                                sunlit horizon"

    "Clap along if you feel like a room without a roof"
        → keyword extraction: "clap room roof without"
        → what a model needs:  "open rooftop under vast boundless sky,
                                no ceiling, crowd with arms wide, freedom"

Design
------
1. Phrase matching (O(n) substring search on lowercased lyric text):
   Checks a curated database of visual phrases ordered longest-first.
   When a match fires, the associated expansion is returned immediately.
   Longer phrases take priority to prevent partial matches shadowing
   more specific descriptions.

2. Sparse fallback:
   When no phrase matches AND scene_words has ≤ 1 meaningful token,
   an emotion-derived atmospheric description is returned so the prompt
   has at least one concrete visual anchor.

3. No-op:
   When scene_words is already rich (≥ 2 tokens) and no phrase matched,
   returns None — caller should use the original scene_words unchanged.

Integration
-----------
Called from ``analysis/prompt_condenser.py`` in both
``condense_for_image_generation`` and ``condense_for_video_generation``,
immediately after the raw scene words are extracted and before the
subject-phrase / fallback logic runs.
"""

from __future__ import annotations

from typing import Optional

from core.schemas import LyricAnalysis


# Visual phrase expansion database
# Each entry: (lyric_phrase_to_match, visual_scene_description)
#
# Matching: case-insensitive substring search on the full lyric line.
# Ordering: longest/most-specific phrase first so compound phrases shadow
#           their shorter substrings ("hot air balloon" before "balloon").
#
# Expansion style: 8–20 words, concrete, compositional, palette-neutral.
# Palette and lighting are added downstream by the condenser from song context.

_PHRASE_EXPANSIONS: list[tuple[str, str]] = [
    # Conceptual metaphors
    ("room without a roof",
     "open rooftop under vast boundless sky, no ceiling, arms wide open, "
     "limitless space above"),
    ("without a roof",
     "open rooftop, sky directly overhead with no ceiling, expansive aerial perspective"),
    ("hot air balloon",
     "colourful hot air balloon soaring through clear open sky, "
     "aerial view of patchwork landscape below, sunlit horizon"),
    ("on top of the world",
     "elevated summit panorama, sweeping landscape below, triumphant wide shot, "
     "open sky above"),
    ("burning bridges",
     "wooden bridge engulfed in dramatic fire, embers and smoke rising, "
     "cinematic wide angle"),
    ("walk on water",
     "figure walking across perfectly still reflective water surface, "
     "impossible calm, supernatural stillness"),
    ("chasing dreams",
     "figure running across open sunlit landscape toward distant horizon, "
     "motion blur, sense of purpose"),
    ("last dance",
     "lone figure dancing on empty floor, single spotlight, elegant slow motion"),
    ("under the stars",
     "open field at night, star-filled sky stretching overhead, "
     "figure in silhouette below vast cosmos"),
    ("lost in the moment",
     "close-up of face with eyes closed, soft light, absorbed in pure feeling"),
    ("world on fire",
     "dramatic landscape engulfed in warm fire light, embers drifting upward, "
     "cinematic scale"),
    # Hands / collective energy
    ("hands up",
     "crowd with arms raised high toward sky, wide shot, collective euphoric energy"),
    ("touch the sky",
     "figure reaching arms upward toward boundless open sky, "
     "upward angle shot, silhouette against bright expanse"),
    ("reach the sky",
     "arms stretching upward toward endless open sky, "
     "wide upward angle, sense of aspiration"),
    ("clap along",
     "crowd clapping in unison, rhythmic collective energy, joyful wide shot"),
    # Dance / party
    ("dance floor",
     "vibrant crowded dance floor, colourful moving light, "
     "bodies in rhythmic motion, wide energetic shot"),
    ("on the floor",
     "polished dance floor, low-angle shot, people dancing, vivid motion blur"),
    ("on the stage",
     "performer on stage, dramatic spotlight, crowd stretching into darkness below"),
    ("take the stage",
     "performer stepping into bright spotlight, crowd in darkness, dramatic reveal"),
    # Beach / ocean / water
    ("let's go to the beach",
     "sun-drenched sandy beach, turquoise ocean, people running toward water, "
     "joyful wide shot"),
    ("go to the beach",
     "wide sandy beach stretching to horizon, gentle waves, warm sunlight, aerial view"),
    ("to the beach",
     "sandy beach, clear turquoise water, warm golden light, coastal wide shot"),
    ("at the beach",
     "sweeping beach panorama, ocean horizon, white sand, warm summer light"),
    ("by the ocean",
     "vast ocean stretching to horizon, deep blue waves, cinematic coastal wide"),
    ("into the ocean",
     "figure wading into vast dark ocean, dramatic wide shot, horizon ahead"),
    ("ocean waves",
     "slow-motion ocean waves rolling toward shore, spray catching light, "
     "cinematic coastal"),
    ("walk on the beach",
     "lone figure walking along empty beach, ocean beside them, golden light"),
    ("ocean",
     "vast ocean stretching to horizon, deep rolling waves, cinematic scale"),
    ("the sea",
     "open sea to horizon, waves and salt haze, cinematic scale"),
    ("waves",
     "ocean waves rolling toward shore, white water crashing on sand, "
     "wide coastal shot"),
    # Celestial / space
    ("starships",
     "fleet of sleek starships soaring through deep star-filled space, "
     "engine glow, cinematic scale"),
    ("starship",
     "sleek starship cutting through dark star-filled space, dramatic wide shot"),
    ("shoot for the stars",
     "rocket launching upward into dark starry sky, fire trail below, "
     "cinematic upward angle"),
    ("reach for the stars",
     "figure reaching upward toward star-filled night sky, vast cosmos above"),
    ("outer space",
     "vast dark space, stars and galaxies stretching to infinity, cinematic silence"),
    ("to the stars",
     "upward shot toward star-filled sky, sense of infinite distance"),
    ("under the moon",
     "moonlit landscape, silver light on ground, figure in gentle moonlight"),
    ("shooting star",
     "bright streak of light across dark night sky, brief vivid trail, awe"),
    ("galaxy",
     "swirling galaxy in deep space, cosmic scale, vivid nebula and star colours"),
    ("to the moon",
     "rocket soaring toward glowing full moon hanging in dark sky"),
    ("moon",
     "full moon rising over dark landscape, silver atmospheric glow, wide shot"),
    ("stars",
     "vast star-filled night sky, pinpoints of light stretching to horizon, deep space"),
    ("space",
     "vast dark space, distant stars, infinite silence, cinematic wide"),
    # Sky / clouds / elevation
    ("above the clouds",
     "aerial view above white clouds, vast sky above, earth below, sense of freedom"),
    ("through the clouds",
     "breaking through cloud layer into open sky above, light flooding in"),
    ("higher than",
     "extreme aerial perspective, soaring far above landscape, "
     "liberation and vast scale"),
    ("so high",
     "elevated aerial perspective, city or landscape far below, "
     "soaring upward motion"),
    ("fly away",
     "figure launching upward into open sky, liberation, soaring wide shot"),
    ("fly high",
     "soaring through open sky, vast aerial perspective, freedom and speed"),
    ("soaring",
     "soaring through vast open sky, speed and freedom, aerial perspective"),
    ("flying",
     "soaring through open sky, motion blur, wide liberating aerial shot"),
    ("take flight",
     "figure lifting off ground into open sky, dramatic upward motion"),
    ("in the air",
     "suspended in open air, aerial perspective, sense of weightlessness"),
    ("float",
     "figure floating weightlessly in open space or sky, surreal stillness"),
    ("rise up",
     "figure rising upward, dramatic upward angle, triumphant motion, open sky"),
    ("rising",
     "rising upward motion, expanding horizon below, upward camera angle"),
    ("fly",
     "figure soaring through open sky, vast aerial perspective, total freedom"),
    ("soar",
     "soaring through clear open sky, speed and scale, liberating aerial shot"),
    ("horizon",
     "clean unbroken horizon line, open landscape, cinematic wide shot"),
    # Sun / light / golden
    ("golden hour",
     "warm amber golden-hour light washing landscape, long soft shadows, "
     "cinematic warmth"),
    ("into the sun",
     "figure moving toward blazing sun on horizon, warm silhouette, dramatic backlight"),
    ("touch the sun",
     "figure silhouetted against blazing sun, dramatic upward angle"),
    ("sunshine",
     "warm golden sunlight flooding open space, radiant rays, bright joyful atmosphere"),
    ("the sun",
     "radiant sun in open sky, golden light streaming down through atmosphere"),
    ("sunrise",
     "warm sunrise colours spreading across horizon, golden dawn light, new beginning"),
    ("sunset",
     "vivid sunset colours washing sky, silhouette against glowing horizon"),
    ("golden light",
     "warm golden light flooding scene, sun-drenched atmosphere, soft shadows"),
    # Storm / weather
    ("thunder and lightning",
     "dramatic stormy sky, lightning bolt illuminating dark clouds, raw power"),
    ("lightning",
     "lightning bolt illuminating dark stormy sky, dramatic flash, atmospheric charge"),
    ("thunder",
     "dark rolling storm clouds building on horizon, raw elemental power"),
    ("pouring rain",
     "heavy rain falling in sheets, water running on pavement, moody wet streets"),
    ("in the rain",
     "figure standing in falling rain, wet reflective pavement, cinematic mood shot"),
    ("the rain",
     "rain falling softly, reflective puddles on pavement, atmospheric mist"),
    ("storm",
     "dark storm clouds building, lightning in distance, dramatic charged sky"),
    ("rain",
     "rain falling in soft sheets, reflective wet surfaces, moody atmosphere"),
    # Fire
    ("go up in flames",
     "dramatic fire engulfing structure, embers rising, cinematic orange light"),
    ("catch fire",
     "object or landscape catching fire, dramatic ignition, vivid orange light"),
    ("set fire",
     "fire spreading dramatically, intense orange light, smoke rising"),
    ("in the fire",
     "figure silhouetted against dramatic fire, intense heat light, embers"),
    ("fire",
     "dramatic flames dancing, warm orange and red glow, intense heat haze"),
    # Nature / landscape
    ("open road",
     "empty road stretching to horizon, wide cinematic shot, sense of freedom"),
    ("down the highway",
     "highway stretching straight ahead, flat open landscape, motion blur"),
    ("highway",
     "highway stretching into distance, flat landscape, cinematic road shot"),
    ("on the road",
     "road unfolding ahead, moving forward perspective, journey and motion"),
    ("into the wild",
     "dense untamed wilderness, figure entering vast natural landscape, epic scale"),
    ("mountain top",
     "dramatic mountain summit, panoramic view, tiny figure against vast sky"),
    ("mountain",
     "dramatic mountain silhouette against sky, epic scale, wide establishing shot"),
    ("waterfall",
     "dramatic waterfall cascading down cliff face, mist rising from base below"),
    ("into the forest",
     "entering dense forest, shafts of light between tall trees, atmospheric depth"),
    ("forest",
     "dense forest, shafts of light between tall trees, atmospheric green depth"),
    ("desert",
     "vast empty desert, heat haze, dramatic sky, cinematic wide shot"),
    ("the field",
     "wide open field, long grass in wind, open sky above, cinematic stillness"),
    ("open field",
     "wide open field stretching to horizon, wind through grass, vast sky above"),
    # Urban / night
    ("neon lights",
     "vivid neon signs reflecting in wet city streets at night, colour and glow"),
    ("neon sign",
     "glowing neon sign in dark night, vivid colour, atmospheric urban glow"),
    ("city lights",
     "panoramic city at night, thousands of lights stretching to horizon, aerial shot"),
    ("city skyline",
     "dramatic city skyline silhouette against dusk sky, architectural scale"),
    ("rooftop",
     "rooftop panorama, city skyline spread below, open sky above, wide shot"),
    ("back alley",
     "narrow urban alley, moody single lamp, atmospheric shadows, wet pavement"),
    ("city street",
     "busy city street at night, motion blur of lights, dynamic energy, wide shot"),
    ("subway",
     "underground subway platform, motion blur of passing train, urban depth"),
    ("neon",
     "glowing neon light, vivid colour, night-time urban atmosphere"),
    # Darkness / shadow / isolation
    ("in the darkness",
     "deep enveloping darkness, single point of light, dramatic isolation"),
    ("in the dark",
     "figure in deep shadow, single warm light source, quiet isolation"),
    ("the darkness",
     "expansive darkness, single light source, high-contrast cinematic scene"),
    ("darkness",
     "deep dramatic shadow, strong directional light, cinematic chiaroscuro"),
    ("alone in",
     "solitary figure in wide empty space, small against vast surroundings"),
    ("all alone",
     "lone figure in wide empty landscape, profound solitude, cinematic wide"),
    ("shadow",
     "dramatic shadow falling across surface, strong directional light, contrast"),
    # Light / illumination
    ("into the light",
     "figure moving from darkness toward bright light source, dramatic reveal"),
    ("the light",
     "single dramatic light source, warm glow in atmospheric scene"),
    ("candlelight",
     "flickering candle flame, warm intimate glow, soft dancing shadows"),
    ("spotlight",
     "intense spotlight beam in darkness, dramatic isolation of subject"),
    # Intimate / personal
    ("through the window",
     "looking through window, soft interior light, reflections on glass"),
    ("at the window",
     "figure at window, soft light from outside, contemplative framing"),
    ("window",
     "soft light streaming through window, warm interior atmosphere"),
    ("in the mirror",
     "figure reflected in mirror, doubled image, introspective close-up"),
    ("mirror",
     "reflective mirror surface, face reflected, introspective intimate moment"),
    ("open door",
     "open doorway framing bright light beyond, threshold and possibility"),
    ("letter",
     "handwritten letter, close-up, warm light on paper, intimate and personal"),
    ("photograph",
     "close-up of photograph, soft warm light on print, memory and nostalgia"),
    ("empty room",
     "bare empty room, natural light through window, quiet contemplative stillness"),
    # Celebration / drink
    ("raise a glass",
     "raised glass catching light, celebratory toast, warm scene"),
    ("champagne",
     "champagne glass with rising bubbles, celebration, soft golden light"),
    ("confetti",
     "colourful confetti falling through air, celebration energy, joyful wide shot"),
    ("bud light",
     "cold glass bottle in warm light, party setting, condensation catching light"),
    ("patrón",
     "elegant glass with spirit, soft bar lighting, celebratory close-up"),
    # Vehicles / journey
    ("on a plane",
     "aerial view from plane window, clouds below, open horizon ahead"),
    ("by train",
     "train moving through dramatic landscape, motion blur, journey wide shot"),
    ("train",
     "train moving through dramatic landscape, motion blur, journey"),
    # Dancing
    ("dancing in the",
     "figure dancing, dynamic motion, colourful light, celebratory energy"),
    ("dance",
     "figure dancing in vivid light, dynamic motion, joyful celebratory energy"),
]

# Sort longest phrase first so compound phrases shadow shorter substrings
_PHRASE_EXPANSIONS.sort(key=lambda x: len(x[0]), reverse=True)

_PHRASE_EXPANSIONS_LOWER: list[tuple[str, str]] = [
    (phrase.lower(), expansion)
    for phrase, expansion in _PHRASE_EXPANSIONS
]


# Emotion atmosphere fallbacks
# Used when no phrase matches AND scene_words is very sparse (≤ 1 token).

_EMOTION_ATMOSPHERES: dict[str, str] = {
    "hope":    "warm golden atmosphere, expansive open horizon, uplifting open space",
    "sadness": "soft diffused grey light, quiet empty space, melancholic stillness",
    "joy":     "bright vivid scene, warm sunlight, joyful open space, celebratory",
    "neutral": "balanced natural light, clean cinematic composition",
    "anger":   "sharp dramatic contrast lighting, intense shadow, raw tension",
    "fear":    "dim uncertain light, deep enveloping shadows, isolating empty space",
    "love":    "warm intimate light, soft golden glow, close emotional presence",
}


# Public API

def expand_scene(
    lyric_text: str,
    analysis: LyricAnalysis,
    scene_words: str,
) -> Optional[str]:
    """
    Expand sparse scene words into a rich cinematic visual description.

    Pass 1 — phrase matching:
        Checks the lyric text against the curated phrase database.
        Returns the first matching expansion (longest phrase wins).
        Fires regardless of how many scene_words tokens already exist,
        because a phrase match is always richer than raw keyword extraction.

    Pass 2 — sparse fallback:
        When no phrase matches and scene_words has ≤ 1 meaningful token,
        returns an emotion-derived atmospheric description.

    Returns None when scene_words is already adequately rich (≥ 2 tokens
    and no phrase match found) — caller should use scene_words unchanged.

    Parameters
    ----------
    lyric_text  : cleaned lyric line (analysis.cleaned_text)
    analysis    : full LyricAnalysis for the segment
    scene_words : raw scene words already extracted by the condenser
    """
    text_lower = lyric_text.lower()

    # Pass 1: phrase expansion database
    for phrase, expansion in _PHRASE_EXPANSIONS_LOWER:
        if phrase in text_lower:
            return expansion

    # Pass 2: sparse fallback
    tokens = [t for t in scene_words.split() if t]
    if len(tokens) <= 1:
        emotion = (analysis.emotion.primary_emotion or "neutral").lower()
        return _EMOTION_ATMOSPHERES.get(emotion)

    return None
