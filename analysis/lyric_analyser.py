from __future__ import annotations

import re
from collections import Counter
from typing import List

from analysis.word_sense import disambiguate_terms, visual_word_for_literal
from core.schemas import (
    Ambience,
    DramaticAct,
    EmotionProfile,
    EnergyLevel,
    LyricAnalysis,
    LyricSegment,
    NarrativeRole,
    VisualAttributes,
)


STOPWORDS = {
    "a", "an", "and", "the", "is", "are", "am", "to", "of", "in", "on", "at", "for",
    "with", "by", "from", "into", "through", "over", "under", "again", "then", "than",
    "i", "me", "my", "you", "your", "we", "our", "they", "their", "he", "she", "it",
    "its", "this", "that", "these", "those", "be", "been", "being", "was", "were", "will",
    "would", "could", "should", "can", "may", "might",
    "do", "does", "did", "have", "has", "had", "as", "or",
    "but", "if", "so", "because", "while", "not", "no", "nor",
    "all", "always", "never", "every", "some", "any", "each", "both",
    # contracted negatives (apostrophe stripped by tokeniser)
    "dont", "didnt", "doesnt", "isnt", "wasnt", "arent", "werent",
    "cant", "wont", "wouldnt", "couldnt", "shouldnt", "havent", "hadnt",
    # contracted existentials / copulas / pronouns
    "theres", "thats", "heres", "whats", "whos",
    "ive", "youve", "weve", "theyve",
    "hed", "shed", "wed", "theyd",
    "ill", "youll", "hell", "shell", "well", "theyll",
    "im", "youre", "hes", "shes", "theyre",
    # common non-visual fillers
    "yeah", "oh", "hey", "cause", "cuz", "gonna", "gotta", "wanna",
    "just", "still", "even", "back", "already", "anymore",
    "now", "when", "where", "how", "what", "who", "why",
    "more", "most", "very", "really", "quite", "about",
    "sometimes", "often", "always", "never", "maybe", "perhaps",
    "today", "tonight", "tomorrow", "yesterday", "soon", "lately",
    # location/quantity words that slip through
    "here", "there", "somewhere", "anywhere", "everywhere", "nowhere",
    "once", "twice", "too", "also", "only", "else", "away",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    # common non-visual verbs missed by base set
    "made", "make", "find", "found", "found", "tell", "told", "say", "said",
    "look", "looked", "go", "gone", "went", "come", "came", "know", "knew",
    "think", "thought", "feel", "felt", "want", "need", "try", "tried",
    "get", "got", "give", "gave", "let", "put", "take", "took", "bring", "brought",
    "keep", "kept", "leave", "left", "show", "turn", "start", "stop", "hold",
    "believe", "remember", "forget", "wonder", "wish", "help", "seem", "hear",
    "wake", "sleep", "live", "die", "run", "walk", "sit", "stand", "fall",
    "out", "up", "down", "off", "away", "around", "along", "upon",
    # abstract adjectives with no visual weight
    "easy", "hard", "good", "bad", "old", "new", "long", "short", "big",
    "little", "much", "many", "same", "different", "true", "false", "real",
    "enough", "sure", "right", "wrong", "next", "last", "other", "another",
    "pretty", "nice", "great", "better", "best", "worse", "worst",
    "together", "alone", "apart", "between", "beneath", "beside", "beyond",
    # filler/vocalisations (apostrophes stripped before tokenising)
    "mmm", "mmmm", "hmm", "hm", "ooh", "uh", "um",
    # extra contracted forms
    "its", "well", "theres", "can", "now",
    # contracted modals that slip through (shoulda known you was...)
    "shoulda", "woulda", "coulda", "mighta", "oughta",
    "hafta", "useta", "supposta",
    # common lyric non-words that pass the length filter
    "woah", "woahhh", "whoa", "ohhh", "ahhh", "yeahh", "heyy",
    # vocalizations not caught by the regex (3+ chars, not in pattern)
    "woo", "wooo",
    # contracted / informal forms with no visual content
    "youd", "til", "darlin", "wouldve", "couldve", "shouldve",
    # abstract adjectives that slip through the length filter
    "mad", "numb", "wide", "open",
}

POSITIVE_WORDS = {
    "light", "gold", "golden", "warm", "hope", "free", "freedom", "rise", "alive",
    "love", "glow", "heaven", "dream", "beautiful", "bright", "sun", "fire", "home",
    "good", "great", "best", "better", "sweet", "joy", "happy", "smile", "shine",
    "thrill", "magic", "win", "glory", "dance", "celebrate", "lucky", "grace",
    "perfect", "pure", "strong", "safe", "together", "peace", "laugh", "wonder",
}

NEGATIVE_WORDS = {
    "dark", "cold", "alone", "empty", "lost", "broken", "shadow", "rain", "night",
    "death", "fall", "fear", "cry", "tear", "pain", "hurt", "storm", "worse", "worst",
    "bad", "wrong", "break", "broke", "gone", "dead", "die", "sad", "regret",
    "mistake", "sin", "crime", "caught", "trapped", "siren", "bleed", "wound",
    "shatter", "crumble", "collapse", "desperate", "bleed", "scar",
}

HIGH_ENERGY_WORDS = {
    "run", "running", "race", "racing", "fire", "burn", "burning", "scream", "fight",
    "crash", "explode", "rise", "wild", "beat", "ride", "riding", "chase", "chasing",
    "fly", "escape", "escaping", "rush", "speed", "slam", "strike", "struck",
    "sprint", "jump", "leap", "blast", "roar", "rage", "fierce", "fury",
}

LOW_ENERGY_WORDS = {
    "alone", "slow", "quiet", "empty", "drift", "sleep", "fade", "still", "soft",
    "whisper", "breathe", "linger", "wait", "rest", "sit", "stand", "watch",
    "silent", "hush", "tender", "gentle", "calm",
}

VISUAL_WORDS = {
    # Environments / nature
    "street", "city", "rain", "light", "shadow", "sky", "ocean", "fire", "window",
    "mirror", "road", "moon", "sun", "star", "stars", "room", "door", "night", "fog",
    "river", "lake", "forest", "tree", "mountain", "hill", "field", "desert",
    "beach", "wave", "cloud", "wind", "snow", "ice", "leaf", "flower", "grass",
    "storm", "thunder", "lightning", "smoke", "dust", "earth", "ground", "horizon",
    "dawn", "dusk", "sunset", "sunrise", "darkness",
    "garden", "jungle", "meadow", "cliff", "waterfall", "island", "shore", "sand",
    "sky", "canopy", "branch", "root", "trunk", "vine", "fruit",
    # Vehicles & movement
    "car", "truck", "train", "bus", "boat", "plane", "bike", "motorcycle",
    "wheel", "bridge", "highway", "lane", "tracks", "engine", "seat",
    # Urban / interior
    "building", "wall", "floor", "ceiling", "stair", "hall", "alley", "corner",
    "park", "bar", "club", "stage", "crowd", "neon", "lamp", "glass", "concrete",
    "subway", "tunnel", "garage", "rooftop", "apartment",
    # People / body
    "hand", "eye", "face", "hair", "heart", "blood", "tear", "smile", "arm",
    "lips", "skin", "body", "shoulder", "finger", "breath",
    # Objects — general
    "phone", "letter", "note", "key", "ring", "gun", "knife", "camera", "screen",
    "bed", "chair", "table", "book", "paper", "money", "dress", "coat", "hat",
    "shoes", "bottle", "cup", "glass", "watch", "clock", "bag",
    # Objects — specifically needed for lyric imagery
    "postcard", "photograph", "photo", "photograph", "picture", "image",
    "shoebox", "box", "envelope", "stamp", "ink", "pen",
    "album", "record", "tape", "guitar", "piano", "drum", "instrument",
    "map", "ticket", "journal", "diary", "newspaper", "magazine",
    "blanket", "pillow", "quilt", "curtain", "candle", "lantern", "torch",
    "flag", "banner", "sign", "label",
    # Food / nature objects
    "mango", "apple", "orange", "lemon", "peach", "cherry", "berry", "grape",
    "bread", "wine", "water", "rain", "river",
    # Memory / time objects
    "memory", "memories", "dream", "vision", "reflection", "portrait",
    "morning", "evening", "afternoon", "shadow", "silhouette",
    # Light phenomena
    "glow", "spark", "flame", "ember", "gold", "silver", "neon", "glitter",
    "flash", "shine", "bright", "haze", "mist", "beam", "ray",
    # Abstract-but-visual
    "ghost", "angel", "devil", "grave", "crown", "throne", "wings",
    # Physical actions that are visually concrete
    "kiss", "embrace", "touch", "punch", "fight", "fall", "rise", "dance",
    "scream", "cry", "bleed", "burn", "drown", "reach", "hold", "catch",
    # Weapons / danger objects (common in emotional/dramatic lyrics)
    "blade", "bullet", "gun", "knife", "sword", "grenade", "bomb", "poison",
    "chain", "rope", "fist", "axe", "arrow", "spear", "shield",
    # Body / skin (physical presence words not yet listed)
    "neck", "chest", "back", "wrist", "knee", "bone", "skull", "cheek",
    "scar", "bruise", "wound", "sweat", "vein", "spine",
    # Clothing / fabric
    "shirt", "dress", "jacket", "coat", "hood", "veil", "glove",
    # Emotional but visually concrete objects
    "ring", "chain", "cross", "locket", "photograph", "letter", "note",
    "wreath", "rose", "thorn", "crown", "mask", "mirror",
    # Weather / atmosphere additions
    "flood", "earthquake", "avalanche", "blizzard", "hurricane", "tornado",
    "ash", "soot", "ember", "spark", "flame",
    # Architecture / space
    "church", "cathedral", "tower", "castle", "ruin", "prison", "cell",
    "grave", "tomb", "coffin", "altar", "throne",
    # Common lyric concrete nouns missed above
    "tear", "smile", "voice", "sound", "echo", "silence",
}

ABSTRACT_WORDS = {
    "love", "pain", "fear", "hope", "memory", "dream", "silence", "freedom", "soul",
    "time", "truth", "fate", "loss"
}

# Words that name people / characters.  These must NOT be picked up by the
# second-pass fallback in estimate_visual_attributes — if "child" or "angel"
# appears in a lyric, we don't want every image to contain a child or angel.
_PERSON_WORDS = {
    "child", "children", "kid", "kids", "baby", "infant",
    "boy", "girl", "man", "woman", "guy", "lady",
    "person", "people", "someone", "anyone", "everyone", "nobody",
    "mother", "father", "mom", "dad", "sister", "brother",
    "friend", "stranger", "lover", "hero", "villain",
    "figure", "ghost", "angel", "devil", "demon", "spirit",
    "shadow", "soul", "voice", "presence",
}


# Optional NLP library extensions
# Silently extend the word sets above using research-validated lexicons when
# the relevant packages are installed.  Falls back gracefully to the built-in
# sets when packages are absent — the pipeline always works without them.
#
# Install any combination of:
#   pip install NRCLex           # 27 k emotion words  → POSITIVE/NEGATIVE_WORDS
#   pip install wordtangible     # 40 k concreteness   → VISUAL_WORDS
#   pip install vaderSentiment   # sentence-level SA    → estimate_emotion() blending


def _extend_from_nrclex() -> None:
    """
    Augment POSITIVE_WORDS and NEGATIVE_WORDS using NRCLex's 27 k-word
    emotion lexicon (Mohammad & Turney 2013).

    Words tagged *only* with positive emotions (joy / trust / anticipation)
    are added to POSITIVE_WORDS; words tagged *only* with negative emotions
    (sadness / fear / anger / disgust) are added to NEGATIVE_WORDS.
    Ambiguous words carrying both polarities are skipped to avoid noise.
    Words already in STOPWORDS are also excluded.
    """
    try:
        from nrclex import NRCLex  # type: ignore
    except ImportError:
        return

    _POS_EMOTIONS = {"joy", "trust", "anticipation", "positive"}
    _NEG_EMOTIONS = {"sadness", "fear", "anger", "disgust", "negative"}

    try:
        # NRCLex stores the bundled dict as __lexicon__ (dunder → not name-mangled).
        # Fall back to the internal loader if the attribute isn't accessible.
        try:
            lexicon: dict = NRCLex().__lexicon__          # word -> list[str]
        except AttributeError:
            from nrclex.core import _load_bundled_lexicon  # type: ignore
            lexicon = _load_bundled_lexicon()
    except Exception:
        return

    for word, emotions in lexicon.items():
        if not isinstance(word, str):
            continue
        try:
            emo_set = (
                set(emotions)
                if not isinstance(emotions, dict)
                else set(emotions.keys())
            )
        except Exception:
            continue
        has_pos = bool(emo_set & _POS_EMOTIONS)
        has_neg = bool(emo_set & _NEG_EMOTIONS)
        w = word.lower()
        if w in STOPWORDS:
            continue
        if has_pos and not has_neg:
            POSITIVE_WORDS.add(w)
        elif has_neg and not has_pos:
            NEGATIVE_WORDS.add(w)


def _extend_from_wordtangible() -> None:
    """
    Augment VISUAL_WORDS using concreteness norms from WordTangible.

    WordTangible aggregates three psycholinguistic databases (MRC, Brysbaert
    2014, Glasgow norms) into a single 1–5 scale.  Any word scoring ≥ 3.5 is
    treated as visually grounded and added to VISUAL_WORDS.  Words already in
    STOPWORDS or _PERSON_WORDS are excluded.

    Requires: ``pip install wordtangible``
    """
    try:
        import wordtangible as _wt  # type: ignore
    except Exception:
        # Catches ImportError (package absent) AND any import-lock deadlock
        # that can occur when this runs on a background thread concurrently
        # with the main thread's first import of sklearn / nltk.
        return

    _THRESHOLD = 3.5   # out of 5.0

    try:
        # Fast path: access the pre-built ratings dict directly.
        # wordtangible.concrete.CONCRETENESS_RATINGS  dict[str, float]
        from wordtangible.concrete import CONCRETENESS_RATINGS  # type: ignore
        ratings: dict = CONCRETENESS_RATINGS
    except Exception:
        # Slow fallback: per-word lookup via the public API
        try:
            word_fn = _wt.word_concreteness
            # Build a minimal ratings dict by probing any known-word attribute
            ratings = {}
            _words_attr = getattr(_wt, "CONCRETENESS_RATINGS", None)
            if isinstance(_words_attr, dict):
                ratings = _words_attr
        except Exception:
            return

    try:
        for word, score in ratings.items():
            if not isinstance(word, str) or not isinstance(score, (int, float)):
                continue
            if float(score) >= _THRESHOLD:
                w = word.lower()
                if len(w) > 2 and w not in STOPWORDS and w not in _PERSON_WORDS:
                    VISUAL_WORDS.add(w)
    except Exception:
        return


# Run extensions at import time.
# NRCLex (< 0.1 s) runs synchronously so emotion scoring is ready immediately.
# WordTangible (~2–3 s CSV load) runs in a daemon background thread so it
# does not delay app startup; VISUAL_WORDS will be fully populated well before
# the user's first lyric analysis (which requires a network call anyway).
_extend_from_nrclex()
_extend_from_wordtangible()


# VADER sentiment analyser (lazy singleton)
# Loaded on the first call to _get_vader(); returns None if vaderSentiment
# is not installed — estimate_emotion() degrades gracefully in that case.

_VADER_SIA = None
_VADER_TRIED: bool = False


def _get_vader():
    """Return a cached VADER SentimentIntensityAnalyzer, or None if unavailable."""
    global _VADER_SIA, _VADER_TRIED
    if _VADER_TRIED:
        return _VADER_SIA
    _VADER_TRIED = True
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore
        _VADER_SIA = SentimentIntensityAnalyzer()
    except Exception:
        _VADER_SIA = None
    return _VADER_SIA


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalise_token(token: str) -> str:
    """
    Very lightweight normalisation.
    This is intentionally simple and interpretable.

    Examples:
    streets -> street
    shadows -> shadow
    lights -> light
    tears -> tear
    """
    token = token.lower().strip()

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"

    if len(token) > 3 and token.endswith("es"):
        if token[:-2] in VISUAL_WORDS or token[:-2] in ABSTRACT_WORDS:
            return token[:-2]
        if token[:-1] in VISUAL_WORDS or token[:-1] in ABSTRACT_WORDS:
            return token[:-1]

    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        singular = token[:-1]
        if singular in VISUAL_WORDS or singular in ABSTRACT_WORDS or singular in NEGATIVE_WORDS:
            return singular

    return token


_VOCALISATION_RE = re.compile(
    r"^[mhH]+$"                          # mmm, hmm, hm…
    r"|^(mm+|hmm+|ooh+|ugh+|uh+|ah+|oh+"  # repeated units, possibly elongated
    r"|la+|na+|da+|ba+|ya+|wa+|ra+|woo+"
    r"|whoa+|woah+|yeah+|hey+|ha+|ho+|hu+)[\s,\-!]*$"  # solo exclamations
    r"|^((oh|ah|eh|uh|whoa|woah|yeah|na|la|da|ba|hey|ha|mm|hmm|woo)"  # repeated pairs
    r"[\s,\-!]*){2,}$",
    re.IGNORECASE,
)


def tokenise(text: str) -> List[str]:
    # Replace hyphens with spaces so "mm-mm-mm" splits into separate tokens.
    text = re.sub(r"-", " ", text.lower())
    text = re.sub(r"[^\w\s]", "", text)
    raw_tokens = [
        token for token in text.split()
        if token and not _VOCALISATION_RE.match(token)
    ]
    return [normalise_token(token) for token in raw_tokens]


def extract_keywords(tokens: List[str], max_keywords: int = 5) -> List[str]:
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(max_keywords)]


def extract_themes(tokens: List[str]) -> List[str]:
    themes = []
    token_set = set(tokens)

    if {"alone", "empty", "lost"} & token_set:
        themes.append("isolation")
    if {"night", "shadow", "dark"} & token_set:
        themes.append("darkness")
    if {"love", "heart", "kiss"} & token_set:
        themes.append("romance")
    if {"fire", "burn", "explode"} & token_set:
        themes.append("intensity")
    if {"dream", "memory", "silence"} & token_set:
        themes.append("introspection")
    if {"road", "street", "city", "train"} & token_set:
        themes.append("journey")
    if {"rain", "storm", "ocean", "sky"} & token_set:
        themes.append("nature")
    if {"light", "glow", "sun", "hope"} & token_set:
        themes.append("hope")
    if {"call", "name", "closer"} & token_set:
        themes.append("connection")

    if not themes:
        themes.append("unknown")

    return themes


def estimate_emotion(tokens: List[str], raw_text: str = "") -> EmotionProfile:
    """
    Estimate valence, arousal, and intensity from lyric tokens.

    Parameters
    ----------
    tokens   : normalised token list (from ``tokenise()``)
    raw_text : the original cleaned text, passed to VADER for sentence-level
               sentiment blending when vaderSentiment is installed.
               Defaults to ``""`` (VADER blending disabled).
    """
    positive_score = sum(1 for token in tokens if token in POSITIVE_WORDS)
    negative_score = sum(1 for token in tokens if token in NEGATIVE_WORDS)
    high_energy_score = sum(1 for token in tokens if token in HIGH_ENERGY_WORDS)
    low_energy_score = sum(1 for token in tokens if token in LOW_ENERGY_WORDS)

    # Density-normalised valence: divide each raw count by its word-set size
    # before computing the ratio.  Without normalisation, the NRC-derived
    # NEGATIVE_WORDS set (~3.4 k entries) would produce ~30 % more hits than
    # POSITIVE_WORDS (~2.6 k entries) on any neutral lyric, systematically
    # biasing the raw ratio toward negative.  Normalising to hit-rate-per-word
    # makes a randomly drawn lyric token equally likely to score positive as
    # negative, yielding a true zero baseline for neutral text.
    _pos_rate = positive_score / max(1, len(POSITIVE_WORDS))
    _neg_rate = negative_score / max(1, len(NEGATIVE_WORDS))
    _total_rate = _pos_rate + _neg_rate
    if _total_rate == 0.0:
        rule_valence = 0.0
    else:
        rule_valence = (_pos_rate - _neg_rate) / _total_rate

    # VADER supplement — blends a sentence-level compound score with the
    # rule-based token score.  VADER handles contractions ("shouldn't", "ain't")
    # and social-media slang better than simple word matching.
    # Weight: 55 % rule-based (interpretable), 45 % VADER (slang-aware).
    sia = _get_vader()
    if sia is not None and raw_text.strip():
        try:
            vader_compound = sia.polarity_scores(raw_text)["compound"]  # -1.0 → 1.0
            valence = round(0.55 * rule_valence + 0.45 * vader_compound, 3)
        except Exception:
            valence = rule_valence
    else:
        valence = rule_valence

    energy_total = high_energy_score + low_energy_score
    if energy_total == 0:
        arousal = 0.5
    else:
        arousal = high_energy_score / energy_total

    intensity = min(1.0, (high_energy_score + negative_score) / max(1, len(tokens) / 3))

    if valence <= -0.25:
        primary = "sadness"
    elif valence >= 0.4:
        primary = "hope"
    else:
        primary = "neutral"

    secondary = None
    if arousal > 0.7:
        secondary = "intensity"
    elif arousal < 0.3:
        secondary = "calm"

    return EmotionProfile(
        primary_emotion=primary,
        secondary_emotion=secondary,
        valence=round(valence, 3),
        arousal=round(arousal, 3),
        intensity=round(min(max(intensity, 0.0), 1.0), 3),
    )


def estimate_narrative_role(segment: LyricSegment, total_segments: int) -> NarrativeRole:
    if total_segments <= 1:
        return NarrativeRole.UNKNOWN

    progress = 0.0
    if total_segments > 1:
        numeric_id = int(segment.segment_id.split("_")[-1])
        progress = (numeric_id - 1) / (total_segments - 1)

    if segment.section_type.value == "chorus":
        return NarrativeRole.CHORUS
    if progress < 0.15:
        return NarrativeRole.INTRO
    if progress < 0.35:
        return NarrativeRole.SETUP
    if progress < 0.65:
        return NarrativeRole.BUILD
    if progress < 0.85:
        return NarrativeRole.CLIMAX
    return NarrativeRole.OUTRO


def estimate_visual_attributes(
    tokens: List[str],
    emotion: EmotionProfile,
    raw_text: str = "",
) -> VisualAttributes:
    imagery = []

    # Word-sense disambiguation for endearment terms
    # "baby" / "honey" / "angel" / "sugar" can refer to either a concrete visual
    # subject OR a term of address for a romantic partner.
    #   endearment → excluded from imagery (already filtered by _PERSON_WORDS),
    #                signals implicit second-person address (handled in condenser)
    #   literal    → inject the concrete visual synonym into imagery
    # Run disambiguation here so the result influences both imagery passes below.
    _senses = disambiguate_terms(raw_text) if raw_text else {}
    for term, sense in _senses.items():
        if sense == "literal":
            visual_word = visual_word_for_literal(term)
            if visual_word and visual_word not in imagery:
                imagery.append(visual_word)

    # First pass: exact VISUAL_WORDS matches (known visual concepts)
    for token in tokens:
        if token in VISUAL_WORDS and token not in imagery:
            imagery.append(token)
        if len(imagery) >= 5:
            break

    # Second pass: any non-stopword concrete word as a fallback visual anchor.
    # Picks up song-specific nouns (e.g. "getaway", "postcard", "photograph")
    # that fall outside the preset VISUAL_WORDS vocabulary.
    # Excludes person/character words so that "child", "angel", "ghost" etc.
    # in a lyric don't force every image to contain a figure.
    # Exception: terms with a confirmed "literal" sense (from _senses above) are
    # already injected as their concrete synonym — no need to re-add them here.
    if len(imagery) < 3:
        for token in tokens:
            if (token not in STOPWORDS
                    and token not in ABSTRACT_WORDS
                    and token not in _PERSON_WORDS
                    and len(token) > 2
                    and token not in imagery):
                imagery.append(token)
            if len(imagery) >= 5:
                break

    motifs = []
    if "rain" in tokens:
        motifs.append("rain")
    if "shadow" in tokens or "dark" in tokens:
        motifs.append("shadow")
    if "light" in tokens:
        motifs.append("light")
    if "fire" in tokens:
        motifs.append("fire")
    if "mirror" in tokens:
        motifs.append("reflection")

    if emotion.valence < -0.3:
        ambience = Ambience.MELANCHOLIC
        lighting = "low-key"
        colour_palette = ["blue", "black", "grey"]
    elif emotion.valence > 0.3:
        ambience = Ambience.HOPEFUL
        lighting = "soft glow"
        colour_palette = ["gold", "white", "orange"]
    else:
        ambience = Ambience.NEUTRAL
        lighting = "balanced"
        colour_palette = ["grey", "blue"]

    if emotion.arousal > 0.7:
        energy = EnergyLevel.HIGH
        camera_style = "dynamic handheld"
    elif emotion.arousal < 0.3:
        energy = EnergyLevel.LOW
        camera_style = "slow tracking shot"
    else:
        energy = EnergyLevel.MEDIUM
        camera_style = "steady cinematic"

    return VisualAttributes(
        imagery=imagery,
        motifs=motifs,
        lighting=lighting,
        colour_palette=colour_palette,
        camera_style=camera_style,
        ambience=ambience,
        energy=energy,
    )


def estimate_literal_vs_abstract(tokens: List[str]) -> float:
    if not tokens:
        return 0.5

    abstract_count = sum(1 for token in tokens if token in ABSTRACT_WORDS)
    visual_count = sum(1 for token in tokens if token in VISUAL_WORDS)

    score = (abstract_count + 1) / (abstract_count + visual_count + 2)
    return round(score, 3)


def estimate_confidence(tokens: List[str], keywords: List[str], themes: List[str]) -> float:
    score = 0.4

    if len(tokens) >= 4:
        score += 0.15
    if len(keywords) >= 2:
        score += 0.15
    if themes and themes[0] != "unknown":
        score += 0.15

    visual_hits = sum(1 for token in tokens if token in VISUAL_WORDS)
    if visual_hits > 0:
        score += 0.15

    return round(min(score, 0.95), 3)


def assign_dramatic_act(segment_index: int, total_segments: int) -> DramaticAct:
    """
    Map a segment's position within the song to a 4-act dramatic stage.

    Thresholds (by song-position ratio):
        0.00 – 0.25  BEGINNING   exposition / world-building
        0.25 – 0.60  RISING      rising tension / complication
        0.60 – 0.80  CLIMAX      peak intensity / turning point
        0.80 – 1.00  RESOLUTION  denouement / emotional landing
    """
    if total_segments <= 1:
        return DramaticAct.BEGINNING
    progress = segment_index / (total_segments - 1)
    if progress < 0.25:
        return DramaticAct.BEGINNING
    if progress < 0.60:
        return DramaticAct.RISING
    if progress < 0.80:
        return DramaticAct.CLIMAX
    return DramaticAct.RESOLUTION


def extract_tfidf_bigrams(texts: List[str], top_n: int = 12) -> List[str]:
    """
    Extract the most distinctive bigrams from a corpus of lyric texts using
    TF-IDF scoring.  Returns a list of high-scoring bigrams such as
    ``["space cowboy", "gangster of love", "midnight toker"]``.

    Falls back to an empty list when scikit-learn is not installed so the
    pipeline degrades gracefully without that dependency.

    Parameters
    ----------
    texts   : list of raw lyric strings (one per segment)
    top_n   : how many corpus-level bigrams to return
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        if len(texts) < 2:
            return []

        vectorizer = TfidfVectorizer(
            ngram_range=(2, 2),
            stop_words="english",
            min_df=1,
            max_features=200,
            token_pattern=r"(?u)\b[a-z][a-z]+\b",
        )
        X = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        # Score each bigram by its maximum TF-IDF across the corpus
        max_scores = np.asarray(X.max(axis=0)).flatten()
        top_indices = max_scores.argsort()[::-1][:top_n]
        return [feature_names[i] for i in top_indices]

    except ImportError:
        return []
    except Exception:
        return []


def enrich_analyses_with_tfidf(
    analyses: List[LyricAnalysis],
    texts: List[str],
) -> None:
    """
    Post-process a list of LyricAnalysis objects **in-place**, adding any
    corpus-level TF-IDF bigrams that appear in each segment's cleaned text.

    This enriches the ``themes`` list with compound phrases the word-set
    heuristic cannot detect (e.g. "space cowboy", "midnight toker") and
    adds them to ``visual_attributes.motifs`` as recurring visual anchors.

    Parameters
    ----------
    analyses : list of LyricAnalysis (modified in-place)
    texts    : raw lyric text for each analysis (parallel list)
    """
    corpus_bigrams = extract_tfidf_bigrams(texts)
    if not corpus_bigrams:
        return

    for analysis, raw_text in zip(analyses, texts):
        text_lower = raw_text.lower()
        matched = [bg for bg in corpus_bigrams if bg in text_lower]

        for phrase in matched:
            if phrase not in analysis.themes:
                analysis.themes.append(phrase)
            if phrase not in analysis.visual_attributes.motifs:
                analysis.visual_attributes.motifs.append(phrase)


def analyse_segment(
    segment: LyricSegment,
    total_segments: int,
    segment_index: int = 0,
) -> LyricAnalysis:
    cleaned = clean_text(segment.text)
    tokens = tokenise(cleaned)
    keywords = extract_keywords(tokens)
    themes = extract_themes(tokens)
    emotion = estimate_emotion(tokens, raw_text=cleaned)
    narrative_role = estimate_narrative_role(segment, total_segments)
    visual_attributes = estimate_visual_attributes(tokens, emotion, raw_text=cleaned)
    literal_vs_abstract = estimate_literal_vs_abstract(tokens)
    confidence = estimate_confidence(tokens, keywords, themes)
    dramatic_act = assign_dramatic_act(segment_index, total_segments)

    return LyricAnalysis(
        segment_id=segment.segment_id,
        cleaned_text=cleaned,
        keywords=keywords,
        themes=themes,
        emotion=emotion,
        narrative_role=narrative_role,
        visual_attributes=visual_attributes,
        literal_vs_abstract=literal_vs_abstract,
        confidence=confidence,
        dramatic_act=dramatic_act,
    )


def analyse_segments(segments: List[LyricSegment]) -> List[LyricAnalysis]:
    total_segments = len(segments)
    analyses = [
        analyse_segment(segment, total_segments, segment_index=i)
        for i, segment in enumerate(segments)
    ]

    # TF-IDF bigram enrichment: detect compound phrases across the full corpus
    # (e.g. "space cowboy", "gangster of love") and inject them into themes/motifs.
    raw_texts = [seg.text for seg in segments]
    enrich_analyses_with_tfidf(analyses, raw_texts)

    return analyses