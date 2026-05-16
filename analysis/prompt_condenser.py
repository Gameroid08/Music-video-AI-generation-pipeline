from __future__ import annotations

import re
from typing import List, Optional

from core.schemas import GlobalVideoState, LyricAnalysis, LyricSegment, PromptPackage
from analysis.lyric_analyser import VISUAL_WORDS, normalise_token
from analysis.scene_expander import expand_scene
from analysis.word_sense import disambiguate_terms

# Scene stopwords — stripped before extracting visual scene words
# These are words that carry no visual information on their own.
# NOTE: pronouns (I/we/you) are intentionally absent here because pronoun
# *presence* is detected separately by _detect_person_presence() to decide
# whether a person should appear in the scene.
_SCENE_STOPWORDS = {
    "the", "a", "an",
    "and", "or", "but", "so", "nor", "yet",
    "in", "on", "at", "to", "of", "by", "from", "with", "for", "through",
    "up", "out", "off", "as", "into", "onto", "over", "under",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "might", "may", "can",
    "not", "no", "never", "always",
    "this", "that", "these", "those",
    "there", "here", "then", "than", "when", "where", "how", "what", "who",
    "all", "just", "more", "some", "any", "every", "each", "both",
    "like", "said", "say", "got", "get", "go", "going", "gone",
    "know", "knew", "think", "thought", "feel", "felt",
    "want", "wanted", "need", "needed",
    "make", "made", "take", "took", "come", "came",
    "give", "gave", "let", "put", "see", "saw", "look",
    "about", "if", "oh", "ah", "yeah", "hey", "cause", "cuz",
    "still", "even", "now", "again", "back", "away", "down", "after", "across",
    "something", "anything", "everything", "nothing", "somewhere",
    "tell", "told", "try", "tried", "start", "stop", "turn",
    "one", "two", "first", "last",
    # contracted negatives (apostrophe stripped by regex)
    "dont", "didnt", "doesnt", "isnt", "wasnt", "arent", "werent",
    "cant", "wont", "wouldnt", "couldnt", "shouldnt", "havent", "hadnt",
    # contracted existentials / copulas / pronouns
    "theres", "thats", "heres", "whats", "whos", "wheres", "hows",
    "ive", "youve", "weve", "theyve", "hed", "shed", "wed", "theyd",
    "ill", "youll", "hell", "shell", "well", "theyll",
    "im", "youre", "hes", "shes", "theyre",
    # personal pronouns — kept out of scene words (handled via pronoun detection)
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself",
    "we", "us", "our", "ours", "ourselves",
    "he", "him", "his", "she", "her", "hers",
    "they", "them", "their", "theirs",
    "it", "its",
    # common non-visual fillers
    "already", "anymore", "ever", "once", "maybe", "really", "very",
    "gonna", "gotta", "wanna", "kinda", "sorta",
    # question words
    "why", "whether",
    # quantity / degree words
    "too", "enough", "only", "else", "also",
    "twice", "half", "many", "much", "few", "little",
    "one", "two", "three", "four", "five",
    # abstract adjectives that carry no visual content
    "easy", "hard", "pretty", "nice", "great", "different", "real", "true",
    "sure", "right", "wrong", "next", "last", "other", "another", "same",
    "mad", "numb", "front", "straight", "known", "open", "wide",
    # common non-visual verbs missed by base list
    "find", "found", "believe", "remember", "forget", "wonder", "wish",
    "wake", "sleep", "bring", "brought", "hold", "keep", "left", "leave",
    "seem", "hear", "heard", "run", "walk", "stand", "fall", "fell",
    "ask", "asked", "understand", "understood", "yes", "know", "knew",
    # prepositions / particles that slip through
    "beneath", "beside", "beyond", "between", "toward", "upon", "along",
    # vocalizations / non-lexical sounds
    "mmm", "mmmm", "hmm", "ooh", "ugh", "woo", "wooo",
    # contracted modals that carry no visual information
    "shoulda", "woulda", "coulda", "mighta", "oughta",
    "hafta", "useta", "supposta",
    # elongated exclamations that pass the len > 2 filter
    "woah", "whoa", "woahh", "woahhh", "ohhh", "ahhh", "yeahh",
    # contracted / informal non-standard forms with no visual content
    "youd", "til", "darlin", "wouldve", "couldve", "shouldve",
}

# Pronoun sets for person-presence detection
_PRONOUNS_PLURAL   = {"we", "us", "our", "ours", "ourselves"}
_PRONOUNS_SINGULAR = {"i", "me", "my", "mine", "myself"}
_PRONOUNS_SECOND   = {"you", "your", "yours", "yourself"}
_PRONOUNS_THIRD    = {"he", "him", "his", "she", "her", "hers", "they", "them", "their"}

# Words that signal shared presence (strengthen plural reading)
_TOGETHER_WORDS = {"together", "beside", "alongside", "holding", "embrace", "hand"}

# Person-nouns that, combined with a singular pronoun ("my lady", "my man"),
# imply two people are present in the scene.
_COMPANION_NOUNS = {
    "lady", "man", "woman", "girl", "boy", "lover", "baby", "babe",
    "darling", "honey", "friend", "partner", "son", "daughter", "wife", "husband",
}

# Verbs that describe an action a body physically performs — visible on screen.
# Pronouns paired with one of these verbs reliably imply a person is present
# in the scene.  Mental/emotional verbs ("feel", "love", "believe") are
# intentionally excluded: "I believe in you" or "my heart aches" do not imply
# a visible person any more than a possessive like "my life" does.
_VISIBLE_ACTIONS = {
    # Locomotion
    "walk", "walking", "walked",
    "run", "running", "ran",
    "stand", "standing", "stood",
    "sit", "sitting", "sat",
    "dance", "dancing", "danced",
    "fall", "falling", "fell",
    "rise", "rising", "rose",
    "kneel", "kneeling", "knelt",
    "crawl", "crawling", "crawled",
    "climb", "climbing", "climbed",
    "swim", "swimming", "swam",
    "fly", "flying", "flew",
    "ride", "riding", "rode",
    "drive", "driving", "drove",
    "leap", "leaping", "leapt",
    "jump", "jumping", "jumped",
    "float", "floating", "floated",
    "drift", "drifting", "drifted",
    "wander", "wandering", "wandered",
    # Physical contact / gesture
    "hold", "holding", "held",
    "touch", "touching", "touched",
    "reach", "reaching", "reached",
    "grab", "grabbing", "grabbed",
    "carry", "carrying", "carried",
    "lift", "lifting", "lifted",
    "throw", "throwing", "threw",
    "catch", "catching", "caught",
    "push", "pushing", "pushed",
    "pull", "pulling", "pulled",
    "fight", "fighting", "fought",
    "embrace", "embracing", "embraced",
    "kiss", "kissing", "kissed",
    "wave", "waving", "waved",
    "bow", "bowing", "bowed",
    "kneel", "kneeling",
    # Facial / body expression
    "cry", "crying", "cried",
    "smile", "smiling", "smiled",
    "laugh", "laughing", "laughed",
    "scream", "screaming", "screamed",
    "sing", "singing", "sang",
    "shout", "shouting", "shouted",
    "watch", "watching", "watched",
    "stare", "staring", "stared",
    "gaze", "gazing", "gazed",
    "face", "facing", "faced",
    # Bodily / physical
    "bleed", "bleeding", "bled",
    "breathe", "breathing", "breathed",
    "sweat", "sweating",
    "wear", "wearing", "wore",
    "dress", "dressing", "dressed",
}


def _pick(items: List[str], max_items: int) -> List[str]:
    seen = set()
    result = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            result.append(cleaned)
            seen.add(cleaned)
        if len(result) >= max_items:
            break
    return result


# Content-safe substitutions
# Most AI generation APIs (Replicate, Kling, Runway, etc.) block prompts that
# contain explicit weapon or graphic-violence vocabulary, regardless of artistic
# intent.  These substitutions replace the literal triggering term with a
# visually equivalent phrase that passes content filters while preserving the
# emotional and compositional meaning of the scene.
#
# Applied as the LAST step in condense_for_image_generation() and
# condense_for_video_generation(), so they never affect any upstream analysis.
_CONTENT_SAFE_SUBS: dict[str, str] = {
    # Weapons / projectiles
    "grenade":   "dark canister",
    "bomb":      "dark device",
    "bullet":    "steel fragment",
    "gun":       "weapon",
    "pistol":    "weapon",
    "rifle":     "weapon",
    "shotgun":   "weapon",
    "missile":   "projectile",
    "rocket":    "projectile",
    "explosive": "charge",
    # Blades
    "knife":     "glinting steel",
    "blade":     "sharp steel",
    "sword":     "steel weapon",
    "dagger":    "pointed steel",
    "axe":       "heavy tool",
    "machete":   "steel edge",
    # Graphic violence verbs / states
    "stab":      "pierce",
    "stabbed":   "pierced",
    # "shoot" and "shot" intentionally omitted: in generation prompts these
    # almost always mean camera shots / shooting stars, not gunfire.
    "bleed":     "wound",
    "bleeding":  "wounded",
    "bled":      "wounded",
    "blood":     "crimson light",
    "bloody":    "crimson",
    "gore":      "crimson",
    "murder":    "tragedy",
    "murdered":  "lost",
    "kill":      "silence",      # "overcome" confused Kling into paper/document imagery
    "killed":    "silenced",     # "silenced a man" reads as drama, not murder
    "killing":   "silencing",
    "dead":      "gone",         # "still" read as adjective (camera still), not death
    "death":     "loss",
    "dying":     "fading",
    # Physical abuse language
    "punch":     "strike",
    "punched":   "struck",
    "beat":      "struck",
    "beaten":    "worn",
    "bruise":    "mark",
    "bruised":   "marked",
    "fist":      "clenched hand",
    "choke":     "grip",
    "choked":    "gripped",
    # Other policy-triggering terms
    "poison":    "bitter draught",
    "poisoned":  "consumed",
    "noose":     "rope",
    "hang":      "suspend",
    "suicide":   "despair",
    "overdose":  "collapse",
    # Profanity — always substituted so prompts pass content filters on first attempt
    "motherfucker": "intensity",
    "motherfuckin": "intense",
    "motherfucka":  "intensity",
    "mothafucka":   "intensity",
    "fuckin":       "intense",
    "fucking":      "intense",
    "fuck":         "raw energy",
    "shits":        "chaos",
    "shit":         "chaos",
    "bullshit":     "noise",
    "bitches":      "fierce",
    "bitch":        "fierce",
    "niggas":       "people",
    "nigga":        "person",
    "asshole":      "antagonist",
    "bastard":      "stranger",
}

# Compiled once at import time for efficiency.
_SAFE_SUB_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _CONTENT_SAFE_SUBS) + r")\b",
    re.IGNORECASE,
)


def _apply_content_safe_subs(text: str) -> str:
    """
    Replace words that commonly trigger AI content filters with visually
    equivalent but policy-safe alternatives.  Case-insensitive, word-boundary
    matched.  Applied as the final step before returning a condensed prompt.
    """
    def _replace(m: re.Match) -> str:
        return _CONTENT_SAFE_SUBS[m.group(0).lower()]
    return _SAFE_SUB_RE.sub(_replace, text)


_VOCALISATION_RE = re.compile(
    r"^[mhH]+$"
    r"|^(mm+|hmm+|ooh+|ugh+|uh+|ah+|oh+"
    r"|la+|na+|da+|ba+|ya+|wa+|ra+|woo+"
    r"|whoa+|woah+|yeah+|hey+|ha+|ho+|hu+)[\s,\-!]*$"
    r"|^((oh|ah|eh|uh|whoa|woah|yeah|na|la|da|ba|hey|ha|mm|hmm|woo)"
    r"[\s,\-!]*){2,}$",
    re.IGNORECASE,
)


def _is_visual_word(word: str) -> bool:
    """True if word or its normalised form appears in VISUAL_WORDS."""
    return word in VISUAL_WORDS or normalise_token(word) in VISUAL_WORDS


def _lyric_to_scene_words(text: str) -> str:
    """
    Extract visual content words from a lyric line, with VISUAL_WORDS nouns
    sorted to the FRONT so the model's highest-attention tokens are concrete.

    Rules
    -----
    1. Strip punctuation, hyphens, stopwords, and non-lexical vocalisations.
    2. Split remaining words into concrete (in VISUAL_WORDS) and abstract.
    3. Return concrete words first, then abstract — up to 8 words total.
    4. If no words survive at all, return "" so the setting fallback fires.

    Word-form matching uses normalise_token() so plurals and simple inflections
    are recognised: "dreams" → "dream", "photographs" → "photograph", etc.

    Examples
        "There's no combination of words I could put on a postcard"
            → "postcard combination words"      (postcard hoisted to front)
        "We'll sit beneath the mango tree"
            → "mango tree"                      (mango + tree both concrete)
        "Like a shoebox of photographs with sepia-toned lovin'"
            → "shoebox photographs"             (both concrete, lovin dropped)
        "But if all of these dreams might find their way"
            → "dreams"                         (dreams normalised → dream ✓)
        "It's always better when we're together"
            → ""                               (no concrete nouns → fallback)
        "mm-mm-mm-mm, mm-mm-mm"
            → ""                               (all vocalisations → fallback)
    """
    # Replace hyphens with spaces before stripping punctuation
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    all_words = [
        w for w in cleaned.split()
        if w not in _SCENE_STOPWORDS
        and len(w) > 2
        and not _VOCALISATION_RE.match(w)
    ]

    # Partition into concrete visual nouns vs. everything else
    # Use _is_visual_word() so plurals/inflections ("dreams", "photographs") match
    concrete = [w for w in all_words if _is_visual_word(w)]
    abstract = [w for w in all_words if not _is_visual_word(w)]

    # Concrete words lead; abstract fill remaining slots
    ordered = concrete + abstract
    return " ".join(ordered[:8])


def _hero_noun(scene_words: str) -> Optional[str]:
    """
    Return the first VISUAL_WORDS noun from scene_words, or None.

    Used to reinforce the subject in the imagery slot so the noun appears
    twice in the prompt — giving CLIP extra weight on the concrete subject.
    Checks both the raw word and its normalised form.
    """
    for word in scene_words.split():
        if _is_visual_word(word):
            return word
    return None


def _has_concrete_noun(scene_words: str) -> bool:
    """True if scene_words contains at least one VISUAL_WORDS token."""
    return any(_is_visual_word(w) for w in scene_words.split())


def _count_concrete_visuals(text: str) -> int:
    """
    Count how many distinct VISUAL_WORDS tokens appear in *text*.

    Used to decide whether to suppress the unconditional "I + you → couple"
    and endearment person-presence triggers.  When the lyric already contains
    at least one concrete visual noun (halo, walls, sun, fire …) the object
    should dominate the generated image rather than a human figure.

    Checks both raw and normalised (plural / inflected) word forms so that
    "halos", "walls", "rays" all count correctly.
    """
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return sum(1 for w in cleaned.split() if _is_visual_word(w))


# Tokens that the LLM imagery analyser sometimes returns but carry no visual weight.
# Applied as a post-filter before including imagery/motif tokens in the prompt.
_IMAGERY_STOPWORDS = _SCENE_STOPWORDS | {
    "like", "thing", "things", "way", "find", "way",
    "moment", "moments", "time", "times",
    "new", "old", "big", "small",
}


def _filter_imagery_tokens(tokens: List[str]) -> List[str]:
    """Remove non-visual tokens from LLM-generated imagery/motif lists."""
    result = []
    for t in tokens:
        cleaned = t.lower().strip()
        if cleaned and cleaned not in _IMAGERY_STOPWORDS and len(cleaned) > 2:
            result.append(t)
    return result


# Subject nouns — character archetypes and roles that should LEAD the prompt
# These are the kinds of figures that should appear as "a cowboy in space" rather
# than being buried after scene/mood words.  Compound noun detection will pair
# these with an adjacent modifier (e.g. "space" → "space cowboy").
_SUBJECT_NOUNS = {
    # western / adventure
    "cowboy", "outlaw", "gunslinger", "ranger", "sheriff", "bandit",
    # space / sci-fi
    "astronaut", "cosmonaut", "spaceman", "rocketman",
    # military / warrior
    "soldier", "warrior", "knight", "gladiator", "samurai", "ninja",
    # maritime
    "sailor", "pirate", "captain",
    # royalty / mythology
    "king", "queen", "prince", "princess", "god", "goddess", "angel", "demon",
    # street / underworld
    "rebel", "joker", "fool", "villain", "trickster", "gambler",
    # traveller / seeker
    "dreamer", "rider", "wanderer", "pilgrim", "stranger", "nomad", "drifter",
    # occupation archetypes that imply a visual character type
    "preacher", "prophet", "witch", "wizard", "sorcerer", "magician",
    "hunter", "thief", "rogue", "spy", "ghost", "shadow",
}

# Single-word modifiers that, when directly adjacent to a _SUBJECT_NOUN, form a
# compound identity (e.g. "space" + "cowboy" → "space cowboy").
_COMPOUND_MODIFIERS = {
    "space", "midnight", "electric", "neon", "golden", "silver", "dark",
    "iron", "steel", "stone", "fire", "ice", "storm", "thunder", "lightning",
    "cosmic", "star", "solar", "lunar", "urban", "desert", "ocean", "sky",
    "blood", "shadow", "ghost", "lost", "lone", "wild", "black", "white",
    "red", "blue", "green", "purple", "chrome", "crystal",
}


def _extract_subject_phrase(text: str) -> Optional[str]:
    """
    Detect a character archetype phrase in a lyric line.

    Returns a compact string like "space cowboy", "midnight rider", or
    "astronaut" that should lead the image prompt.  Returns None if no
    recognisable subject noun is found.

    Strategy
    --------
    1. Tokenise and lower-case the lyric.
    2. Find each token that is in _SUBJECT_NOUNS (raw or normalised).
    3. Check the immediately preceding token — if it is a _COMPOUND_MODIFIER,
       return "modifier noun" as the compound phrase.
    4. Otherwise return just the bare noun.
    5. If multiple subject nouns exist, return the first.
    """
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    words   = cleaned.split()

    for i, word in enumerate(words):
        norm = normalise_token(word)
        if word in _SUBJECT_NOUNS or norm in _SUBJECT_NOUNS:
            canonical = word if word in _SUBJECT_NOUNS else norm
            # Check for a compound modifier immediately before
            if i > 0 and words[i - 1] in _COMPOUND_MODIFIERS:
                return f"{words[i - 1]} {canonical}"
            return canonical
    return None


def _resolve_character_descriptor(text: str, global_state: "GlobalVideoState") -> Optional[str]:
    """
    Gender-aware replacement for ``_detect_person_presence``.

    Reads singer / you character tokens from ``global_state.characters`` and
    returns a gendered phrase ("woman in scene", "man and woman together", …).
    Falls back to ``_detect_person_presence`` when no gender is configured so
    behaviour is identical to the old code path for unconfigured songs.

    Third-person pronouns (he/she/they) map to a neutral descriptor for a
    separate character — they do NOT use the singer or 'you' character, which
    matches the requirement that segments about "someone else" generate a
    different, unrelated figure.
    """
    singer_char = next((c for c in global_state.characters if c.character_id == "singer"), None)
    you_char    = next((c for c in global_state.characters if c.character_id == "you"),    None)

    # Only gender-specific words count here — "consistent recurring figure" is a
    # continuity hint for the prompt, not a person-presence descriptor.
    _GENDER_WORDS = {"woman", "man", "person"}
    singer_word = next(
        (t for t in (singer_char.appearance_tokens if singer_char else []) if t in _GENDER_WORDS),
        "",
    )
    you_word = next(
        (t for t in (you_char.appearance_tokens if you_char else []) if t in _GENDER_WORDS),
        "",
    )

    # No gender configured at all — behave exactly like original
    if not singer_word and not you_word:
        return _detect_person_presence(text)

    singer_word = singer_word or "person"
    you_word    = you_word    or "person"

    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    words   = set(cleaned.split())

    has_plural        = bool(_PRONOUNS_PLURAL   & words)
    has_singular      = bool(_PRONOUNS_SINGULAR & words)
    has_second        = bool(_PRONOUNS_SECOND   & words)
    has_third         = bool(_PRONOUNS_THIRD    & words)
    has_together      = bool(_TOGETHER_WORDS    & words)
    has_companion     = bool(_COMPANION_NOUNS   & words)
    has_first_subject = bool({"i", "my"}        & words)
    has_visible       = bool(_VISIBLE_ACTIONS   & words)

    # Third-person gender inferred from the actual pronoun — this is a
    # different person from both the singer and the "you" character.
    has_he  = bool({"he", "him", "his"}   & words)
    has_she = bool({"she", "her", "hers"} & words)
    if has_he and not has_she:
        third_word = "man"
    elif has_she and not has_he:
        third_word = "woman"
    else:
        third_word = "person"

    # Plural / together stays unconditional
    if has_plural or has_together:
        return f"{singer_word} and {you_word} together in scene"

    # Concrete-visual guard (mirrors _detect_person_presence)
    # Suppress "I + you" and endearment triggers when the lyric contains at
    # least one concrete VISUAL_WORDS noun so the object dominates the image.
    _n_concrete = _count_concrete_visuals(text)

    if has_first_subject and has_second:
        if _n_concrete == 0:
            return f"{singer_word} and {you_word} together in scene"
        # fall through to visible-action gate below

    # Endearment terms as implicit second-person address
    # "baby, don't go" / "oh honey, stay" → the addressed person is present
    # even without a traditional second-person pronoun or visible-action verb.
    _endo_senses = disambiguate_terms(text)
    _has_endearment = any(s == "endearment" for s in _endo_senses.values())
    if _has_endearment and _n_concrete == 0:
        if has_first_subject or has_singular:
            return f"{singer_word} and {you_word} in scene"
        return f"{you_word} in scene"

    # All remaining cases require a visible embodied action or a companion noun
    if not has_visible and not has_companion:
        return None

    if has_singular and has_companion:
        return f"{singer_word} and {you_word} in scene"
    if has_second and (has_singular or has_companion):
        return f"{singer_word} and {you_word} in scene"
    if has_second:
        return f"{you_word} in scene"
    if has_singular:
        return f"{singer_word} in scene"
    if has_third:
        return f"{third_word} in scene"   # third person — not singer or you

    return None


def _detect_person_presence(text: str) -> Optional[str]:
    """
    Detect whether people should appear in the scene based on pronouns AND
    the presence of a physically visible action verb.

    The key insight is that most pop lyrics contain possessive pronouns
    ("my heart", "my life", "your love") or mental-state verbs ("I feel",
    "I believe", "I know") that do NOT imply a human figure is visible on
    screen.  Only when a pronoun accompanies a verb describing a body
    performing a visible action should person presence be triggered.

    Exceptions that still fire without a visible verb:
      - Plural / collective pronouns (we / us / our / together) → reliable
        indicators of multiple people, even without an action verb.
      - Both "I" and "you" in the same line → face-to-face intimate
        exchange; implies two people regardless of the verb.

    Rules (checked in order):
      "we / us / our / together"         → "couple together in scene"
      "I/me/my" + "you/your"             → "couple together in scene"
      [any pronoun] + [visible action]   → person / couple (see below)
      no pronoun + visible action        → None  (action is implied abstract)
      no pronoun or action               → None  (object / landscape shot)
    """
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    words   = set(cleaned.split())

    has_plural   = bool(_PRONOUNS_PLURAL   & words)
    has_singular = bool(_PRONOUNS_SINGULAR & words)
    has_second   = bool(_PRONOUNS_SECOND   & words)
    has_third    = bool(_PRONOUNS_THIRD    & words)
    has_together = bool(_TOGETHER_WORDS    & words)
    has_companion = bool(_COMPANION_NOUNS  & words)

    # Unconditional plural / collective trigger
    # "we", "us", "our", "together" — reliable without needing a visible verb.
    if has_plural or has_together:
        return "couple together in scene"

    # Both first-person SUBJECT and second-person → intimate pair
    # "I need you", "I love you", "I believe in you" — the speaker is directly
    # addressing someone, implying face-to-face co-presence even without a
    # physical action verb.
    # Use only subject/possessive forms ("i", "my") here, NOT the object form
    # ("me"), to avoid false positives on lines like "your love haunts me"
    # where "me" is merely the recipient of a metaphorical action.
    has_first_subject = bool({"i", "my"} & words)

    # Concrete-visual guard
    # When the lyric already contains a concrete VISUAL_WORDS noun (halo, walls,
    # sun, fire …) the unconditional "I + you" and endearment triggers are
    # suppressed so the visual object dominates the generated image rather than
    # a human figure.  The plural/together gate above stays unconditional because
    # collective pronouns reliably mean multiple people are genuinely present.
    # The visible-action gate further below is also unaffected — "you stood
    # outside" correctly adds a person even if the lyric has a visual noun.
    _n_concrete = _count_concrete_visuals(text)

    if has_first_subject and has_second:
        if _n_concrete == 0:
            return "couple together in scene"
        # else: at least one concrete visual exists — fall through to the
        # visible-action gate so person presence requires a physical verb.

    # Endearment terms as implicit second-person address
    # "baby, don't go" / "oh honey, stay" — a vocative term of endearment
    # implies the addressed person is present in the scene even without an
    # explicit "you" pronoun or a visible-action verb.
    # Gated the same way: suppressed when a concrete visual noun is present.
    _endo_senses = disambiguate_terms(text)
    _has_endearment = any(s == "endearment" for s in _endo_senses.values())
    if _has_endearment and _n_concrete == 0:
        if has_first_subject or has_singular:
            return "couple together in scene"
        return "person in scene"

    # Remaining cases require a visible embodied action
    # This prevents "my heart is gold", "I believe", "your voice haunts me"
    # from producing spurious "person in scene" descriptors.
    has_visible = bool(_VISIBLE_ACTIONS & words)
    if not has_visible:
        return None

    # Pronoun + visible action → include a human figure
    if has_singular and has_companion:
        return "couple together in scene"
    if has_second and (has_singular or has_companion):
        return "couple together in scene"
    if has_second:
        return "two people"
    if has_singular or has_third:
        return "person in scene"

    return None


def _brief_setting(full_setting: str) -> str:
    """
    Compress a verbose genre setting string to 2–3 words for use as a
    fallback anchor when a lyric has no extractable concrete nouns.

    The full setting strings (e.g. "clean contemporary spaces or vivid abstract
    backgrounds") are designed to be read by humans; they are too long to sit at
    the front of a CLIP prompt without dominating.  This helper strips adjectives
    and takes the most specific noun phrase from the first clause.

    Examples
    --------
    "clean contemporary spaces or vivid abstract backgrounds" → "contemporary spaces"
    "peaceful outdoor nature, gentle open landscape"          → "outdoor landscape"
    "wide open plains, dusty road, farmland, blue sky"        → "open plains"
    "dramatic landscape or gritty urban environment"          → "dramatic landscape"
    "neon-lit city or abstract digital space"                 → "neon city"
    """
    # Take the first clause only (before comma or 'or')
    clause = re.split(r",|\bor\b", full_setting.strip(), maxsplit=1)[0].strip()
    # Drop leading filler adjectives that add no visual specificity
    _DROP_ADJ = {
        "clean", "bright", "vivid", "bold", "warm", "soft", "quiet", "dark",
        "wide", "vast", "gentle", "raw", "flat", "harsh", "heavy", "rich",
        "cool", "muted", "stark", "deep", "open", "blurred",
    }
    words = [w for w in clause.split() if w.lower() not in _DROP_ADJ]
    # Also drop "neon-lit" → keep "neon"
    words = [re.sub(r"-lit$|-toned$|-filled$", "", w) for w in words]
    return " ".join(words[:3]).strip() if words else clause


# Regex to detect whole lines that are pure non-lexical vocalisations —
# "woahhh oh oh oh", "na na na na", "yeah yeah yeah baby", etc.
# Used to skip the scene/setting fallback and render pure atmosphere instead.
_FILLER_LINE_RE = re.compile(
    r"^[\s,\-!.?~]*"
    r"(oh+|ah+|eh+|uh+|ooh+|whoa+|woah+|yeah+|yea+|hey+|"
    r"ha+|ho+|hu+|na+|la+|da+|ba+|ra+|wa+|mm+|hmm+|hm+)"
    r"([\s,\-!.?~]+"
    r"(oh+|ah+|eh+|uh+|ooh+|whoa+|woah+|yeah+|yea+|hey+|"
    r"ha+|ho+|hu+|na+|la+|da+|ba+|ra+|wa+|mm+|hmm+|hm+|baby|babe))*"
    r"[\s,\-!.?~]*$",
    re.IGNORECASE,
)


def _is_filler_lyric(text: str) -> bool:
    """
    Return True when the entire lyric line is non-lexical vocalisations.

    Examples that return True
    -------------------------
    "woahhh oh oh oh"
    "na na na na na"
    "yeah yeah yeah, baby"
    "mm-mm-mm-mm"
    "oh oh oh oh oh oh"

    Examples that return False
    --------------------------
    "Easy come, easy go"      (has lexical content)
    "oh, what a night"        (has 'night' — visual word)
    """
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_FILLER_LINE_RE.match(stripped))


# Section → shot-mode phrases
# Injected into every prompt so chorus shots are wide/energetic and verse shots
# are intimate, giving the video a consistent structural visual rhythm.
_SECTION_SHOT_MODE: dict[str, str] = {
    "chorus":     "wide cinematic frame, high energy",
    "hook":       "wide cinematic frame, high energy",
    "verse":      "intimate close-up framing",
    "pre_chorus": "medium shot, building tension",
    "bridge":     "dramatic angle, transitional shift",
    "intro":      "wide establishing shot",
    "outro":      "slow pull-back, reflective wide shot",
}


def _resolve_character_with_wardrobe(text: str, global_state: GlobalVideoState) -> Optional[str]:
    """
    Wraps ``_resolve_character_descriptor`` and appends each in-scene
    character's wardrobe tokens so clothing stays consistent across shots.

    Returns None (no person in scene) when the base descriptor is None.
    """
    descriptor = _resolve_character_descriptor(text, global_state)
    if not descriptor:
        return None

    singer_char = next((c for c in global_state.characters if c.character_id == "singer"), None)
    you_char    = next((c for c in global_state.characters if c.character_id == "you"),    None)

    if not ((singer_char and singer_char.wardrobe_tokens) or (you_char and you_char.wardrobe_tokens)):
        return descriptor

    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    words   = set(cleaned.split())

    has_singular     = bool(_PRONOUNS_SINGULAR & words)
    has_second       = bool(_PRONOUNS_SECOND   & words)
    has_plural       = bool(_PRONOUNS_PLURAL   & words)
    has_together     = bool(_TOGETHER_WORDS    & words)
    has_first_subj   = bool({"i", "my"}        & words)
    has_visible      = bool(_VISIBLE_ACTIONS   & words)

    singer_present = (
        (has_singular and has_visible)
        or has_plural or has_together
        or (has_first_subj and has_second)
    )
    you_present = (
        (has_second and (has_visible or has_first_subj))
        or has_plural or has_together
    )

    wardrobe: list[str] = []
    if singer_present and singer_char and singer_char.wardrobe_tokens:
        wardrobe.extend(singer_char.wardrobe_tokens)
    if you_present and you_char and you_char.wardrobe_tokens:
        wardrobe.extend(you_char.wardrobe_tokens)

    if not wardrobe:
        return descriptor
    return f"{descriptor}, {', '.join(wardrobe)}"


def condense_for_image_generation(
    prompt_package: PromptPackage,
    analysis: LyricAnalysis,
    global_state: GlobalVideoState,
    segment: Optional[LyricSegment] = None,
) -> str:
    """
    Build a short, visually-focused prompt optimised for SDXL's 77-token CLIP limit.

    Priority order (most → least CLIP attention):
    1. Lyric scene words — the concrete nouns/verbs from the actual lyric line
    2. Song aesthetic    — global style phrase (e.g. "warm pastoral, peaceful")
    3. Preset imagery / motifs
    4. Person presence   — "couple together" / "a person" when pronouns present
    5. Lighting          ─┐  from SongContext so they stay constant across the
    6. Palette           ─┘  whole video (prevents per-segment palette drift)
    7. Emotion / mood
    8. Art direction     — rendering style (e.g. "35mm film photography, warm grain")

    Key design choices:
    - Concrete nouns from the lyric come FIRST because SDXL's CLIP encoder
      weights early tokens most heavily.
    - Person presence is derived from pronouns, not from the imagery fallback,
      so figures appear only when the lyric genuinely refers to people.
    - The art_direction tail keeps the visual medium consistent across all
      images in the same video (no mixing of photo-real and illustration).
    """
    # Pull song-level context
    song_ctx     = global_state.song_context    # None only on very old code paths
    acoustic_ctx = global_state.acoustic_context  # None when no audio file given

    if song_ctx:
        aesthetic_note = song_ctx.aesthetic
        lighting       = song_ctx.lighting
        palette        = song_ctx.palette[:3]
        setting        = song_ctx.setting      # fallback when lyric has no nouns
        art_direction  = song_ctx.art_direction
    else:
        aesthetic_note = None
        lighting       = global_state.style_profile.lighting or "cinematic lighting"
        palette        = _pick(global_state.style_profile.palette, 3)
        setting        = None
        art_direction  = None

    # Acoustic fallback — fills palette / lighting gaps when genre analysis
    # cannot produce them (e.g. unknown genre, very short lyrics files).
    if not palette and acoustic_ctx:
        palette = acoustic_ctx.palette_hint[:3]
    if (not lighting or lighting == "cinematic lighting") and acoustic_ctx and acoustic_ctx.lighting_hint:
        lighting = acoustic_ctx.lighting_hint

    # Override lighting and palette for strongly negative segments.
    # The genre-derived song_ctx values (e.g. "bright even light, bold vibrant
    # primaries" for pop) clash with sadness/grief content.  Replace with the
    # per-segment emotion-derived values when valence is clearly negative.
    if analysis.emotion.valence <= -0.3:
        lighting = analysis.visual_attributes.lighting
        palette  = analysis.visual_attributes.colour_palette[:3]
        if analysis.emotion.primary_emotion == "sadness":
            aesthetic_note = None   # suppress "energetic, clean" for grief

    imagery = _pick(_filter_imagery_tokens(analysis.visual_attributes.imagery), 2)
    motifs  = _pick(_filter_imagery_tokens(analysis.visual_attributes.motifs),  2)
    emotion = analysis.emotion.primary_emotion
    camera  = analysis.visual_attributes.camera_style or "cinematic"

    parts: List[str] = []

    # 0. Subject phrase — character archetype leads when present
    # "some people call me a space cowboy" → "space cowboy" at position 1.
    # CLIP attention decays with token position, so the character identity must
    # come first.  When found, person_presence is suppressed (redundant).
    subject_phrase = _extract_subject_phrase(analysis.cleaned_text)
    if subject_phrase:
        parts.append(subject_phrase)

    # 1. Scene anchor: concrete nouns/scene from the lyric line
    # Detect pure-vocalisaton lines ("woahhh oh oh oh", "na na na") first —
    # they have no extractable visual content and need a different fallback.
    is_filler = _is_filler_lyric(analysis.cleaned_text)
    scene_words = "" if is_filler else _lyric_to_scene_words(analysis.cleaned_text)

    # Scene expansion: replace sparse keyword tokens with a rich visual scene
    # description when a known phrase or metaphor is found in the lyric.
    if not is_filler and not subject_phrase:
        _expanded = expand_scene(analysis.cleaned_text, analysis, scene_words)
        if _expanded:
            scene_words = _expanded

    hero        = _hero_noun(scene_words)          # first concrete noun, or None

    if subject_phrase:
        # Subject phrase already leads — add scene_words as supporting context
        # but strip the subject noun itself to avoid exact repetition.
        subject_tokens = set(subject_phrase.lower().split())
        supporting = " ".join(
            w for w in scene_words.split()
            if w.lower() not in subject_tokens
        ).strip()
        if supporting:
            parts.append(supporting)
    elif hero:
        # No archetype noun but there's a concrete visual noun — lead with it
        parts.append(scene_words)
    elif is_filler:
        # Pure vocalisation ("woahhh oh oh oh"): use acoustic scene context when
        # available so the visual environment stays coherent with the song's
        # sonic character.  Fall back to a generic atmosphere cue otherwise.
        if acoustic_ctx and acoustic_ctx.scene_hint:
            parts.append(acoustic_ctx.scene_hint)
        else:
            parts.append("abstract emotional atmosphere, cinematic mood")
    elif setting:
        # No concrete noun (pure abstraction like "love is the answer",
        # "it's always better when we're together") — use a COMPRESSED version
        # of the genre setting so we don't flood the first token positions with
        # a verbose phrase that drowns out every other descriptor.
        parts.append(_brief_setting(setting))
    elif acoustic_ctx and acoustic_ctx.scene_hint:
        # No genre setting either — use acoustic-derived scene as last resort.
        parts.append(acoustic_ctx.scene_hint)

    # 1b. Verse narrative modifier
    # Injected when this segment belongs to a verse with a detectable narrative
    # arc (dream/waking, memory, journey, etc.).  Positions the image within the
    # story told across the verse — e.g. "ethereal dreamlike haze" at the start
    # of a dream arc, "dream dissolving into waking reality" at the end.
    verse_ctx = global_state.verse_contexts.get(analysis.segment_id) if global_state.verse_contexts else None
    if verse_ctx and verse_ctx.scene_modifier:
        parts.append(verse_ctx.scene_modifier)

    # 1c. Section shot mode (chorus → wide, verse → close-up, etc.)
    if segment is not None:
        _sec_val = segment.section_type.value if hasattr(segment.section_type, "value") else str(segment.section_type)
        _shot = _SECTION_SHOT_MODE.get(_sec_val, "")
        if _shot:
            parts.append(_shot)

    # 2. Song aesthetic note
    if aesthetic_note:
        parts.append(aesthetic_note)

    # 3. Imagery + motifs — reinforce hero noun if present
    # Deduplicate against scene_words: don't re-list words already in step 1.
    # Exception: the hero noun intentionally repeats once for CLIP double-weight.
    _scene_word_set = set(scene_words.lower().split())

    if subject_phrase:
        _filtered_im = [t for t in _filter_imagery_tokens(imagery + motifs)
                        if t.lower() not in _scene_word_set]
        visual_terms = _pick(_filtered_im, 3)
    elif hero:
        # Hero repeats (CLIP emphasis); all other scene words are stripped.
        _non_hero_scene = _scene_word_set - {hero.lower()}
        _candidates = [hero] + [t for t in imagery + motifs
                                if t != hero and t.lower() not in _non_hero_scene]
        visual_terms = _pick(_filter_imagery_tokens(_candidates), 3)
    else:
        _filtered_im = [t for t in _filter_imagery_tokens(imagery + motifs)
                        if t.lower() not in _scene_word_set]
        visual_terms = _pick(_filtered_im, 3)

    if visual_terms:
        parts.append(", ".join(visual_terms))

    # 4. Person presence: pronouns → include human figures + wardrobe
    # Suppressed when a subject_phrase was found (the character is already named).
    # Uses singer/you gender and wardrobe tokens from global_state.characters.
    person = _resolve_character_with_wardrobe(analysis.cleaned_text, global_state)
    if person and not subject_phrase:
        parts.append(person)

    # 5. Lighting
    parts.append(lighting)

    # 6. Colour palette
    if palette:
        parts.append(", ".join(palette))

    # 7. Mood
    parts.append(f"{emotion} mood")

    # 8. Art direction — rendering medium for visual consistency
    if art_direction:
        parts.append(art_direction)
    else:
        parts.append(camera)

    return _apply_content_safe_subs(", ".join(parts))


# Video scene-word extraction — keeps action verbs
# Derived from _SCENE_STOPWORDS but with verbs that describe visible motion
# removed, so they survive into the video prompt.
_VIDEO_SCENE_STOPWORDS = _SCENE_STOPWORDS - {
    "run", "walk", "stand", "fall", "fly", "ride", "call", "reach",
    "look", "turn", "wake", "dance", "sing", "fight", "climb",
    "soar", "drift", "fade", "burn", "shine", "rise", "move",
    "chase", "wander", "float", "fall", "leap", "crawl", "watch",
}


def _motion_cue_for_emotion(emotion: str, energy: str) -> str:
    """
    Return a Kling-friendly motion cue based on the segment's emotion and energy.

    High-energy / joyful segments get dynamic handheld movement.
    Sad / low-energy segments get slow drifting.
    Neutral gets smooth cinematic movement.
    """
    emotion = emotion.lower()
    energy  = energy.lower()

    if energy == "high" or emotion in ("joy", "excitement", "euphoria", "triumph", "celebration"):
        return "dynamic handheld camera, energetic motion, vivid movement"
    if emotion in ("sadness", "grief", "longing", "melancholy", "regret"):
        return "slow gentle drift, languid camera movement, soft fade"
    if emotion in ("anger", "rage", "defiance", "tension"):
        return "intense shaky camera, rapid cuts, dramatic push-in"
    if emotion in ("love", "romance", "tenderness", "warmth"):
        return "slow romantic dolly, warm cinematic glide"
    if emotion in ("mystery", "fear", "unease", "dread"):
        return "creeping slow zoom, eerie still camera, ominous drift"
    if energy == "low":
        return "slow meditative drift, still wide shot"
    # Default: smooth neutral cinematic
    return "smooth cinematic motion, gentle camera movement"


def _lyric_to_scene_words_video(text: str) -> str:
    """
    Like _lyric_to_scene_words but retains motion/action verbs.

    Kling text-to-video can depict action ("cowboy riding", "angel falling")
    so verbs carry genuine visual weight here — unlike still-image generation
    where they confuse the diffusion model.
    """
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    all_words = [
        w for w in cleaned.split()
        if w not in _VIDEO_SCENE_STOPWORDS
        and len(w) > 2
        and not _VOCALISATION_RE.match(w)
    ]
    concrete = [w for w in all_words if _is_visual_word(w)]
    abstract = [w for w in all_words if not _is_visual_word(w)]
    return " ".join((concrete + abstract)[:10])


def _sparse_scene_fallback(text: str, setting: Optional[str]) -> str:
    """
    When scene word extraction produces fewer than 2 useful tokens, build a
    richer scene description directly from the lyric text.

    Strategy: strip only the very lightest stopwords (pronouns, articles,
    contractions) and return up to 6 words — giving Kling a natural-language
    fragment rather than a barren single word like "home" or "doing doing".
    """
    _LIGHT_STOPS = {
        "i", "me", "my", "you", "your", "we", "our", "he", "she", "they",
        "the", "a", "an", "it", "its", "im", "dont", "cant", "wont",
        "cause", "cuz", "yeah", "oh", "well", "sure",
    }
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    words = [w for w in cleaned.split() if w not in _LIGHT_STOPS and len(w) > 1]
    if len(words) >= 2:
        return " ".join(words[:6])
    return setting or ""


def condense_for_video_generation(
    prompt_package: PromptPackage,
    analysis: LyricAnalysis,
    global_state: GlobalVideoState,
    aesthetic_override: Optional[str] = None,
    lighting_override: Optional[str] = None,
    segment: Optional[LyricSegment] = None,
) -> str:
    """
    Build a text-to-video prompt for Kling's text-to-video endpoint.

    Differences from ``condense_for_image_generation``:
    - Action verbs from the lyric are kept (they describe motion Kling can depict)
    - An explicit ``cinematic motion`` cue is added so Kling produces camera movement
    - The verse arc modifier is used as an atmosphere hint rather than stripped
    - Person presence is always included (Kling handles human figures well)
    - Slightly fewer palette terms to save token budget for motion descriptors

    Priority order (subject → action → scene → motion cue → style → mood):
    0. Subject archetype phrase     — "space cowboy", "midnight rider"
    1. Scene words + action verbs   — concrete nouns and motion verbs from lyric
    1b. Verse arc modifier          — atmospheric / narrative context
    2. Explicit motion cue          — "cinematic motion, smooth camera movement"
    3. Song aesthetic note
    4. Imagery / motifs
    5. Person presence
    6. Lighting
    7. Colour palette  (2 colours max — keep prompt tight)
    8. Mood
    """
    song_ctx     = global_state.song_context
    acoustic_ctx = global_state.acoustic_context

    if song_ctx:
        aesthetic_note = aesthetic_override or song_ctx.aesthetic
        lighting       = lighting_override  or song_ctx.lighting
        palette        = song_ctx.palette[:2]
        setting        = song_ctx.setting
    else:
        aesthetic_note = aesthetic_override or None
        lighting       = lighting_override  or global_state.style_profile.lighting or "cinematic lighting"
        palette        = _pick(global_state.style_profile.palette, 2)
        setting        = None

    # Acoustic fallback for palette / lighting
    if not palette and acoustic_ctx:
        palette = acoustic_ctx.palette_hint[:2]
    if (not lighting or lighting == "cinematic lighting") and acoustic_ctx and acoustic_ctx.lighting_hint:
        lighting = acoustic_ctx.lighting_hint

    # Override lighting and palette for strongly negative segments (same logic
    # as condense_for_image_generation).  Skipped when caller passes explicit
    # overrides — those take precedence.
    if analysis.emotion.valence <= -0.3 and not lighting_override and not aesthetic_override:
        lighting = analysis.visual_attributes.lighting
        palette  = analysis.visual_attributes.colour_palette[:2]
        if analysis.emotion.primary_emotion == "sadness":
            aesthetic_note = None

    imagery = _pick(_filter_imagery_tokens(analysis.visual_attributes.imagery), 2)
    motifs  = _pick(_filter_imagery_tokens(analysis.visual_attributes.motifs),  1)
    emotion = analysis.emotion.primary_emotion
    energy  = analysis.visual_attributes.energy.value

    parts: List[str] = []

    # 0. Subject phrase
    subject_phrase = _extract_subject_phrase(analysis.cleaned_text)
    if subject_phrase:
        parts.append(subject_phrase)

    # 1. Scene words including action verbs
    scene_words = _lyric_to_scene_words_video(analysis.cleaned_text)

    # Scene expansion: replace sparse keyword tokens with a rich visual scene
    # description when a known phrase or metaphor is found in the lyric.
    if not subject_phrase:
        _expanded = expand_scene(analysis.cleaned_text, analysis, scene_words)
        if _expanded:
            scene_words = _expanded

    if subject_phrase:
        subject_tokens = set(subject_phrase.lower().split())
        supporting = " ".join(
            w for w in scene_words.split() if w.lower() not in subject_tokens
        ).strip()
        # If too sparse, use the light-strip fallback for richer context
        if not supporting or len(supporting.split()) < 2:
            supporting = _sparse_scene_fallback(analysis.cleaned_text, setting) or supporting
            # Remove subject tokens from fallback too
            supporting = " ".join(
                w for w in supporting.split() if w.lower() not in subject_tokens
            ).strip()
        if supporting:
            parts.append(supporting)
    else:
        # No subject phrase — use scene words if rich enough, else sparse fallback
        if len(scene_words.split()) >= 2:
            parts.append(scene_words)
        else:
            fallback = _sparse_scene_fallback(analysis.cleaned_text, setting)
            if fallback:
                parts.append(fallback)
            elif acoustic_ctx and acoustic_ctx.scene_hint:
                parts.append(acoustic_ctx.scene_hint)
            elif setting:
                parts.append(setting)

    # 1b. Verse arc atmosphere
    verse_ctx = (
        global_state.verse_contexts.get(analysis.segment_id)
        if global_state.verse_contexts else None
    )
    if verse_ctx and verse_ctx.scene_modifier:
        parts.append(verse_ctx.scene_modifier)

    # 1c. Section shot mode
    if segment is not None:
        _sec_val = segment.section_type.value if hasattr(segment.section_type, "value") else str(segment.section_type)
        _shot = _SECTION_SHOT_MODE.get(_sec_val, "")
        if _shot:
            parts.append(_shot)

    # 2. Emotion-aware motion cue for Kling
    # For filler / vocalisation lines use the tempo-derived acoustic motion hint
    # (it is more grounded in the song's actual pace than the lyric emotion cue).
    _is_filler_video = _is_filler_lyric(analysis.cleaned_text)
    if _is_filler_video and acoustic_ctx and acoustic_ctx.motion_hint:
        motion_cue = acoustic_ctx.motion_hint
    else:
        motion_cue = _motion_cue_for_emotion(emotion, energy)
    # Intensify / soften based on four-act position
    dramatic_act = getattr(analysis, "dramatic_act", None)
    if dramatic_act is not None:
        act_val = dramatic_act.value if hasattr(dramatic_act, "value") else str(dramatic_act)
        if act_val == "climax":
            # Peak of the song — override to high-intensity regardless of base cue
            if "slow" in motion_cue or "gentle" in motion_cue or "still" in motion_cue:
                motion_cue = "sweeping dramatic camera, intense cinematic surge, peak emotional intensity"
            else:
                motion_cue = motion_cue + ", building to dramatic climax"
        elif act_val == "resolution":
            # Denouement — soften to a calming motion
            if "slow" not in motion_cue and "gentle" not in motion_cue:
                motion_cue = "slow gentle pull-back, peaceful settling, soft cinematic release"
    parts.append(motion_cue)

    # 3. Song aesthetic note
    if aesthetic_note:
        parts.append(aesthetic_note)

    # 4. Imagery / motifs
    visual_terms = _pick(_filter_imagery_tokens(imagery + motifs), 2)
    if visual_terms:
        parts.append(", ".join(visual_terms))

    # 5. Person presence + wardrobe
    person = _resolve_character_with_wardrobe(analysis.cleaned_text, global_state)
    if person and not subject_phrase:
        parts.append(person)

    # 6. Lighting
    parts.append(lighting)

    # 7. Colour palette
    if palette:
        parts.append(", ".join(palette))

    # 8. Mood
    parts.append(f"{emotion} mood")

    return _apply_content_safe_subs(", ".join(parts))


def build_negative_prompt_for_image(global_state: GlobalVideoState) -> str:
    """
    Build a short negative prompt for SDXL.
    Keep it under ~30 tokens.
    """
    terms = _pick(global_state.style_profile.negative_prompt_terms, 5)
    if not terms:
        return "blurry, low quality, distorted anatomy, extra limbs"
    return ", ".join(terms)
