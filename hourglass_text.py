# Copyright 2026 The HourGlass Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Portions of this file are adapted from OmniVoice (https://github.com/k2-fsa/OmniVoice),
# Copyright 2026 Xiaomi Corp. (authors: Han Zhu), licensed under the Apache License, Version 2.0: the
# per-character duration weight table and the Unicode block table (reproduced unchanged), the order in which
# _char_weight decides a character's weight, the proportional length estimate and the short-target length
# boost, all from omnivoice/utils/duration.py.
"""Text front end of HourGlass speech synthesis: how many frames a text gets, and where a long text is cut.

The model is told how many 80 ms frames to fill. That count comes from the reference recording: its
speaking rate, read as phonetic weight per frame of speech, applied to the weight of the text to be said.
The weights are OmniVoice's per-character duration weights, so a digit costs several letters and a space a
fraction of one. Three adjustments follow the proportional estimate: a cap at a minimum number of
characters per second, a power-curve lift of estimates under two seconds (OmniVoice's short-target boost),
and an optional higher price for letters that are spelled out one by one.

A text whose reference plus estimate would run past ``max_seq_seconds`` is cut into segments, each
synthesised on the same reference and joined afterwards (see ``hourglass_audio.assemble_segments``).

Two optional steps live here as well. ``separate_repeats`` puts commas between the words of a run of one
repeated word in the text to be said. ``spelled_letter_count`` counts the spelled-out letters that the length
estimate can price higher.

Only the standard library is used.
"""

from __future__ import annotations

import bisect
import logging
import math
import re
import unicodedata
from collections.abc import Callable

__all__ = [
    "FRAMES_PER_SECOND",
    "MIN_SEGMENT_FRAMES",
    "NOT_SPELLED",
    "estimate_target_length",
    "normalize_text",
    "plan_row_segments",
    "separate_repeats",
    "speech_frames",
    "spelled_letter_count",
    "text_weight",
]

logger = logging.getLogger(__name__)

# Codec frames per second: one frame per 80 ms.
FRAMES_PER_SECOND = 12.5


def normalize_text(text: str) -> str:
    """Return ``text`` as given.

    Case, punctuation and digits are kept. The text-to-speech reader applies the optional
    :func:`separate_repeats` afterwards.

    Args:
        text: A transcript or a text to synthesise.
    Returns:
        ``text``.
    """
    return text


# ---------------------------------------------------------------------------------------------------------
# Per-character duration weights
#
# The weight table and the Unicode block table below are those of OmniVoice's ``RuleDurationEstimator``
# (``omnivoice/utils/duration.py``, Apache-2.0), reproduced unchanged together with their comments. A
# character outside every listed block takes the weight of the next block up (a binary search over the
# block ends), exactly as in the original, so the table is kept whole.
# ---------------------------------------------------------------------------------------------------------

_WEIGHTS = {
    # --- Logographic (1 char = full syllable/word) ---
    "cjk": 3.0,  # Chinese, Japanese Kanji, etc.
    # --- Syllabic / Blocks
    "hangul": 2.5,  # Korean Hangul
    "kana": 2.2,  # Japanese Hiragana/Katakana
    "ethiopic": 3.0,  # Amharic/Ge'ez
    "yi": 3.0,  # Yi script
    # --- Abugida (Consonant-Vowel complexes) ---
    "indic": 1.8,  # Hindi, Bengali, Tamil, etc.
    "thai_lao": 1.5,  # Thai, Lao
    "khmer_myanmar": 1.8,  # Khmer, Myanmar
    # --- Abjad (Consonant-heavy) ---
    "arabic": 1.5,  # Arabic, Persian, Urdu
    "hebrew": 1.5,  # Hebrew
    # --- Alphabet (Segmental) ---
    "latin": 1.0,  # English, Spanish, French, Vietnamese, etc. (Baseline)
    "cyrillic": 1.0,  # Russian, Ukrainian
    "greek": 1.0,  # Greek
    "armenian": 1.0,  # Armenian
    "georgian": 1.0,  # Georgian
    # --- Symbols & Misc ---
    "punctuation": 0.5,  # Pause capability
    "space": 0.2,  # Word boundary/Breath (0.05 / 0.22)
    "digit": 3.5,  # Numbers
    "mark": 0.0,  # Diacritics/Accents (Silent modifiers)
    "default": 1.0,  # Fallback for unknown scripts
}

# Format: (End_Codepoint, Type_Key)
_RANGES = [
    (0x02AF, "latin"),  # Latin (Basic, Supplement, Ext, IPA)
    (0x03FF, "greek"),  # Greek & Coptic
    (0x052F, "cyrillic"),  # Cyrillic
    (0x058F, "armenian"),  # Armenian
    (0x05FF, "hebrew"),  # Hebrew
    (0x077F, "arabic"),  # Arabic, Syriac, Arabic Supplement
    (0x089F, "arabic"),  # Arabic Extended-B (+ Syriac Supp)
    (0x08FF, "arabic"),  # Arabic Extended-A
    (0x097F, "indic"),  # Devanagari
    (0x09FF, "indic"),  # Bengali
    (0x0A7F, "indic"),  # Gurmukhi
    (0x0AFF, "indic"),  # Gujarati
    (0x0B7F, "indic"),  # Oriya
    (0x0BFF, "indic"),  # Tamil
    (0x0C7F, "indic"),  # Telugu
    (0x0CFF, "indic"),  # Kannada
    (0x0D7F, "indic"),  # Malayalam
    (0x0DFF, "indic"),  # Sinhala
    (0x0EFF, "thai_lao"),  # Thai & Lao
    (0x0FFF, "indic"),  # Tibetan (Abugida)
    (0x109F, "khmer_myanmar"),  # Myanmar
    (0x10FF, "georgian"),  # Georgian
    (0x11FF, "hangul"),  # Hangul Jamo
    (0x137F, "ethiopic"),  # Ethiopic
    (0x139F, "ethiopic"),  # Ethiopic Supplement
    (0x13FF, "default"),  # Cherokee
    (0x167F, "default"),  # Canadian Aboriginal Syllabics
    (0x169F, "default"),  # Ogham
    (0x16FF, "default"),  # Runic
    (0x171F, "default"),  # Tagalog (Baybayin)
    (0x173F, "default"),  # Hanunoo
    (0x175F, "default"),  # Buhid
    (0x177F, "default"),  # Tagbanwa
    (0x17FF, "khmer_myanmar"),  # Khmer
    (0x18AF, "default"),  # Mongolian
    (0x18FF, "default"),  # Canadian Aboriginal Syllabics Ext
    (0x194F, "indic"),  # Limbu
    (0x19DF, "indic"),  # Tai Le & New Tai Lue
    (0x19FF, "khmer_myanmar"),  # Khmer Symbols
    (0x1A1F, "indic"),  # Buginese
    (0x1AAF, "indic"),  # Tai Tham
    (0x1B7F, "indic"),  # Balinese
    (0x1BBF, "indic"),  # Sundanese
    (0x1BFF, "indic"),  # Batak
    (0x1C4F, "indic"),  # Lepcha
    (0x1C7F, "indic"),  # Ol Chiki (Santali)
    (0x1C8F, "cyrillic"),  # Cyrillic Extended-C
    (0x1CBF, "georgian"),  # Georgian Extended
    (0x1CCF, "indic"),  # Sundanese Supplement
    (0x1CFF, "indic"),  # Vedic Extensions
    (0x1D7F, "latin"),  # Phonetic Extensions
    (0x1DBF, "latin"),  # Phonetic Extensions Supplement
    (0x1DFF, "default"),  # Combining Diacritical Marks Supplement
    (0x1EFF, "latin"),  # Latin Extended Additional (Vietnamese)
    (0x309F, "kana"),  # Hiragana
    (0x30FF, "kana"),  # Katakana
    (0x312F, "cjk"),  # Bopomofo (Pinyin)
    (0x318F, "hangul"),  # Hangul Compatibility Jamo
    (0x9FFF, "cjk"),  # CJK Unified Ideographs (Main)
    (0xA4CF, "yi"),  # Yi Syllables
    (0xA4FF, "default"),  # Lisu
    (0xA63F, "default"),  # Vai
    (0xA69F, "cyrillic"),  # Cyrillic Extended-B
    (0xA6FF, "default"),  # Bamum
    (0xA7FF, "latin"),  # Latin Extended-D
    (0xA82F, "indic"),  # Syloti Nagri
    (0xA87F, "default"),  # Phags-pa
    (0xA8DF, "indic"),  # Saurashtra
    (0xA8FF, "indic"),  # Devanagari Extended
    (0xA92F, "indic"),  # Kayah Li
    (0xA95F, "indic"),  # Rejang
    (0xA97F, "hangul"),  # Hangul Jamo Extended-A
    (0xA9DF, "indic"),  # Javanese
    (0xA9FF, "khmer_myanmar"),  # Myanmar Extended-B
    (0xAA5F, "indic"),  # Cham
    (0xAA7F, "khmer_myanmar"),  # Myanmar Extended-A
    (0xAADF, "indic"),  # Tai Viet
    (0xAAFF, "indic"),  # Meetei Mayek Extensions
    (0xAB2F, "ethiopic"),  # Ethiopic Extended-A
    (0xAB6F, "latin"),  # Latin Extended-E
    (0xABBF, "default"),  # Cherokee Supplement
    (0xABFF, "indic"),  # Meetei Mayek
    (0xD7AF, "hangul"),  # Hangul Syllables
    (0xFAFF, "cjk"),  # CJK Compatibility
    (0xFDFF, "arabic"),  # Arabic Presentation Forms-A
    (0xFE6F, "default"),  # Variation Selectors
    (0xFEFF, "arabic"),  # Arabic Presentation Forms-B
    (0xFFEF, "latin"),  # Fullwidth Latin
]
_BREAKPOINTS = [end for end, _ in _RANGES]
_ARABIC_TATWEEL = 0x0640


def _char_weight(char: str) -> float:
    """One character's duration weight, decided in the same order as OmniVoice's estimator."""
    code = ord(char)
    if 65 <= code <= 90 or 97 <= code <= 122:  # ASCII letters
        return _WEIGHTS["latin"]
    if code == 32:
        return _WEIGHTS["space"]
    if code == _ARABIC_TATWEEL:  # a stretching stroke, not a sound
        return _WEIGHTS["mark"]
    category = unicodedata.category(char)
    if category.startswith("M"):
        return _WEIGHTS["mark"]
    if category.startswith(("P", "S")):
        return _WEIGHTS["punctuation"]
    if category.startswith("Z"):
        return _WEIGHTS["space"]
    if category.startswith("N"):
        return _WEIGHTS["digit"]
    index = bisect.bisect_left(_BREAKPOINTS, code)
    if index < len(_RANGES):
        return _WEIGHTS.get(_RANGES[index][1], _WEIGHTS["default"])
    if code > 0x20000:  # CJK extensions and the historic ideographs above them
        return _WEIGHTS["cjk"]
    return _WEIGHTS["default"]


def text_weight(text: str) -> float:
    """Total duration weight of ``text``: the sum of its characters' weights (an ASCII letter weighs 1.0).

    Args:
        text: Any text.
    Returns:
        The summed weight, 0.0 for an empty text.
    """
    return sum(_char_weight(char) for char in text)


# ---------------------------------------------------------------------------------------------------------
# Spelled-out letters
# ---------------------------------------------------------------------------------------------------------

# A spelled letter is a single letter followed by a period ("a.", the "u." and "s." of "u.s."), or a run of
# two or more consonants that holds no vowel ("www", "tv"; "y" counts as a vowel). Neither may touch
# another letter of any script or an apostrophe, so "it's." holds no "s." and an accented word holds no
# consonant run.
_NOT_LETTER_BEFORE = r"(?<![^\W\d_])(?<!')"
_NOT_LETTER_AFTER = r"(?![^\W\d_])(?!')"
_SPELLED = re.compile(
    _NOT_LETTER_BEFORE + r"[a-z]\.|" + _NOT_LETTER_BEFORE + r"[b-df-hj-np-tv-xz]{2,}" + _NOT_LETTER_AFTER
)
# Vowel-less runs that are read as words or sounds, not letter by letter.
NOT_SPELLED = frozenset({
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "hmm", "hm", "mm", "mmm", "shh", "sh", "ssh",
    "psst", "pst", "brr", "grr", "bzz", "tsk", "nth", "pfft", "zzz", "ll", "th", "nd", "rd",
})
# Two neighbouring spelled tokens belong to one run unless a letter or a digit (of any script) stands
# between them.
_RUN_BREAK = re.compile(r"[^\W_]")


def _spelled_runs(text: str) -> list[list[str]]:
    """The spelled-letter tokens of ``text``, lowercased and grouped into runs, in order."""
    lowered = text.lower()
    runs: list[list[str]] = []
    end = -1
    for match in _SPELLED.finditer(lowered):
        token = match.group(0)
        if token.rstrip(".") in NOT_SPELLED:
            continue
        if runs and not _RUN_BREAK.search(lowered, end, match.start()):
            runs[-1].append(token)
        else:
            runs.append([token])
        end = match.end()
    return runs


def spelled_letter_count(text: str, min_run: int) -> int:
    """How many letters of ``text`` are spelled out one by one, in runs of at least ``min_run`` tokens.

    A run is a sequence of spelled tokens with nothing between neighbours but characters that are neither
    letters nor digits: the alphabet read as "a. b. c. ... z." is one run of 26 tokens, "u. s." one of 2.
    Case is ignored.

    Args:
        text: The text to be said.
        min_run: The shortest run whose letters count, in tokens; 1 counts every token.
    Returns:
        The number of letters in the counted tokens (periods not counted).
    Raises:
        ValueError: ``min_run`` is below 1.
    """
    if min_run < 1:
        raise ValueError(f"min_run must be at least 1, got {min_run}")
    return sum(
        sum(char.isalpha() for char in token)
        for run in _spelled_runs(text)
        if len(run) >= min_run
        for token in run
    )


# ---------------------------------------------------------------------------------------------------------
# Repeated words
# ---------------------------------------------------------------------------------------------------------

# An ASCII word, with an inner apostrophe or hyphen followed by letters ("that's", "pot-roast").
_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
# Letters touching any other word character (a digit, an underscore, a non-ASCII letter) are not a word.
_WORD_CHAR = re.compile(r"\w")
_SPACE = re.compile(r"\s+")


def separate_repeats(text: str, min_run: int) -> str:
    """Put a comma after each word of a run of one repeated word, except the run's last word.

    For example, "knock knock knock" becomes "knock, knock, knock" when ``min_run`` is 3 or less. A run is
    the same word (compared without case) two or more times in a row with only whitespace between the
    occurrences; any other character between two words ends the run, so a text whose repeats are
    already separated comes back unchanged and the rewrite is idempotent. Only commas are added; the
    whitespace and the case of every word are kept.

    Args:
        text: The text to be said.
        min_run: The shortest run that is rewritten, at least 2.
    Returns:
        ``text`` with the commas inserted.
    Raises:
        ValueError: ``min_run`` is below 2.
    """
    if min_run < 2:
        raise ValueError(f"min_run must be at least 2, got {min_run}")
    # Filtered after matching rather than with lookarounds, so that "knock2" is no word at all instead of
    # the word "knoc".
    words = [
        word
        for word in _WORD.finditer(text)
        if not _WORD_CHAR.match(text, word.end())
        and not (word.start() and _WORD_CHAR.match(text, word.start() - 1))
    ]
    commas: list[int] = []
    start = 0  # first word of the current run
    for i in range(1, len(words) + 1):  # one past the last word closes the final run
        if (
            i < len(words)
            and words[i].group().lower() == words[start].group().lower()
            and _SPACE.fullmatch(text, words[i - 1].end(), words[i].start())
        ):
            continue
        if i - start >= min_run:
            commas.extend(word.end() for word in words[start : i - 1])
        start = i
    pieces: list[str] = []
    copied = 0
    for position in commas:
        pieces.append(text[copied:position])
        copied = position
    pieces.append(text[copied:])
    return ",".join(pieces)


# ---------------------------------------------------------------------------------------------------------
# Target length
# ---------------------------------------------------------------------------------------------------------

# OmniVoice's short-target boost: an estimate under this duration is lifted along
# floor * (estimate / floor) ** (1 / strength).
_BOOST_SECONDS = 2.0
_BOOST_STRENGTH = 3.0


def speech_frames(ref_frames: int, speech_ratio: float | None) -> int:
    """Frames of the reference that hold speech, the base the speaking rate is read from.

    Args:
        ref_frames: The reference's frame count.
        speech_ratio: Share of the reference that is speech, in (0, 1], or ``None`` to use every frame.
    Returns:
        ``ref_frames`` scaled by the ratio and rounded, at least 1.
    Raises:
        ValueError: ``speech_ratio`` is outside (0, 1].
    """
    if speech_ratio is None:
        return ref_frames
    if not 0.0 < speech_ratio <= 1.0:
        raise ValueError(f"speech_ratio must be in (0, 1], got {speech_ratio}")
    return max(1, round(ref_frames * speech_ratio))


def estimate_target_length(
    ref_num_frames: int,
    ref_text: str,
    target_text: str,
    *,
    min_chars_per_second: float,
    spelled_letter_weight: float,
    spelled_letter_min_run: int,
    frames_per_second: float = 12.5,
) -> int:
    """Frames to generate for ``target_text``, from the speaking rate of the reference.

    The proportional estimate is ``ref_num_frames * text_weight(target) / text_weight(reference)`` (both
    texts stripped; a text of zero weight counts as 1.0). It is then

    1. capped at the time the target's characters take at ``min_chars_per_second`` (spaces included), which
       bounds the over-allotment a terse reference transcript would cause;
    2. lifted toward two seconds when shorter, by OmniVoice's power-curve boost.

    With ``spelled_letter_weight`` on, each spelled-out letter of the target (in runs of at least
    ``spelled_letter_min_run`` tokens) costs that weight instead of a letter's 1.0, in the weight and in the
    cap's character count alike, since a letter said by its name takes about a syllable.

    Args:
        ref_num_frames: Frames of reference speech the rate is read from (see :func:`speech_frames`).
        ref_text: The reference's transcript.
        target_text: The text to be said.
        min_chars_per_second: Characters per second for the cap; 0 turns the cap off.
        spelled_letter_weight: Price of a spelled letter, 0 (off) or at least 1.
        spelled_letter_min_run: Shortest run of spelled tokens that is priced, at least 1.
        frames_per_second: The codec's frame rate.
    Returns:
        The frame count, at least 1.
    Raises:
        ValueError: ``min_chars_per_second`` is negative, ``spelled_letter_weight`` is neither 0 nor a
            finite number of at least 1, or ``spelled_letter_min_run`` is below 1.
    """
    if min_chars_per_second < 0.0:
        raise ValueError(f"min_chars_per_second must be >= 0, got {min_chars_per_second}")
    if not (spelled_letter_weight == 0.0 or 1.0 <= spelled_letter_weight < math.inf):
        raise ValueError(
            f"spelled_letter_weight must be 0 or a finite number >= 1, got {spelled_letter_weight}"
        )
    if spelled_letter_min_run < 1:
        raise ValueError(f"spelled_letter_min_run must be >= 1, got {spelled_letter_min_run}")
    ref = text_weight(ref_text.strip()) or 1.0
    target = text_weight(target_text.strip()) or 1.0
    # Each spelled letter already counts 1.0 in `target`; W - 1 more brings it to W.
    extra_letters = 0.0
    if spelled_letter_weight > 0.0:
        extra_letters = (spelled_letter_weight - 1.0) * spelled_letter_count(
            target_text.strip(), spelled_letter_min_run
        )
        target += extra_letters
    estimate = ref_num_frames * target / ref
    if min_chars_per_second > 0.0:
        chars = len(target_text.strip()) + extra_letters
        estimate = min(estimate, chars / min_chars_per_second * frames_per_second)
    floor = _BOOST_SECONDS * frames_per_second
    if estimate < floor:
        estimate = floor * (estimate / floor) ** (1.0 / _BOOST_STRENGTH)
    return max(1, round(estimate))


# ---------------------------------------------------------------------------------------------------------
# Long texts
# ---------------------------------------------------------------------------------------------------------

# A segment always has room for about three seconds of speech, even beside a reference that fills the cap.
MIN_SEGMENT_FRAMES = 38
# Cut on the whitespace after the mark, so the mark stays with the piece it ends.
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
_CLAUSE_END = re.compile(r"(?<=,)\s+")


def _segment_budget(max_seq_frames: int, ref_frames: int) -> int:
    """Frames one segment may take beside the reference: what the cap leaves, at least the floor."""
    room = max_seq_frames - ref_frames
    if room < MIN_SEGMENT_FRAMES:
        logger.warning(
            "a %d-frame reference leaves %d of %d frames; each segment gets %d frames, so the sequences "
            "run past max_seq_seconds", ref_frames, room, max_seq_frames, MIN_SEGMENT_FRAMES,
        )
    return max(room, MIN_SEGMENT_FRAMES)


def _cut_text(text: str, estimate: Callable[[str], int], budget: int) -> list[str]:
    """Cut ``text`` into segments, packing pieces greedily up to ``budget`` frames each under ``estimate``.

    The text is cut at sentence ends first, an over-long sentence at commas, an over-long clause between
    words, and the pieces are packed left to right. Nothing is dropped or reordered; whitespace is collapsed
    to single spaces. A single word over the budget stands as its own segment.
    """
    text = " ".join(text.split())
    if not text or estimate(text) <= budget:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if not sentence:
            continue
        if estimate(sentence) <= budget:
            pieces.append(sentence)
            continue
        for clause in _CLAUSE_END.split(sentence):
            if not clause:
                continue
            if estimate(clause) <= budget:
                pieces.append(clause)
            else:
                pieces.extend(clause.split())
    segments: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if current and estimate(candidate) > budget:
            segments.append(current)
            current = piece
        else:
            current = candidate
    if current:
        segments.append(current)
    if " ".join(segments).split() != text.split():
        raise AssertionError("cutting the text changed its words")
    return segments


def plan_row_segments(
    text: str,
    *,
    ref_text: str,
    ref_frames: int,
    ref_speech_ratio: float | None,
    max_seq_seconds: float,
    min_chars_per_second: float,
    spelled_letter_weight: float,
    spelled_letter_min_run: int,
    frames_per_second: float = 12.5,
) -> list[str] | None:
    """Decide whether one text is synthesised whole or in segments, and where it is cut.

    When the reference plus the estimated target would be longer than ``max_seq_seconds``, the text is cut
    into segments for a per-segment frame budget, and each segment is synthesised on that same reference.
    The budget subtracts every reference frame the model sees, while the length estimate reads the speaking
    rate from the reference's speech frames only (``ref_speech_ratio``). A sequence can still run past
    ``max_seq_seconds``: beside a long reference the budget is raised to ``MIN_SEGMENT_FRAMES``, and a single
    word over the budget is a segment of its own.

    Args:
        text: The text to be said, as the model will read it.
        ref_text: The reference's transcript.
        ref_frames: The reference's frame count.
        ref_speech_ratio: Share of the reference that is speech, or ``None`` to use every frame.
        max_seq_seconds: Longest sequence (reference plus target) to synthesise at once; 0 or less never
            cuts.
        min_chars_per_second: As in :func:`estimate_target_length`; must be the value generation uses.
        spelled_letter_weight: As in :func:`estimate_target_length`.
        spelled_letter_min_run: As in :func:`estimate_target_length`.
        frames_per_second: The codec's frame rate.
    Returns:
        The segments in order (two or more), or ``None`` to synthesise ``text`` whole: cutting is off, the
        whole text fits, or there is nothing to cut (a single word).
    """
    if max_seq_seconds <= 0.0:
        return None
    max_seq_frames = round(max_seq_seconds * frames_per_second)
    ref_speech = speech_frames(ref_frames, ref_speech_ratio)

    def estimate(piece: str) -> int:
        return estimate_target_length(
            ref_speech,
            ref_text,
            piece,
            min_chars_per_second=min_chars_per_second,
            spelled_letter_weight=spelled_letter_weight,
            spelled_letter_min_run=spelled_letter_min_run,
            frames_per_second=frames_per_second,
        )

    if ref_frames + estimate(text) <= max_seq_frames:
        return None
    segments = _cut_text(text, estimate, _segment_budget(max_seq_frames, ref_frames))
    return segments if len(segments) > 1 else None
