"""Text normalization for comparing Arabic, Hebrew and English text."""

from __future__ import annotations

import re
import unicodedata

_ARABIC_LETTERS = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ـ": None}
)
_LINE_HYPHENATION = re.compile(r"(?<=[^\W\d_])[-\u00ad]\s*\n\s*(?=[^\W\d_])")
_ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
_HEBREW = re.compile(r"[\u0590-\u05ff\ufb1d-\ufb4f]")
_LATIN = re.compile(r"[A-Za-z]")
_NUMBER = re.compile(r"\d+(?:[.,٫٬]\d+)*")


def normalize(text: str) -> str:
    """Reduce text to a comparable form.

    Unifies presentation forms and digits, removes Arabic diacritics, tatweel and
    Hebrew niqqud, maps alef variants to bare alef, alef maqsura to yaa and taa marbuta
    to haa, lowercases, and turns punctuation into single spaces.
    """
    text = unicodedata.normalize("NFKC", _LINE_HYPHENATION.sub("", text))
    text = text.translate(_ARABIC_LETTERS).lower()
    characters: list[str] = []
    for character in text:
        category = unicodedata.category(character)
        if category in {"Mn", "Cf"}:  # diacritics, zero-width and direction marks
            continue
        if category == "Nd":
            characters.append(str(unicodedata.digit(character)))
        elif category[0] in "LNM":
            characters.append(character)
        else:
            characters.append(" ")
    return " ".join("".join(characters).split())


def extract_numbers(text: str) -> set[str]:
    """Return the numbers in a text, with unified digits and no thousands separators."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text
    )
    numbers = set()
    for match in _NUMBER.findall(text):
        number = match.replace("٫", ".").replace("٬", ",")
        numbers.add(re.sub(r",(?=\d{3}(?!\d))", "", number))
    return numbers


def detect_language(text: str) -> str:
    """Guess ``ar``, ``he`` or ``en`` from the most common script."""
    counts = {
        "en": len(_LATIN.findall(text)),
        "ar": len(_ARABIC.findall(text)),
        "he": len(_HEBREW.findall(text)),
    }
    return max(counts, key=lambda language: counts[language])
