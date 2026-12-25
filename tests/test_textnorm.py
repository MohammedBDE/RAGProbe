import pytest

from ragprobe.textnorm import detect_language, extract_numbers, normalize


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("مُحَمَّدٌ", "محمد"),
        ("أإآٱ", "اااا"),
        ("مستشفى", "مستشفي"),
        ("مدرسة", "مدرسه"),
        ("مـــرحبا", "مرحبا"),
        ("ﻻ", "لا"),
        ("٢٠٢٤", "2024"),
        ("שָׁלוֹם", "שלום"),
        ("בית־ספר", "בית ספר"),
        ("“Hello”,  World!", "hello world"),
        ("infor-\nmation", "information"),
        ("\u200fשלום\u200e", "שלום"),
    ],
)
def test_equivalent_spellings_normalize_alike(left, right):
    assert normalize(left) == normalize(right)


def test_different_letters_stay_different():
    assert normalize("كتاب") != normalize("كتب")


def test_numbers_are_unified():
    assert extract_numbers("1,200 و ٣٫٥ و 15%") == {"1200", "3.5", "15"}


@pytest.mark.parametrize(
    ("text", "language"),
    [("مرحبا بكم في RAG", "ar"), ("שלום לכולם", "he"), ("hello", "en"), ("123", "en")],
)
def test_language_detection(text, language):
    assert detect_language(text) == language
