import pytest

from app.normalize import clean_whitespace, normalize


@pytest.mark.parametrize(
    ("variant", "canonical"),
    [
        ("ሐ", "ሀ"),
        ("ኀ", "ሀ"),
        ("ሓ", "ሃ"),
        ("ኆ", "ሆ"),  # h families, several orders
        ("ሠ", "ሰ"),
        ("ሢ", "ሲ"),
        ("ዐ", "አ"),
        ("ዓ", "ኣ"),
        ("ዕ", "እ"),
        ("ፀ", "ጸ"),
        ("ፁ", "ጹ"),
    ],
)
def test_homophone_families_map_to_one_form(variant, canonical):
    assert normalize(variant) == canonical


def test_word_with_variants():
    assert normalize("ዓለም") == normalize("ኣለም")
    assert normalize("ሐበሻ") == normalize("ሀበሻ")


def test_other_letters_unchanged():
    assert normalize("ሰላም ለዓለም") == "ሰላም ለኣለም"
    assert normalize("ቤት") == "ቤት"


def test_punctuation_removed():
    assert normalize("ሰላም፣ እንዴት ነህ? ደህና ነኝ።") == "ሰላም እንዴት ነህ ደህና ነኝ"


def test_latin_text_kept():
    assert normalize("PA በበኩሉ") == "PA በበኩሉ"


def test_clean_whitespace_only_touches_spaces():
    assert clean_whitespace("  ሐበሻ።\n ነው ") == "ሐበሻ። ነው"
