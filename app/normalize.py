"""Amharic text normalization (FR-12, requirements section 11).

Several Fidel families are pronounced the same in modern Amharic, so a model
writing ሐ where the reference has ሀ is not really an error. One rule set is
applied to training text, references and model output alike.

Rule set v1 (record every change in docs/decisions.md and re-run the baselines):
  1. Homophone families -> one canonical family, all 7 orders:
     ሐ, ኀ -> ሀ    ሠ -> ሰ    ዐ -> አ    ፀ -> ጸ
  2. Ethiopic and ASCII punctuation removed.
  3. Whitespace collapsed.
Numbers are not normalized yet.
"""

from __future__ import annotations

import re
import unicodedata

# Each Fidel family occupies a block of 8 code points; orders 1-7 are offsets 0-6.
_FAMILY_MAP = {
    0x1210: 0x1200,  # ሐ -> ሀ
    0x1280: 0x1200,  # ኀ -> ሀ
    0x1220: 0x1230,  # ሠ -> ሰ
    0x12D0: 0x12A0,  # ዐ -> አ
    0x1340: 0x1338,  # ፀ -> ጸ
}

_TABLE = {src + order: chr(dst + order) for src, dst in _FAMILY_MAP.items() for order in range(7)}

# Ethiopic punctuation U+1360-U+1368 (። ፣ ፤ ፥ ፦ ፧ ፨ ...) plus ASCII punctuation.
_PUNCT = re.compile(r"[፠-፨!-/:-@\[-`{-~«»“”‘’…]")
_SPACE = re.compile(r"\s+")


def clean_whitespace(text: str) -> str:
    """The only change made to 'raw' text before scoring."""
    return _SPACE.sub(" ", text).strip()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TABLE)
    text = _PUNCT.sub(" ", text)
    return clean_whitespace(text)
