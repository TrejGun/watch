"""Automatic captions far too sparse for speech are not a transcript (#12).
The numbers are the ONI run of 2026-12-21: real speech in auto captions ran 145+ words a minute;
wrong-language garble and music ran 3-42."""
import pytest

from watch_core.subs import AUTO_MIN_WPM, captions_usable
from watch_core.util import words_per_minute


def rows_of(words, n_rows=10):
    """n_rows rows carrying `words` words in all."""
    per = max(1, words // n_rows)
    return [{"start": float(i), "end": float(i + 1), "text": " ".join(["w"] * per)} for i in range(n_rows)]


def test_words_per_minute():
    assert words_per_minute(rows_of(300), 120.0) == 150.0
    assert words_per_minute([], 120.0) == 0.0
    assert words_per_minute(rows_of(10), 0) == 0.0


@pytest.mark.parametrize("words, dur_s, automatic, usable", [
    (346, 492.0, True, False),     # asnb188ed5E: de-orig garble for English speech, 42 wpm
    (500, 1774.0, True, False),    # SBscLjqT08o: de-orig, 17 wpm
    (10, 218.0, True, False),      # u9j7qJd1e1E: "[Music] foreign"
    (2600, 1039.0, True, True),    # Fn-xwWvALNU: real en-orig speech, 150 wpm
    (4088, 6114.0, False, True),   # gQW4xzYiyms: manual subtitles, sparse commentary (40 wpm) stay
    (10, 218.0, False, True),      # manual subtitles are the author's own: never second-guessed
    (10, 0.0, True, True),         # duration unknown: cannot judge, keep
])
def test_captions_usable(words, dur_s, automatic, usable):
    assert captions_usable(rows_of(words), automatic, dur_s) is usable


def test_no_rows_is_never_usable():
    assert captions_usable([], False, 100.0) is False


def test_threshold_sits_between_garble_and_speech():
    assert 42 < AUTO_MIN_WPM < 145
