import pytest

from watch_core.speech import is_no_speech, label, overlap_speaker, who, whisper_prompt


@pytest.mark.parametrize("hints, meta, prompt", [
    # --hints wins (#9)
    ("Duplicant, Sporechid", {"title": "Seed Duplication"}, "Duplicant, Sporechid"),
    # else the video's title carries its own words
    (None, {"title": "Seed Duplication - Infinite Decor Plants"}, "Seed Duplication - Infinite Decor Plants"),
    # a local file's "title" is its file name: no prompt
    (None, {"title": "audio.webm", "source": "local"}, None),
    (None, {}, None),
])
def test_whisper_prompt(hints, meta, prompt):
    assert whisper_prompt(hints, meta) == prompt


def said(*texts):
    return [{"start": float(i), "end": float(i + 1), "text": t} for i, t in enumerate(texts)]


@pytest.mark.parametrize("rows, dur_s, silent", [
    (said("You"), 41.3, True),                       # 9jGxn1jZQxk: music only, whisper's one hallucinated word
    (said("you", "you"), 6769.4, True),              # 1RUnhYzVnZk: 113 min without commentary
    (said("Thank you."), 0.0, True),                 # a known hallucination, even without a duration
    (said("[Music]"), 120.0, True),
    (said("so this is it", "okay"), 3600.0, True),   # a few real words in an hour: not a transcript
    ([], 300.0, True),
    (said(*["the duplicants need oxygen"] * 40), 60.0, False),   # 160 words a minute: speech
    (said("Build the electrolyzer here, then the pump."), 0.0, False),  # duration unknown: real words stay
])
def test_is_no_speech(rows, dur_s, silent):
    assert is_no_speech(rows, dur_s) is silent

TURNS = [(0.0, 5.0, 7), (5.0, 10.0, 3), (12.0, 15.0, 7)]


def test_overlap_speaker():
    assert overlap_speaker(4.0, 6.5, TURNS) == 3
    assert overlap_speaker(10.5, 11.5, TURNS) is None


def test_who_word_in_a_gap_goes_to_nearest_turn():
    assert who(10.5, 11.0, TURNS) == 3
    assert who(11.5, 11.9, TURNS) == 7
    assert who(1.0, 2.0, []) is None


def test_label_segments_renames_by_first_appearance():
    rows = [{"start": 0.5, "end": 4.0, "text": "a"},
            {"start": 6.0, "end": 9.0, "text": "b"},
            {"start": 12.5, "end": 14.0, "text": "c"},
            {"start": 20.0, "end": 21.0, "text": "nobody"}]
    assert label(rows, TURNS) == 2
    assert [r.get("speaker") for r in rows] == ["S1", "S2", "S1", None]


def test_label_words_splits_into_turns():
    words = [(0.0, 0.5, " Hello"), (0.6, 1.0, " there."), (5.2, 6.0, " Hi"), (6.1, 7.0, " back.")]
    rows = [{"start": 0.0, "end": 7.0, "text": "Hello there. Hi back.", "words": words}]
    turns = [(0.0, 5.0, 1), (5.0, 10.0, 2)]
    assert label(rows, turns) == 2
    assert [(r["speaker"], r["text"]) for r in rows] == [("S1", "Hello there."), ("S2", "Hi back.")]


def test_label_words_short_blip_goes_to_previous_speaker():
    words = [(0.0, 1.0, " one"), (1.1, 2.0, " two"), (2.1, 2.4, " uh"), (2.5, 3.5, " three")]
    rows = [{"start": 0.0, "end": 3.5, "text": "", "words": words}]
    turns = [(0.0, 2.05, "A"), (2.05, 2.45, "B"), (2.45, 4.0, "A")]
    label(rows, turns)
    assert len(rows) == 1
    assert rows[0]["speaker"] == "S1"
    assert rows[0]["text"] == "one two uh three"


TITLE = "How to Use Transit Tubes Without Power in Oxygen Not Included"


@pytest.mark.parametrize("rows, silent", [
    # 9jGxn1jZQxk, music only: whisper given the title as its prompt wrote the title back, 11 words in 41 s
    (said(TITLE), True),
    (said(TITLE + ".", "you"), True),
    (said("transit tubes without power"), True),       # a piece of the prompt
    (said(TITLE, "Today we build a transit tube network with no power at all"), False),
])
def test_echo_of_the_prompt_is_no_speech(rows, silent):
    assert is_no_speech(rows, 41.3, prompt=TITLE) is silent
