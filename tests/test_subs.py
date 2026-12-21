import pytest

from watch_core.subs import ROW_CHARS, parse_vtt, pick_subs

TRACK = [{"ext": "vtt", "url": "https://example.invalid"}]


def info(language=None, manual=(), auto=()):
    return {"language": language,
            "subtitles": {k: TRACK for k in manual},
            "automatic_captions": {k: TRACK for k in auto}}


@pytest.mark.parametrize("case, lang, expected", [
    # the region bug (#1): video language en-US, tracks without a region
    (info("en-US", manual=["en", "zh-TW"], auto=["en-orig", "zh-Hans-en"]), None, ("en", False)),
    (info("en-US", auto=["en-orig", "fr-en"]), None, ("en-orig", True)),
    (info("en-US", auto=["en", "fr-en"]), None, ("en", True)),
    # an exact or longer manual key still wins over the base language
    (info("en-US", manual=["en", "en-US"]), None, ("en-US", False)),
    (info("en", manual=["en-GB"]), None, ("en-GB", False)),
    # no region: as before
    (info("en", manual=["en"], auto=["en-orig"]), None, ("en", False)),
    (info("en", auto=["en-orig", "de-en"]), None, ("en-orig", True)),
    # --lang overrides the video language
    (info("en", manual=["en", "ru"]), "ru", ("ru", False)),
    # unknown language: a single manual track, else the original auto track
    (info(None, manual=["de"]), None, ("de", False)),
    (info(None, manual=["de", "fr"], auto=["fr-orig"]), None, ("fr-orig", True)),
    # live chat is not subtitles
    (info(None, manual=["live_chat"]), None, None),
    # the original auto track in another language is not taken
    (info("en", auto=["de-orig", "en-de"]), None, None),
    (info("en"), None, None),
])
def test_pick_subs(case, lang, expected):
    assert pick_subs(case, lang) == expected


def test_pick_subs_handles_missing_keys():
    assert pick_subs({}, None) is None


BOTH = info("en", manual=["en", "de"], auto=["en-orig", "ru-en"])


@pytest.mark.parametrize("lang, kind, expected", [
    # a priority list (#8): the first language that has any track wins, manual before auto within it
    ("ru,en", "any", ("en", False)),
    ("de,en", "any", ("de", False)),
    ("fr, en", "any", ("en", False)),
    ("fr,es", "any", None),
    # --subs narrows the kind
    ("en", "auto", ("en-orig", True)),
    ("en", "manual", ("en", False)),
    ("de", "auto", None),
])
def test_pick_subs_priority_and_kind(lang, kind, expected):
    assert pick_subs(BOTH, lang, kind) == expected


def test_pick_subs_skips_machine_translations():
    # YouTube lists a machine translation of the original into every language as a plain key ("ru");
    # where an -orig track exists, a plain auto key is a translation, never the speech
    case = info("en", auto=["en-orig", "ru", "de"])
    assert pick_subs(case, "ru") is None
    assert pick_subs(case, "ru,en") == ("en-orig", True)


def test_pick_subs_auto_only_track_of_a_later_language():
    case = info("en", manual=["de"], auto=["en-orig"])
    assert pick_subs(case, "en,de") == ("en-orig", True)
    assert pick_subs(case, "en,de", "manual") == ("de", False)


VTT = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:02.500
Hello <c>there</c>

00:00:02.500 --> 00:00:04.000
Hello there
general Kenobi

00:00:10.000 --> 00:00:11.000
Tom &amp; Jerry

01:02:03.500 --> 01:02:04.000
late line
"""


def test_parse_vtt_strips_tags_drops_rolling_repeats_and_merges():
    rows = parse_vtt(VTT)
    assert rows == [
        {"start": 1.0, "end": 4.0, "text": "Hello there general Kenobi"},
        {"start": 10.0, "end": 11.0, "text": "Tom & Jerry"},
        {"start": 3723.5, "end": 3724.0, "text": "late line"},
    ]


def test_parse_vtt_does_not_merge_past_row_chars():
    long = "x" * (ROW_CHARS - 5)
    text = f"WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n{long}\n\n00:00:02.000 --> 00:00:03.000\nnext one\n"
    rows = parse_vtt(text)
    assert [r["text"] for r in rows] == [long, "next one"]


def test_parse_vtt_skips_blocks_without_timing():
    assert parse_vtt("WEBVTT\n\nNOTE nothing here\n") == []
