import pytest

import watch


def test_parse_args_defaults():
    a = watch.parse_args(["https://youtu.be/x"])
    assert a.source == "https://youtu.be/x" and a.model == "small" and a.max_frames == 36


def test_parse_args_subs_kind_and_whisper_language():
    a = watch.parse_args(["src", "--lang", "ru,en", "--subs", "manual"])
    assert a.subs == "manual"
    assert watch.whisper_lang(a.lang) == "ru"
    assert watch.whisper_lang(None) is None
    assert watch.parse_args(["src"]).subs == "any"


def test_parse_args_comments():
    assert watch.parse_args(["src"]).comments == 0
    assert watch.parse_args(["src", "--comments"]).comments == 100
    assert watch.parse_args(["src", "--comments", "20"]).comments == 20


def test_parse_args_rejects_unknown_subs_kind():
    with pytest.raises(SystemExit):
        watch.parse_args(["src", "--subs", "both"])


def test_parse_args_call_has_fewer_frames():
    assert watch.parse_args(["call.m4a", "--call"]).max_frames == 24


def test_parse_args_needs_a_source():
    with pytest.raises(SystemExit):
        watch.parse_args([])


def test_parse_args_shots_need_a_time():
    with pytest.raises(SystemExit):
        watch.parse_args(["--shots", "/tmp/run"])
    assert watch.parse_args(["--shots", "/tmp/run", "1:02"]).shots == ["/tmp/run", "1:02"]


@pytest.mark.parametrize("flags, local, expected", [
    ([], False, True),
    ([], True, False),
    (["--call"], False, False),
    (["--frames"], False, False),
    (["--whisper"], False, False),
    (["--no-transcript"], False, False),
])
def test_wants_subs(flags, local, expected):
    assert watch.wants_subs(watch.parse_args(["src", *flags]), local) is expected


@pytest.mark.parametrize("flags, local, subs, expected", [
    # --no-transcript on a URL reads the metadata only (#13)
    (["--no-transcript"], False, False, False),
    # frames still need the video
    (["--no-transcript", "--frames"], False, False, True),
    # a local file is only linked, and probed for its duration
    (["--no-transcript"], True, False, True),
    # subtitles found: nothing to download
    ([], False, True, False),
    # no subtitles: the audio for whisper
    ([], False, False, True),
    (["--call"], False, False, True),
])
def test_media_needed(flags, local, subs, expected):
    assert watch.media_needed(watch.parse_args(["src", *flags]), local, subs) is expected
