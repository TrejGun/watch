from watch_core.output import parse_transcript_md, render_lines, speaker_share, transcript_text


def test_transcript_text_is_empty_without_speech():
    # a one-newline file passed `test -s` as a transcript (#14)
    assert transcript_text([]) == ""
    assert transcript_text(["[00:01] hi", "[00:02] there"]) == "[00:01] hi\n[00:02] there\n"

ROWS = [{"start": 5.0, "end": 9.0, "text": "hello", "speaker": "S1"},
        {"start": 65.0, "end": 70.0, "text": "world"}]


def test_render_lines_short_and_long():
    assert render_lines(ROWS, 600) == ["[00:05] S1: hello", "[01:05] world"]
    assert render_lines(ROWS, 3600) == ["[0:00:05] S1: hello", "[0:01:05] world"]


def test_parse_transcript_md_round_trip_drops_speakers():
    text = "\n".join(render_lines(ROWS, 600)) + "\n"
    assert parse_transcript_md(text, 100.0) == [
        {"start": 5.0, "text": "hello", "end": 65.0},
        {"start": 65.0, "text": "world", "end": 100.0},
    ]


def test_parse_transcript_md_long_timestamps_and_junk():
    text = "# title\n[1:00:02] S2: late\nnot a line\n"
    assert parse_transcript_md(text, 3700.0) == [{"start": 3602.0, "text": "late", "end": 3700.0}]


def test_speaker_share():
    rows = [{"start": 0, "end": 30, "speaker": "S2"}, {"start": 30, "end": 40, "speaker": "S1"},
            {"start": 40, "end": 50}]
    assert speaker_share(rows) == {"S1": 25, "S2": 75}
    assert speaker_share([]) == {}
