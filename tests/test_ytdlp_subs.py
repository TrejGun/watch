"""ytdlp_subs(): yt-dlp is the boundary (ytdlp_info, download_subs are replaced); the choice, parsing and
fallback logic is real."""
import pytest

from watch_core import subs

VTT = "WEBVTT\n\n" + "\n\n".join(
    f"00:00:{i:02d}.000 --> 00:00:{i + 1:02d}.000\nthe duplicants need oxygen and food every cycle" for i in range(50))
INFO = {"language": "en", "duration": 60, "title": "T",
        "subtitles": {"en": [{}]}, "automatic_captions": {"en-orig": [{}]}}


@pytest.fixture
def info(monkeypatch):
    monkeypatch.setattr(subs, "ytdlp_info", lambda url: INFO)


def test_reads_the_chosen_track(tmp_path, monkeypatch, info):
    asked = []

    def download(url, out, key, automatic):
        asked.append((key, automatic))
        (out / f"subs.{key}.vtt").write_text(VTT)

    monkeypatch.setattr(subs, "download_subs", download)
    meta, got = subs.ytdlp_subs("u", tmp_path, None)
    assert asked == [("en", False)]
    assert meta["title"] == "T"
    assert (got["track"], got["automatic"], got["lang"]) == ("en", False, "en")
    assert got["rows"][0]["start"] == 0.0


def test_a_failing_subtitle_download_falls_back(tmp_path, monkeypatch, info):
    # HTTP 429 on the subtitle file crashed the whole run (#16)
    def download(url, out, key, automatic):
        raise RuntimeError("ERROR: Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(subs, "download_subs", download)
    meta, got = subs.ytdlp_subs("u", tmp_path, None)
    assert got is None
    assert meta["title"] == "T"
