"""fetch(): yt-dlp retried on a transient 403/410, Apify only for the hosts it covers (#2).
yt-dlp and Apify are the boundary: they are replaced, the retry and routing logic is real."""
import pytest

from watch_core import media

YOUTUBE = "https://www.youtube.com/watch?v=x"
TIKTOK = "https://www.tiktok.com/@a/video/1"
E403 = "ERROR: unable to download video data: HTTP Error 403: Forbidden"


def downloader(errors):
    """A stand-in for via_ytdlp that fails with the given messages in turn, then succeeds."""
    calls = []

    def download(src, out, audio_only=False):
        calls.append(src)
        if errors:
            raise RuntimeError(errors.pop(0))
        return out / "audio.webm", {"title": "t"}

    return download, calls


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(media.time, "sleep", lambda s: None)


@pytest.fixture
def apify(monkeypatch):
    calls = []

    def via_apify(src, out):
        calls.append(src)
        return out / "video.mp4", {"title": "apify"}

    monkeypatch.setattr(media, "via_apify", via_apify)
    return calls


@pytest.mark.parametrize("error", [E403, "HTTP Error 410: Gone", "HTTP Error 429: Too Many Requests"])
def test_transient_error_is_retried(tmp_path, monkeypatch, apify, error):
    download, calls = downloader([error])
    monkeypatch.setattr(media, "via_ytdlp", download)
    f, meta = media.fetch(YOUTUBE, tmp_path, audio_only=True)
    assert meta == {"title": "t"}
    assert len(calls) == 2
    assert apify == []


def test_lasting_403_on_youtube_reports_the_ytdlp_error(tmp_path, monkeypatch, apify):
    download, calls = downloader([E403] * media.DOWNLOAD_TRIES)
    monkeypatch.setattr(media, "via_ytdlp", download)
    with pytest.raises(RuntimeError, match="HTTP Error 403"):
        media.fetch(YOUTUBE, tmp_path, audio_only=True)
    assert len(calls) == media.DOWNLOAD_TRIES
    assert apify == []


def test_other_error_on_youtube_is_raised_at_once(tmp_path, monkeypatch, apify):
    download, calls = downloader(["ERROR: Video unavailable"])
    monkeypatch.setattr(media, "via_ytdlp", download)
    with pytest.raises(RuntimeError, match="Video unavailable"):
        media.fetch(YOUTUBE, tmp_path)
    assert len(calls) == 1
    assert apify == []


def test_tiktok_falls_back_to_apify(tmp_path, monkeypatch, apify):
    download, calls = downloader(["ERROR: Unsupported URL"])
    monkeypatch.setattr(media, "via_ytdlp", download)
    f, meta = media.fetch(TIKTOK, tmp_path)
    assert meta == {"title": "apify"}
    assert len(calls) == 1
    assert apify == [TIKTOK]


def test_partial_files_are_removed_between_tries(tmp_path, monkeypatch, apify):
    def download(src, out, audio_only=False):
        (out / "audio.part").write_bytes(b"x")
        (out / "audio.webm").write_bytes(b"x")
        raise RuntimeError(E403)

    monkeypatch.setattr(media, "via_ytdlp", download)
    with pytest.raises(RuntimeError):
        media.fetch(YOUTUBE, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def clipper(errors):
    """A stand-in for download_clip: fails with the given messages in turn, leaving a partial clip, then succeeds."""
    calls = []

    def download(url, sdir, start, end):
        calls.append((start, end))
        if errors:
            (sdir / "clip.mp4.part").write_bytes(b"x")
            raise RuntimeError(errors.pop(0))
        (sdir / "clip.mp4").write_bytes(b"x")

    return download, calls


@pytest.mark.parametrize("error", ["ERROR: ffmpeg exited with code 8", E403])
def test_shot_clip_is_retried_on_a_passing_error(tmp_path, monkeypatch, error):
    # PLjdeWIDW1U --shots 1:00 failed once with "ffmpeg exited with code 8" and passed on the next run (#18)
    download, calls = clipper([error])
    monkeypatch.setattr(media, "download_clip", download)
    clip, offset = media.clip_at(YOUTUBE, 60.0, tmp_path)
    assert clip.name == "clip.mp4" and offset == media.SHOT_LEAD_S
    assert calls == [(59.0, 61.0)] * 2
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]


def test_shot_clip_other_errors_are_not_retried(tmp_path, monkeypatch):
    download, calls = clipper(["ERROR: Video unavailable"])
    monkeypatch.setattr(media, "download_clip", download)
    with pytest.raises(RuntimeError, match="unavailable"):
        media.clip_at(YOUTUBE, 60.0, tmp_path)
    assert len(calls) == 1
