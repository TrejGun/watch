import pytest

from watch_core.media import apify_media_url, apify_meta, apify_request, frame_name, parse_probe, shot_name

VIDEO = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':
  Duration: 00:36:12.48, start: 0.000000, bitrate: 1200 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p, 1280x720
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo
"""
AUDIO_WITH_COVER = """Input #0, mp3, from 'audio.mp3':
  Duration: 01:00:00.00, start: 0.025057, bitrate: 128 kb/s
  Stream #0:0: Audio: mp3, 44100 Hz, stereo, fltp, 128 kb/s
  Stream #0:1: Video: mjpeg (Baseline), yuvj420p, 600x600, 90k tbr (attached pic)
"""


def test_parse_probe_video():
    dur, has_video = parse_probe(VIDEO)
    assert dur == pytest.approx(36 * 60 + 12.48)
    assert has_video


def test_parse_probe_cover_art_is_not_video():
    assert parse_probe(AUDIO_WITH_COVER) == (3600.0, False)


def test_parse_probe_garbage():
    assert parse_probe("not ffmpeg output") == (0.0, False)


@pytest.mark.parametrize("url, actor", [
    ("https://www.tiktok.com/@a/video/1", "clockworks~tiktok-scraper"),
    ("https://www.instagram.com/reel/x/", "apify~instagram-scraper"),
])
def test_apify_request_covered_hosts(url, actor):
    got, inp = apify_request(url)
    assert got == actor
    assert url in str(inp)


def test_apify_request_other_host():
    with pytest.raises(RuntimeError, match="only covers TikTok and Instagram"):
        apify_request("https://www.youtube.com/watch?v=x")


def test_apify_media_url():
    assert apify_media_url({"mediaUrls": ["m"], "videoUrl": "v"}) == "m"
    assert apify_media_url({"mediaUrls": [], "videoUrl": "v"}) == "v"
    assert apify_media_url({}) is None


def test_apify_meta_tiktok_and_instagram_fields():
    tt = apify_meta({"text": "hi", "authorMeta": {"name": "a", "fans": 5}, "playCount": 9, "webVideoUrl": "w"}, "u")
    assert tt["title"] == "hi" and tt["uploader"] == "a" and tt["followers"] == 5
    assert tt["view_count"] == 9 and tt["webpage_url"] == "w"
    ig = apify_meta({"caption": "c", "ownerUsername": "o", "videoViewCount": 3}, "u")
    assert ig["title"] == "c" and ig["uploader"] == "o" and ig["view_count"] == 3 and ig["webpage_url"] == "u"


def test_frame_and_shot_names():
    assert frame_name(7, 125.4) == "f_007_02m05s.jpg"
    assert shot_name(3723.9) == "shot_1h02m03s.jpg"
