import json

import pytest

from watch_core import batch


def test_read_list_ids_urls_comments_and_blanks():
    text = "# TabeYuriko\ne_-QyyEr4aE\n\nhttps://youtu.be/PLjdeWIDW1U  extra words\n  # skipped\n"
    assert batch.read_list(text) == ["https://www.youtube.com/watch?v=e_-QyyEr4aE", "https://youtu.be/PLjdeWIDW1U"]


@pytest.mark.parametrize("url, is_list", [
    ("https://www.youtube.com/playlist?list=PL123", True),
    ("https://www.youtube.com/watch?v=abc&list=PL123", True),
    ("https://www.youtube.com/@TabeYuriko", True),
    ("https://www.youtube.com/channel/UC123/videos", True),
    ("https://www.youtube.com/watch?v=PLjdeWIDW1U", False),
    ("/tmp/video.mp4", False),
])
def test_is_list_url(url, is_list):
    assert batch.is_list_url(url) is is_list


@pytest.mark.parametrize("url, expected", [
    ("https://www.youtube.com/@TabeYuriko", "https://www.youtube.com/@TabeYuriko/videos"),
    ("https://www.youtube.com/@TabeYuriko/", "https://www.youtube.com/@TabeYuriko/videos"),
    ("https://www.youtube.com/@TabeYuriko/featured", "https://www.youtube.com/@TabeYuriko/videos"),
    ("https://www.youtube.com/@TabeYuriko/shorts", "https://www.youtube.com/@TabeYuriko/shorts"),
    ("https://www.youtube.com/playlist?list=PL1", "https://www.youtube.com/playlist?list=PL1"),
])
def test_channel_home_means_its_videos(url, expected):
    assert batch.channel_videos(url) == expected


def test_flat_entries_nested_tabs_and_ids():
    info = {"entries": [
        {"_type": "playlist", "entries": [{"id": "aaaaaaaaaaa", "title": "A", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa"}]},
        {"id": "bbbbbbbbbbb", "title": "B", "url": "bbbbbbbbbbb"},
        None,
    ]}
    assert batch.flat_entries(info) == [
        {"url": "https://www.youtube.com/watch?v=aaaaaaaaaaa", "id": "aaaaaaaaaaa", "title": "A"},
        {"url": "https://www.youtube.com/watch?v=bbbbbbbbbbb", "id": "bbbbbbbbbbb", "title": "B"},
    ]


def test_pick_match_and_limit():
    es = [{"title": t} for t in ("Pacu Ranch", "Seed Duplication", "seed farm", "Steel")]
    assert [e["title"] for e in batch.pick(es, "seed")] == ["Seed Duplication", "seed farm"]
    assert [e["title"] for e in batch.pick(es, limit=2)] == ["Pacu Ranch", "Seed Duplication"]


def test_item_dir_keeps_the_id_verbatim(tmp_path):
    # the old run-dir slug turned e_-QyyEr4aE into e-QyyEr4aE, so a loop could not find it by id (#6)
    item = {"url": "https://www.youtube.com/watch?v=e_-QyyEr4aE"}
    assert batch.item_dir(tmp_path, 1, item).name == "01-e_-QyyEr4aE"


def manifest(d, vid, **kw):
    d.mkdir(parents=True, exist_ok=True)
    m = {"source": f"https://www.youtube.com/watch?v={vid}", "meta": {"id": vid, "title": f"T {vid}"},
         "duration_s": 75.0, "transcript_from": "subtitles", "subtitles": {"track": "en", "automatic": False},
         "has_speech": True, **kw}
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "transcript.md").write_text("[00:00] one two three\n[00:05] four\n")


def test_resume_skips_finished_and_retries_a_failure_once(tmp_path):
    items = [{"url": f"https://www.youtube.com/watch?v={v}"} for v in ("aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc")]
    manifest(tmp_path / "01-aaaaaaaaaaa", "aaaaaaaaaaa")
    calls = []

    def run_one(item, d):
        vid = batch.item_id(item)
        calls.append(vid)
        if vid == "bbbbbbbbbbb" and calls.count(vid) == 1:
            raise RuntimeError("HTTP Error 403: Forbidden\ntraceback…")
        if vid == "ccccccccccc":
            raise RuntimeError("Video unavailable")
        manifest(d, vid)

    rows = batch.run_batch(items, tmp_path, run_one, jobs=2)
    assert sorted(calls) == ["bbbbbbbbbbb", "bbbbbbbbbbb", "ccccccccccc", "ccccccccccc"]
    assert [r["source"] for r in rows] == ["subtitles", "subtitles", "failed: Video unavailable"]
    assert rows[0]["words"] == 4 and rows[0]["length"] == "1:15"
    index = (tmp_path / "index.md").read_text().splitlines()
    assert index[2] == "| 01 | T aaaaaaaaaaa | 1:15 | `aaaaaaaaaaa` | [01-aaaaaaaaaaa/transcript.md](01-aaaaaaaaaaa/transcript.md) | 4 | subtitles |"
    assert index[4].endswith("| 0 | failed: Video unavailable |")


def test_a_manifest_of_another_video_is_not_done(tmp_path):
    manifest(tmp_path / "01-aaaaaaaaaaa", "zzzzzzzzzzz")
    assert not batch.finished(tmp_path / "01-aaaaaaaaaaa", "aaaaaaaaaaa")
    assert batch.finished(tmp_path / "01-aaaaaaaaaaa", "zzzzzzzzzzz")
    assert not batch.finished(tmp_path / "nothing", "aaaaaaaaaaa")


def test_index_sources_and_lengths(tmp_path):
    manifest(tmp_path / "a", "a", subtitles={"track": "en-orig", "automatic": True}, duration_s=3725)
    manifest(tmp_path / "b", "b", transcript_from=None, has_speech=False, subtitles=None)
    ra = batch.index_row(1, tmp_path / "a", {"url": "u"})
    rb = batch.index_row(2, tmp_path / "b", {"url": "u"})
    assert (ra["source"], ra["length"]) == ("auto captions", "1:02:05")
    assert rb["source"] == "no speech"
