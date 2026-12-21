import sys

import pytest

from watch_core.util import META_KEYS, fmt_ts, meta_of, seconds, slugify


@pytest.mark.parametrize("src, slug", [
    ("https://www.youtube.com/watch?v=e_-QyyEr4aE", "https-www-youtube-com-watch-v-e-QyyEr4aE"),
    ("https://www.youtube.com/watch?v=_mfr0A9VLrE", "https-www-youtube-com-watch-v-mfr0A9VLrE"),
    ("???", "video"),
])
def test_slugify(src, slug):
    assert slugify(src) == slug


def test_slugify_keeps_the_last_60_chars():
    assert slugify("a" * 100 + "-end") == ("a" * 100 + "-end")[-60:]


@pytest.mark.parametrize("t, s", [("754", 754.0), ("12:34", 754.0), ("1:02:03", 3723.0), ("0:01.5", 1.5)])
def test_seconds(t, s):
    assert seconds(t) == s


@pytest.mark.parametrize("x, long, out", [(65.9, False, "01:05"), (3723, True, "1:02:03"), (0, True, "0:00:00")])
def test_fmt_ts(x, long, out):
    assert fmt_ts(x, long) == out


def test_meta_of_takes_only_known_keys():
    m = meta_of({"title": "T", "duration": 10, "formats": [1, 2]})
    assert set(m) == set(META_KEYS)
    assert m["title"] == "T" and m["duration"] == 10 and m["uploader"] is None


def test_heavy_dependencies_are_not_imported_at_load():
    # a fresh interpreter: other test files import numpy themselves
    import subprocess
    from pathlib import Path
    scripts = Path(__file__).parent.parent / "skills" / "watch" / "scripts"
    code = ("import sys, watch_core.batch, watch_core.comments, watch_core.media, watch_core.output, "
            "watch_core.speech, watch_core.subs; "
            "print([m for m in ('yt_dlp', 'faster_whisper', 'mlx_whisper', 'sherpa_onnx', 'imageio_ffmpeg', 'numpy')"
            " if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=scripts, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
