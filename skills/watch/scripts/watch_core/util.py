"""Shared helpers: logging, names, times, metadata, HTTP, ffmpeg."""
import functools
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

RUNS = Path.home() / ".claude" / "watch-runs"
MODELS = Path.home() / ".cache" / "watch-models"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36"
QUIET = {"quiet": True, "no_warnings": True, "noprogress": True}
META_KEYS = ("id", "title", "description", "uploader", "channel", "upload_date",
             "view_count", "like_count", "comment_count", "repost_count", "duration", "webpage_url")


def log(msg):
    print(f"[watch] {msg}", file=sys.stderr, flush=True)


def slugify(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-")[-60:] or "video"


def seconds(t):
    """'754', '12:34' or '1:02:03' -> seconds."""
    s = 0.0
    for part in t.split(":"):
        s = s * 60 + float(part)
    return s


def fmt_ts(x, long):
    """Seconds -> 'mm:ss', or 'h:mm:ss' when long."""
    h, m, sec = int(x // 3600), int(x % 3600 // 60), int(x % 60)
    return f"{h}:{m:02d}:{sec:02d}" if long else f"{m:02d}:{sec:02d}"


def words_per_minute(rows, dur):
    """Words of all rows per minute of media; 0 when the duration is unknown."""
    if dur <= 0:
        return 0.0
    return sum(len(r["text"].split()) for r in rows) / (dur / 60)


def meta_of(info):
    return {k: info.get(k) for k in META_KEYS}


def ytdlp_info(url):
    """yt-dlp's metadata of a URL; nothing is downloaded."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"skip_download": True, **QUIET}) as ydl:
        return ydl.extract_info(url, download=False)


def http(url, token=None, data=None, timeout=300):
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


@functools.cache
def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ff(*args):
    subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", *args], check=True)
