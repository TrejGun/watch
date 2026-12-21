"""Media: download (yt-dlp, then Apify), probe, contact sheets, single shots, audio for whisper."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

from .util import MODELS, QUIET, ff, ffmpeg_exe, http, log, meta_of, seconds

APIFY_ACTORS = {
    "tiktok": lambda url: ("clockworks~tiktok-scraper",
                           {"postURLs": [url], "shouldDownloadVideos": True, "resultsPerPage": 1}),
    "instagram": lambda url: ("apify~instagram-scraper",
                              {"directUrls": [url], "resultsType": "posts", "resultsLimit": 1}),
}
SHOT_LEAD_S = 1.0  # our own choice: the clip for a shot starts this much before it and lasts twice as long
# YouTube answers a media download with 403 now and then; the same request passes seconds later (#2)
TRANSIENT = ("HTTP Error 403", "HTTP Error 410", "HTTP Error 429")
DOWNLOAD_TRIES = 3
RETRY_PAUSE_S = 10


# ---------- download ----------

def via_ytdlp(url, out, audio_only=False):
    import yt_dlp
    name = "audio" if audio_only else "video"
    opts = {
        "outtmpl": str(out / f"{name}.%(ext)s"),
        "format": "ba/b" if audio_only else "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "ffmpeg_location": ffmpeg_exe(),
        **QUIET,
    }
    if not audio_only:
        opts["merge_output_format"] = "mp4"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    files = sorted(out.glob(f"{name}.*"))
    if not files:
        raise RuntimeError("yt-dlp produced no file")
    return files[0], meta_of(info)


def apify_token():
    if os.environ.get("APIFY_TOKEN"):
        return os.environ["APIFY_TOKEN"]
    p = Path.home() / ".config" / "watch" / "apify_token"
    if p.exists():
        return p.read_text().strip()
    return None


def apify_actor(url):
    """The APIFY_ACTORS key covering this URL's host, or None."""
    host = url.lower()
    return next((name for name in APIFY_ACTORS if name in host), None)


def apify_request(url):
    """-> (actor, input) for a URL Apify covers; RuntimeError for any other host."""
    name = apify_actor(url)
    if name is None:
        raise RuntimeError("Apify fallback only covers TikTok and Instagram")
    return APIFY_ACTORS[name](url)


def apify_media_url(item):
    return (item.get("mediaUrls") or [None])[0] or item.get("videoUrl")


def apify_meta(it, url):
    """Apify item (TikTok or Instagram scraper) -> our metadata fields."""
    a = it.get("authorMeta") or {}
    return {
        "title": it.get("text") or it.get("caption"),
        "uploader": a.get("name") or it.get("ownerUsername"),
        "followers": a.get("fans"),
        "upload_date": it.get("createTimeISO") or it.get("timestamp"),
        "view_count": it.get("playCount") or it.get("videoPlayCount") or it.get("videoViewCount"),
        "like_count": it.get("diggCount") or it.get("likesCount"),
        "comment_count": it.get("commentCount") or it.get("commentsCount"),
        "save_count": it.get("collectCount"),
        "share_count": it.get("shareCount"),
        "webpage_url": it.get("webVideoUrl") or it.get("url") or url,
    }


def via_apify(url, out):
    token = apify_token()
    if not token:
        raise RuntimeError("no Apify token (set APIFY_TOKEN or ~/.config/watch/apify_token)")
    actor, inp = apify_request(url)
    log(f"yt-dlp failed, trying Apify {actor} (~$0.01-0.02)")
    items = json.loads(http(f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items?timeout=240", token, inp))
    if not items:
        raise RuntimeError("Apify returned no items")
    it = items[0]
    vurl = apify_media_url(it)
    if not vurl:
        raise RuntimeError(f"no video URL in Apify item (keys: {list(it)[:15]})")
    blob = http(vurl, token if "api.apify.com" in vurl else None)
    f = out / "video.mp4"
    f.write_bytes(blob)
    return f, apify_meta(it, url)


def fetch(src, out, audio_only=False):
    p = Path(src).expanduser()
    if p.exists():
        dst = out / ("video" + p.suffix)
        if not dst.exists():
            dst.symlink_to(p.resolve())
        return dst, {"title": p.name, "source": "local"}
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        try:
            return via_ytdlp(src, out, audio_only)
        except Exception as e:
            err = e
            log(f"yt-dlp (try {attempt}/{DOWNLOAD_TRIES}): {str(e).splitlines()[0][:200]}")
            for f in [*out.glob("video.*"), *out.glob("audio.*")]:
                f.unlink()
            if not any(t in str(e) for t in TRANSIENT):
                break
            if attempt < DOWNLOAD_TRIES:
                time.sleep(RETRY_PAUSE_S)
    if apify_actor(src) is None:
        raise err
    return via_apify(src, out)


# ---------- probe, frames, shots ----------

def parse_probe(stderr):
    """ffmpeg -i stderr -> (duration_s, has_real_video). Cover art in audio files is not video."""
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", stderr)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    has_video = any("Video:" in l and "attached pic" not in l for l in stderr.splitlines())
    return dur, has_video


def probe(media):
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(media)], capture_output=True, text=True)
    return parse_probe(r.stderr)


def frame_name(i, t):
    return f"f_{i:03d}_{int(t // 60):02d}m{int(t % 60):02d}s.jpg"


def shot_name(s):
    return f"shot_{int(s // 3600)}h{int(s % 3600 // 60):02d}m{int(s % 60):02d}s.jpg"


def frames(video, out, dur, max_frames):
    step = max(1.0, dur / max_frames)
    fdir = out / "frames"
    fdir.mkdir(exist_ok=True)
    ff("-i", str(video), "-vf", f"fps=1/{step:.3f},scale=720:-2", "-q:v", "3", str(fdir / "f_%03d.jpg"))
    files = sorted(fdir.glob("f_*.jpg"))
    stamped = []
    for i, f in enumerate(files):
        t = i * step
        new = fdir / frame_name(i, t)
        f.rename(new)
        stamped.append({"file": str(new), "t": round(t, 1)})
    # contact sheets: 3x2 grid, 6 frames per sheet, same sampling
    sdir = out / "sheets"
    sdir.mkdir(exist_ok=True)
    ff("-i", str(video), "-vf", f"fps=1/{step:.3f},scale=480:-2,tile=3x2:padding=6:color=white",
       "-q:v", "3", str(sdir / "sheet_%02d.jpg"))
    sheets = []
    for k, s in enumerate(sorted(sdir.glob("sheet_*.jpg"))):
        ts = [x["t"] for x in stamped[k * 6:(k + 1) * 6]]
        sheets.append({"file": str(s), "frames_t": ts})
    return step, stamped, sheets


def clip_at(url, s, sdir):
    """Download only a few seconds of the video around s (yt-dlp download ranges); -> (file, offset of s).
    A passing media error is retried like fetch() does (#18)."""
    start = max(0.0, s - SHOT_LEAD_S)
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        try:
            download_clip(url, sdir, start, s + SHOT_LEAD_S)
            break
        except Exception as e:
            log(f"shot clip at {s:.0f} s (try {attempt}/{DOWNLOAD_TRIES}): {str(e).splitlines()[0][:200]}")
            for f in sdir.glob("clip.*"):
                f.unlink()
            if attempt == DOWNLOAD_TRIES or not any(t in str(e) for t in (*TRANSIENT, "ffmpeg exited with code")):
                raise
            time.sleep(RETRY_PAUSE_S)
    files = sorted(sdir.glob("clip.*"))
    if not files:
        raise RuntimeError(f"yt-dlp produced no clip at {s:.0f} s")
    return files[0], s - start


def download_clip(url, sdir, start, end):
    """sdir/clip.<ext>: the video from start to end seconds."""
    import yt_dlp
    from yt_dlp.utils import download_range_func
    # a partial download checks for "ffmpeg" on PATH alone (ffmpeg_location is not consulted there), and
    # imageio-ffmpeg's binary has another name: link it as ffmpeg and put its folder on PATH for this process
    ffdir = MODELS / "bin"
    ffdir.mkdir(parents=True, exist_ok=True)
    link = ffdir / "ffmpeg"
    if link.resolve() != Path(ffmpeg_exe()).resolve():
        link.unlink(missing_ok=True)
        link.symlink_to(ffmpeg_exe())
    os.environ["PATH"] = f"{ffdir}{os.pathsep}{os.environ.get('PATH', '')}"
    opts = {"outtmpl": str(sdir / "clip.%(ext)s"), "format": "bv*[height<=1080][ext=mp4]/bv*/b",
            "download_ranges": download_range_func(None, [(start, end)]),
            "force_keyframes_at_cuts": True, "ffmpeg_location": str(ffdir), **QUIET}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def shots(out, times):
    """One full frame (1280 px) at each given time of an existing run. A video already in the run dir (local
    file, --frames) is cut directly; otherwise only a few seconds around each time are downloaded."""
    man = json.loads((out / "manifest.json").read_text())
    video = next((f for f in sorted(out.glob("video.*")) if probe(f)[1]), None)
    sdir = out / "shots"
    sdir.mkdir(exist_ok=True)
    for t in times:
        s = seconds(t)
        f = sdir / shot_name(s)
        src, at = (video, s) if video else clip_at(man["source"], s, sdir)
        ff("-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale=1280:-2", "-q:v", "3", str(f))
        if not video:
            src.unlink()
        print(f)


def extract_wav(video, out):
    wav = out / "audio.wav"
    try:
        ff("-i", str(video), "-vn", "-ar", "16000", "-ac", "1", str(wav))
        return wav
    except subprocess.CalledProcessError:
        return None
