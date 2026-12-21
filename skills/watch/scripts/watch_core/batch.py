"""Many videos in one run (#5, #6): a playlist or channel URL, or a file of URLs and ids.

Each video goes to <root>/<nn>-<id>/; a video whose manifest.json names its id is done and skipped, so a stopped
batch resumes. index.md beside them lists every video: number, title, length, id, transcript, words, source.
"""
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .util import QUIET, log

YT_ID = re.compile(r"[A-Za-z0-9_-]{11}")
LIST_URL = re.compile(r"[?&]list=|/playlist\b|youtube\.com/(@|channel/|c/|user/)")
CHANNEL_HOME = re.compile(r"(youtube\.com/(?:@[^/?#]+|channel/[^/?#]+|c/[^/?#]+|user/[^/?#]+))/?(?:featured)?/?$")


def video_url(item):
    """A bare YouTube id -> its watch URL; anything else as it is."""
    return f"https://www.youtube.com/watch?v={item}" if YT_ID.fullmatch(item) else item


def read_list(text):
    """A batch file: one URL or id a line; blank lines and # comments skipped. Read from a file, never stdin:
    `uv run` inside `while read` swallowed lines of the list (#6)."""
    return [video_url(s.split()[0]) for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#")]


def is_list_url(src):
    return bool(LIST_URL.search(src or ""))


def channel_videos(url):
    """A channel's home lists its tabs (videos, shorts, live); its long videos are the /videos tab."""
    return CHANNEL_HOME.sub(r"\1/videos", url)


def flat_entries(info):
    """yt-dlp's flat playlist -> video URLs, nested playlists (channel tabs) included."""
    out = []
    for e in info.get("entries") or []:
        if not e:
            continue
        if e.get("_type") == "playlist" or e.get("entries"):
            out += flat_entries(e)
        elif e.get("id") or e.get("url"):
            out.append({"url": e.get("url") if (e.get("url") or "").startswith("http") else video_url(e["id"]),
                        "id": e.get("id"), "title": e.get("title")})
    return out


def pick(entries, match_title=None, limit=None):
    if match_title:
        rx = re.compile(match_title, re.I)
        entries = [e for e in entries if rx.search(e.get("title") or "")]
    return entries[:limit] if limit else entries


def list_entries(src):
    import yt_dlp
    with yt_dlp.YoutubeDL({**QUIET, "extract_flat": "in_playlist", "skip_download": True}) as ydl:
        info = ydl.extract_info(channel_videos(src), download=False)
    return flat_entries(info)


def item_id(item):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", item["url"])
    return item.get("id") or (m.group(1) if m else None)


def item_dir(root, n, item):
    """<nn>-<id>: the id kept as it is, so a finished video is found by it (the old slug turned e_-Qyy into e-Qyy)."""
    vid = item_id(item)
    name = vid if vid else re.sub(r"[^A-Za-z0-9_-]+", "-", item["url"]).strip("-")[-40:]
    return Path(root) / f"{n:02d}-{name}"


def finished(d, vid):
    """Done when manifest.json is written and names this video."""
    try:
        man = json.loads((Path(d) / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return not vid or (man.get("meta") or {}).get("id") == vid or man.get("source", "").endswith(vid)


def words(path):
    try:
        return sum(len(line.split()) - 1 for line in Path(path).read_text().splitlines() if line.startswith("["))
    except OSError:
        return 0


def fmt_len(s):
    s = int(s or 0)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def source_of(man):
    """Where a run's text came from, as the index says it."""
    got = man.get("transcript_from")
    if got == "subtitles":
        return "auto captions" if (man.get("subtitles") or {}).get("automatic") else "subtitles"
    if got == "whisper" and man.get("engine") == "mlx":
        return "whisper (Apple GPU)"
    if got:
        return got
    return "no speech" if man.get("has_speech") is False else ""


def index_row(n, d, item, error=None):
    try:
        man = json.loads((Path(d) / "manifest.json").read_text())
    except (OSError, ValueError):
        man = None
    if not man:
        return {"n": n, "title": item.get("title") or item["url"], "length": "", "id": item_id(item) or "",
                "file": "", "words": 0, "source": f"failed: {error}" if error else "not done"}
    source = source_of(man)
    return {"n": n, "title": (man.get("meta") or {}).get("title") or item.get("title") or item["url"],
            "length": fmt_len(man.get("duration_s")), "id": item_id(item) or "",
            "file": f"{Path(d).name}/transcript.md", "words": words(Path(d) / "transcript.md"), "source": source}


def render_index(rows):
    head = "| # | Title | Length | Id | Transcript | Words | Text |\n|---|---|---|---|---|---|---|\n"
    def line(r):
        title = str(r["title"]).replace("|", "\\|")
        link = f"[{r['file']}]({r['file']})" if r["file"] else ""
        return f"| {r['n']:02d} | {title} | {r['length']} | `{r['id']}` | {link} | {r['words']} | {r['source']} |\n"
    return head + "".join(line(r) for r in sorted(rows, key=lambda r: r["n"]))


def run_batch(items, root, run_one, jobs=1, tries=2):
    """run_one(item, dir) does one video; a failure is retried once, then recorded with its cause."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows, lock, total = {}, threading.Lock(), len(items)

    def write_index():
        (root / "index.md").write_text(render_index(list(rows.values())))

    def one(n, item):
        d = item_dir(root, n, item)
        error = None
        if finished(d, item_id(item)):
            log(f"[{n}/{total}] {item_id(item) or item['url']}: done before, skipped")
        else:
            for t in range(tries):
                try:
                    d.mkdir(parents=True, exist_ok=True)
                    run_one(item, d)
                    error = None
                    break
                except Exception as e:
                    error = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
                    log(f"[{n}/{total}] {item_id(item) or item['url']}: failed ({error})"
                        + ("; retrying" if t + 1 < tries else ""))
        with lock:
            rows[n] = index_row(n, d, item, error)
            write_index()
            log(f"[{n}/{total}] {rows[n]['title'][:60]}: {rows[n]['source']}, {rows[n]['words']} words")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(lambda p: one(*p), enumerate(items, 1)))
    failed = [r for r in rows.values() if r["source"].startswith("failed")]
    log(f"batch: {total} videos, {total - len(failed)} done, {len(failed)} failed; index {root / 'index.md'}")
    return [rows[n] for n in sorted(rows)]
