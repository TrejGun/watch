"""The platform's own subtitles: pick a track, read it, parse WebVTT."""
import html
import re

from .util import QUIET, log, meta_of

ROW_CHARS = 160  # our own choice: about one spoken sentence a row


def pick_subs(info, lang):
    """-> (key, automatic) of the subtitle track to read, or None. Manual subtitles first; of the automatic
    captions only the original-language track (YouTube lists machine translations into every language too)."""
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    auto = info.get("automatic_captions") or {}
    want = lang or info.get("language")
    # YouTube may give the video's language with a region (en-US) and its tracks without one (en, en-orig)
    base = want.split("-")[0] if want else None
    if want:
        for k in manual:
            if k == want or k.startswith(want + "-"):
                return k, False
        for k in manual:
            if k == base or k.startswith(base + "-"):
                return k, False
    elif len(manual) == 1:
        return next(iter(manual)), False
    orig = next((k for k in auto if k.endswith("-orig")), None)
    if orig and (not want or orig.startswith(want) or orig.split("-")[0] == base):
        return orig, True
    for k in (want, base):
        if k and k in auto:
            return k, True
    return None


def parse_vtt(text):
    """WebVTT -> rows. Auto captions roll: each cue repeats the line before it, so a line already emitted
    among the last few is skipped."""
    rows, recent = [], []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        i = next((n for n, l in enumerate(lines) if "-->" in l), None)
        if i is None:
            continue
        m = re.findall(r"(?:(\d+):)?(\d+):(\d+)\.(\d+)", lines[i])
        if len(m) < 2:
            continue
        start, end = (int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000 for h, mi, s, ms in m[:2])
        for l in lines[i + 1:]:
            t = html.unescape(re.sub(r"<[^>]+>", "", l)).strip()
            if not t or t in recent:
                continue
            recent = (recent + [t])[-3:]
            rows.append({"start": round(start, 1), "end": round(end, 1), "text": t})
    # captions come in short lines; join neighbours into rows of up to ROW_CHARS, so fewer timestamps cost tokens
    merged = []
    for r in rows:
        if merged and len(merged[-1]["text"]) + len(r["text"]) < ROW_CHARS and r["start"] - merged[-1]["end"] < 2:
            merged[-1]["text"] += " " + r["text"]
            merged[-1]["end"] = r["end"]
        else:
            merged.append(dict(r))
    return merged


def ytdlp_subs(url, out, lang):
    """-> (meta, (lang, rows) or None). Reads the platform's subtitles without downloading the video."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"skip_download": True, **QUIET}) as ydl:
        info = ydl.extract_info(url, download=False)
    picked = pick_subs(info, lang)
    if not picked:
        return meta_of(info), None
    key, automatic = picked
    opts = {"skip_download": True, "writesubtitles": not automatic, "writeautomaticsub": automatic,
            "subtitleslangs": [key], "subtitlesformat": "vtt", "outtmpl": str(out / "subs"), **QUIET}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = sorted(out.glob("subs*.vtt"))
    if not files:
        return meta_of(info), None
    rows = parse_vtt(files[0].read_text(encoding="utf-8"))
    log(f"subtitles: {key} ({'automatic' if automatic else 'manual'}), {len(rows)} lines, no whisper needed")
    return meta_of(info), (key.removesuffix("-orig"), rows) if rows else None
