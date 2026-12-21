"""The platform's own subtitles: pick a track, read it, parse WebVTT."""
import html
import re

from .util import QUIET, log, meta_of, words_per_minute, ytdlp_info

ROW_CHARS = 160  # our own choice: about one spoken sentence a row
# automatic captions under this many words a minute are garble or music, not speech (#12): measured on 69 videos,
# speech ran 145+ words a minute, a wrong-language track and music 3-42
AUTO_MIN_WPM = 60


def captions_usable(rows, automatic, dur):
    """Manual subtitles are the author's and always kept; automatic captions only when dense enough for speech."""
    if not rows:
        return False
    return not automatic or dur <= 0 or words_per_minute(rows, dur) >= AUTO_MIN_WPM


SUBS_KINDS = ("any", "manual", "auto")


def pick_for(manual, auto, want):
    """-> (key, automatic) of a track in one language, or None: manual first, then the original auto track."""
    # YouTube may give the video's language with a region (en-US) and its tracks without one (en, en-orig)
    base = want.split("-")[0]
    for k in manual:
        if k == want or k.startswith(want + "-"):
            return k, False
    for k in manual:
        if k == base or k.startswith(base + "-"):
            return k, False
    orig = next((k for k in auto if k.endswith("-orig")), None)
    if orig:  # the other automatic keys are machine translations of it
        return (orig, True) if orig.startswith(want) or orig.split("-")[0] == base else None
    for k in (want, base):
        if k in auto:
            return k, True
    return None


def pick_subs(info, lang, kind="any"):
    """-> (key, automatic) of the subtitle track to read, or None. lang is one code or a priority list
    ("ru,en"), else the video's own language; kind limits it to manual or automatic tracks. Of the automatic
    captions only the original-language track counts (YouTube lists machine translations into every language)."""
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"} if kind != "auto" else {}
    auto = (info.get("automatic_captions") or {}) if kind != "manual" else {}
    wants = [w.strip() for w in lang.split(",") if w.strip()] if lang else []
    if not wants and info.get("language"):
        wants = [info["language"]]
    for want in wants:
        hit = pick_for(manual, auto, want)
        if hit:
            return hit
    if wants:
        return None
    if len(manual) == 1:
        return next(iter(manual)), False
    orig = next((k for k in auto if k.endswith("-orig")), None)
    return (orig, True) if orig else None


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


def download_subs(url, out, key, automatic):
    """One subtitle track as out/subs.<key>.vtt."""
    import yt_dlp
    opts = {"skip_download": True, "writesubtitles": not automatic, "writeautomaticsub": automatic,
            "subtitleslangs": [key], "subtitlesformat": "vtt", "outtmpl": str(out / "subs"), **QUIET}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def ytdlp_subs(url, out, lang, kind="any"):
    """-> (meta, subs or None); subs = {lang, rows, track, automatic}. Reads the platform's subtitles without
    downloading the video."""
    info = ytdlp_info(url)
    picked = pick_subs(info, lang, kind)
    if not picked:
        return meta_of(info), None
    key, automatic = picked
    try:
        download_subs(url, out, key, automatic)
    except Exception as e:
        log(f"subtitles: {key} could not be downloaded ({str(e).splitlines()[0][:160]}); whisper instead")
        return meta_of(info), None
    files = sorted(out.glob("subs*.vtt"))
    if not files:
        return meta_of(info), None
    rows = parse_vtt(files[0].read_text(encoding="utf-8"))
    track = f"{key} ({'automatic' if automatic else 'manual'})"
    dur = float(info.get("duration") or 0)
    if not captions_usable(rows, automatic, dur):
        log(f"subtitles: {track}, {len(rows)} lines, {words_per_minute(rows, dur):.0f} words a minute: "
            f"too few for speech, ignored; whisper instead")
        return meta_of(info), None
    log(f"subtitles: {track}, {len(rows)} lines, no whisper needed")
    return meta_of(info), {"lang": key.removesuffix("-orig"), "rows": rows, "track": key, "automatic": automatic}
