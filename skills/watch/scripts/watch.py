#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["yt-dlp", "imageio-ffmpeg", "faster-whisper", "av<17", "sherpa-onnx", "numpy",
#   "mlx-whisper; sys_platform == 'darwin' and platform_machine == 'arm64'"]
# ///
# av<17: PyAV 19 dropped open(metadata_errors=...), faster-whisper 1.2.1 still passes it -> every transcript came back empty
"""watch: turn a video (URL or local file) into text for Claude; pictures only where the text points.

Usage: uv run watch.py <url|file> [--out DIR] [--model small] [--lang uk] [--frames [--max-frames 36]]
       uv run watch.py --shots <run dir> <time> [<time> ...]     (time: 754, 12:34 or 1:02:03)
       uv run watch.py <call recording> --call [--speakers 2] [--no-diarize]
Text first: the platform's own subtitles (manual, then the original-language auto captions); whisper only
when there are none. No video is downloaded and no frame is taken unless --frames or --shots asks for it.
The code lives in watch_core/ beside this file.
"""
import argparse
import json
import time
from pathlib import Path

from watch_core.media import extract_wav, fetch, frames, probe, shots
from watch_core.output import parse_transcript_md, render_lines, speaker_share, transcript_text
from watch_core.speech import ENGINES, resolve_engine, diarize, is_no_speech, label, transcribe, whisper_prompt
from watch_core.batch import is_list_url, list_entries, pick, read_list, run_batch
from watch_core.comments import render_comments, ytdlp_comments
from watch_core.subs import SUBS_KINDS, ytdlp_subs
from watch_core.util import RUNS, log, meta_of, slugify, ytdlp_info


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--frames", action="store_true", help="also download the video and make contact sheets (off by default)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--shots", nargs="+", metavar="ARG", help="RUN_DIR then times: one full frame at each time")
    ap.add_argument("--model", default="small")
    ap.add_argument("--engine", choices=ENGINES, default="auto",
                    help="whisper on the Apple GPU (mlx) or the CPU; auto: the GPU where there is one")
    ap.add_argument("--lang", default=None, help="language, or a priority list for subtitles (ru,en); whisper takes the first")
    ap.add_argument("--subs", choices=SUBS_KINDS, default="any", help="which subtitle tracks may be read")
    ap.add_argument("--hints", default=None, help="names and terms whisper should expect; default: the video's title")
    ap.add_argument("--comments", type=int, nargs="?", const=100, default=0, metavar="N",
                    help="also read the top N comments (default 100) into comments.md")
    ap.add_argument("--batch", metavar="FILE", help="a file of URLs or ids, one a line: each into its own folder")
    ap.add_argument("--jobs", type=int, default=1, help="videos at a time in a batch or playlist")
    ap.add_argument("--match-title", metavar="REGEX", help="in a batch or playlist, only titles matching it")
    ap.add_argument("--limit", type=int, default=None, help="in a batch or playlist, the first N videos only")
    ap.add_argument("--whisper", action="store_true", help="ignore the platform's subtitles, transcribe locally")
    ap.add_argument("--no-transcript", action="store_true")
    ap.add_argument("--call", action="store_true", help="call recording: speaker labels, audio-only OK")
    ap.add_argument("--speakers", type=int, default=-1, help="known number of speakers (better accuracy); -1 = auto")
    ap.add_argument("--no-diarize", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5, help="auto-clustering distance; higher = fewer speakers")
    ap.add_argument("--rediarize", metavar="RUN_DIR", help="redo speaker labels for an existing run (no re-transcription)")
    a = ap.parse_args(argv)
    if a.shots and len(a.shots) < 2:
        ap.error("--shots needs a run dir and at least one time")
    if not (a.rediarize or a.shots or a.source or a.batch):
        ap.error("source is required")
    if a.max_frames is None:
        a.max_frames = 24 if a.call else 36
    return a


def whisper_lang(lang):
    """Whisper takes one language: the first of a --lang priority list."""
    return lang.split(",")[0].strip() if lang else None


def wants_subs(a, local):
    """The platform's subtitles are tried only for a URL in plain video mode."""
    return not local and not (a.call or a.frames or a.whisper or a.no_transcript)


def media_needed(a, local, subs):
    """Media is fetched only to transcribe it or to take frames; a URL with --no-transcript needs its metadata only."""
    if subs:
        return False
    return local or a.frames or not a.no_transcript


def rediarize(out, speakers, threshold):
    man = json.loads((out / "manifest.json").read_text())
    seg_file = out / "segments.json"
    words_file = out / "words.json"
    if words_file.exists():  # word-level: one pseudo-segment carrying every word, label() re-splits it
        ws = [tuple(w) for w in json.loads(words_file.read_text())]
        tr = [{"start": ws[0][0], "end": ws[-1][1], "text": "", "words": ws}] if ws else []
    elif seg_file.exists():
        tr = json.loads(seg_file.read_text())
    else:  # runs made before segments.json existed: rebuild from transcript.md
        tr = parse_transcript_md((out / "transcript.md").read_text(), man["duration_s"])
    for r in tr:
        r.pop("speaker", None)
    wav = extract_wav(Path(man["video"]), out)
    t0 = time.time()
    n = label(tr, diarize(wav, speakers, threshold))
    wav.unlink(missing_ok=True)
    lines = render_lines(tr, man["duration_s"])
    (out / "transcript.md").write_text(transcript_text(lines))
    seg_file.write_text(json.dumps(tr, ensure_ascii=False))
    man.update(speakers_found=n, speaker_share=speaker_share(tr))
    man.setdefault("timing", {})["diarize_s"] = round(time.time() - t0)
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2))
    print(json.dumps({"speakers_found": n, "speaker_share_pct": man["speaker_share"], "diarize_s": man["timing"]["diarize_s"]}))
    print(f"transcript: {out / 'transcript.md'} ({len(lines)} lines)")


def run(a, report=True):
    out = Path(a.out) if a.out else RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-{slugify(a.source)}"
    out.mkdir(parents=True, exist_ok=True)
    timing, lang, tr, n_spk, subs, meta, video, engine = {}, None, [], 0, None, {}, None, None
    local = Path(a.source).expanduser().exists()
    if wants_subs(a, local):
        meta, subs = ytdlp_subs(a.source, out, a.lang, a.subs)
    if subs:
        lang, tr = subs["lang"], subs["rows"]
        dur, has_video = float(meta.get("duration") or (tr[-1]["end"] if tr else 0)), False
    elif media_needed(a, local, subs):
        video, fetched = fetch(a.source, out, audio_only=not a.frames)
        meta = meta or fetched
        dur, has_video = probe(video)
        log(f"media ok: {dur / 60:.1f} min, video={'yes' if has_video else 'no (audio only)'}")
    else:
        meta = meta_of(ytdlp_info(a.source))
        dur, has_video = float(meta.get("duration") or 0), False
        log("metadata only (--no-transcript): nothing downloaded")
    step, fr, sheets = frames(video, out, dur, a.max_frames) if a.frames and has_video else (0, [], [])

    wav = None if subs or a.no_transcript else extract_wav(video, out)
    if wav:
        t0 = time.time()
        prompt = whisper_prompt(a.hints, meta)
        engine = resolve_engine(a.engine, whisper_lang(a.lang))
        lang, tr = transcribe(wav, a.model, whisper_lang(a.lang), words=a.call, prompt=prompt, engine=engine)
        timing["transcribe_s"] = round(time.time() - t0)
        if tr and is_no_speech(tr, dur, prompt):
            log(f"no speech: whisper heard only {' '.join(r['text'] for r in tr)[:80]!r} in {dur / 60:.1f} min")
            tr = []
        if a.call and not a.no_diarize and tr:
            t0 = time.time()
            try:
                n_spk = label(tr, diarize(wav, a.speakers, a.threshold))
            except Exception as e:
                log(f"diarization failed, transcript left without speakers: {e}")
            timing["diarize_s"] = round(time.time() - t0)
        wav.unlink(missing_ok=True)

    n_comments = None
    if a.comments and not local:
        try:
            rows = ytdlp_comments(a.source, a.comments)
            (out / "comments.json").write_text(json.dumps(rows, ensure_ascii=False))
            (out / "comments.md").write_text(render_comments(rows))
            n_comments = len(rows)
        except Exception as e:
            log(f"comments could not be read: {str(e).splitlines()[0][:160]}")

    lines = render_lines(tr, dur)
    (out / "transcript.md").write_text(transcript_text(lines))
    (out / "segments.json").write_text(json.dumps(tr, ensure_ascii=False))
    if a.call and tr and "words" in tr[0]:
        (out / "words.json").write_text(json.dumps([w for r in tr for w in r["words"]], ensure_ascii=False))
    manifest = {"source": a.source, "dir": str(out), "video": str(video) if video else None,
                "transcript_from": "subtitles" if subs else (
                    ("parakeet" if engine == "parakeet" else "whisper") if tr else None),
                "engine": None if subs else engine,
                "subtitles": {"track": subs["track"], "automatic": subs["automatic"]} if subs else None,
                "duration_s": round(dur, 1),
                "frame_step_s": round(step, 2), "meta": meta, "transcript_lang": lang,
                "transcript": str(out / "transcript.md"), "has_speech": bool(tr),
                "mode": "call" if a.call else "video", "has_video": has_video, "speakers_found": n_spk,
                "timing": timing, "whisper_model": a.model,
                "comments": str(out / "comments.md") if n_comments is not None else None, "comments_count": n_comments,
                "sheets": sheets, "frames": fr}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if report:
        print_report(manifest, meta, sheets, lines, out)
    return manifest


def print_report(manifest, meta, sheets, lines, out):
    meta_short = {k: (v[:300] + "…" if isinstance(v, str) and len(v) > 300 else v) for k, v in meta.items()}
    print(json.dumps({**{k: manifest[k] for k in ("dir", "mode", "duration_s", "transcript_from", "transcript_lang", "has_speech", "speakers_found", "timing")},
                      "meta": meta_short}, ensure_ascii=False, indent=2))
    if sheets:
        print(f"\nSHEETS ({len(sheets)}):")
        for s in sheets:
            print(f"  {s['file']}  t={s['frames_t']}")
    print(f"\nSHOTS: uv run --quiet --script {Path(__file__).resolve()} --shots {out} <time> [<time> ...]")
    if len(lines) > 400:
        print(f"\nTRANSCRIPT: {len(lines)} lines, too long for stdout -> Read {out / 'transcript.md'} in chunks")
    else:
        print("\nTRANSCRIPT:")
        print("\n".join(lines) if lines else "  (no speech detected)")


def main(argv=None):
    a = parse_args(argv)
    if a.rediarize:
        return rediarize(Path(a.rediarize), a.speakers, a.threshold)
    if a.shots:
        return shots(Path(a.shots[0]), a.shots[1:])
    if a.batch or is_list_url(a.source):
        return run_many(a)
    return run(a)


def run_many(a):
    """A playlist or channel URL, or --batch FILE: each video into <root>/<nn>-<id>/, index.md beside them."""
    if a.batch:
        items = [{"url": u} for u in read_list(Path(a.batch).expanduser().read_text())]
    else:
        items = list_entries(a.source)
    items = pick(items, a.match_title, a.limit)
    root = Path(a.out) if a.out else RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-{slugify(a.batch or a.source)}"
    log(f"batch: {len(items)} videos, {a.jobs} at a time, into {root}")

    def one(item, d):
        run(argparse.Namespace(**{**vars(a), "source": item["url"], "out": str(d), "batch": None}), report=False)

    rows = run_batch(items, root, one, jobs=a.jobs)
    print((root / "index.md").read_text() if rows else "(no videos)")
    return rows


if __name__ == "__main__":
    main()
