"""Transcript output: transcript.md lines, reading them back, speaker shares."""
import re

from .util import fmt_ts

LINE_RE = re.compile(r"\[(?:(\d+):)?(\d+):(\d+)\] (?:S\d+: )?(.*)")


def render_lines(rows, dur):
    """Rows -> transcript.md lines: '[mm:ss] S1: text' ('h:mm:ss' when the media is an hour or longer)."""
    long = dur >= 3600
    return [f"[{fmt_ts(r['start'], long)}] " + (f"{r['speaker']}: " if r.get("speaker") else "") + r["text"]
            for r in rows]


def transcript_text(lines):
    """transcript.md's content: empty when there is no speech, so the file's size says whether there is text."""
    return "\n".join(lines) + "\n" if lines else ""


def parse_transcript_md(text, duration):
    """transcript.md -> rows without speakers; each row ends where the next starts, the last at duration.
    For runs made before segments.json existed."""
    rows = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if m:
            t = int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3])
            rows.append({"start": float(t), "text": m[4]})
    for i, r in enumerate(rows):
        r["end"] = rows[i + 1]["start"] if i + 1 < len(rows) else duration
    return rows


def speaker_share(rows):
    """-> {speaker: percent of speaking time}, rounded, by speaker name."""
    share = {}
    for r in rows:
        if r.get("speaker"):
            share[r["speaker"]] = share.get(r["speaker"], 0) + r["end"] - r["start"]
    tot = sum(share.values()) or 1
    return {k: round(v / tot * 100) for k, v in sorted(share.items())}
