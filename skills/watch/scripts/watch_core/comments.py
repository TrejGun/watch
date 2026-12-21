"""A video's comments (#7): yt-dlp reads them with the metadata, no media is downloaded."""
from .util import QUIET, log

COMMENT_KEYS = ("id", "parent", "author", "text", "like_count", "is_pinned", "author_is_uploader", "timestamp")


def comment_opts(limit):
    """yt-dlp options for the top `limit` comments, the best first, replies included."""
    return {"skip_download": True, "getcomments": True, **QUIET,
            "extractor_args": {"youtube": {"comment_sort": ["top"], "max_comments": [str(limit), "all", "all", "all"]}}}


def shape_comments(raw):
    """yt-dlp comments -> the fields worth reading; replies carry their parent's id, top-level ones "root"."""
    return [{k: c.get(k) for k in COMMENT_KEYS} for c in raw or []]


def render_comments(rows):
    """Markdown: pinned and the uploader's first, then by likes; a reply is indented under its comment."""
    by_parent = {}
    for c in rows:
        by_parent.setdefault(c["parent"] or "root", []).append(c)
    order = lambda c: (not c.get("is_pinned"), not c.get("author_is_uploader"), -(c.get("like_count") or 0))
    out = []

    def walk(parent, depth):
        for c in sorted(by_parent.get(parent, []), key=order):
            tags = "".join(f" [{t}]" for t, on in (("pinned", c.get("is_pinned")),
                                                   ("author", c.get("author_is_uploader"))) if on)
            text = " ".join((c.get("text") or "").split())
            out.append(f"{'  ' * depth}- **{c.get('author') or '?'}** ({c.get('like_count') or 0} likes){tags}: {text}")
            walk(c["id"], depth + 1)

    walk("root", 0)
    return "\n".join(out) + ("\n" if out else "")


def ytdlp_comments(url, limit):
    import yt_dlp
    log(f"comments: reading up to {limit}")
    with yt_dlp.YoutubeDL(comment_opts(limit)) as ydl:
        info = ydl.extract_info(url, download=False)
    rows = shape_comments(info.get("comments"))
    log(f"comments: {len(rows)} read")
    return rows
