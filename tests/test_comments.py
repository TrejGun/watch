from watch_core.comments import comment_opts, render_comments, shape_comments


def c(id, text, parent="root", likes=0, **kw):
    return {"id": id, "parent": parent, "author": f"@{id}", "text": text, "like_count": likes,
            "is_pinned": False, "author_is_uploader": False, "timestamp": 0, **kw}


def test_comment_opts_limit_and_no_download():
    o = comment_opts(50)
    assert o["skip_download"] and o["getcomments"]
    assert o["extractor_args"]["youtube"]["max_comments"][0] == "50"
    assert o["extractor_args"]["youtube"]["comment_sort"] == ["top"]


def test_shape_keeps_only_known_fields():
    raw = [{**c("a", "hi"), "author_thumbnail": "x", "html": "<b>"}]
    assert set(shape_comments(raw)[0]) == {"id", "parent", "author", "text", "like_count", "is_pinned",
                                           "author_is_uploader", "timestamp"}
    assert shape_comments(None) == []


def test_render_orders_pinned_author_likes_and_nests_replies():
    rows = [c("low", "meh", likes=1), c("top", "great tip", likes=90), c("pin", "read me", is_pinned=True),
            c("up", "I fixed it in 2025", author_is_uploader=True), c("r1", "thanks\nworks", parent="top", likes=3)]
    assert render_comments(rows).splitlines() == [
        "- **@pin** (0 likes) [pinned]: read me",
        "- **@up** (0 likes) [author]: I fixed it in 2025",
        "- **@top** (90 likes): great tip",
        "  - **@r1** (3 likes): thanks works",
        "- **@low** (1 likes): meh",
    ]


def test_render_nothing():
    assert render_comments([]) == ""
