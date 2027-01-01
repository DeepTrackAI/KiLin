"""Show Markdown with the renderer of the page, in Node.js.

The renderer is one part of ``app.js``: its patterns and functions need each
other. Tests take it as a whole, so that they do not list its parts.

"""

from __future__ import annotations

from pathlib import Path

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"


def markdown_renderer() -> str:
    """Return the part of ``app.js`` that shows Markdown.

    Returns
    -------
    str
        JavaScript with ``renderMarkdown()`` and everything that it needs,
        but ``document``, ``katex`` and ``bridge``.

    """

    source = _APP.read_text(encoding="utf-8")
    start = source.index("// Markdown blocks the renderer recognizes")
    return source[start : source.index("const MESSAGE_MONTHS", start)]
