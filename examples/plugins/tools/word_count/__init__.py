"""A deterministic word counter for a Markdown file in workspace outputs.

This example accompanies Tutorial 180. It uses no private KíLín imports,
models or external services. It accepts an exact output basename.

"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from kilin.tools import (
    Tool, ToolContext, ToolRequest, ToolResult, check_int, reject_unknown,
)


@dataclass(frozen=True, slots=True)
class WordCountSettings:
    """Settings for reporting frequent words.

    Attributes
    ----------
    top_words: int
        Number of frequent words to include, from one to fifty.

    """

    top_words: int = 5


def parse_settings(data: dict, where: str) -> WordCountSettings:
    """Validate settings from an intent or workspace.

    Parameters
    ----------
    data: dict
        Raw settings, excluding the name.
    where: str
        Diagnostic location of the configuration.

    Returns
    -------
    WordCountSettings
        Validated settings.

    """

    reject_unknown(where, data, ("top_words",))
    return WordCountSettings(
        top_words=check_int(where, data, "top_words", 5, 1, 50)
    )


def run(
    settings: WordCountSettings, request: ToolRequest, context: ToolContext,
) -> ToolResult:
    """Count whitespace-separated words in a bounded Markdown output.

    Parameters
    ----------
    settings: WordCountSettings
        Validated number of frequent words to report.
    request: ToolRequest
        Exact output basename, optionally after "count words in ".
    context: ToolContext
        Workspace root and progress service.

    Returns
    -------
    ToolResult
        Word counts or a diagnostic, with no source-evidence claim.

    """

    name = request.question.strip()
    prefix = "count words in "
    if name.lower().startswith(prefix):
        name = name[len(prefix):].strip()
    path = Path(name)
    # Restrict the example to a direct, regular Markdown output, never a
    # user-supplied absolute path, subdirectory or symlink.
    if (path.name != name or "/" in name or "\\" in name
            or path.suffix.lower() != ".md" or ":" in name):
        return ToolResult("Choose a Markdown output basename.", (), {})
    folder = context.project_root / "outputs"
    file = folder / name
    try:
        if (
            folder.is_symlink() or folder.is_junction()
            or file.is_symlink() or not file.is_file()
            or file.resolve().parent != folder.resolve()
            or folder.resolve().parent != context.project_root.resolve()
        ):
            return ToolResult("That output is unavailable.", (), {})
        with file.open("rb") as stream:
            content = stream.read(1024 * 1024 + 1)
        if len(content) > 1024 * 1024:
            return ToolResult("Output exceeds the 1 MiB limit.", (), {})
        words = content.decode("utf-8").split()
    except (OSError, UnicodeError, ValueError):
        return ToolResult("Could not read the Markdown output.", (), {})
    top = Counter(word.casefold() for word in words).most_common(
        settings.top_words
    )
    context.done(f"Counted {len(words)} words")
    answer = f"{name} has {len(words):,} whitespace-separated words."
    answer += "\nFrequent words: " + ", ".join(
        f"{word} ({count})" for word, count in top
    )
    return ToolResult(answer, (), {"count": len(words), "top": top})


PLUGIN = Tool(
    name="word_count",
    summary="Count words in a Markdown output file.",
    version="1.0.0",
    api_version=1,
    parse_settings=parse_settings,
    run=run,
)
