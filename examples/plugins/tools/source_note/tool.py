"""Demonstrate exact evidence, resource ownership and recorded choices.

Choose one complete indexed excerpt from a selected source. Keep model
services unused and publish a new output without changing source files.

"""

from dataclasses import dataclass
from pathlib import Path

from kilin.tools import (
    Chunk,
    ToolContext,
    ToolRequest,
    ToolResult,
    WorkspaceResource,
    template_resource,
    ask_choice,
    check_int,
    reject_unknown,
    save_output_file,
    SourcePolicy,
    SourceScope,
    ToolSourceServices,
    require_source_services,
)


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated limits for the source-note operation.

    Attributes
    ----------
    max_options: int
        Maximum number of eligible sources offered to the user.
    max_chars: int
        Maximum length of a complete excerpt in characters.

    """

    max_options: int = 5
    max_chars: int = 2000


def parse_settings(data: dict, where: str) -> Settings:
    """Reject unknown settings and validate the two numeric limits.

    Parameters
    ----------
    data: dict
        Raw tool settings, excluding the tool name.
    where: str
        Configuration location used in errors.

    Returns
    -------
    Settings
        Validated limits.

    """

    reject_unknown(where, data, ("max_options", "max_chars"))
    return Settings(
        max_options=check_int(where, data, "max_options", 5, 1, 20),
        max_chars=check_int(where, data, "max_chars", 2000, 100, 10000),
    )


def workspace_resources(settings: Settings) -> tuple[WorkspaceResource, ...]:
    """Declare an explanatory guide copied into each new workspace.

    Parameters
    ----------
    settings: Settings
        Validated limits; the guide is the same for every configuration.

    Returns
    -------
    tuple[WorkspaceResource, ...]
        One package-owned resource and its workspace destination.

    """

    return (template_resource(
        Path(__file__).parent / "templates" / "source_note_guide.md",
        "source_note",
    ),)


def _eligible(
    settings: Settings, services: ToolSourceServices,
) -> list[Chunk]:
    """Select at most one complete eligible chunk per selected file.

    Parameters
    ----------
    settings: Settings
        Validated limits.
    services: ToolSourceServices
        Bound lookup view of selected physical files.

    Returns
    -------
    list[Chunk]
        Complete excerpts in deterministic source-path order.

    """

    first: dict[Path, Chunk] = {}
    for chunk in services.chunks:
        if (
            chunk.path.is_absolute()
            or ".." in chunk.path.parts
            or not chunk.path.parts
            or chunk.path.suffix.lower() not in (".md", ".txt")
            or not chunk.text.strip()
            or len(chunk.text) > settings.max_chars
        ):
            continue
        # Keep the original fragment, not a truncated or synthesized quote.
        first.setdefault(chunk.path, chunk)
    paths = sorted(first, key=lambda path: path.as_posix())
    return [first[path] for path in paths[:settings.max_options]]


def run(
    settings: Settings, request: ToolRequest, context: ToolContext,
) -> ToolResult:
    """Save one exact excerpt after an explicit selection when necessary.

    Parameters
    ----------
    settings: Settings
        Validated limits.
    request: ToolRequest
        User request; selection is made from the current source inventory.
    context: ToolContext
        Indexed source data, recorded-choice and output services.

    Returns
    -------
    ToolResult
        A source-linked note, or an explanation that no note was saved.

    """

    policy = SourcePolicy(purpose="lookup")
    services = require_source_services(context, policy)
    excerpts = _eligible(settings, services)
    if not excerpts:
        return ToolResult(
            "No eligible indexed excerpt is available.", (),
            {"saved": None, "reason": "no_excerpt"},
        )
    options = tuple(chunk.path.as_posix() for chunk in excerpts)
    if len(options) == 1:
        choice = 0
    else:
        choice = ask_choice("Which source should I excerpt?", options,
                            context)
    if choice is None:
        return ToolResult(
            "No source was selected; no note was saved.", (),
            {"saved": None, "reason": "no_selection"},
        )
    chunk = excerpts[choice]
    chosen = require_source_services(
        context, policy, SourceScope("restricted", (chunk.path,)),
    )
    if chunk not in chosen.chunks:
        raise RuntimeError("Selected excerpt is no longer available.")
    chosen.validate()
    location = f"{chunk.path.as_posix()}:{chunk.start_line}-{chunk.end_line}"
    note = f"# Source note\n\nSource: {location}\n\n{chunk.text}\n"
    saved = save_output_file(context.project_root, "source_note.md", note)
    context.done("Saved one source note")
    evidence = ({
        "citation": 1,
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "text": chunk.text,
        "cell": chunk.cell,
    },)
    return ToolResult(
        f"Saved {saved.as_posix()} from {chunk.path.as_posix()} [1].",
        evidence,
        {"saved": saved.as_posix(), "source": chunk.path.as_posix()},
    )
