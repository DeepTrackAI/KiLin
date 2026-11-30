"""A minimal deterministic tool using only the public authoring API.

The settings control how many times the original question is repeated.
There are no model calls, filesystem operations, or required assets.

"""

from dataclasses import dataclass

from kilin.tools import (
    Tool,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
)


@dataclass(frozen=True)
class Settings:
    """Validated repetition settings.

    Attributes
    ----------
    count: int
        Number of repetitions, from one to ten.

    """

    count: int


def parse_settings(data: dict, where: str) -> Settings:
    """Validate settings from the project type or workspace.

    Parameters
    ----------
    data: dict
        Raw settings, without the tool name.
    where: str
        Diagnostic location of the configuration.

    Returns
    -------
    Settings
        Validated repetition settings.

    """

    reject_unknown(where, data, ("count",))
    return Settings(check_int(where, data, "count", 1, 1, 10))


def run(
    settings: Settings, request: ToolRequest, context: ToolContext,
) -> ToolResult:
    """Return the question repeated without invoking host services.

    Parameters
    ----------
    settings: Settings
        Validated repetition count.
    request: ToolRequest
        Original user question.
    context: ToolContext
        Host services, not needed by this deterministic operation.

    Returns
    -------
    ToolResult
        Repeated question and count, with no claimed source evidence.

    """

    return ToolResult(
        answer="\n".join([request.question] * settings.count),
        evidence=(),
        summary={"count": settings.count},
    )


PLUGIN = Tool(
    name="repeat_question",
    summary="Repeat a question a specified number of times.",
    version="0.1.0",
    api_version=1,
    parse_settings=parse_settings,
    run=run,
)
