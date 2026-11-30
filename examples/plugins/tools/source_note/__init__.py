"""Expose the source-note example's versioned tool descriptor.

The implementation imports only the public host contract and its own
package-local module. Merely importing it does not read or write a workspace.

"""

from kilin.tools import Tool
from .tool import parse_settings, run, workspace_resources

PLUGIN = Tool(
    name="source_note",
    summary="Save one complete indexed excerpt as a source-linked note.",
    version="0.1.0",
    api_version=1,
    parse_settings=parse_settings,
    run=run,
    workspace_resources=workspace_resources,
)
