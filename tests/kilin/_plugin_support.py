"""Provide synthetic plugin source for loading and management tests.

The fixture exercises package-relative imports, validated settings and
workspace resources without introducing a real external plugin dependency.

"""


_SOURCE = '''from dataclasses import dataclass
from pathlib import Path
from kilin.tools import Tool, ToolResult, template_resource, check_int
from .helper import word

@dataclass(frozen=True)
class Settings:
    count: int

def parse_settings(data, where):
    return Settings(check_int(where, data, "count", 2, 1, 10))

def run(settings, request, context):
    from .lazy import suffix
    return ToolResult(word * settings.count + suffix, (), {})

def resources(settings):
    return (template_resource(Path(__file__).parent / "template.md",
                              "NAME"),)

PLUGIN = Tool(name="NAME", summary="Example user tool.", version="1.2.3",
              api_version=1, parse_settings=parse_settings, run=run,
              workspace_resources=resources)
'''
