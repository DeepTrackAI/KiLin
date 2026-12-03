"""Inspect raw trace fixtures independently of the canonical reader.

This traversal leaves stored references and event numbers unchanged so tests
can inspect or deliberately corrupt stored nodes without decoding them.

"""

from kilin._trace_project import TRACE_FORMAT_VERSION


def _trace_events(data):
    """Yield raw stored nodes for explicit hierarchy inspection only.

    Parameters
    ----------
    data: dict
        Decoded local hierarchical trace JSON. Compact references remain
        raw; semantic analysis uses ``read_recording`` instead.

    """
    def visit(value):
        """Traverse stored trace containers without interpreting event text.

        Parameters
        ----------
        value: object
            Nested trace node or container to traverse.

        """
        if isinstance(value, dict):
            event = value.get("event")
            if isinstance(event, dict) and type(event.get("sequence")) is int:
                yield value
            for key, child in value.items():
                if key not in ("event", "completion", "details",
                               "exact_content", "timing"):
                    yield from visit(child)
        elif isinstance(value, list):
            for child in value:
                yield from visit(child)

    if (type(data.get("trace_format_version")) is not int
            or data["trace_format_version"] != TRACE_FORMAT_VERSION
            or data.get("sequence_scope") != "project"):
        raise ValueError("Unsupported local trace format.")
    yield from visit(data.get("sessions"))
