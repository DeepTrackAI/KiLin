"""Construct and inspect trace fixtures independently of the reader.

The fixtures record isolated configuration and source histories, provide
model-free headless engine dependencies, and inspect raw stored nodes
without decoding or changing references or event numbers.

"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock

from kilin._trace_configuration import (
    CONFIGURATION_EVENT,
    configuration_content_bytes,
    configuration_content_reference,
)
from kilin._trace_project import TRACE_FORMAT_VERSION
from kilin._trace_snapshots import (
    SOURCE_SNAPSHOT_FIELDS, SOURCE_SNAPSHOT_REFERENCE,
)
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin._llm_fakes import fake_llm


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


def _configuration(root, value=1):
    """Produce a JSON-ready observation with every effective setting group."""
    return {
        "profile": {"temperature": 0.0, "thinking": False},
        "effort_levels": {"mlx": [{"name": "Low", "model": "model"}]},
        "router_models": {"mlx": "router"},
        "search_depth": [5, 8, 10, 15, 20],
        "source_cards": {"enabled": False},
        "behavior": {"project": str(root), "prompt": "KíLín"},
        "tools": {"example": {"limit": value}},
    }


SCAN = "source.scan.completed"
INDEX = "index.check.completed"
SEMANTIC = "gui.source_organization.observed"
REFERENCE = SOURCE_SNAPSHOT_REFERENCE


def observation(kind, value=1, reason="open"):
    """Supply large stable groups with independent operation-specific data."""
    files = {f"source_{i}.txt": {"size_bytes": value, "sha256": "a" * 64}
             for i in range(6)}
    if kind == SCAN:
        return {"repository": reason, "complete": True,
                "selected_file_count": len(files),
                "selected_files": list(files),
                "entries": [{"path": name, **data}
                            for name, data in files.items()]}
    if kind == INDEX:
        return {"index_path": reason, "source_manifest": {"files": files},
                "expected_metadata": {"embedding_model": "model"},
                "saved_metadata": {"embedding_model": "model"},
                "changes": {"matches": reason == "open"},
                "reusable": reason == "open"}
    return {"project": reason, "reason": reason, "revision": value,
            "sha256": "b" * 64, "source_organization": {"files": files},
            "selected": list(files), "pending": [], "pending_roles": [],
            "retained_versions": [], "binding_matches": True,
            "changed": reason != "open", "error": None}


def _observations(payload):
    """Read configuration observations from the actual stored hierarchy."""
    nodes = [node for session in payload["sessions"].values()
             for node in session.get("operations", {}).values()
             if node["event"]["event_type"] == CONFIGURATION_EVENT]
    return sorted(nodes, key=lambda node: node["event"]["sequence"])


def _event_metadata(value):
    """Collect event metadata from the controlled diagnostic hierarchy."""
    if isinstance(value, dict):
        if "sequence" in value and "event_type" in value:
            yield value
        for child in value.values():
            yield from _event_metadata(child)
    elif isinstance(value, list):
        for child in value:
            yield from _event_metadata(child)


class ConfigurationRecordingFixture(unittest.TestCase):
    """Record configuration histories in isolated trace directories."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.directory = self.root / "logs" / "traces"
        self.directory.mkdir(parents=True)
        (self.root / "profile.ini").touch()
        self.path = self.directory / "project.json"
        self.config = _configuration(self.root)

    def _logger(self, policy="raise", name="project.json", scope="project"):
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.directory / name,
                        failure_policy=policy),
            default_directory=self.directory, project_directory=self.root,
            scope=scope,
        )
        self.addCleanup(logger.close)
        return logger

    def _emit(self, logger, configuration=None):
        logger.emit(CONFIGURATION_EVENT, component="gui_engine",
                    data=self.config if configuration is None
                    else configuration)

    def _nodes(self):
        return _observations(json.loads(self.path.read_text("utf-8")))

    def _record_change_and_restore(self):
        """Publish known A, A, B, B, A, A inputs across two runs."""
        first = self._logger()
        with first.span("gui.project.open", component="gui_engine"):
            self._emit(first)
        first.close()
        second = self._logger()
        with second.span("gui.project.open", component="gui_engine"):
            self._emit(second)
        changed = _configuration(self.root, 2)
        self._emit(second, changed)
        self._emit(second, changed)
        self._emit(second)
        self._emit(second)
        second.close()
        return {first.trace_id: (1,), second.trace_id: (1, 2, 2, 1, 1)}

    def _record_threaded(self):
        """Publish known inputs concurrently through two independent sinks."""
        first, second = self._logger(), self._logger()
        barrier = Barrier(2)

        def run(logger, values):
            for value in values:
                barrier.wait(timeout=10)
                self._emit(logger, _configuration(self.root, value))

        expected = {first.trace_id: (1, 2, 1, 2, 1),
                    second.trace_id: (1, 1, 2, 1, 2)}
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run, logger, expected[logger.trace_id])
                     for logger in (first, second)]
            for task in tasks:
                task.result(timeout=30)
        first.close()
        second.close()
        return expected

    def _assert_recording_identity(self):
        """Check the actual persisted metadata without a replay reader."""
        payload = json.loads(self.path.read_text("utf-8"))
        counter = json.loads((self.directory / ".sequence.json")
                             .read_text("utf-8"))
        self.assertEqual(payload["trace_scope"], "project")
        self.assertEqual(payload["sequence_scope"], "project")
        self.assertEqual(payload["trace_format_version"],
                         counter["format_version"])
        self.assertIs(payload["trace_incomplete"], False)
        self.assertIs(counter["incomplete"], False)
        events = sorted(_event_metadata(payload["sessions"]),
                        key=lambda event: event["sequence"])
        self.assertEqual([event["sequence"] for event in events],
                         list(range(1, counter["last_sequence"] + 1)))
        ids = [event["event_id"] for event in events]
        self.assertTrue(all(isinstance(value, str) and value for value in ids))
        self.assertEqual(len(set(ids)), len(events))

    def _assert_ordered_observations(self, expected):
        """Check raw full/reference decisions against each writer's inputs."""
        rows = self._nodes()
        self.assertEqual(len(rows), sum(map(len, expected.values())))
        positions = dict.fromkeys(expected, 0)
        resolved = {}
        latest = None
        for row in rows:
            event = row["event"]
            trace_id = event["trace_id"]
            self.assertIn(trace_id, expected)
            position = positions[trace_id]
            self.assertLess(position, len(expected[trace_id]))
            configuration = _configuration(self.root,
                                           expected[trace_id][position])
            positions[trace_id] += 1
            sequence = event["sequence"]
            encoded = configuration_content_bytes(configuration)
            if latest is not None and latest[1] == encoded:
                self.assertEqual(
                    row["details"], configuration_content_reference(
                        latest[0], encoded,
                        configuration["behavior"]["project"]
                    )
                )
            else:
                self.assertEqual(row["details"], configuration)
                latest = (sequence, encoded)
            resolved[sequence] = configuration
        self.assertEqual(positions, {key: len(values)
                                     for key, values in expected.items()})
        self._assert_recording_identity()
        return resolved

    def _record_processes(self):
        """Publish known inputs from separate Python processes."""
        code = """
import json, sys
from pathlib import Path
from kilin.trace_logging import TraceConfig, TraceLogger
root = Path(sys.argv[1])
path = root / 'logs' / 'traces' / 'project.json'
logger = TraceLogger(TraceConfig(enabled=True, output_path=path,
                                failure_policy='raise'),
                     default_directory=path.parent, project_directory=root,
                     scope='project')
try:
    data = json.loads(sys.argv[2])
    for value in json.loads(sys.argv[3]):
        data['tools']['example']['limit'] = value
        logger.emit('gui.project.configuration.effective',
                    component='gui_engine', data=data)
finally:
    logger.close()
print(logger.trace_id)
"""
        processes = []
        expected = {}
        try:
            for values in ([1, 2, 2, 1], [1, 1, 2, 1], [2, 1, 1, 2]):
                process = subprocess.Popen(
                    [sys.executable, "-c", code, str(self.root),
                     json.dumps(self.config), json.dumps(values)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True,
                )
                processes.append((process, values))
            for process, values in processes:
                stdout, stderr = process.communicate(timeout=45)
                self.assertEqual(process.returncode, 0, stderr)
                trace_id = stdout.strip()
                self.assertTrue(trace_id)
                self.assertNotIn(trace_id, expected)
                expected[trace_id] = values
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        return expected


def observations(payload, kind=None):
    """Locate only top-level source observation operation nodes."""
    return sorted([
        node for session in payload["sessions"].values()
        for node in session.get("operations", {}).values()
        if node["event"]["event_type"] in SOURCE_SNAPSHOT_FIELDS
        and (kind is None or node["event"]["event_type"] == kind)
    ], key=lambda node: node["event"]["sequence"])


def reference_for(node):
    """Compute the required digest independently of production helpers."""
    fields = SOURCE_SNAPSHOT_FIELDS[node["event"]["event_type"]]
    data = {field: node["details"][field] for field in fields}
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return {"sequence": node["event"]["sequence"],
            "sha256": sha256(encoded).hexdigest()}


class SourceSnapshotFixture(unittest.TestCase):
    """Record source snapshots in an isolated project trace directory."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.directory = self.root / "logs" / "traces"
        self.directory.mkdir(parents=True)
        (self.root / "profile.ini").touch()
        self.path = self.directory / "project.json"

    def _logger(self, policy="raise", scope="project", name="project.json"):
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.directory / name,
                        failure_policy=policy),
            default_directory=self.directory, project_directory=self.root,
            scope=scope,
        )
        self.addCleanup(logger.close)
        return logger

    def _emit(self, logger, kind, data, **kwargs):
        logger.emit(kind, component="fixture", data=data, **kwargs)

    def _raw(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _rows(self, kind=None):
        return observations(self._raw(), kind)


def _chat_model(llm, **kwargs):
    """Replace only the loaded chat model, not the engine or RAG session."""
    model = Mock()
    model.llm = llm
    model.model_id = llm.model_id
    model.backend = llm.backend
    model.temperature = llm.settings.temperature
    model.thinking = llm.settings.thinking
    model.max_new_tokens = llm.settings.max_new_tokens
    model.messages = []

    def configure(values):
        for key, value in values.items():
            setattr(model, key, value)

    model.configure_generation.side_effect = configure

    def bind(root, settings):
        values = dict(settings)
        model.project_generation_settings = dict(settings)
        if values["thinking"]:
            values["temperature"] = values["thinking_temperature"]
        configure(values)

    model.bind_project_generation.side_effect = bind
    return model


def _embedding_model(model_id, **kwargs):
    """Supply deterministic model identity without downloading weights."""
    model = Mock()
    model.model_id = model_id
    model.backend = kwargs["backend"]
    model.model_source = model_id
    model._retrieval_model_identity = "hf:fixture"
    model.count_tokens.side_effect = lambda text: len(text.split())
    model.embed_documents.side_effect = (
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts]
    )
    return model


def _snapshot(root):
    """Retain paths and bytes to detect any modification during inspection."""
    return {path.relative_to(root).as_posix():
            path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")}
