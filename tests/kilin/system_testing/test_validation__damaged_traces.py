"""Name each contradiction inside a recorded trace, and repair none.

One value of a real recording is changed at a time.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import unittest

from tests.kilin.system_testing._replay_support import ExperimentFixture


class TestDamagedTraces(ExperimentFixture):

    def setUp(self):
        super().setUp()
        self.fixture._ask("What is saved?", effort="light")
        self.engine.close()
        traces = self.root / "logs/traces"
        self.project_trace = traces / "project.json"
        self.chat_trace, = traces.glob("conversation_*.json")

    def _event(self, path, event_type):
        """Read the envelope of the first event of a kind."""
        found = []
        original = path.read_bytes()
        self._change(path, event_type, lambda node: found.append(
            node["event"]))
        path.write_bytes(original)
        return found[0]

    def _check(self, path, cases):
        """Expect the code and the text of an issue for each change."""
        original = path.read_bytes()
        for event_type, change, code, text in cases:
            with self.subTest(event_type=event_type, code=code, text=text):
                self._change(path, event_type, change)
                report = self.assertInvalid(code)
                self.assertTrue(any(
                    issue.code == code and text in issue.message
                    for issue in report.issues), report.issues)
            path.write_bytes(original)
        self.assertValid()

    def test_identities_and_order_of_the_events(self):
        other = self._event(self.project_trace, "index.lexical.build.started")
        chat = self._event(self.chat_trace, "turn.started")
        kind = "index.save.started"

        def envelope(**changes):
            return lambda node: node["event"].update(changes)

        self._check(self.project_trace, [
            (kind, envelope(event_id=other["event_id"]),
             "event.duplicate", "Repeated event identity."),
            (kind, envelope(span_id=other["span_id"]),
             "span.identity", "Invalid span identity."),
            (kind, lambda node: node.pop("completion"),
             "span.incomplete", "Missing or mismatched span."),
            (kind, envelope(event_type="index.load.started"),
             "span.incomplete", "Missing or mismatched span."),
            (kind, envelope(parent_span_id="span_of_nothing"),
             "span.parent", "Invalid parent span link."),
            (kind, envelope(parent_span_id=chat["span_id"]),
             "span.parent", "Invalid parent span link."),
        ])

    def test_fields_that_every_event_has(self):
        def envelope(**changes):
            return lambda node: node["event"].update(changes)

        def completion(**changes):
            return lambda node: node["completion"].update(changes)

        kind = "index.save.started"
        self._check(self.project_trace, [
            (kind, change, "event.invalid", text) for change, text in (
                (envelope(sequence="7"), "Invalid event sequence."),
                (envelope(sequence=0), "Invalid event sequence."),
                (envelope(component=""), "Missing event metadata: component"),
                (envelope(timestamp_utc="2026-01-01T00:00:00+01:00"),
                 "Expected a UTC event timestamp."),
                (envelope(timestamp_utc="yesterday"), "yesterday"),
                (envelope(elapsed_ms=-1), "Invalid event elapsed time."),
                (envelope(parent_span_id=""),
                 "Invalid event correlation: parent_span_id"),
                (envelope(started_status=None),
                 "Invalid original start status."),
            )])
        self._check(self.project_trace, [
            (kind, completion(event_type="index.load.completed"),
             "hierarchy.invalid", "Mismatched span completion."),
            (kind, completion(sequence=1),
             "hierarchy.invalid", "Mismatched span completion."),
        ])
        data = json.loads(self.chat_trace.read_text(encoding="utf-8"))
        self.chat_trace.write_text(json.dumps(
            {**data, "trace_incomplete": True}), encoding="utf-8")
        self.assertInvalid("trace.incomplete")

    def test_environment_of_a_logger(self):
        def environment(**changes):
            return lambda node: node["details"]["environment"].update(changes)

        self._check(self.project_trace, [
            ("trace.started", lambda node: node["details"].pop("environment"),
             "trace.environment", "Missing logger environment."),
            ("trace.started", environment(python=3),
             "trace.environment", "Invalid python."),
            ("trace.started", environment(packages=["numpy"]),
             "trace.environment", "Missing package versions."),
        ])

    def test_changes_that_a_replay_cannot_repeat(self):
        def instead(event_type):
            return lambda node: node["event"].update(event_type=event_type)

        # These events are not in this recording. Any other event stands in.
        kind = "source.chunk.summary"
        self._check(self.project_trace, [
            (kind, instead("project.behavior.saved"),
             "configuration.history", "Unsupported persistent or resource"),
            (kind, instead("gui.folder.add"),
             "configuration.history", "Unsupported persistent or resource"),
            (kind, instead("gui.project.configuration.snapshot.failed"),
             "configuration.history", "configuration snapshot failed"),
            (kind, instead("source.synchronization.external"),
             "source.history.external", "external source changes"),
        ])

    def test_number_of_a_chat(self):
        self.engine.resume_project(str(self.root))
        self.engine.create_conversation()
        self.engine.close()
        text = "Conversation number is missing or not a new one."
        self._check(self.project_trace, [
            ("gui.conversation.create.result", lambda node, value=value:
             node["details"].update(number=value),
             "conversation.history", text) for value in (None, 1, True, "2")])

    def test_title_of_a_chat(self):
        self._check(self.chat_trace, [
            ("conversation.title.generated",
             lambda node: node["details"].update(name="Another title"),
             "conversation.state", "metadata differs from history"),
            ("conversation.title.generated",
             lambda node: node["details"].update(name=None),
             "conversation.title", "Missing or invalid recorded string."),
        ])


if __name__ == "__main__":
    unittest.main()
