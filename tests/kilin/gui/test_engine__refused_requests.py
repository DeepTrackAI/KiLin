"""Refuse requests with wrong values, and leave the project as it is.

The page sends only valid values. The engine checks them again, because a
command can also come from elsewhere, and a wrong one must not be saved.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import unittest
from unittest.mock import patch

from kilin.gui.preferences import default_effort_levels
from tests.kilin.gui._engine_support import EngineRecordingFixture


def _changed(value: dict, *path: str, to: object) -> dict:
    """Copy nested settings with one value replaced."""
    copy = inner = deepcopy(value)
    for key in path[:-1]:
        inner = inner[key]
    inner[path[-1]] = to
    return copy


class TestRefusedRequests(EngineRecordingFixture):

    def setUp(self) -> None:
        super().setUp()
        self.project = str(self.engine.session.project.root)
        self.before = self._saved()

    def _saved(self) -> dict[str, bytes]:
        """Read every file of the projects, except the traces."""
        return {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and "logs" not in path.parts}

    def _refused(self, name: str, *arguments: object) -> dict:
        """Send one request, and return its only answer."""
        self.events.clear()
        getattr(self.engine, name)(*arguments)
        self.assertEqual(self._saved(), self.before)
        self.assertEqual(len(self.events), 1, self.events)
        return self.events[0]

    def _check_errors(self, name: str, cases) -> None:
        for arguments, reason in cases:
            with self.subTest(command=name, reason=reason):
                event = self._refused(name, *arguments)
                self.assertEqual(event["event"], "error")
                self.assertIn(reason, event["message"])

    def test_settings_of_the_source_cards(self) -> None:
        valid = self.engine._source_card_settings(self.project, "writing")
        self._check_errors("save_source_card_settings", [
            ((None,), "Invalid source-card settings request."),
            (({**valid, "more": 1},), "Invalid source-card settings request."),
            ((_changed(valid, "policy", to={"enabled": True}),),
             "Invalid source-card indexing policy."),
            ((_changed(valid, "models", to={"mlx": {}}),),
             "Specify both source-card model backends."),
            ((_changed(valid, "models", "mlx", to={"model_id": "a/b"}),),
             "Invalid source-card model settings."),
            ((_changed(valid, "models", "mlx", "temperature", to=1.5),),
             "Source-card inference parameters are shared by backends."),
        ])

    def test_new_project(self) -> None:
        source = [str(self.root / "source.txt")]
        levels = default_effort_levels("mlx")
        levels[0]["model"] = ""
        other = str(self.root / "other")
        cases = [
            ((source, "", other), "Choose a project type."),
            ((source, "nothing", other), "nothing"),
            ((source, "writing", other, {}),
             "Choose files for every added source."),
        ]
        cases += [((source, "writing", other, None, settings), reason)
                  for settings, reason in (
            ({"_gui_full_snapshot": 1},
             "Invalid creation-settings provenance."),
            ({"_gui_router_models": {"cloud": "a/b"}},
             "Invalid intent models."),
            ({"_gui_router_models": ["a/b"]}, "Invalid intent models."),
            ({"_gui_effort_levels": {"cloud": levels}},
             "Invalid effort levels."),
            ({"_gui_effort_levels": {"mlx": levels}},
             "Enter a Hugging Face model ID."),
            ({"_gui_search_depth": [0] * 5}, "whole numbers from 1 to 200"),
            ({"_gui_source_cards": {}},
             "Invalid source-card settings request."),
        )]
        self._check_errors("open_project", cases)
        # The project that was open is still open.
        self.assertEqual(
            str(self.engine.session.project.root), self.project)

    def test_answer_settings(self) -> None:
        for settings, reason in (
            (["temperature"], "Answer settings must be an object."),
            ({"thinking": "yes"}, "Thinking must be a boolean."),
            ({"temperature": "warm"}, "Temperature must be numeric."),
            ({"thinking": False, "temperature": 0.5,
              "nonthinking_temperature": 0.6},
             "Inconsistent answer temperature snapshot."),
            ({"thinking_temperature": 2.5},
             "Temperature must be between zero and two."),
            ({"max_new_tokens": 0}, "Output limit must be positive or Auto."),
        ):
            with self.subTest(settings=settings):
                event = self._refused(
                    "save_answer_settings", settings, 7, self.project)
                self.assertEqual(
                    (event["event"], event["request_id"], event["verified"]),
                    ("answer_settings_failed", 7, True))
                self.assertIn(reason, event["message"])
        for number in (0, True, "7"):
            with self.subTest(request_id=number):
                event = self._refused(
                    "save_answer_settings", {}, number, self.project)
                self.assertIn(
                    "Invalid answer-settings request ID.", event["message"])

    def test_effort_of_an_answer(self) -> None:
        self._check_errors("ask", [
            (("Why?", None, None, effort),
             "Choose an effort level and a search depth.")
            for effort in (
                "quick", "{", [2, 2], {}, {"model": 2}, {"search_depth": 2},
                {"model": 5, "search_depth": 2},
                {"model": 2, "search_depth": -1},
                {"model": True, "search_depth": 2},
                {"model": 2, "search_depth": "2"},
            )])
        self.assertEqual(self.engine.session.turns, [])

    def test_sampling_of_a_model(self) -> None:
        request = {
            "project": self.project, "request_id": 3, "model_id": "a/model",
            "backend": "mlx", "thinking": False, "operation": "inspect"}
        for key, value in (("project", None), ("model_id", " "),
                           ("backend", "cloud"), ("thinking", 1),
                           ("request_id", 0), ("operation", "delete")):
            with self.subTest(key=key):
                event = self._refused(
                    "model_generation_settings", {**request, key: value})
                self.assertEqual(
                    (event["event"], event[key], event["saved"]),
                    ("model_generation_settings", value, False))
                self.assertEqual(
                    event["error"], "Invalid model settings request.")
        event = self._refused("model_generation_settings",
                              {**request, "project": "", "draft": "{}"})
        self.assertEqual(
            event["error"], "Close the project before editing a draft.")

    def test_behavior_of_the_project(self) -> None:
        for request, revision, reason in (
            (0, "r", "Invalid project behavior request ID."),
            ("1", "r", "Invalid project behavior request ID."),
            (1, None, "Invalid project behavior revision."),
        ):
            with self.subTest(reason=reason, request=request):
                event = self._refused(
                    "save_behavior_settings", self.project, "memory", "",
                    {}, revision, request)
                self.assertEqual(
                    (event["event"], event["request_id"], event["error"]),
                    ("project_behavior", request, reason))

    def test_sources_tools_and_names(self) -> None:
        for name in ("check_sources", "add_project_sources"):
            self._check_errors(name, [
                ((value,), "Choose source files or folders.")
                for value in ([], "a.md", ["a.md", ""], [None])])
        known = str(self.root / "source.txt")
        self.events.clear()
        self.engine.add_project_sources([known], None, {known: [known]})
        self.assertEqual(self.events[-1]["message"],
                         "Could not finish adding sources: "
                         "Selections require new sources.")
        self.assertEqual(
            [path.name for path in self.workspace.glob("sources/*")],
            ["source.txt"])
        self.before = self._saved()
        self._check_errors("save_tool_settings", [
            (("python", ["on"]), "Tool settings must be an object.")])
        self._check_errors("rename_project", [
            ((name,), "Use a single folder name without / or \\.")
            for name in ("", " ", ".", "..", "a/b", "a\\b")])
        self._check_errors("rename_project", [
            (("source.txt",), "already exists")])

    def test_models(self) -> None:
        profile = self.engine.session.project.profile
        request = {
            "chat_model": profile.chat_model("mlx"),
            "embedding_model": profile.embedding_model("mlx"),
            "query_format": "other"}
        with patch("kilin.gui.engine.downloaded_models", return_value=[]):
            self._check_errors("apply_model_settings", [
                ((request,), "Choose a supported embedding query format."),
                (({**request, "chat_model": ""},),
                 "Enter a Hugging Face model ID."),
                (({**request, "query_format": "plain"},),
                 "Confirm the model downloads before applying."),
                (({**request, "search_depth": [1]},),
                 "Expected 5 search-depth steps."),
            ])


if __name__ == "__main__":
    unittest.main()
