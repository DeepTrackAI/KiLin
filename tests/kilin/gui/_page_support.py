"""Run the whole page of the app in Node.js, without Qt and without a browser.

``_page.js`` makes the elements of ``index.html`` with those features of a
browser that the page uses, loads all its scripts in their order, and gives
them a bridge that notes each call. The steps of a test then let something
happen, and check what the page shows and what it asks for:

- ``send(event, data)``: the engine sends an event.
- ``click(what)``, ``enter(what, value)``, ``press(what, key)``: the user acts.
  ``what`` is an element, its id, or a selector.
- ``at(what)``, ``shown(what)``, ``text(what)``: what is in the page now.
- ``asked(method)``: arguments of the calls of the bridge since the last time.
- ``pass(ms)``: time goes by. Timers run at the end of each step.
- ``await wait()``: what waits for a promise runs, too.
- ``await answer(button)``: the user answers the question that KíLín asks.

The steps can use the names in the scripts as well, such as ``busy``. There
are no sizes, styles or fonts. ``_frontend_support.py`` runs single functions.

"""

from __future__ import annotations

from functools import cache
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.kilin.gui._engine_support import EngineRecordingFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


@cache
def engine_events() -> dict[str, dict[str, object]]:
    """Let the engine open a project and tell the page all about it.

    Returns
    -------
    dict[str, dict[str, object]]
        The last event of each name, as the engine sends it. The project has
        one chat with two answers, and ``opened`` has both of them.

    """

    fixture = EngineRecordingFixture()
    with (
        TemporaryDirectory() as folder,
        patch.dict("os.environ", {
            "KILIN_PREFERENCES_FILE": str(Path(folder) / "none.json")}),
        patch("kilin.gui.engine.downloaded_models", return_value=[]),
    ):
        try:
            fixture.setUp()
            fixture._ask("What is RFE?", effort="light")
            fixture._ask("Why?", effort="light")
            engine, project = fixture.engine, str(fixture.workspace)
            engine.resume_project(project)
            chat = {
                "project": project, "request_id": 1,
                "conversation_id": engine.active_conversation.conversation_id}
            engine.settings("writing", "")
            engine.settings_info()
            engine.versions("1")
            engine.behavior_settings()
            engine.tool_settings()
            engine.conversation_feedback(project)
            engine.memory_status(project)
            engine.memory_messages(project, 0)
            engine.outline(chat)
            engine.regeneration(chat)
            engine.model_generation_settings({
                "operation": "inspect", "project": project, "request_id": 1,
                "backend": "torch", "model_id": "Qwen/Qwen3-8B",
                "thinking": False})
            return {event["event"]: event for event in fixture.events}
        finally:
            fixture.doCleanups()


class PageFixture(unittest.TestCase):
    """Test cases that let something happen in the page."""

    def page(self, steps: str, **values: object) -> None:
        """Run steps in a new page, and fail with what went wrong in them.

        Parameters
        ----------
        steps: str
            JavaScript. ``E`` has the events of ``engine_events``.
        **values: object
            Constants for the steps.

        """

        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is not available")
        constants = "".join(
            f"const {name} = {json.dumps(value)};\n"
            for name, value in {"E": engine_events(), **values}.items())
        done = subprocess.run(
            [node, str(Path(__file__).with_name("_page.js")), str(_WEB)],
            input=constants + steps, capture_output=True, encoding="utf-8",
            timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
