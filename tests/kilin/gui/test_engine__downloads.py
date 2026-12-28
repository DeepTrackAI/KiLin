"""Tell the page how a download goes on, and when it ends."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from kilin.gui.engine import ChatEngine


class TestDownloads(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.events: list[dict] = []
        self.shown = Event()
        self.engine = ChatEngine(Path(temporary.name), self._receive)
        self.addCleanup(self.engine.close)
        self.enterContext(patch(
            "kilin.gui.engine.downloaded_models", return_value=[]))

    def _receive(self, event: dict) -> None:
        self.events.append(event)
        if event.get("completed_bytes") == 40:
            self.shown.set()

    def test_progress_while_the_model_arrives(self) -> None:
        def download(_model_id, progress_callback):
            progress_callback(10, 0)
            progress_callback(40, 100)
            # A late report about another file never goes back.
            progress_callback(20, 50)
            self.assertTrue(self.shown.wait(20))

        with patch("kilin.gui.engine.download_model", download):
            self.engine.download("a/model")
        first, *_, running, last = [
            event for event in self.events
            if event["event"] == "model_download_progress"]
        self.assertEqual(
            [(event["completed_bytes"], event["total_bytes"])
             for event in (first, running, last)],
            [(0, 0), (40, 100), (100, 100)])
        self.assertEqual((first["eta_seconds"], last["eta_seconds"]),
                         (None, 0.0))
        # 60 of 100 bytes are missing at the speed so far.
        self.assertGreater(running["bytes_per_second"], 0)
        self.assertAlmostEqual(
            running["eta_seconds"] * running["bytes_per_second"], 60)
        self.assertEqual(
            {(event["model_id"], event["index"], event["total"])
             for event in (first, running, last)}, {("a/model", 1, 1)})
        self.assertEqual(self.events[-1]["event"], "model_downloaded")

    def test_failed_download_stops_reporting(self) -> None:
        with patch("kilin.gui.engine.download_model",
                   side_effect=OSError("no connection")):
            self.engine.download("a/model")
        self.assertEqual(
            [event["event"] for event in self.events],
            ["model_download_started", "model_download_progress", "error"])
        self.assertEqual(self.events[-1]["message"],
                         "Could not download a/model: no connection")

    def test_installation_without_anything_to_download(self) -> None:
        with (
            patch("kilin.gui.engine.required_models", return_value=[]),
            patch("kilin.gui.engine.installed_backends",
                  return_value={"mlx": True, "torch": True}),
            patch("kilin.gui.engine.download_model") as download,
        ):
            self.engine.install_required_models()
        download.assert_not_called()
        self.assertEqual(
            self.events[0],
            {"event": "installation_complete", "elapsed_seconds": 0.0})
        self.assertEqual(
            (self.events[-1]["event"], self.events[-1]["ready"]),
            ("readiness", True))


if __name__ == "__main__":
    unittest.main()
