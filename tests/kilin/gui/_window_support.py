"""Use the window module in tests, without a Qt application.

The desktop window needs PySide6, which is not installed in every job.
Signals and slots of the bridge work without an application, and the methods
of the window are called with a stand-in for it.

"""

from functools import partial
import importlib
import json
from types import ModuleType
import unittest
from unittest.mock import MagicMock


def window_module() -> ModuleType:
    """Import the window, or skip the tests where Qt is not installed.

    Returns
    -------
    ModuleType
        ``kilin.gui.window``.

    Raises
    ------
    unittest.SkipTest
        If PySide6 is not installed.

    """

    try:
        return importlib.import_module("kilin.gui.window")
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("PySide6"):
            raise unittest.SkipTest("PySide6 is not installed") from error
        raise


class BridgeFixture(unittest.TestCase):
    """A bridge without a page, and what it sends.

    Attributes
    ----------
    window: ModuleType
        The module of the window.
    commands: list[dict]
        Commands for the engine.
    events: list[dict]
        Events for the page.

    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.window = window_module()

    def setUp(self) -> None:
        self.bridge = self.window.ChatBridge()
        self.commands: list[dict] = []
        self.events: list[dict] = []
        self.bridge.commandRequested.connect(self.commands.append)
        self.bridge.event.connect(
            lambda raw: self.events.append(json.loads(raw)))

    def received(self, signal) -> list[tuple]:
        """Collect what a signal of the bridge brings from now on.

        Parameters
        ----------
        signal: object
            A signal of the bridge.

        Returns
        -------
        list[tuple]
            The arguments of each time that it is sent.

        """

        found: list[tuple] = []
        signal.connect(lambda *values: found.append(values))
        return found


def stand_in(window: ModuleType, *, running: bool = True) -> MagicMock:
    """Make a window that is not shown and has no engine.

    Parameters
    ----------
    window: ModuleType
        The module of the window.
    running: bool, optional
        Whether the engine's process seems to run. Defaults to True.

    Returns
    -------
    MagicMock
        First argument for the methods of ``ChatWindow``. A method that calls
        another one of the window finds a mock, except ``_replace_engine``.

    """

    fake = MagicMock()
    fake._closing = fake._stopping = fake._switching_folder = False
    fake._pending = []
    fake._stdout, fake._stderr = bytearray(), bytearray()
    fake._recovery_event = fake._unopened_project = None
    fake._stopped_pid = 0
    states = window.QProcess.ProcessState
    fake.process.state.return_value = (
        states.Running if running else states.NotRunning)
    fake._replace_engine = partial(window.ChatWindow._replace_engine, fake)
    return fake
