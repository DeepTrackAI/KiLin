"""KíLín test suite.

This package contains tests for the KíLín framework, organized to mirror
the structure of the kilin package.

Tests are designed to run independently, without modifying user data or
requiring external services unless explicitly stated.

"""
# Isolate both pytest and unittest before any test imports KíLín. Fresh
# interpreters launched by tests inherit the empty directory; plugin-specific
# tests explicitly select their own temporary directory.
import atexit
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

_plugin_directory = TemporaryDirectory(prefix="kilin-test-plugins-")
os.environ["KILIN_PLUGINS_DIR"] = str(Path(_plugin_directory.name).resolve())


# Windows cannot remove the test-owned lease file until its descriptor is
# closed. Production leases must survive until process exit; release only
# this disposable test store at test-interpreter shutdown, before tempfile's
# own exit-time cleanup. Never import or initialize the catalog here.
_test_pid = os.getpid()


@atexit.register
def _cleanup_test_plugin_directory():
    """Close the disposable test lease after the test runner has finished."""

    if os.getpid() != _test_pid:
        return
    lifecycle = sys.modules.get("kilin.plugins._lifecycle")
    if lifecycle is not None:
        root = Path(_plugin_directory.name).resolve()
        if lifecycle._LEASE_ROOT == root and lifecycle._LEASE_FD is not None:
            os.close(lifecycle._LEASE_FD)
            lifecycle._LEASE_FD = None
    _plugin_directory.cleanup()
