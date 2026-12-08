"""Exercise exact native macOS release checks without Apple tools.

Fixtures use actual plist and wheel metadata without native dependencies.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import hashlib
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tests.setup.check_macos_version import check_app


ROOT = Path(__file__).resolve().parents[2]


class TestMacOSVersion(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.app = self.root / "dist/KíLín.app"
        self.contents = self.app / "Contents"
        self.resources = self.contents / "Resources"
        self.resources.mkdir(parents=True)
        self.launcher = self.contents / "MacOS/KiLin"
        self.launcher.parent.mkdir()
        self.plist = self.contents / "Info.plist"

    def _write_plist(self, short, build):
        self.plist.write_bytes(plistlib.dumps({
            "CFBundleShortVersionString": short,
            "CFBundleVersion": build,
        }))

    def _write_launcher(self, spec, checksum=""):
        self.launcher.write_text(
            f'#!/bin/bash\nKILIN_SPEC="{spec}"\n'
            f'KILIN_WHEEL_SHA="{checksum}"\n', encoding="utf-8",
        )
        self.launcher.chmod(0o755)

    def _write_wheel(self, version, metadata_version=None):
        wheel = self.resources / f"kilin-{version}-py3-none-any.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr(
                f"kilin-{version}.dist-info/METADATA",
                f"Name: kilin\nVersion: {metadata_version or version}\n",
            )
        checksum = hashlib.sha256(wheel.read_bytes()).hexdigest()
        self._write_launcher(f"@RESOURCES@/{wheel.name}[app]", checksum)
        return wheel

    def test_exact_versions_for_each_release_stage(self):
        for version, short, build in (
            ("0.1.0b1", "0.1.0", "0.1.1001"),
            ("0.1.0b2", "0.1.0", "0.1.1002"),
            ("0.1.0rc1", "0.1.0", "0.1.2001"),
            ("0.1.0", "0.1.0", "0.1.3000"),
            ("10.20.3rc999", "10.20.3", "10.20.32999"),
        ):
            with self.subTest(version=version):
                self._write_plist(short, build)
                self._write_launcher(f"kilin[app]=={version}")
                check_app(self.app, version)
                with self.assertRaisesRegex(ValueError, "missing wheel"):
                    check_app(self.app, version, require_wheel=True)

    def test_stale_numeric_bundle_version_rejected(self):
        self._write_plist("0.1.0", "0.1.1001")
        self._write_launcher("kilin[app]==0.1.0b2")
        with self.assertRaisesRegex(ValueError, "CFBundleVersion"):
            check_app(self.app, "0.1.0b2")
        self._write_plist("0.1.1", "0.1.1002")
        with self.assertRaisesRegex(ValueError, "CFBundleShortVersionString"):
            check_app(self.app, "0.1.0b2")

    def test_stale_pypi_requirement_rejected(self):
        self._write_plist("0.1.0", "0.1.1002")
        self._write_launcher("kilin[app]==0.1.0b1")
        with self.assertRaisesRegex(ValueError, "mismatched PyPI spec"):
            check_app(self.app, "0.1.0b2")

    def test_wheel_name_version_and_checksum(self):
        self._write_plist("0.1.0", "0.1.1002")
        wheel = self._write_wheel("0.1.0b2")
        check_app(self.app, "0.1.0b2", require_wheel=True)
        wheel.write_bytes(wheel.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            check_app(self.app, "0.1.0b2")
        wheel.unlink()
        wheel = self._write_wheel("0.1.0b1")
        with self.assertRaisesRegex(ValueError, "filename version"):
            check_app(self.app, "0.1.0b2")
        wheel.unlink()
        self._write_wheel("0.1.0b2", metadata_version="0.1.0b1")
        with self.assertRaisesRegex(ValueError, "name or version differs"):
            check_app(self.app, "0.1.0b2")

    def test_wheel_selection_and_extra_wheels(self):
        self._write_plist("0.1.0", "0.1.1002")
        wheel = self._write_wheel("0.1.0b2")
        checksum = hashlib.sha256(wheel.read_bytes()).hexdigest()
        self._write_launcher("kilin[app]==0.1.0b2", checksum)
        with self.assertRaisesRegex(ValueError, "does not select"):
            check_app(self.app, "0.1.0b2")
        self._write_wheel("0.1.0b1")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check_app(self.app, "0.1.0b2")

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"),
                         "Shell fixture requires POSIX and Bash")
    def test_shell_checks_mounted_release_and_wheel(self):
        """Reject mounted-image mismatches after local app verification."""

        self._write_plist("0.1.0", "0.1.1002")
        wheel = self._write_wheel("0.1.0b2")
        uv = self.resources / "uv"
        uv.write_bytes(b"fake uv")
        uv.chmod(0o755)
        (self.app.parent / "KíLín.dmg").touch()
        scripts = self.root / "tests/setup"
        scripts.mkdir(parents=True)
        for name in ("check_macos_app.sh", "check_macos_version.py"):
            shutil.copyfile(ROOT / "tests/setup" / name, scripts / name)
        (self.root / "pyproject.toml").write_text(
            '[project]\nversion = "0.1.0b2"\n', encoding="utf-8",
        )
        image = self.root / "image"
        image.mkdir()
        mounted = image / self.app.name
        shutil.copytree(self.app, mounted)
        (image / "Applications").symlink_to("/Applications")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        commands = {
            "file": "printf 'Mach-O arm64\\n'\n",
            "plutil": "exit 0\n",
            "codesign": (
                'printf "%s\\n" "$4" >> "$MOCK_CODESIGN_LOG"\n'
                'if [ ! "$4" -ef "$MOCK_BUILT_APP" ] && '
                '[ "${MOCK_MOUNT_SIGNATURE_FAIL:-0}" = 1 ]; then\n'
                '  echo "invalid mounted signature" >&2; exit 1\n'
                'fi\n'
            ),
            "hdiutil": (
                'case "$1" in\n'
                'attach) while [ "$1" != -mountpoint ]; do shift; done; '
                'cp -R "$MOCK_IMAGE/." "$2/";;\n'
                'detach) rm -rf "$2/KíLín.app" "$2/Applications";;\n'
                'verify) exit 0;;\n'
                '*) exit 1;;\nesac\n'
            ),
        }
        for name, body in commands.items():
            command = bin_dir / name
            command.write_text("#!/bin/sh\n" + body, encoding="utf-8")
            command.chmod(0o755)
        (bin_dir / "python3").symlink_to(sys.executable)
        signature_log = self.root / "codesign.log"
        env = dict(os.environ, MOCK_IMAGE=str(image),
                   MOCK_BUILT_APP=str(self.app),
                   MOCK_CODESIGN_LOG=str(signature_log),
                   PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
        command = ["bash", str(scripts / "check_macos_app.sh"), "--wheel"]

        result = subprocess.run(command, env=env, capture_output=True,
                                text=True, check=False, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        verified = signature_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(verified), 2)
        self.assertEqual(Path(verified[0]).resolve(), self.app.resolve())
        self.assertEqual(Path(verified[1]).name, self.app.name)
        self.assertNotEqual(verified[0], verified[1])

        # All files checked by the previous checker still agree; only the
        # mounted application's signature fails. The mount is cleaned up.
        result = subprocess.run(
            command, env=dict(env, MOCK_MOUNT_SIGNATURE_FAIL="1"),
            capture_output=True, text=True, check=False, timeout=20,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid mounted signature", result.stderr)
        verified = signature_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(verified), 4)
        self.assertFalse(Path(verified[-1]).parent.exists())
        mounted_plist = mounted / self.plist.relative_to(self.app)
        mounted_plist.write_bytes(plistlib.dumps({
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "0.1.1001",
        }))
        result = subprocess.run(command, env=env, capture_output=True,
                                text=True, check=False, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        shutil.copyfile(self.plist, mounted_plist)
        mounted_wheel = mounted / wheel.relative_to(self.app)
        mounted_wheel.write_bytes(b"different wheel")
        result = subprocess.run(command, env=env, capture_output=True,
                                text=True, check=False, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum differs", result.stderr)
        mounted_wheel.unlink()
        result = subprocess.run(command, env=env, capture_output=True,
                                text=True, check=False, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing wheel", result.stderr)
