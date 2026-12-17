"""Exercise the installed-wheel resource and dependency contracts.

Resource failures are tested with independent temporary package trees,
without a packaging backend or a network connection.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch
from urllib.parse import urlparse

from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import canonicalize_name, parse_wheel_filename

from tests.setup import check_installed_wheel as checker


class TestInstalledResources(unittest.TestCase):
    """Detect missing, empty, and stale installed resources."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = root / "source"
        self.installed = root / "installed"
        self.name = "tools/example/defaults.json"
        for package in (self.source, self.installed):
            resource = package / self.name
            resource.parent.mkdir(parents=True)
            resource.write_bytes(b'{"value": 1}\n')
        source = patch.object(checker, "SOURCE", self.source)
        source.start()
        self.addCleanup(source.stop)

    def test_matching_resource(self) -> None:
        checker._check_resources(self.installed)

    def test_missing_resource(self) -> None:
        (self.installed / self.name).unlink()
        with self.assertRaisesRegex(AssertionError, "Missing wheel resource"):
            checker._check_resources(self.installed)

    def test_empty_resource(self) -> None:
        (self.installed / self.name).write_bytes(b"")
        with self.assertRaisesRegex(AssertionError, "Empty wheel resource"):
            checker._check_resources(self.installed)

    def test_stale_resource_with_same_length(self) -> None:
        (self.installed / self.name).write_bytes(b'{"value": 2}\n')
        with self.assertRaisesRegex(AssertionError, "differs from source"):
            checker._check_resources(self.installed)

    def test_no_source_resources(self) -> None:
        (self.source / self.name).unlink()
        with self.assertRaisesRegex(AssertionError, "No data files found"):
            checker._check_resources(self.installed)


class TestDependencyGroups(unittest.TestCase):
    """Keep test-only requirements outside the installed core."""

    def test_test_dependencies_are_separate_from_runtime(self) -> None:
        manifest = Path(__file__).resolve().parents[2] / "pyproject.toml"
        with manifest.open("rb") as stream:
            data = tomllib.load(stream)
        test = data["dependency-groups"]["test"]
        self.assertIn("pytest>=8,<11", test)
        self.assertIn("nbformat", test)
        self.assertIn("tzdata==2026.4; sys_platform == 'win32'", test)
        runtime = data["project"]["dependencies"]
        for name in ("pytest", "nbformat", "tzdata"):
            with self.subTest(dependency=name):
                self.assertFalse(any(
                    item.startswith(name) for item in runtime
                ))


class TestOcrInstallation(unittest.TestCase):
    """Require local PDF recognition in the standard locked installation."""

    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[2]
        self.project = tomllib.loads(
            (root / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        lock = tomllib.loads(
            (root / "uv.lock").read_text(encoding="utf-8")
        )
        self.packages = {item["name"]: item for item in lock["package"]}
        self.ocr = ("onnxruntime", "opencv-python-headless", "pypdfium2",
                    "rapidocr")

    def test_ocr_is_required_by_the_core_and_lock(self) -> None:
        """Prevent a standard sync from dropping the recognition runtime."""
        core = {
            canonicalize_name(req.name): str(req.specifier)
            for req in map(Requirement, self.project["dependencies"])
            if req.marker is None
        }
        root = self.packages["kilin"]
        locked = {dep["name"] for dep in root["dependencies"]
                  if "marker" not in dep}
        metadata = {dep["name"]: dep["specifier"]
                    for dep in root["metadata"]["requires-dist"]
                    if "marker" not in dep}
        self.assertNotIn("ocr", self.project["optional-dependencies"])
        self.assertNotIn("ocr", root["optional-dependencies"])
        for name in self.ocr:
            with self.subTest(package=name):
                self.assertIn(name, core)
                self.assertIn(name, locked)
                self.assertEqual(core[name], metadata[name])
                self.assertEqual(core[name],
                                 "==" + self.packages[name]["version"])

    def test_ocr_has_wheels_for_supported_python312_targets(self) -> None:
        """Detect loss of binary installation on supported platforms.

        Check the OCR dependency closure, including conditional platform
        dependencies, rather than only the four directly pinned packages.
        Wheel tags establish availability, not actual runtime compatibility.

        """
        mac = list(mac_platforms(version=(14, 0), arch="arm64"))
        linux_x64 = [f"manylinux_2_{n}_x86_64" for n in range(5, 29)]
        linux_x64 += ["manylinux2014_x86_64", "manylinux2010_x86_64",
                      "manylinux1_x86_64", "linux_x86_64"]
        linux_arm = [f"manylinux_2_{n}_aarch64" for n in range(17, 29)]
        linux_arm += ["manylinux2014_aarch64", "linux_aarch64"]
        targets = (
            ("darwin", "Darwin", "arm64", "posix", mac),
            ("linux", "Linux", "x86_64", "posix", linux_x64),
            ("linux", "Linux", "aarch64", "posix", linux_arm),
            ("win32", "Windows", "AMD64", "nt", ["win_amd64"]),
        )
        for platform, system, machine, os_name, platforms in targets:
            env = {**default_environment(), "sys_platform": platform,
                   "platform_system": system, "platform_machine": machine,
                   "os_name": os_name, "python_version": "3.12",
                   "python_full_version": "3.12.0", "extra": ""}
            tags = set(cpython_tags((3, 12), abis=["cp312"],
                                    platforms=platforms))
            tags.update(compatible_tags((3, 12), interpreter="cp312",
                                        platforms=platforms))
            pending = deque(self.ocr)
            visited = set()
            while pending:
                name = pending.popleft()
                if name in visited:
                    continue
                visited.add(name)
                package = self.packages[name]
                with self.subTest(platform=platform, machine=machine,
                                  package=name):
                    wheels = (parse_wheel_filename(
                        urlparse(wheel["url"]).path.rsplit("/", 1)[-1]
                    )[3] for wheel in package.get("wheels", ()))
                    self.assertTrue(any(tags & wheel for wheel in wheels),
                                    "OCR must not require a source build")
                for dep in package.get("dependencies", ()):
                    marker = dep.get("marker")
                    if marker is None or Marker(marker).evaluate(env):
                        pending.append(dep["name"])


class TestMacOpenCvBuilds(unittest.TestCase):
    """Keep the two OpenCV distributions on Apple Silicon identical.

    MLX pulls in opencv-python while the core requires the headless build.
    Both install the same cv2 package folder, so different versions would
    overwrite each other's files. Unpinned, opencv-python also resolves to
    releases without macOS 14 wheels and is then compiled from source.

    """

    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[2]
        self.project = tomllib.loads(
            (root / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        lock = tomllib.loads(
            (root / "uv.lock").read_text(encoding="utf-8")
        )
        self.packages = {item["name"]: item for item in lock["package"]}
        self.mac = {**default_environment(), "sys_platform": "darwin",
                    "platform_system": "Darwin", "platform_machine": "arm64",
                    "os_name": "posix", "python_version": "3.12",
                    "python_full_version": "3.12.0", "extra": ""}

    def test_mlx_extras_pin_the_headless_opencv_build(self) -> None:
        headless = next(
            str(req.specifier)
            for req in map(Requirement, self.project["dependencies"])
            if canonicalize_name(req.name) == "opencv-python-headless"
        )
        for extra in ("mlx", "app"):
            with self.subTest(extra=extra):
                pins = [
                    str(req.specifier) for req in map(
                        Requirement,
                        self.project["optional-dependencies"][extra],
                    )
                    if canonicalize_name(req.name) == "opencv-python"
                    and req.marker is not None
                    and req.marker.evaluate(self.mac)
                ]
                self.assertEqual(pins, [headless])

    def test_locked_opencv_builds_match_and_have_macos14_wheels(self) -> None:
        gui = self.packages["opencv-python"]
        headless = self.packages["opencv-python-headless"]
        self.assertEqual(gui["version"], headless["version"])
        platforms = list(mac_platforms(version=(14, 0), arch="arm64"))
        tags = set(cpython_tags((3, 12), abis=["cp312"],
                                platforms=platforms))
        tags.update(compatible_tags((3, 12), interpreter="cp312",
                                    platforms=platforms))
        for package in (gui, headless):
            with self.subTest(package=package["name"]):
                wheels = (parse_wheel_filename(
                    urlparse(wheel["url"]).path.rsplit("/", 1)[-1]
                )[3] for wheel in package.get("wheels", ()))
                self.assertTrue(any(tags & wheel for wheel in wheels))


if __name__ == "__main__":
    unittest.main()
