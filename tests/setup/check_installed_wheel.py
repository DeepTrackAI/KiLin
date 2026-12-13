"""Verify a wheel installation without importing from the source tree.

Run this file with ``python -I`` in an independent environment after
installing the wheel. It checks packaged resources and CLI discoverability,
without importing optional backends or opening a Qt application. The
resources expected are every data file of the source package beside this
checkout (not a list kept by hand). Installed resources must match the
checkout exactly, and core chat-template inspection must work without
optional backends or Qt.

"""

from __future__ import annotations

from importlib import import_module, metadata, resources
from importlib.resources.abc import Traversable
from pathlib import Path
import subprocess
import sys
import sysconfig
import tomllib


# The source package of this checkout.
SOURCE = Path(__file__).resolve().parents[2] / "kilin"
# Data files of the source package that are documentation for developers,
# not runtime resources.
NOT_SHIPPED = frozenset({"gui/README.md"})


def source_resources() -> list[str]:
    """Return the data files of the source package that must be installed.

    Returns
    -------
    list[str]
        Paths relative to the package, in order: every file that is not
        Python code, a cache or hidden, except ``NOT_SHIPPED``.

    Raises
    ------
    AssertionError
        If the source package is not beside this file.

    """

    if not SOURCE.is_dir():
        raise AssertionError(f"Source package not found: {SOURCE}")
    names = []
    for path in sorted(SOURCE.rglob("*")):
        relative = path.relative_to(SOURCE)
        if (
            path.is_file()
            and path.suffix not in {".py", ".pyc"}
            and "__pycache__" not in relative.parts
            and not any(part.startswith(".") for part in relative.parts)
            and relative.as_posix() not in NOT_SHIPPED
        ):
            names.append(relative.as_posix())
    return names


def _check_resources(package: Traversable) -> None:
    """Require the installed resources to match the checkout exactly.

    Parameters
    ----------
    package : importlib.resources.abc.Traversable
        Root of the installed package's resources.

    Raises
    ------
    AssertionError
        If resources are absent, empty, or differ from the checkout.

    """

    expected = source_resources()
    if not expected:
        raise AssertionError(f"No data files found in {SOURCE}")
    for name in expected:
        resource = package.joinpath(*name.split("/"))
        if not resource.is_file():
            raise AssertionError(f"Missing wheel resource: {name}")
        installed = resource.read_bytes()
        if not installed:
            raise AssertionError(f"Empty wheel resource: {name}")
        if installed != (SOURCE / name).read_bytes():
            raise AssertionError(f"Wheel resource differs from source: {name}")


def _check_core_thinking_switch() -> None:
    """Verify that core template rendering detects both switch outcomes.

    Raises
    ------
    AssertionError
        If template inspection fails or imports an optional runtime.

    """

    from kilin.llm._profiles import thinking_switch

    for template, expected in (
        ("{% if enable_thinking %}think{% else %}answer{% endif %}", True),
        ("answer", False),
    ):
        if thinking_switch(template) is not expected:
            raise AssertionError("Core thinking-switch inspection failed")
    for name in ("PySide6", "mlx", "mlx_lm", "torch", "transformers"):
        if name in sys.modules:
            raise AssertionError(f"Core inspection must not import {name}")


def _check_core_ocr(requirements: list[str]) -> None:
    """Verify standard installation and lazy loading of local recognition.

    Parameters
    ----------
    requirements : list[str]
        Installed KíLín distribution requirements from wheel metadata.

    Raises
    ------
    AssertionError
        If a required OCR package is extra-only, the OCR runtime was loaded
        during core import, or the pinned model resources are incomplete.
    ImportError
        If a required OCR runtime cannot be imported.

    """

    modules = {
        "onnxruntime": "onnxruntime",
        "opencv-python-headless": "cv2",
        "pypdfium2": "pypdfium2",
        "rapidocr": "rapidocr",
    }
    core = [item.lower() for item in requirements if ";" not in item]
    for package, module in modules.items():
        if not any(item.startswith(f"{package}==") for item in core):
            raise AssertionError(f"{package} must be a core dependency")
        if module in sys.modules:
            raise AssertionError(f"Core inspection must not import {module}")
    for module in modules.values():
        import_module(module)

    from kilin.sources.extensions import _pdf_ocr

    if not _pdf_ocr._ocr_available():
        raise AssertionError("Installed OCR resources are incomplete")


def check_installed_package() -> None:
    """Validate the installed distribution and its resource inventory.

    Raises
    ------
    AssertionError
        If imports or packaged resources resolve incorrectly.
    subprocess.CalledProcessError
        If the installed console entry point cannot display help.

    """

    import kilin

    package_file = Path(kilin.__file__).resolve()
    if not package_file.is_relative_to(Path(sys.prefix).resolve()):
        raise AssertionError(
            "KíLín was imported outside the isolated installation: "
            f"{package_file}"
        )
    installed_version = metadata.version("kilin")
    if not installed_version or kilin.__version__ != installed_version:
        raise AssertionError("Public KíLín version differs from metadata")
    with (SOURCE.parent / "pyproject.toml").open("rb") as stream:
        manifest = tomllib.load(stream)["project"]
    authors = ", ".join(author["name"] for author in manifest["authors"])
    if metadata.metadata("kilin")["Author"] != authors:
        raise AssertionError("Installed wheel author metadata differs")
    if installed_version != manifest["version"]:
        raise AssertionError("Installed wheel version differs from source")
    distribution = metadata.distribution("kilin")
    licences = [
        item for item in (distribution.files or ())
        if item.parts[-2:] == ("licenses", "LICENSE")
        and item.parts[0].endswith(".dist-info")
    ]
    if len(licences) != 1:
        raise AssertionError("Wheel must include exactly one Apache LICENSE")
    licence = Path(distribution.locate_file(licences[0]))
    content = licence.read_text(encoding="utf-8")
    if (
        "Apache License" not in content
        or "Version 2.0, January 2004" not in content
        or "END OF TERMS AND CONDITIONS" not in content
    ):
        raise AssertionError("Installed LICENSE is missing or incomplete")

    if "PySide6" in sys.modules:
        raise AssertionError("Core imports must not load PySide6")

    _check_resources(resources.files("kilin"))
    _check_core_thinking_switch()

    scripts = Path(sysconfig.get_path("scripts"))
    script = scripts / ("kilin.exe" if sys.platform == "win32" else "kilin")
    if not script.is_file():
        raise AssertionError("The kilin console script was not installed")
    result = subprocess.run(
        [script, "--help"],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    if "--gui" not in result.stdout:
        raise AssertionError("The CLI help does not expose --gui")

    # pip install "kilin[app]" brings the window and the platform's backend,
    # and kilin-gui opens it (on Windows without a console).
    gui = scripts / (
        "kilin-gui.exe" if sys.platform == "win32" else "kilin-gui"
    )
    if not gui.is_file():
        raise AssertionError("The kilin-gui script was not installed")
    requirements = metadata.requires("kilin") or []
    _check_core_ocr(requirements)
    jinja = [item.lower() for item in requirements
             if item.lower().startswith("jinja2")]
    if jinja != ["jinja2==3.1.6"]:
        raise AssertionError("Jinja2 must be a core wheel dependency")
    app = " ".join(
        item for item in requirements if 'extra == "app"' in item
    )
    for package_name in ("PySide6", "mlx-lm", "torch", "transformers"):
        if package_name not in app:
            raise AssertionError(f"The app extra does not list {package_name}")
    from kilin.gui._paths import gui_install_command

    for backend in ("mlx", "torch"):
        command = gui_install_command(backend)
        if f"kilin[gui,{backend}]" not in command:
            raise AssertionError(
                f"Installed repair advice must target {backend}: {command}"
            )
    print(f"Verified kilin {metadata.version('kilin')} wheel resources")


if __name__ == "__main__":
    check_installed_package()
