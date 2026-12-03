"""Verify exact release metadata in a built or mounted macOS app.

The checker is independent of the source package and does not execute the
launcher or the bundled wheel. It accepts a pinned PyPI requirement or a
wheel of the exact source version; release CI explicitly requires a wheel.

"""

from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path
import plistlib
import re
import tomllib
from zipfile import ZipFile


def check_app(app: Path, version: str, require_wheel: bool = False) -> None:
    """Check both bundle versions and the launcher's installation source.

    Parameters
    ----------
    app : pathlib.Path
        Application bundle to inspect.
    version : str
        Canonical release version from the checkout manifest.
    require_wheel : bool, optional
        Reject PyPI-only apps when verifying a bundled-wheel build.

    Raises
    ------
    ValueError
        If release metadata, installation source or wheel identity differs.

    """

    match = re.fullmatch(
        r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
        r"(?:(b|rc)([1-9][0-9]{0,2}))?", version,
    )
    if match is None:
        raise ValueError(f"Unsupported release version: {version!r}")
    major, minor, patch, stage, number = match.groups()
    ordinal = {"b": 1000, "rc": 2000, None: 3000}[stage]
    ordinal += int(number or 0)
    short = f"{major}.{minor}.{patch}"
    build = f"{major}.{minor}.{int(patch) * 10000 + ordinal}"
    contents = app / "Contents"
    with (contents / "Info.plist").open("rb") as stream:
        plist = plistlib.load(stream)
    for key, expected in (
        ("CFBundleShortVersionString", short),
        ("CFBundleVersion", build),
    ):
        if plist.get(key) != expected:
            raise ValueError(
                f"{app}: {key} is {plist.get(key)!r}; expected {expected!r}"
            )

    launcher = (contents / "MacOS/KiLin").read_text(encoding="utf-8")
    values = {}
    for name in ("KILIN_SPEC", "KILIN_WHEEL_SHA"):
        assignments = re.findall(rf'^{name}="([^"\n]*)"$', launcher, re.M)
        if len(assignments) != 1:
            raise ValueError(f"{app}: expected one {name} assignment")
        values[name] = assignments[0]
    spec = values["KILIN_SPEC"]
    checksum = values["KILIN_WHEEL_SHA"]
    wheels = sorted((contents / "Resources").glob("*.whl"))
    if not wheels:
        if require_wheel or spec != f"kilin[app]=={version}" or checksum:
            raise ValueError(f"{app}: missing wheel or mismatched PyPI spec")
        return
    if len(wheels) != 1:
        raise ValueError(f"{app}: expected exactly one bundled wheel")
    wheel = wheels[0]
    if not wheel.name.startswith(f"kilin-{version}-"):
        raise ValueError(f"{app}: bundled wheel filename version differs")
    if spec != f"@RESOURCES@/{wheel.name}[app]":
        raise ValueError(f"{app}: launcher does not select the bundled wheel")
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != digest:
        raise ValueError(f"{app}: bundled wheel checksum differs")
    with ZipFile(wheel) as archive:
        metadata_paths = [
            name for name in archive.namelist()
            if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)
        ]
        if metadata_paths != [f"kilin-{version}.dist-info/METADATA"]:
            raise ValueError(f"{app}: bundled wheel metadata path differs")
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
    if (metadata.get_all("Name") != ["kilin"]
            or metadata.get_all("Version") != [version]):
        raise ValueError(f"{app}: bundled wheel name or version differs")


def main() -> None:
    """Validate one bundle against the release manifest."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("app", type=Path)
    parser.add_argument("--wheel", action="store_true")
    args = parser.parse_args()
    with args.manifest.open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    check_app(args.app, version, require_wheel=args.wheel)


if __name__ == "__main__":
    main()
