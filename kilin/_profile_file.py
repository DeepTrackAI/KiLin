"""Read and write the ``profile.ini`` of a project.

Several modules keep settings in this file, each one in its own sections.
They all read it as plain text, in which a "%" has no special meaning: a model
can be in a folder such as ``100% local``, and a setting of a tool can be any
text. Sections and options that a module does not know stay as they are.

Key Features
------------
- One way to read the file, also if a project has none yet.
- The file is replaced completely or not at all.

Module Structure
----------------
- ``PROFILE_FILE``: name of the file in the folder of a project.
- ``parse_profile``: the settings in a text, such as that of a new project.
- ``read_profile``: the settings of a project.
- ``profile_text``: settings as the text of the file.
- ``write_profile``: save the settings of a project.

Examples
--------
>>> from kilin._profile_file import parse_profile
>>> profile = parse_profile("[models]")
>>> profile.set("models", "chat_mlx", "/models/100% local")
>>> profile.get("models", "chat_mlx")
'/models/100% local'

"""

from __future__ import annotations

from configparser import ConfigParser
from io import StringIO
from pathlib import Path
from typing import Final

from kilin.atomic_writes import atomic_write_text

__all__ = [
    "PROFILE_FILE",
    "parse_profile",
    "profile_text",
    "read_profile",
    "write_profile",
]

PROFILE_FILE: Final[str] = "profile.ini"


def parse_profile(text: str) -> ConfigParser:
    """Read the settings in a text.

    Parameters
    ----------
    text: str
        Text of a ``profile.ini``.

    Returns
    -------
    configparser.ConfigParser
        Its sections and options, not checked.

    Raises
    ------
    configparser.Error
        If the text is no INI file.

    """

    profile = ConfigParser(interpolation=None)
    profile.read_string(text)
    return profile


def read_profile(root: str | Path) -> ConfigParser:
    """Read the settings of a project.

    Parameters
    ----------
    root: str | pathlib.Path
        Folder of the project.

    Returns
    -------
    configparser.ConfigParser
        Its sections and options, not checked; empty without a file.

    Raises
    ------
    configparser.Error
        If the file is no INI file.
    UnicodeDecodeError
        If the file is no UTF-8 text.

    """

    profile = ConfigParser(interpolation=None)
    profile.read(Path(root) / PROFILE_FILE, encoding="utf-8")
    return profile


def profile_text(profile: ConfigParser) -> str:
    """Return settings as the text of the file.

    Parameters
    ----------
    profile: configparser.ConfigParser
        Sections and options in the order in which they are written.

    Returns
    -------
    str
        Text without the comments of the file that was read.

    """

    stream = StringIO()
    profile.write(stream)
    return stream.getvalue()


def write_profile(root: str | Path, profile: ConfigParser) -> None:
    """Save the settings of a project.

    Parameters
    ----------
    root: str | pathlib.Path
        Folder of the project, which must exist.
    profile: configparser.ConfigParser
        All sections and options of the file.

    Raises
    ------
    OSError
        If the file cannot be written. The old one is then unchanged.

    """

    atomic_write_text(Path(root) / PROFILE_FILE, profile_text(profile))
