"""Name sources by the shortest unique ending of each path.

A list of files is easiest to read with plain file names. Only files of the
same name need their folders to be told apart.

Key Features
------------

- **As short as possible**

    A name gets no more folders than it takes to make it unique.

Module Structure
----------------

- ``short_names``

    Return a name for each path.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools._shared.paths import short_names
>>> paths = [Path("code/readme.md"), Path("data/readme.md"), Path("x/a.pdf")]
>>> list(short_names(paths).values())
['code/readme.md', 'data/readme.md', 'a.pdf']

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

__all__ = [
    "short_names",
]


def short_names(paths: Sequence[Path]) -> dict[Path, str]:
    """Name each file by the shortest path ending that is unique.

    Parameters
    ----------
    paths: Sequence[pathlib.Path]
        Files to name.

    Returns
    -------
    dict[pathlib.Path, str]
        For example ``dev_intro/readme.md`` when several ``readme.md``
        files exist, and ``smith2020.pdf`` otherwise.

    """

    files = dict.fromkeys(paths)
    endings = Counter(
        path.parts[-size:]
        for path in files for size in range(1, len(path.parts) + 1)
    )
    names: dict[Path, str] = {}
    for path in files:
        parts = path.parts
        size = 1
        while size < len(parts) and endings[parts[-size:]] > 1:
            size += 1
        names[path] = "/".join(parts[-size:])

    return names
