"""Provide the optional KíLín graphical-interface package.

The package initializer has no GUI-startup side effects. The ``app`` module
launches the Qt interface, ``window`` hosts a local web page, and ``engine``
runs model and repository operations in a separate process. Web assets live
in the sibling ``web`` directory. Importing ``kilin.gui`` does not start Qt.

Key Features
------------

- **Separate entry point**

    Keep graphical startup separate from the package-level model and retrieval
    API.

- **Process separation**

    Separate the Qt/web presentation layer from blocking backend operations.

Module Structure
----------------

- ``app``: start the Qt application and its window.
- ``window``: the window, the bridge to the page, and the engine's process.
- ``engine``: run the commands of the page, in the process of the engine.
- ``preferences``: defaults for new projects, and the user's changes to them.
- ``model_settings``: effort levels and search depth of a project.
- ``model_catalog``: the models that KíLín suggests or finds on the computer.
- ``_activation``: the passkey that a new user account enters once.
- ``_paths``: folders of the user, and how to install a backend.
- ``_outline``: outline of a chat and overview of a project, for the page.
- ``_plugin_management``: list, check, install and remove plugins.
- ``_reference_preview``: show the cited passage in its source.
- ``_report_pdf``: write a report as a PDF.
- ``_source_organization``: roles and relations of the sources.

This initializer exports nothing.

Examples
--------
>>> import kilin.gui

Launch the interface explicitly with ``python -m kilin.gui`` in a suitable
environment. This package does not re-export the Qt classes.

"""

__all__ = []
