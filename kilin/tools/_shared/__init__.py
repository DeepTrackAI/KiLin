"""Private services shared by registered KíLín tools.

An operation that several tools need stands here once: choosing documents,
reading them in parts, checking what the model says, or planning a long run.
These modules are internal services, not executable tools or externally
configurable plugins, and none of them imports a tool.

Key Features
------------

- **Shared operations**

    Reuse common algorithms without importing another executable tool.

- **Private implementation**

    Keep shared infrastructure separate from tool-owned packages.

Module Structure
----------------

- ``choose_document``, ``search_sources``, ``source_access`` and
  ``group_reading``

    The documents that a request is about, with their passages and files.

- ``earlier_turns``

    The passages that an earlier answer listed.

- ``terms``, ``term_filter``, ``mentions`` and ``scan_settings``

    The exact terms of a question, and where the documents mention them.

- ``code_text``

    Code in an answer as it stands in its file.

- ``document_notes``, ``sentences``, ``enough_evidence``,
  ``model_results`` and ``citations``

    Notes and selections of the model, and checks of what it returns.

- ``planning``, ``long_lists``, ``outputs`` and ``paths``

    The plan of a long run and the user's choices, saved files, and short
    names of files.

- ``report_templates``, ``report_selection``, ``report_headlines`` and
  ``report_numbers``

    Templates of reports, and checks of a written report.

- ``references``, ``author_year``, ``latex_text``, ``claims`` and
  ``_rating``

    A paper's reference list and its citations, and whether a paper
    supports a sentence.

Examples
--------
>>> from kilin.tools._shared.planning import PLAN_CHOICE_CONTINUE
>>> PLAN_CHOICE_CONTINUE
'continue'

"""

__all__: list[str] = []
