# Tutorial CSV statistics

This user tool implements Python tool API v1 and is versioned independently
of KíLín (`1.0.0`). It uses only Python's standard library and `kilin.tools`.
The matching project type is `../../project_types/tutorial-research-notes-csv.json`
relative to this package's README.

Place a UTF-8 CSV containing a single column named `value` directly in a
disposable workspace's `outputs/` folder. Ask `summarize csv measurements.csv`
using the actual basename (without quotation marks or trailing punctuation).
Only ASCII letters, digits, underscores, and hyphens are accepted in the
stem (1–64 characters, starting with a letter or digit). A directory or an
absolute path is never accepted. This exercise reads **outputs**, not indexed
sources; no CSV source reader is added to KíLín.

## Settings and result

- `max_rows`: integer 1–10000, default 1000. The matching intent explicitly
  sets 1000; saved workspace tool settings take precedence. No rows are
  silently skipped or truncated. The fixed file-size bound is 1 MiB.
- Values must be finite decimal numbers (optional exponent, magnitude at
  most 1e100). Surrounding whitespace in a numeric field is accepted. Blank
  rows, missing values, multiple columns and incorrect headers are rejected.
- The answer reports count, mean, minimum, maximum and **sample** standard
  deviation (undefined for one value). The summary keeps the unrounded
  floating-point results, the basename and SHA-256 of the bytes analyzed.
  This is computational provenance, not a KíLín source citation.
- A rejected input returns an incomplete diagnostic, with no numerical
  result. The tool does not write files, call models, prompt the user, or
  access the network. Its path checks are best effort, not a security sandbox.

The tool is designed for the fictional tutorial data, not for unreviewed
scientific production analysis. See Tutorial 210 for review, validation,
tests and explicitly authorized installation.
