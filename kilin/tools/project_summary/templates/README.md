# Whole-project report templates

Add or edit Markdown files in the project directory
`templates/project_summary/`. Name a template by title, filename, or its
qualified path in chat. The report reads the selected project documents;
no source indexing takes place when a template is edited.

## A complete example

```markdown
---
title: Lab Overview
description: Summarize the collection and identify relevant datasets.
max_words: 250
scope: project
---

# Headline (max 90 characters)

A title describing the collection.

**Documents:** {documents}

## Main Themes (80-150 words, all documents)

Describe what the documents collectively establish.

## Datasets (per document, table)

When: The document describes a dataset.
Do: | Dataset | Size | Licence |
```

## Basic format

Use front matter with `title`, `description`, `scope: project`, and
optionally `max_words` (at least 50) or `reference`. Start the title with
`# ` and section headings with `## `. Limits such as `(80-150 words)`,
`(max 100 words)` and `(3-5 items)` are checked. One-line fields use
`**Label:** instruction`.

## Reports on the whole project

A template with `scope: project` in its front matter is a report on all
the eligible logical documents of the project rather than one: KíLín maps
each selected anchor and its permitted members once and writes the report
from the successful excerpts ("write a project overview",
"summarize the whole project", or the template's name). Two are shipped:
`project_overview.md` and `literature_table.md`.

Its sections can be:

- written from all documents, like `## Main Themes (180-260 words)`,
  citing original physical evidence files as `[n]`;
- **per document**: a condition and what to write for each document that
  meets it, listed by KíLín with how many documents match:

  ```markdown
  ## Deep-Learning Models (per document)

  When: the document trains or uses a deep-learning model.
  Do: name the architecture, the training data and the task (max 40 words).
  ```

  With `(per document, table)` and `Do: | Dataset | Size | Licence |`,
  each matching logical group is a table row. The condition and each
  nonmissing cell must be supported by the original text of the files that
  were read. A cell without support says *not confirmed*.
  A supporting file has its own physical citation even when the row names
  the anchor. Unread material is not negative evidence.

A section that must speak of every document, such as an overview of
the collection, says so in its brackets: `## Scope of the Collection
(80-120 words, all documents)`. KíLín then has it rewritten until it
covers every successfully mapped logical group with independent physical
evidence; a shared attachment alone cannot establish this. Leave it out where only some
documents belong, such as agreements between documents.

Project templates use `**Documents:** {documents}` (the number of
documents, written by code) and `{key_documents}` in a section's
instruction (documents chosen from the project, with an item limit), not
`{citation}` and `{references}`. Per-document sections do not count
towards `max_words`.

A report can label groups `G1`, `G2`, etc., while `[n]` always refers to
a physical source. A logical group may have multiple physical members;
shared members appear once in the physical source list. The tool settings
`target_roles`, `evidence_roles`, and `related_evidence` govern membership.
Templates do not change those policies or request extra reads.

## When a template cannot be used

“Which templates do I have?” lists both report namespaces. “Check my
lab_overview template” reports validation problems or the section limits.
If a name is ambiguous, include its full `templates/project_summary/`
path, for example `templates/project_summary/lab notes.md` in backticks
or quotes. Include `.md` in an unquoted path followed by other words.
Templates on individual documents belong in the other report tool's
namespace. Structural validation does not establish factual accuracy.
