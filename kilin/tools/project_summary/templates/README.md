# Templates for reports on the whole project

Each Markdown file in this folder (other than this one) is a template for a
report on all documents of the project. To use one, name it in the chat by its
title or file name:

- "write a project overview"
- "make a literature table"
- "fill the lab overview template"

KíLín reads an excerpt of every document, writes each section of the template
from what it read, checks it, and saves the report to `outputs/`. A new or
changed template can be used at the next question; nothing has to be indexed
again. Two templates are shipped: `project_overview.md` and
`literature_table.md`. To make your own, copy one of them, rename it, and edit
it.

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

## The rules

**Front matter** (between the two `---` lines at the top):

- `scope: project`: makes this a report on the whole project. Without it, the
  template is one for a single document and belongs in
  `templates/generate_paper_summary/`.
- `title` and `description`: the name of the template as you will say it, and
  one line on what the report is for.
- `max_words` (optional): the most words for all sections about all documents
  together (at least 50). Entries for each document do not count.
- `reference` (optional): where the format comes from.

**Headline**: a line starting with `# `. With a limit, such as
`(max 90 characters)`, KíLín writes it; without one, the line is printed as the
title.

**Sections about all documents**: a line starting with `## `, and under it what
the section should say. It is written from the notes on all documents, and
cites them as `[n]`. Limits in brackets are checked: `(80-150 words)`,
`(max 100 words)`, `(3-5 items)`. With `all documents` in the brackets, such as
`(80-120 words, all documents)`, the section has to cite every document that
was read. Leave this out where only some documents belong, for example for
agreements between them.

**Sections with an entry for each document**: a condition, and what to write
for each document that meets it. KíLín adds how many documents meet it:

```markdown
## Deep-Learning Models (per document)

When: the document trains or uses a deep-learning model.
Do: name the architecture, the training data and the task (max 40 words).
```

With `(per document, table)` and `Do: | Dataset | Size | Licence |`, each of
these documents is a row of a table. KíLín asks for each value by the name of
its column alone, so let the name say what belongs there: `Samples or data set`
and not `Data`, where results can end up as well. The condition and each value
have to be supported by the text that was read. A value without support says
*not confirmed*. That nothing was found in this text does not mean that the
document does not have it. A template can have at most 26 such sections.

**One-line fields**: `**Label:** instruction` puts a single line in the report.

**Placeholders**:

- `{documents}`: the number of documents, written by code
  (`**Documents:** {documents}`).
- `{key_documents}`: in a section's instruction, its items are chosen from the
  documents of the project. Such a section needs a limit on items, such as
  `(1-3 items)`.

`{citation}` and `{references}` are only for reports on a single document.

## Documents with several files

A document can have files that are linked to it, such as a supplement, if the
settings of the tool permit it (`target_roles`, `evidence_roles`,
`related_evidence`). The report then numbers the documents `G1`, `G2`, ..., and
`[n]` always means a file. A template cannot change which files are read.

## When a template cannot be used

"Which templates do I have?" lists the templates of both kinds. "Check my
lab_overview template" tells what is wrong with it, or its sections and limits.
If a template for a single document has the same name, use the complete path in
backticks or quotes, such as `templates/project_summary/lab notes.md`. A path
without quotes needs its `.md` if words follow.

The model can still get facts wrong: the checks compare words, numbers and
citations with the documents, not whether a statement is right.
