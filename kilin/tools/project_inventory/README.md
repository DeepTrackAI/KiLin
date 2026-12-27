# `project_inventory`

Answers questions about the files of the project, not about their content: "How
many papers are in this project?", "List the PDFs in papers", "Which files
could not be read?" A search cannot count, and a model would guess from a few
passages. This tool reads the list of selected files and the index, and calls
no model.

## How it works

- The answer has the number of files by type and by folder, and names the
  selected files without searchable text.
- In the list by folder, a file counts for the first folder inside the one that
  the user added, or for the added folder itself. Files that were added one by
  one are at the "(top level)".
- The question can narrow it to types ("PDFs", "markdown", "notebooks", ".py")
  and folders ("in papers"). The files are then listed by name, with their
  number of parts and their size; so are all files when the question asks for a
  list.
- Any folder can be named, with all files below it: "in Data", "the Data
  folder", "Data/raw". If several have the name, the files of all of them are
  listed. The first folders inside an added one are also recognized without
  such words ("list the tutorials"), unless their name means a type of file
  ("notebooks").

## Limits

- It counts files, and the answer says so: a folder of PDFs can hold tutorials
  as well as papers.
- Types and folders are recognized by their words. Other descriptions of files
  ("the long ones", "last year's") are not understood.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `MAX_LISTED` | 200 | 1–2000 | Most files listed by name. The counts include all. |
| `MAX_FOLDERS` | 20 | 1–100 | Most folders listed, the largest first. The others are counted in one line. |
