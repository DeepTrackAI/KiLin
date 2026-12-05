# Word count

Count whitespace-separated words in a UTF-8 Markdown output, using a bounded
read of at most 1 MiB plus one byte. Report the most frequent case-folded
words. This is not a linguistic tokenizer; punctuation remains part of a word.
No model, external source or network service is used. It reads a direct regular
file under `outputs/`, rejects path traversal, symlinks and linked output
folders, and does not modify the file. The checks are not a security sandbox.

`top_words` is an integer from 1 to 50, default 5; the accompanying project
type selects 3. Use a request such as `count words in source_note.md` with an
existing Markdown output of that name, or supply only the basename. A missing,
invalid or oversized output yields a diagnostic with no evidence claim.
The tool is useful in an intent added to a project type that generates reports;
Tutorial 190 demonstrates this with a generated paper summary.
