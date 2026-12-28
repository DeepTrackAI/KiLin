# `paper_overview`

Gives a short summary of one paper in the chat: "Give me a short summary of the
Smith paper", "Summarize another paper". A search would mix the passages of
several papers. This tool first settles which paper is meant, and then reads
only this one.

## How it works

1. The paper is the one that the question names or points back to. Otherwise
   the user chooses from at most four, the likeliest first. Where nobody can be
   asked, or the user cancels, no paper is guessed: the answer names the best
   matches and asks for a file. A bibliography file is never taken for a paper.
2. The model gets the first passages of the paper (title, abstract,
   introduction), then the passages closest to the question, and then the
   others, as far as they fit into `MAX_TOKENS`. They are put back into the
   order of the paper. Permitted
   [linked files](../../../docs/tool_packages.md#roles-and-linked-files) share
   this limit.
3. The model writes the summary in one call. The result lists citations to
   passages that do not exist.

The summary follows the
[instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools).

## Limits

A long paper is summarized from a part of its text, and the answer says so. To
have all of it read, ask to read the whole paper
([`batch_review`](../batch_review/README.md)) or for a report
([`generate_paper_summary`](../generate_paper_summary/README.md)). For the
entries of a bibliography, ask about the bibliography.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `MAX_TOKENS` | 6000 | 1000–20000 | Most estimated tokens that are read of the paper and its linked files together. |
| `TARGET_ROLES` | none | roles | Roles that the paper may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to it may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that are read too; an empty list reads only the paper. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `HEURISTICS.OPENING_PASSAGES` | 2 | 1–100 | First passages of the paper that are read before all others. |
| `MODEL_CALLS.THINKING` | `inherit` | `inherit`, `on`, `off` | Has no effect here: the tool makes no internal call, and the summary follows the chat. |
