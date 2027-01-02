# `assistant_guide`

Answers "What can you do for me?" with one example question for each kind of
request that the project type supports. The examples are about the project's
own files and topics, and ready to send.

## How it works

- The examples are the suggested questions of the project
  (`kilin.question_suggestions`). Which files and words they name is chosen at
  random from the
  [seed of the turn](../../../docs/model_management.md#seeds-of-projects-and-turns):
  each answer shows others, and the same seed shows the same ones again.
- Every answer ends with how to add files (drag them onto **sources** in the
  Workspace panel, or attach them with **+** in the message box) and how to
  remove one.
- A question about files, such as "how to drag files" or "What do you do with my
  papers?", gets only what sources are and these steps, without examples. "How
  can you help me to review a paper?" names a file too, but it asks for the
  examples.
- A project without sources is told how to add files first, and to ask again once
  they are indexed, to see examples about them. Then it gets the fixed suggestions
  of its type. A project with sources but without usable examples gets the fixed
  suggestions too, and is not called empty.

No model writes the answer. When the project has no suggestions that are up to
date, making them can take one request to the router model. A question about
files needs none.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `MAX_LISTED` | 20 | 1–100 | Most examples in an answer, one for each kind of request. |
