"""Keep project conversation memory distinct from research sources.

Saved conversations, the user's feedback on messages and the sentences that
KíLín was asked to remember are authoritative. A rebuildable memory index
gives previous questions and selected answers a separate, bounded retrieval
channel. Neither stored memories nor their provenance identifiers are valid
primary-source evidence or citations.

Key Features
------------

- **Stable feedback identity**

    Completed UUID4 turns retain per-message reactions across branches.

- **Remembered entries**

    Keep sentences word for word, for one chat or for the whole project.

- **Project-local indexing**

    Embed eligible messages incrementally under intent and feedback policy.

- **Separated retrieval**

    Supply memory hits without changing documentary evidence indexes.

Module Structure
----------------

- ``models`` and ``feedback``

    Stable message identity and durable Save/Like/Dislike/Exclude state.

- ``remembered``

    What the user asked KíLín to remember, and the chats that the project
    overview leaves out.

- ``index`` and ``persistence``

    Policy-aware synchronization and checksum-verified derived vectors.

- ``retrieval``

    Independent semantic/lexical ranking, budgets, and provenance rendering.

- ``recall``

    Recognition of questions about an earlier discussion.

- ``inspection``

    Read-only list of the messages for the settings, and their summaries.

Examples
--------
>>> from kilin.conversation_memory.index import memory_fingerprint
>>> len(memory_fingerprint("user", "Earlier question"))
64

"""

__all__: list[str] = []
