"""Provide deterministic source-card and scientific-paper test fixtures.

The fixtures retain explicit chunk provenance, content hashes, card
metadata and precomputed vectors. They exercise the real card contracts
without reading a document or loading an embedding or answering model.

"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from kilin.chunking import Chunk
from kilin.retrievals.source_cards import (
    CARD_STATUS_VALID, CardStatement, SourceCard, SourceCardResult,
    SourceDescriptor,
)
from kilin.retrievals.source_cards.index import (
    IndexedSourceCard, SourceCardVector, card_digest, search_text_digest,
)


HASH = sha256(b"original").hexdigest()


class _ExampleCardKind:
    """Provide a deterministic card kind for index and cache tests."""

    identifier = "example"
    schema_version = 1
    validation_version = 1

    def precheck(self, source):
        return bool(source.chunk_ids)

    def validate(self, card):
        if card.statements[0].field != "finding":
            raise ValueError("Expected the finding field.")


def _fixture(name="a.pdf", *, content="Evidence A"):
    """Create a complete source card with an original provenance chunk."""
    path = Path(name)
    source = SourceDescriptor(path, path.stem, path.suffix, ("c1",))
    chunk = Chunk("c1", path, content, 1, 1, "pdf_page", None, "Page 1")
    card = SourceCard(
        path, "example", 1, 1, HASH, (),
        (CardStatement("finding", content, ("c1",)),),
        model_id="model:a", generation_settings="temp:0",
    )
    record = IndexedSourceCard(
        SourceCardResult(path, "example", CARD_STATUS_VALID, card),
        HASH, 1, 1, "model:a", "temp:0",
    )
    return record, source, chunk


def _vector(record, texts=("search a",), values=((1.0, 0.0),)):
    """Create a card-bound vector group from precomputed embeddings."""
    return SourceCardVector(
        record.result.path, record.result.kind,
        card_digest(record.result.card), search_text_digest(texts), values,
    )


PATH = Path("articles/paper.pdf")
DIGEST = "a" * 64


def _chunks(path=PATH):
    return (
        Chunk("first", path, "A study of optical trapping in cells. ",
              1, 5, "pdf_page", None, "Page 1"),
        Chunk("second", path, "We used fluorescence microscopy for "
              "measurements.", 1, 5, "pdf_page", None, "Page 2"),
        Chunk("third", path, "Results showed improved tracking quality.",
              1, 4, "pdf_page", None, "Page 3"),
        Chunk("fourth", path, "Limitations include small sample size.",
              1, 5, "pdf_page", None, "Page 4"),
    )


def _source(chunks=None, path=PATH):
    passages = _chunks(path) if chunks is None else chunks
    return SourceDescriptor(
        path, "Optical trapping study", path.suffix.lower(),
        tuple(chunk.identifier for chunk in passages),
    )


def _reply(**changes):
    result = {
        "applicable": True,
        "reason": "",
        "title": "Optical trapping study",
        "authors": "A. Researcher and B. Scientist",
        "year": "2026",
        "venue": "Example Journal",
        "identifiers": "doi:10.1234/example",
        "abstract": "Trapping was evaluated [1, 3].",
        "aim": "The authors studied optical trapping [1].",
        "methods": "They used fluorescence microscopy [2].",
        "data": "",
        "findings": "Tracking quality improved [3].",
        "limitations": "Samples were small [4].",
    }
    result.update(changes)
    return json.dumps(result)
