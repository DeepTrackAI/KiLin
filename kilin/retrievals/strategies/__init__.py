"""Hold the retrieval strategies, each with its results.

Lexical retrieval uses TF-IDF weights, semantic retrieval uses embedding
cosine similarity, code retrieval follows recognized entity relationships,
and hybrid retrieval combines these rankings through reciprocal ranks.
Source-first retrieval fuses source positions before selecting evidence.
Each strategy has its own score semantics.

Key Features
------------

- **Independent strategies**

    Keep text, vector, and symbolic matching independently callable.

- **Rank fusion**

    Combine channel rankings without treating their raw scores as
    interchangeable.

Module Structure
----------------

- ``retrieval_lexical``

    Index and search of the words of the passages.

- ``retrieval_semantic``

    Index and search of the vectors of the passages.

- ``retrieval_code``

    Search from code that the question names, along the code graph.

- ``retrieval_hybrid``

    One ranking of passages from the others.

- ``retrieval_sources``

    Ranking of documents, and the choice of their passages.

Examples
--------
>>> import kilin
>>> terms = kilin.lexical_terms("read_repository_files")

"""

__all__: list[str] = []
