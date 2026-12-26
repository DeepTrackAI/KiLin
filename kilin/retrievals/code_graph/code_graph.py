"""Build a source-oriented graph of code entities and relationships.

Structural source units provide entities and containment relationships.
Optional suffix-specific extensions add imports, inheritance, calls, and
other references without executing the source. Names are derived from
repository-relative paths and available symbols. Resolution is heuristic:
external references and ambiguous names need not map to a unique local
entity, and not every runtime dependency is represented.

Key Features
------------

- **Structural entities**

    Collect modules, classes, functions, and nested source-unit symbols.

- **Heuristic relations**

    Combine containment with relationships supplied by supported language
    extensions.

- **Stable ordering**

    Deduplicate records and return a reproducibly sorted graph for fixed input.

- **Distinct names**

    Files that would share a module name, such as ``pkg/utils.py`` and
    ``pkg/utils.js``, are told apart by their file type: ``pkg.utils:py``.

Module Structure
----------------

- ``CodeEntity``

    One named source-code element.

- ``CodeRelation``

    One directed relationship between code entities.

- ``CodeGraph``

    Entities and deterministic code relationships.

- ``build_code_graph``

    Build a code graph without relying on directory roles.

- ``module_names``

    The names a file's module can have in a graph.

- ``plain_name``

    An entity's name without its module's qualifier, for matching words.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".py"])
>>> files = kilin.read_repository_files(report)
>>> units = kilin.extract_source_units(files)
>>> graph = kilin.build_code_graph(files, units)

"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import re

from kilin.sources import source_kinds as kinds
from kilin.sources.sources import SourceFile, SourceUnit

__all__ = [
    "CodeEntity",
    "CodeRelation",
    "CodeGraph",
    "build_code_graph",
    "module_names",
    "plain_name",
]

_EXTENSION_PACKAGE = "kilin.retrievals.code_graph.extensions"
# File types written in the same language share their names: a notebook's
# functions are Python functions.
_SAME_LANGUAGE = {".ipynb": ".py"}


class _ReachableNames(dict[str, set[str]]):
    """Names one file can call, keyed by their last part.

    The mapping holds the names of the file's own language and of languages
    it calls by plain name. ``prefixed`` holds, for each prefix the language
    writes before a call into another one (MATLAB's ``py``), the names of
    that language. Prefixed target identities are qualified before a
    relation loses the prefix; literal file references keep their paths.
    Unresolved spellings cannot masquerade as final entity identities.

    """

    __slots__ = (
        "prefixed", "prefixed_targets", "plain_targets", "file_targets",
        "caller_module", "entity_names",
    )

    def __init__(self) -> None:
        """Start with no names and no other languages.

        """

        super().__init__()
        self.prefixed: dict[str, dict[str, set[str]]] = {}
        self.prefixed_targets: dict[str, dict[str, set[str]]] = {}
        self.plain_targets: dict[str, set[str]] = {}
        self.file_targets: dict[str, str] = {}
        self.caller_module = ""
        self.entity_names: frozenset[str] = frozenset()


def _language(path: Path) -> str:
    """Return the file type that stands for a file's language.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source path.

    Returns
    -------
    str
        Lowercase suffix, with notebooks counted as Python.

    """

    suffix = path.suffix.lower()
    return _SAME_LANGUAGE.get(suffix, suffix)


def _reachable_names(
    known: dict[str, dict[str, set[str]]],
    language: str,
    calls_into: dict[str, str],
    *,
    qualified_targets: dict[str, dict[str, set[str]]],
    file_targets: dict[str, str],
    caller: Path,
    entity_names: frozenset[str],
) -> _ReachableNames:
    """Return the names a file of one language can call.

    Parameters
    ----------
    known: dict[str, dict[str, set[str]]]
        Known names of each language.
    language: str
        File type of the calling file's language.
    calls_into: dict[str, str]
        The extension's ``CALLS_INTO``: for each prefix written before a
        call into another language, that language's file type; an empty
        prefix means plain calls.
    qualified_targets: dict[str, dict[str, set[str]]]
        Per-language final identities of names in colliding files, keyed
        by plain name.
    file_targets: dict[str, str]
        Exact source paths mapped to final module names.
    caller: pathlib.Path
        File producing the relations, for lexical local-call resolution.
    entity_names: frozenset[str]
        Final graph entity names, to keep unresolved references distinct.

    Returns
    -------
    _ReachableNames
        Copies of the names, so resolving never changes ``known``.

    """

    names = _ReachableNames()
    names.file_targets = file_targets
    names.entity_names = entity_names
    names.caller_module = file_targets[caller.as_posix()]
    plain = [language] + [
        other for prefix, other in calls_into.items() if not prefix
    ]
    for other in plain:
        for short_name, qualified in known.get(other, {}).items():
            names.setdefault(short_name, set()).update(qualified)
        for name, targets in qualified_targets.get(other, {}).items():
            names.plain_targets.setdefault(name, set()).update(targets)
    for prefix, other in calls_into.items():
        if prefix:
            names.prefixed[prefix] = known.get(other, {})
            names.prefixed_targets[prefix] = qualified_targets.get(other, {})
    return names


@dataclass(frozen=True, slots=True)
class CodeEntity:
    """One named source-code element.

    Parameters
    ----------
    name: str
        Stable qualified name.
    kind: str
        Source-unit kind.
    path: pathlib.Path
        File containing the entity.

    Attributes
    ----------
    name: str
        Stable qualified name.
    kind: str
        Source-unit kind.
    path: pathlib.Path
        File containing the entity.

    """

    name: str
    kind: str
    path: Path


@dataclass(frozen=True, slots=True)
class CodeRelation:
    """One directed relationship between code entities.

    Parameters
    ----------
    source: str
        Qualified source entity.
    relation: str
        Relationship type.
    target: str
        Qualified or external target entity.

    Attributes
    ----------
    source: str
        Qualified source entity.
    relation: str
        Relationship type.
    target: str
        Qualified or external target entity.

    """

    source: str
    relation: str
    target: str


@dataclass(frozen=True, slots=True)
class CodeGraph:
    """Entities and deterministic code relationships.

    Parameters
    ----------
    entities: tuple[CodeEntity, ...]
        Named elements found in source units.
    relations: tuple[CodeRelation, ...]
        Structural and language-specific relationships.

    Attributes
    ----------
    entities: tuple[CodeEntity, ...]
        Named elements found in source units.
    relations: tuple[CodeRelation, ...]
        Structural and language-specific relationships.

    """

    entities: tuple[CodeEntity, ...]
    relations: tuple[CodeRelation, ...]


def build_code_graph(
    files: list[SourceFile],
    units: list[SourceUnit],
) -> CodeGraph:
    """Build a code graph without relying on directory roles.

    Parameters
    ----------
    files: list[SourceFile]
        Source files already converted to text.
    units: list[SourceUnit]
        Natural units extracted from those files.

    Returns
    -------
    CodeGraph
        Stable entities and relationships.

    Raises
    ------
    ValueError
        If the source-file or source-unit input is empty.
    RuntimeError
        If a language hook returns an invalid relation collection.

    Notes
    -----
    Language hooks inspect text without executing it. Missing hooks leave
    structural entities/containment only. Relations may target external or
    unresolved names not represented by graph.entities. Fixed inputs produce
    sorted deduplicated records; this is not a complete runtime call graph.
    Entities are ordered by name, kind, and path.

    Files whose module names would be the same, such as ``pkg/utils.py``
    and ``pkg/utils.js``, get their file type after a colon
    (``pkg.utils:py``, ``pkg.utils:js.helper``), so that their entities
    and relations stay apart. Every other name is unchanged. Language hooks
    still match plain names. Explicit cross-language references and
    literal file imports preserve their target identities during
    extraction; other relations are qualified within the caller's plain
    language scope. Ambiguous targets are not assigned to a file.

    A plain call is matched only to names of the caller's own language. A
    language hook that calls into another language declares it in
    ``CALLS_INTO``, a mapping from the prefix it writes before such a call
    to that language's file type: MATLAB's ``{"py": ".py"}`` links
    ``py.helpers.smooth(x)`` to the Python function ``helpers.smooth``, and
    HTML's ``{"": ".js"}`` lets plain handler calls reach JavaScript.

    """

    if not files or not units:
        raise ValueError("Source files and source units are required.")

    entities: set[CodeEntity] = set()
    # Relations are kept per file, to qualify colliding names afterwards.
    relations_of: dict[Path, set[CodeRelation]] = {}
    # Names are kept per language, so a call in one language is never
    # matched to a same-named function in another by accident.
    known: dict[str, dict[str, set[str]]] = {}

    for source_file in files:
        module = _module_name(source_file.path)
        entities.add(CodeEntity(module, "source_file", source_file.path))
        _remember_name(
            known.setdefault(_language(source_file.path), {}), module
        )

    for unit in units:
        _add_unit(
            unit,
            _module_name(unit.path),
            entities,
            relations_of.setdefault(unit.path, set()),
            known.setdefault(_language(unit.path), {}),
        )

    extensions: dict[Path, object] = {}
    for source_file in files:
        suffix = source_file.path.suffix.lower().lstrip(".")
        if not suffix:
            continue
        module_name = f"{_EXTENSION_PACKAGE}.code_graph_{suffix}"
        try:
            extension = import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name == module_name:
                continue
            raise
        extensions[source_file.path] = extension

        extract_constants = getattr(
            extension, "extract_module_constants", None
        )
        if extract_constants is not None:
            names = known.setdefault(_language(source_file.path), {})
            for short_name, module in extract_constants(source_file).items():
                names.setdefault(short_name, set()).add(module)

    # Compute identities once. A spelling shared by a Python file and a
    # notebook must still describe two distinct prefixed targets.
    modules = _qualified_modules(files)
    qualified_targets: dict[str, dict[str, set[str]]] = {}
    colliding_names = {
        entity.name for entity in entities if entity.path in modules
    }
    for entity in entities:
        if entity.name in colliding_names:
            targets = qualified_targets.setdefault(
                _language(entity.path), {}
            )
            targets.setdefault(entity.name, set()).add(
                _qualified_name(entity.name, entity.path, modules)
            )
    file_targets = {
        file.path.as_posix(): modules.get(file.path, _module_name(file.path))
        for file in files
    }
    entity_names = frozenset(
        _qualified_name(entity.name, entity.path, modules)
        for entity in entities
    )

    for source_file in files:
        extension = extensions.get(source_file.path)
        if extension is None:
            continue
        suffix = source_file.path.suffix.lower().lstrip(".")

        reachable = _reachable_names(
            known,
            _language(source_file.path),
            getattr(extension, "CALLS_INTO", {}),
            qualified_targets=qualified_targets,
            file_targets=file_targets, caller=source_file.path,
            entity_names=entity_names,
        )
        extracted = extension.extract_code_relations(source_file, reachable)
        if not isinstance(extracted, set) or any(
            not isinstance(item, CodeRelation) for item in extracted
        ):
            raise RuntimeError(f"Invalid code-graph extension: {suffix}.")
        relations_of.setdefault(source_file.path, set()).update(extracted)

    entities, relations = _distinct_names(
        entities, relations_of, extensions, modules,
    )
    # All identity fields participate in sorting to keep graph fingerprints
    # reproducible.
    return CodeGraph(
        tuple(
            sorted(
                entities,
                key=lambda item: (
                    item.name,
                    item.kind,
                    item.path.as_posix(),
                ),
            )
        ),
        tuple(
            sorted(
                relations,
                key=lambda item: (
                    item.source,
                    item.relation,
                    item.target,
                ),
            )
        ),
    )


def module_names(path: Path) -> tuple[str, str, str]:
    """Return the names a file's module can have in a code graph.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source-file path.

    Returns
    -------
    tuple[str, str, str]
        The plain name (``pkg.utils``), used unless another file would
        share it; the name qualified by the file type (``pkg.utils:py``),
        used when that tells the files apart; and the name qualified by
        the whole path (``pkg.utils:pkg/utils.py``), used otherwise, as for
        ``a.b.py`` and ``a/b.py``.

    """

    plain = _module_name(path)
    return (
        plain,
        f"{plain}:{path.suffix.lstrip('.')}",
        f"{plain}:{path.as_posix()}",
    )


def plain_name(entity: CodeEntity) -> str:
    """Return an entity's name without its module's qualifier.

    Parameters
    ----------
    entity: CodeEntity
        Graph entity, possibly of a file whose module name collides.

    Returns
    -------
    str
        The name with a qualified module (``pkg.utils:py.helper``) written
        as the plain module (``pkg.utils.helper``), for matching question
        words; other names unchanged. Graph identity uses the full name.

    """

    plain, *qualified = module_names(entity.path)
    for module in qualified:
        if entity.name == module or entity.name.startswith(f"{module}."):
            return plain + entity.name[len(module):]
    return entity.name


def _dotted_r_symbol(entity: CodeEntity) -> str | None:
    """Return the name of an R function if a period is part of it.

    Parameters
    ----------
    entity: CodeEntity
        Graph entity.

    Returns
    -------
    str | None
        The whole name without its module (``read.data``). None for other
        entities, whose last period stands before the name.

    """

    name, module = plain_name(entity), f"{_module_name(entity.path)}."
    if entity.kind != kinds.R_FUNCTION or not name.startswith(module):
        return None
    symbol = name.removeprefix(module)
    return symbol if "." in symbol else None


def _names_dotted_symbol(text: str, entity: CodeEntity) -> bool:
    """Return whether a text names an R function with a period in its name.

    Parameters
    ----------
    text: str
        Case-folded text of a question.
    entity: CodeEntity
        Graph entity.

    Returns
    -------
    bool
        Whether the text has the whole name, alone or after its module.
        False for entities without a period in their name.

    """

    symbol = _dotted_r_symbol(entity)
    if symbol is None:
        return False
    names = (symbol.casefold(), plain_name(entity).casefold())
    return any(
        name in text and re.search(
            rf"(?<![A-Za-z0-9_.]){re.escape(name)}(?![A-Za-z0-9_.])", text,
        ) is not None
        for name in names
    )


def _qualified_modules(files: list[SourceFile]) -> dict[Path, str]:
    """Determine the stable module identities for colliding files.

    Parameters
    ----------
    files: list[SourceFile]
        Source files of the graph.

    Returns
    -------
    dict[pathlib.Path, str]
        Qualified module name for each file sharing a plain module name.

    """

    paths: dict[str, list[Path]] = {}
    for source_file in files:
        paths.setdefault(_module_name(source_file.path), []).append(
            source_file.path
        )
    # Each colliding file's module name: its file type when that tells the
    # files apart, otherwise its whole path.
    modules: dict[Path, str] = {}
    for shared in paths.values():
        if len(shared) < 2:
            continue
        typed = len({path.suffix for path in shared}) == len(shared)
        for path in shared:
            modules[path] = module_names(path)[1 if typed else 2]
    return modules


def _qualified_name(
    name: str, path: Path, modules: dict[Path, str],
) -> str:
    """Replace the module prefix without changing the symbol spelling.

    Parameters
    ----------
    name: str
        Plain name defined by the file.
    path: pathlib.Path
        Physical repository-relative file.
    modules: dict[pathlib.Path, str]
        Qualified identities for colliding files.

    Returns
    -------
    str
        Qualified name, or the original name if it is outside the module
        or the file does not collide.

    """

    module = modules.get(path)
    if module is None:
        return name
    plain = _module_name(path)
    if name != plain and not name.startswith(f"{plain}."):
        return name
    return module + name[len(plain):]


def _distinct_names(
    entities: set[CodeEntity],
    relations_of: dict[Path, set[CodeRelation]],
    extensions: dict[Path, object],
    modules: dict[Path, str],
) -> tuple[set[CodeEntity], set[CodeRelation]]:
    """Qualify the names of files that would share a module name.

    Parameters
    ----------
    entities: set[CodeEntity]
        Entities with plain names.
    relations_of: dict[pathlib.Path, set[CodeRelation]]
        Relations with plain sources, by the file that produced them. The
        targets of calls and inheritance have their final names already.
    extensions: dict[pathlib.Path, object]
        Language hook of each file that has one.
    modules: dict[pathlib.Path, str]
        Qualified module names of the colliding files.

    Returns
    -------
    tuple[set[CodeEntity], set[CodeRelation]]
        Entities and relations, with the names of colliding files (what
        they define and the sources of their relations) qualified, and
        every other name unchanged.

    """

    relations: set[CodeRelation] = set().union(*relations_of.values())
    if not modules:
        return entities, relations

    defined: dict[Path, set[str]] = {path: set() for path in modules}
    for entity in entities:
        if entity.path in defined:
            defined[entity.path].add(entity.name)

    def target(relation: CodeRelation, path: Path) -> str:
        """Qualify the target of a relation unless it is final already.

        Parameters
        ----------
        relation: CodeRelation
            Relation whose target needs qualification.
        path: pathlib.Path
            File producing the relation.

        Returns
        -------
        str
            Qualified target or its unresolved spelling.

        """

        name = relation.target
        if relation.relation in {"calls", "inherits"}:
            return name
        if relation.relation == "contains":
            return _qualified_name(name, path, modules)
        # What is imported or referenced can be in any file that the
        # language reaches.
        calls_into = getattr(extensions.get(path), "CALLS_INTO", {})
        reachable = {_language(path)} | {
            other for prefix, other in calls_into.items() if not prefix
        }
        owners = [
            other for other, names in defined.items()
            if name in names and _language(other) in reachable
        ]
        return _qualified_name(name, owners[0], modules) if (
            len(owners) == 1
        ) else name

    renamed = {
        CodeEntity(
            _qualified_name(entity.name, entity.path, modules),
            entity.kind,
            entity.path,
        )
        for entity in entities
    }
    relations = {
        CodeRelation(
            # A source is code of the file that produced the relation, even
            # a nested function no entity records.
            _qualified_name(relation.source, path, modules),
            relation.relation,
            target(relation, path),
        )
        for path, produced in relations_of.items()
        for relation in produced
    }
    return renamed, relations


def _add_unit(
    unit: SourceUnit,
    parent: str,
    entities: set[CodeEntity],
    relations: set[CodeRelation],
    known: dict[str, set[str]],
) -> None:
    """Add one natural unit and its children.

    Parameters
    ----------
    unit: SourceUnit
        Source unit whose symbol and children are incorporated into the graph.
    parent: str
        Qualified containing module or entity name.
    entities: set[CodeEntity]
        Mutable set accumulating deduplicated CodeEntity records.
    relations: set[CodeRelation]
        Mutable set accumulating deduplicated CodeRelation records.
    known: dict[str, set[str]]
        Mapping from recognized names to candidate qualified entity names.

    """

    name = _unit_name(unit, parent)
    entities.add(CodeEntity(name, unit.kind, unit.path))
    _remember_name(known, name)
    if name != parent:
        relations.add(CodeRelation(parent, "contains", name))

    for child in unit.children:
        _add_unit(child, name, entities, relations, known)


def _unit_name(unit: SourceUnit, parent: str) -> str:
    """Return a qualified name for one source unit.

    Parameters
    ----------
    unit: SourceUnit
        Source unit whose symbol and children are incorporated into the graph.
    parent: str
        Qualified containing module or entity name.

    Returns
    -------
    str
        A qualified name for one source unit.

    """

    if unit.symbol is None:
        return parent
    if unit.kind in kinds.CONTEXT_KINDS or unit.kind.endswith("_block"):
        return parent
    if unit.kind == kinds.R_FUNCTION:
        # A period is an ordinary part of the name of an R function, so
        # ``summary.lm`` in the file ``summary.R`` belongs to no class.
        return f"{parent}.{unit.symbol}"
    if unit.kind in kinds.CLASS_KINDS and (unit.symbol == parent):
        return f"{parent}.{unit.symbol}"
    if unit.symbol == parent or unit.symbol.startswith(f"{parent}."):
        return unit.symbol
    if unit.symbol.startswith(f"{parent.split('.')[-1]}."):
        prefix = parent.rsplit(".", 1)[0]
        return f"{prefix}.{unit.symbol}"
    return f"{parent}.{unit.symbol}"


def _module_name(path: Path) -> str:
    """Return a module name from a relative file path.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source-file path.

    Returns
    -------
    str
        A module name from a relative file path.

    Notes
    -----
    The final suffix is removed and remaining path components are joined with
    periods. Package __init__ filenames are not collapsed to their parent
    package here.

    """

    return ".".join(path.with_suffix("").parts)


def _file_reference(path: Path, known: _ReachableNames) -> str:
    """Resolve a literal file reference against the exact selected path.

    Parameters
    ----------
    path: pathlib.Path
        Normalized repository-relative path written in the source.
    known: _ReachableNames
        Names that the file can call, with the selected files.

    Returns
    -------
    str
        The final module name, or the literal path when it is not selected.

    """

    spelling = path.as_posix()
    if spelling in known.file_targets:
        return known.file_targets[spelling]
    return _unresolved_reference(spelling, known)


def _remember_name(known: dict[str, set[str]], name: str) -> None:
    """Record a qualified name by its final component.

    Parameters
    ----------
    known: dict[str, set[str]]
        Mapping from recognized names to candidate qualified entity names.
    name: str
        Name to register or resolve using the known-entity map.

    """

    known.setdefault(name.split(".")[-1], set()).add(name)


def _unresolved_reference(name: str, known: _ReachableNames) -> str:
    """Keep an unresolved spelling from becoming an accidental edge.

    Parameters
    ----------
    name: str
        Original reference with no uniquely resolved physical target.
    known: _ReachableNames
        Names that the file can call, with the final entity names.

    Returns
    -------
    str
        The original spelling unless it is also a graph entity identity;
        in that case, an explicit unresolved label distinct from entities.

    """

    while name in known.entity_names:
        name = f"unresolved:{name}"
    return name


def _candidates(name: str, known: dict[str, set[str]]) -> set[str]:
    """Return the known names that end like a reference.

    Parameters
    ----------
    name: str
        Reference as it is written.
    known: dict[str, set[str]]
        Qualified names of one language, by their last part.

    Returns
    -------
    set[str]
        Names with the same last part. A file named after the function that
        it defines (MATLAB's helper.m) is left out, since a call means the
        function.

    """

    leaf = name.rsplit(".", 1)[-1]
    names = known.get(leaf, set())
    return {found for found in names if f"{found}.{leaf}" not in names}


def _prefixed_target(
    prefix: str, name: str, known: _ReachableNames,
) -> str | None:
    """Return the entity of another language that a call means.

    Parameters
    ----------
    prefix: str
        What the caller's language writes before such a call (``py``).
    name: str
        Rest of the call.
    known: _ReachableNames
        Names that the file can call.

    Returns
    -------
    str | None
        Final name of the entity, or None unless there is exactly one. A
        name with a module must be the end of the entity's name: the same
        function in an unrelated module is not enough.

    """

    found = {
        candidate for candidate in _candidates(name, known.prefixed[prefix])
        if candidate == name or candidate.endswith(f".{name}")
    }
    if "." not in name and len(found) > 1:
        # A file of this name at the top is not what is called.
        found.discard(name)
    if len(found) != 1:
        return None
    resolved, = found
    targets = known.prefixed_targets[prefix].get(resolved, {resolved})
    return next(iter(targets)) if len(targets) == 1 else None


def _plain_target(
    reference: str, candidate: str, known: _ReachableNames,
    scope: str | None, module: str | None,
) -> str:
    """Preserve the physical identity of a resolved plain-language name.

    Parameters
    ----------
    reference: str
        Original reference before plain-name lookup.
    candidate: str
        Name selected by the spelling resolver.
    known: _ReachableNames
        Names that the file can call, with their final names.
    scope: str | None
        Enclosing lexical scope of the reference.
    module: str | None
        Plain module of the caller.

    Returns
    -------
    str
        Unique final name, a lexical local target, or the original
        reference when multiple physical owners remain possible.

    """

    targets = known.plain_targets.get(candidate)
    if targets is None:
        return candidate
    if len(targets) == 1:
        return next(iter(targets))
    # A direct lexical call can resolve to its own file; an explicitly
    # dotted module reference cannot select a physical file by spelling.
    if module and scope:
        parent = candidate.rsplit(".", 1)[0]
        local = (
            "." not in reference and parent == module
            or reference.startswith(("self.", "cls."))
            and parent.startswith(f"{module}.")
            and scope.startswith(f"{parent}.")
        )
        if local and candidate.startswith(f"{module}."):
            qualified = known.caller_module + candidate[len(module):]
            if qualified in targets:
                return qualified
    return _unresolved_reference(reference, known)


def _resolve_name(
    name: str,
    known: _ReachableNames,
    scope: str | None = None,
    module: str | None = None,
) -> str:
    """Resolve a referenced name to one known entity when it is clear.

    Parameters
    ----------
    name: str
        Name to register or resolve using the known-entity map.
    known: _ReachableNames
        Names that the file can call.
    scope: str | None, optional
        Qualified name of the entity containing the reference, such as
        ``pkg.module.Class.method``. Defaults to ``None`` (no scope rule).
    module: str | None, optional
        Qualified name of the module containing the reference. Defaults to
        ``None`` (no scope rule).

    Returns
    -------
    str
    A unique known qualified name when resolvable, otherwise the reference
    string (explicitly labeled if it would name an unrelated entity).

    Notes
    -----
    A reference that starts with a prefix the language uses to call another
    one (``py.helpers.smooth`` in MATLAB) is resolved among that language's
    names only. A qualified cross-language reference must match its whole
    name or a unique qualified suffix; a same-leaf fallback is not enough.
    Otherwise candidates share the reference's last component,
    and a file named after its function counts as that function. One
    candidate is taken. Otherwise, in order:

    1. a dotted reference (``sources_py.extract_source_units``) takes the
       only candidate that is it or ends with it;
    2. with ``scope`` and ``module``, as Python looks names up: a plain
       name (``_candidate``) takes the only candidate defined at the top
       level of the same module, and a ``self.``/``cls.`` attribute the
       candidate defined in the innermost class enclosing the reference;
    3. the only candidate that differs from the reference itself.

    Anything still ambiguous is kept unresolved rather than guessed with
    runtime import or dispatch semantics.

    """

    first, _, rest = name.partition(".")
    if rest and first in known.prefixed:
        return (_prefixed_target(first, rest, known)
                or _unresolved_reference(name, known))

    candidates = _candidates(name, known)
    if len(candidates) == 1:
        return _plain_target(
            name, next(iter(candidates)), known, scope, module,
        )

    parts = name.split(".")
    if len(parts) > 1 and parts[0] not in {"self", "cls"}:
        suffixed = {
            candidate
            for candidate in candidates
            if candidate == name or candidate.endswith(f".{name}")
        }
        if len(suffixed) == 1:
            return _plain_target(
                name, next(iter(suffixed)), known, scope, module,
            )

    if scope and module:
        parents = {
            candidate: candidate.rsplit(".", 1)[0]
            for candidate in candidates
            if "." in candidate
        }
        if len(parts) == 1:
            # Class attributes are not visible to plain names in methods.
            top_level = [
                candidate
                for candidate, parent in parents.items()
                if parent == module
            ]
            if len(top_level) == 1:
                return _plain_target(
                    name, top_level[0], known, scope, module,
                )
        elif len(parts) == 2 and parts[0] in {"self", "cls"}:
            members = [
                candidate
                for candidate, parent in parents.items()
                if parent.startswith(f"{module}.")
                and scope.startswith(f"{parent}.")
            ]
            if members:
                depth = max(candidate.count(".") for candidate in members)
                innermost = [c for c in members if c.count(".") == depth]
                if len(innermost) == 1:
                    return _plain_target(
                        name, innermost[0], known, scope, module,
                    )

    nested = {candidate for candidate in candidates if candidate != name}
    if len(nested) == 1:
        return _plain_target(
            name, next(iter(nested)), known, scope, module,
        )
    return _unresolved_reference(name, known)
