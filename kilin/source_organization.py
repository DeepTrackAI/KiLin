"""Declare source roles, relationship types and deterministic discovery rules.

Project types describe a vocabulary, not the role of any actual source file.
The declarations are immutable, contain no executable references, and can be
validated without loading models, tools or project workspaces. The semantic
manifest captures accepted declarations separately from installed project-type
defaults.

Key Features
------------
- Generic directed dependencies and symmetric associations in every type.
- Explicit default role and a closed set of supported discovery detectors.
- Strict validation of declarations and references between their records.

Module Structure
----------------
Classes:
- ``RelationType``: one named relationship and its graph behavior.
- ``DiscoveryRule``: one named deterministic detector declaration.
- ``SourceOrganization``: immutable vocabulary and discovery defaults.

Functions:
- ``parse_source_organization``: validate a JSON-compatible declaration.

Examples
--------
>>> from kilin.source_organization import parse_source_organization
>>> organization = parse_source_organization({
...     "roles": ["document", "supplementary"],
...     "default_role": "document",
... })
>>> organization.default_role
'document'
>>> organization.relation_ids
('attached_to', 'related_to')

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final, Literal, TypeAlias

__all__ = [
    "RelationBehavior", "DiscoveryMode", "RelationType", "DiscoveryRule",
    "SourceOrganization", "DEFAULT_SOURCE_ORGANIZATION",
    "DISCOVERY_DETECTORS", "parse_source_organization",
]

RelationBehavior: TypeAlias = Literal["dependency", "association"]
DiscoveryMode: TypeAlias = Literal["apply", "propose"]
_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_-]{0,31}")
# This registry declares capabilities, not executable import paths. Detection
# itself belongs to the separate source-discovery service.
DISCOVERY_DETECTORS: Final[tuple[str, ...]] = ("latex_bibliography",)


def _identifier(value: object, where: str) -> str:
    """Validate an unmodified role, relation or rule identifier.

    Parameters
    ----------
    value: object
        Candidate identifier.
    where: str
        Diagnostic location.

    Returns
    -------
    str
        Valid identifier; whitespace and case are never normalized.

    Raises
    ------
    ValueError
        If the value is no such identifier.

    """
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{where} must match [a-z][a-z0-9_-]{{0,31}}."
        )
    return value


@dataclass(frozen=True, slots=True)
class RelationType:
    """One named relation with a fixed graph behavior.

    Attributes
    ----------
    id: str
        Relation identifier.
    behavior: RelationBehavior
        ``dependency`` is directed from dependent to parent;
        ``association`` is symmetric and preserves independence.

    """

    id: str
    behavior: RelationBehavior

    def __post_init__(self) -> None:
        """Reject invalid identifiers and unsupported graph behaviors."""
        _identifier(self.id, "Relation ID")
        if self.behavior not in ("dependency", "association"):
            raise ValueError(
                f"Relation {self.id!r} behavior must be dependency or "
                "association."
            )


@dataclass(frozen=True, slots=True)
class DiscoveryRule:
    """One declarative rule for a supported deterministic detector.

    Attributes
    ----------
    id: str
        Unique rule identifier within a vocabulary.
    detector: str
        Name from ``DISCOVERY_DETECTORS``.
    relation: str
        Declared relation the detector may propose or apply.
    mode: DiscoveryMode
        ``apply`` or ``propose``. Omit the rule to disable discovery.

    """

    id: str
    detector: str
    relation: str
    mode: DiscoveryMode

    def __post_init__(self) -> None:
        """Reject unknown detectors, modes and malformed identifiers."""
        _identifier(self.id, "Discovery rule ID")
        _identifier(self.relation, f"Rule {self.id!r} relation")
        if self.detector not in DISCOVERY_DETECTORS:
            raise ValueError(
                f"Rule {self.id!r} has unknown detector {self.detector!r}."
            )
        if self.mode not in ("apply", "propose"):
            raise ValueError(
                f"Rule {self.id!r} mode must be apply or propose."
            )


_GENERIC_RELATIONS: Final[tuple[RelationType, ...]] = (
    RelationType("attached_to", "dependency"),
    RelationType("related_to", "association"),
)


@dataclass(frozen=True, slots=True)
class SourceOrganization:
    """Immutable source-organization defaults of a project type.

    Attributes
    ----------
    roles: tuple[str, ...]
        Unique role identifiers, in declaration order.
    default_role: str
        Declared role for sources without a user assignment.
    relation_types: tuple[RelationType, ...]
        Generic and project-specific relation declarations.
    automatic_rules: tuple[DiscoveryRule, ...]
        Deterministic discovery declarations, not executed here.

    """

    roles: tuple[str, ...]
    default_role: str
    relation_types: tuple[RelationType, ...] = _GENERIC_RELATIONS
    automatic_rules: tuple[DiscoveryRule, ...] = ()

    def __post_init__(self) -> None:
        """Validate vocabulary consistency and detector compatibility."""
        # Require immutable containers even for direct Python construction.
        if type(self.roles) is not tuple or not self.roles:
            raise ValueError("roles must be a nonempty tuple of identifiers.")
        for role in self.roles:
            _identifier(role, "Role ID")
        if len(set(self.roles)) != len(self.roles):
            raise ValueError("Duplicate role IDs in roles.")
        if _identifier(self.default_role, "default_role") not in self.roles:
            raise ValueError("default_role must be declared in roles.")
        if type(self.relation_types) is not tuple or not all(
            type(item) is RelationType for item in self.relation_types
        ):
            raise ValueError("relation_types must be a tuple of RelationType.")
        relations = {item.id: item.behavior for item in self.relation_types}
        if len(relations) != len(self.relation_types):
            raise ValueError("Duplicate IDs in relation_types.")
        for generic in _GENERIC_RELATIONS:
            if relations.get(generic.id) != generic.behavior:
                raise ValueError(
                    f"Relation {generic.id!r} must have behavior "
                    f"{generic.behavior!r}."
                )
        if type(self.automatic_rules) is not tuple or not all(
            type(item) is DiscoveryRule for item in self.automatic_rules
        ):
            raise ValueError("automatic_rules must be a tuple of rules.")
        rule_ids = set()
        detectors = set()
        for rule in self.automatic_rules:
            if rule.id in rule_ids:
                raise ValueError(f"Duplicate discovery rule ID {rule.id!r}.")
            if rule.detector in detectors:
                raise ValueError(
                    f"Duplicate discovery detector {rule.detector!r}."
                )
            rule_ids.add(rule.id)
            detectors.add(rule.detector)
            if rule.relation not in relations:
                raise ValueError(
                    f"Rule {rule.id!r} has undeclared relation "
                    f"{rule.relation!r}."
                )
            # LaTeX bibliography discovery finds directed dependencies,
            # not symmetric associations. Custom relation IDs are allowed.
            if relations[rule.relation] != "dependency":
                raise ValueError(
                    f"Detector {rule.detector!r} requires a dependency "
                    "relation."
                )

    @property
    def relation_ids(self) -> tuple[str, ...]:
        """Return all available relation identifiers in declaration order."""
        return tuple(item.id for item in self.relation_types)


DEFAULT_SOURCE_ORGANIZATION: Final[SourceOrganization] = SourceOrganization(
    ("unassigned",), "unassigned",
)


def _object(value: object, fields: tuple[str, ...], where: str) -> dict:
    """Check a JSON object and reject keys outside its contract.

    Parameters
    ----------
    value: object
        JSON-compatible candidate object.
    fields: tuple[str, ...]
        Allowed field names.
    where: str
        Diagnostic location.

    Returns
    -------
    dict
        Checked object; required fields are checked by the caller.

    Raises
    ------
    ValueError
        If the value is no object or has an unknown field.

    """
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object.")
    for key in value:
        if key not in fields:
            raise ValueError(f"{where} has unknown field {key!r}.")
    return value


def parse_source_organization(
    data: object, *, where: str = "source_organization",
) -> SourceOrganization:
    """Validate a project type's explicit source-organization declaration.

    Parameters
    ----------
    data: object
        JSON object with required ``roles`` and ``default_role``. Optional
        ``relation_types`` maps IDs to behavior objects; generic relations
        are supplied when omitted. Optional ``automatic_rules`` is a list.
    where: str, optional
        Location used in diagnostics. Defaults to ``source_organization``.

    Returns
    -------
    SourceOrganization
        Fully validated, immutable records independent of the input.

    Raises
    ------
    ValueError
        For malformed, duplicate or inconsistent declarations. Duplicate
        JSON object keys must be rejected by the JSON reader before parsing.

    """
    try:
        raw = _object(data, (
            "roles", "default_role", "relation_types", "automatic_rules",
        ), where)
        roles = raw.get("roles")
        if not isinstance(roles, list):
            raise ValueError("roles must be a nonempty list of identifiers.")
        relation_types = raw.get("relation_types", {})
        if not isinstance(relation_types, dict):
            raise ValueError("relation_types must be an object.")
        relations = {item.id: item for item in _GENERIC_RELATIONS}
        for name, value in relation_types.items():
            value = _object(value, ("behavior",), f"relation_types.{name}")
            relations[name] = RelationType(name, value.get("behavior"))
        automatic_rules = raw.get("automatic_rules", [])
        if not isinstance(automatic_rules, list):
            raise ValueError("automatic_rules must be a list.")
        rules = []
        for number, value in enumerate(automatic_rules):
            rule = _object(value, ("id", "detector", "relation", "mode"),
                           f"automatic_rules[{number}]")
            rules.append(DiscoveryRule(
                rule.get("id"), rule.get("detector"), rule.get("relation"),
                rule.get("mode"),
            ))
        return SourceOrganization(
            tuple(roles), raw.get("default_role"), tuple(relations.values()),
            tuple(rules),
        )
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
