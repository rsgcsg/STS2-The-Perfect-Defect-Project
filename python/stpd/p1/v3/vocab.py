"""Explicit append-only definition and field registry for ``stpd/p1-v3-wire-1``.

IDs are *semantic identities*, never transport aliases.  ``0`` is reserved for
``UNKNOWN`` in every namespace; an unknown definition therefore keeps both an
explicit ``def_known == 0`` flag and its text/structured fields.  Distinct
definitions are never aliased through a hash collision: the registry is an
ordered list and appending is the only mutation.

The registry also owns the variable-length extension field ids used by
:mod:`stpd.p1.v3.schema`.  A field path is registered once and then stable
forever; unregistered future fields still encode with ``field_id == 0`` plus
their path text, so a new public field is never silently dropped.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

VOCAB_SCHEMA = "stpd/p1-v3-vocab-1"
MAX_ID = 0xFFFF
UNKNOWN = 0

# Namespaces are explicit so a card cannot collide with a relic or an action.
NAMESPACES: tuple[str, ...] = (
    "card",
    "relic",
    "potion",
    "enemy",
    "event",
    "orb",
    "companion",
    "option",
    "node",
    "status",
    "intent",
    "keyword",
    "enchant",
    "action",
    "character",
    "field",
)
DEFINITION_NAMESPACES = NAMESPACES[:-1]


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _text(value: object, what: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string or null")
    return value


class Definition:
    """One registered definition: stable id plus optional offline static text."""

    __slots__ = ("id", "name", "description")

    def __init__(self, identifier: str, name: str | None = None,
                 description: str | None = None) -> None:
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("definition id must be a non-empty string")
        self.id = identifier
        self.name = _text(name, "definition name")
        self.description = _text(description, "definition description")

    @classmethod
    def _reserved_unknown(cls) -> Definition:
        value = cls.__new__(cls)
        value.id, value.name, value.description = "", None, None
        return value

    def to_json(self) -> dict[str, str]:
        value = {"id": self.id}
        if self.name is not None:
            value["name"] = self.name
        if self.description is not None:
            value["description"] = self.description
        return value

    @classmethod
    def from_json(cls, value: object) -> Definition:
        if isinstance(value, str):
            return cls(value)
        if not isinstance(value, dict) or set(value) - {"id", "name", "description"}:
            raise ValueError("invalid vocabulary definition")
        return cls(value["id"], value.get("name"), value.get("description"))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Definition)
                and (self.id, self.name, self.description)
                == (other.id, other.name, other.description))

    def __hash__(self) -> int:
        return hash((self.id, self.name, self.description))

    def __repr__(self) -> str:
        return f"Definition({self.id!r}, name={self.name!r}, description={self.description!r})"


def _entry(value: str | Mapping[str, Any] | Definition) -> Definition:
    if isinstance(value, Definition):
        return value
    if isinstance(value, str):
        return Definition(value)
    if isinstance(value, Mapping):
        unknown = set(value) - {"id", "name", "description"}
        if unknown:
            raise ValueError(f"unknown definition keys: {sorted(unknown)}")
        return Definition(value["id"], value.get("name"), value.get("description"))
    raise ValueError("definition must be a string, mapping or Definition")


class Vocabulary:
    """Immutable ordered registry with a content digest.

    ``id`` for a definition is its 1-based position in its namespace; position
    ``0`` is the reserved ``UNKNOWN`` sentinel.  Appending never renumbers an
    existing definition.
    """

    __slots__ = ("_namespaces", "_index", "_version", "_digest")

    def __init__(self, namespaces: Mapping[str, Iterable[Definition]] | None = None,
                 *, version: int = 1) -> None:
        if not isinstance(version, int) or version < 1:
            raise ValueError("vocabulary version must be a positive integer")
        registered: dict[str, tuple[Definition, ...]] = {}
        index: dict[str, dict[str, int]] = {}
        for namespace in NAMESPACES:
            source = () if namespaces is None else namespaces.get(namespace, ())
            entries = [Definition._reserved_unknown()]  # reserved UNKNOWN
            seen: dict[str, int] = {"": UNKNOWN}
            for raw in source:
                definition = _entry(raw)
                if definition.id in seen:
                    raise ValueError(f"duplicate {namespace} definition {definition.id!r}")
                if len(entries) > MAX_ID:
                    raise ValueError(f"{namespace} registry exceeds {MAX_ID} entries")
                seen[definition.id] = len(entries)
                entries.append(definition)
            registered[namespace] = tuple(entries)
            index[namespace] = seen
        self._namespaces = MappingProxyType(registered)
        self._index = MappingProxyType({key: MappingProxyType(value)
                                        for key, value in index.items()})
        self._version = version
        self._digest = hashlib.sha256(_canonical(self._body())).hexdigest()

    def _body(self) -> dict[str, Any]:
        return {
            "schema": VOCAB_SCHEMA,
            "version": self._version,
            "namespaces": {
                namespace: [definition.to_json() for definition in entries[1:]]
                for namespace, entries in self._namespaces.items()
            },
        }

    # -- read side -------------------------------------------------------
    @property
    def version(self) -> int:
        return self._version

    @property
    def digest(self) -> str:
        return self._digest

    @property
    def version_token(self) -> int:
        """Compact wire header token (first 64 bits of the content digest)."""
        return int.from_bytes(bytes.fromhex(self._digest)[:8], "little") or 1

    @property
    def namespaces(self) -> Mapping[str, tuple[Definition, ...]]:
        return self._namespaces

    def entries(self, namespace: str) -> tuple[Definition, ...]:
        try:
            return self._namespaces[namespace]
        except KeyError as error:
            raise ValueError(f"unknown vocabulary namespace {namespace!r}") from error

    def __len__(self) -> int:
        return sum(len(entries) - 1 for entries in self._namespaces.values())

    def def_id(self, namespace: str, identifier: object) -> int:
        if not isinstance(identifier, str):
            return UNKNOWN
        return self._index[namespace].get(identifier, UNKNOWN)

    def is_known(self, namespace: str, def_id: int) -> bool:
        return isinstance(def_id, int) and 1 <= def_id < len(self._namespaces[namespace])

    def definition(self, namespace: str, def_id: int) -> Definition | None:
        if not self.is_known(namespace, def_id):
            return None
        return self._namespaces[namespace][def_id]

    def identifier(self, namespace: str, def_id: int) -> str | None:
        definition = self.definition(namespace, def_id)
        return None if definition is None else definition.id

    def static_text(self, namespace: str, def_id: int) -> tuple[str | None, str | None] | None:
        definition = self.definition(namespace, def_id)
        if definition is None or (definition.name is None and definition.description is None):
            return None
        return definition.name, definition.description

    def field_id(self, path: object) -> int:
        return self.def_id("field", path)

    # -- append-only extension ------------------------------------------
    def extend(self, definitions: Mapping[str, Iterable[str | Mapping[str, Any] | Definition]]
               | None = None, *, fields: Iterable[str] = ()) -> Vocabulary:
        """Return a new vocabulary with new ids appended; existing ids are fixed."""
        if not definitions and not fields:
            return self
        merged: dict[str, list[Definition]] = {
            namespace: list(entries[1:]) for namespace, entries in self._namespaces.items()
        }
        for namespace, values in (definitions or {}).items():
            if namespace not in merged:
                raise ValueError(f"unknown vocabulary namespace {namespace!r}")
            for value in values:
                definition = _entry(value)
                known = self._index[namespace].get(definition.id)
                if known is not None:
                    old = self._namespaces[namespace][known]
                    if old.name is not None and definition.name is not None \
                            and old.name != definition.name:
                        raise ValueError(
                            f"{namespace} definition {definition.id!r} renames static text")
                    if old.description is not None and definition.description is not None \
                            and old.description != definition.description:
                        raise ValueError(
                            f"{namespace} definition {definition.id!r} changes static text")
                    merged[namespace][known - 1] = Definition(
                        old.id,
                        old.name if old.name is not None else definition.name,
                        old.description if old.description is not None
                        else definition.description,
                    )
                    continue
                merged[namespace].append(definition)
        for path in fields:
            if not isinstance(path, str) or not path:
                raise ValueError("extension field path must be a non-empty string")
            known = self._index["field"].get(path)
            if known is None:
                merged["field"].append(Definition(path))
            elif merged["field"][known - 1].id != path:
                raise ValueError(f"field id {known} reuses a different path")
        return Vocabulary(merged, version=self._version + 1)

    # -- serialization ---------------------------------------------------
    def to_json(self) -> dict[str, Any]:
        body = self._body()
        return {**body, "digest": self._digest}

    def dumps(self) -> bytes:
        return _canonical(self.to_json())

    @classmethod
    def loads(cls, raw: bytes | bytearray | memoryview | str) -> Vocabulary:
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError("invalid vocabulary JSON") from error
        return cls.from_json(value)

    @classmethod
    def from_json(cls, value: object) -> Vocabulary:
        if not isinstance(value, dict) or value.get("schema") != VOCAB_SCHEMA:
            raise ValueError("invalid vocabulary schema")
        unknown = set(value) - {"schema", "version", "namespaces", "digest"}
        if unknown or set(value.get("namespaces", {})) - set(NAMESPACES):
            raise ValueError("invalid vocabulary fields")
        namespaces = {namespace: [Definition.from_json(entry)
                                  for entry in entries]
                      for namespace, entries in value["namespaces"].items()}
        vocabulary = cls(namespaces, version=value["version"])
        if value.get("digest") != vocabulary.digest:
            raise ValueError("vocabulary digest mismatch")
        return vocabulary

    @classmethod
    def empty(cls) -> Vocabulary:
        return cls()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vocabulary) and self.digest == other.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __repr__(self) -> str:
        return f"Vocabulary(version={self._version}, digest={self._digest[:12]}...)"


def can_extend(old_vocab: Vocabulary, new_vocab: Vocabulary) -> bool:
    """True iff ``new_vocab`` only appends definitions/fields/text to ``old_vocab``.

    Renaming, reordering, truncating, reusing a static text with another value or
    lowering the version is not a backward-compatible extension.
    """
    if not isinstance(old_vocab, Vocabulary) or not isinstance(new_vocab, Vocabulary):
        return False
    if new_vocab.version < old_vocab.version:
        return False
    for namespace, old_entries in old_vocab.namespaces.items():
        new_entries = new_vocab.namespaces[namespace]
        if len(new_entries) < len(old_entries):
            return False
        for index in range(1, len(old_entries)):
            old, new = old_entries[index], new_entries[index]
            if old.id != new.id:
                return False
            if old.name is not None and old.name != new.name:
                return False
            if old.description is not None and old.description != new.description:
                return False
    return True


def require_extension(old_vocab: Vocabulary, new_vocab: Vocabulary) -> None:
    if not can_extend(old_vocab, new_vocab):
        raise ValueError("vocabulary change is not an append-only compatible extension")


def _scan_definition(value: object) -> tuple[str, str | None, str | None] | None:
    if not isinstance(value, dict):
        return None
    identifier = value.get("definition_id")
    if not isinstance(identifier, str) or not identifier:
        return None
    name = value.get("name") if isinstance(value.get("name"), str) else None
    description = (value.get("description")
                   if isinstance(value.get("description"), str) else None)
    return identifier, name, description


def vocabulary_from_observations(observations: Iterable[Mapping[str, Any]], *,
                                 include_static_text: bool = True) -> Vocabulary:
    """Convenience builder: register observed definitions/kinds/fields.

    This is an offline helper for tools and tests, not a producer path.  It keeps
    the first observed static text per definition; a later dynamic variant then
    remains an explicit text leaf instead of being mistaken for static text.
    """
    found: dict[str, dict[str, Definition]] = {
        namespace: {} for namespace in DEFINITION_NAMESPACES
    }
    fields: set[str] = set()

    def register(namespace: str, identifier: object, name: str | None = None,
                 description: str | None = None) -> None:
        if not isinstance(identifier, str) or not identifier:
            return
        previous = found[namespace].get(identifier)
        if previous is None:
            found[namespace][identifier] = Definition(
                identifier,
                name if include_static_text else None,
                description if include_static_text else None,
            )
        elif include_static_text:
            if previous.name is None and name is not None:
                found[namespace][identifier] = Definition(identifier, name, previous.description)
            if previous.description is None and description is not None:
                current = found[namespace][identifier]
                found[namespace][identifier] = Definition(
                    identifier, current.name, description)

    def walk(value: object, path: str = "$", parent: str = "") -> None:
        if isinstance(value, dict):
            scanned = _scan_definition(value)
            if scanned is not None:
                identifier, name, description = scanned
                namespace = _definition_namespace(path, value)
                register(namespace, identifier, name, description)
            for key, item in value.items():
                child = f"{path}.{key}"
                if key == "catalog" and isinstance(item, list):
                    for entry in item:
                        if isinstance(entry, dict) and isinstance(entry.get("kind"), str):
                            register("action", entry["kind"])
                if key in {"keywords", "keyword"} and isinstance(item, list):
                    for entry in item:
                        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                            register("keyword", entry["name"])
                if key in {"statuses", "buffs", "debuffs"} and isinstance(item, list):
                    for entry in item:
                        if isinstance(entry, dict):
                            status = entry.get("name") or entry.get("definition_id")
                            register("status", status)
                walk(item, child, key)
        elif isinstance(value, list):
            for item in value:
                walk(item, path + "[]", parent)

    for observation in observations:
        walk(observation)
    # An explicit field registry for the extension paths seen in this build.
    # Unknown future paths still encode with field_id 0 plus path text.
    definitions = {namespace: list(entries.values()) for namespace, entries in found.items()}
    return Vocabulary(definitions).extend(fields=sorted(fields))


def _definition_namespace(path: str, value: Mapping[str, Any]) -> str:
    lowered = path.lower()
    if "enem" in lowered:
        return "enemy"
    if "potion" in lowered:
        return "potion"
    if "relic" in lowered:
        return "relic"
    if "orb" in lowered:
        return "orb"
    if "companion" in lowered:
        return "companion"
    if "option" in lowered:
        return "option"
    if "boss" in lowered:
        return "enemy"
    if "event" in lowered and "event_id" in value:
        return "event"
    if "character" in lowered or "character_definition_id" in value:
        return "character"
    return "card"


__all__ = [
    "MAX_ID",
    "NAMESPACES",
    "UNKNOWN",
    "VOCAB_SCHEMA",
    "Definition",
    "Vocabulary",
    "can_extend",
    "require_extension",
    "vocabulary_from_observations",
]
