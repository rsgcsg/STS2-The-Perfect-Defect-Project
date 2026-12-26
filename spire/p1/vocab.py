"""Bind the checkpoint digest and frame token to the same ordered identifiers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

NAMESPACES = (
    "card", "relic", "potion", "enemy", "event", "orb", "companion", "option",
    "node", "status", "intent", "keyword", "enchant", "action", "character", "field",
)


def _definition(entry: object) -> dict[str, str]:
    # The published digest expands shorthand ids and omits null static text.
    if isinstance(entry, str):
        entry = {"id": entry}
    if not isinstance(entry, dict) or entry.keys() - {"id", "name", "description"}:
        raise ValueError("invalid vocabulary definition")
    if not entry.get("id") or not all(v is None or isinstance(v, str) for v in entry.values()):
        raise ValueError("invalid vocabulary id or text")
    return {k: v for k, v in entry.items() if v is not None}


@dataclass(frozen=True)
class Vocabulary:
    digest: str
    identifiers: Mapping[str, tuple[str | None, ...]]

    @property
    def version_token(self) -> int:
        return int.from_bytes(bytes.fromhex(self.digest)[:8], "little") or 1

    def identifier(self, namespace: str, def_id: int) -> str | None:
        entries = self.identifiers[namespace]
        return entries[def_id] if 0 < def_id < len(entries) else None

    @classmethod
    def loads(cls, raw: bytes | str) -> Vocabulary:
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("schema") != "stpd/p1-v3-vocab-1":
            raise ValueError("invalid vocabulary schema")
        digest = value.pop("digest", None)
        spaces = value.get("namespaces")
        if (value.keys() != {"schema", "version", "namespaces"}
                or not isinstance(spaces, dict) or spaces.keys() - set(NAMESPACES)):
            raise ValueError("invalid vocabulary fields")
        if type(value["version"]) is not int or value["version"] < 1:
            raise ValueError("invalid vocabulary version")

        identifiers = {}
        for namespace in NAMESPACES:
            entries = spaces.get(namespace, [])
            if not isinstance(entries, list) or len(entries) > 0xFFFF:
                raise ValueError(f"invalid {namespace} registry")
            spaces[namespace] = [_definition(entry) for entry in entries]
            ids = tuple(entry["id"] for entry in spaces[namespace])
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate {namespace} definition")
            identifiers[namespace] = (None, *ids)  # zero denotes UNKNOWN
        canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(canonical.encode()).hexdigest() != digest:
            raise ValueError("vocabulary digest mismatch")
        return cls(digest, MappingProxyType(identifiers))
