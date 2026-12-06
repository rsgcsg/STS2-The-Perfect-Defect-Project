"""Frozen P1v3 public semantic / wire contract (``stpd/p1-v3-wire-1``).

Three layers are deliberately independent:

* :mod:`stpd.p1.v3.schema` -- public semantics and the compact columnar wire
  layout.  It has no model, GPU batch or executor knowledge.
* :mod:`stpd.p1.v3.wire` -- byte codec for that layout only.  CUDA buckets,
  padding and index widths live in Track 2.
* :mod:`stpd.p1.v3.encode` -- public observation + catalog -> typed row.

A row is a pure function of public model-visible facts.  Transport aliases,
``choice_id`` bindings and hidden RNG/meta are not model features.
"""
from __future__ import annotations

from .encode import EncodedP1v3, encode_batch, encode_observation
from .schema import PROTOCOL, SCHEMA_HASH, Header, P1v3Row
from .vocab import Vocabulary

__all__ = [
    "PROTOCOL",
    "SCHEMA_HASH",
    "EncodedP1v3",
    "Header",
    "P1v3Row",
    "Vocabulary",
    "encode_batch",
    "encode_observation",
]
