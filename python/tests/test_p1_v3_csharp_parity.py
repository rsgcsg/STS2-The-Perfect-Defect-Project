"""Cross-language C# -> Python -> RL6 GPU batch parity for ``stpd/p1-v3-wire-1``.

The C# side (``components/direct-host``) is a standalone .NET 9 producer: no
game DLL, no Node, no per-row JSON.  The only JSON is the shared frozen
vocabulary document plus the manifest emitted next to the binary rows.  This
test builds its tiny ``EmitParityFixture`` tool, decodes every emitted row with
the Python contract, re-packs it to prove canonical byte parity, feeds the raw
C# bytes straight into ``wire_rows_to_gpu_batch`` and runs MFast-256 forward.

It also proves the fairness invariant the C# encoder owns: shuffling the hidden
draw pile changes the input multiset order but not a single wire byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig
from stpd.p1.v3 import schema, wire
from stpd.p1.v3.batch import GLOBAL_SCENE_FAMILY_INDEX, wire_rows_to_gpu_batch
from stpd.p1.v3.vocab import Vocabulary

ROOT = Path(__file__).resolve().parents[2]
DIRECT_HOST = ROOT / "components" / "direct-host"
TOOL_PROJECT = DIRECT_HOST / "DirectHost.ParityTool" / "DirectHost.ParityTool.csproj"
VOCAB_FILE = DIRECT_HOST / "fixtures" / "p1v3_vocab_v1.json"

SCENARIOS = (
    "combat", "draw", "draw_mutated", "shop", "event", "select", "map",
    "unknown", "preview5", "reward", "ref_remap",
)


def _dotnet() -> str | None:
    configured = os.environ.get("DOTNET")
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    return shutil.which("dotnet")


def _run(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.update({
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_NOLOGO": "1",
        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
    })
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                            text=True, timeout=timeout)
    if result.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} failed ({result.returncode})\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}")
    return result


@pytest.fixture(scope="session")
def csharp_parity(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    dotnet = _dotnet()
    if dotnet is None:
        pytest.skip("dotnet SDK is unavailable for the C# parity fixture")
    output = tmp_path_factory.mktemp("direct-host-parity")
    binaries = output / "bin"
    _run([dotnet, "build", str(TOOL_PROJECT), "-c", "Release", "--nologo", "-v:q",
          "--output", str(binaries), "-p:NuGetAudit=false"], timeout=240)
    data = output / "data"
    _run([dotnet, str(binaries / "EmitParityFixture.dll"), "--output", str(data)],
         timeout=120)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    return data, manifest


@pytest.fixture(scope="session")
def expected_vocab(csharp_parity: tuple[Path, dict]) -> Vocabulary:
    """Load the exact frozen vocabulary the C# tool emitted and Python decodes."""
    data, manifest = csharp_parity
    raw = (data / manifest["vocab_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["vocab_sha256"]
    vocabulary = Vocabulary.loads(raw)
    assert vocabulary.digest == manifest["vocab_digest"]
    assert vocabulary.version_token == manifest["vocab_version"]
    assert vocabulary.version_token != 0
    assert raw == VOCAB_FILE.read_bytes()
    return vocabulary


def unpack_wire_row(raw: bytes, *, expected_vocab: Vocabulary) -> wire.P1v3Row:
    """Decode with strict vocabulary binding enabled.

    The public P1v3 contract spells this parameter ``vocabulary``; it validates
    the header token, every definition id/known flag and shop-offer namespace.
    Passing it is mandatory here: decoding without a vocabulary would accept a
    different registration order as the same integer ids.
    """
    return wire.unpack_wire_row(raw, vocabulary=expected_vocab, verify_digests=True)


def _raw_fixtures(data: Path, manifest: dict) -> dict[str, bytes]:
    return {entry["name"]: (data / entry["file"]).read_bytes()
            for entry in manifest["scenarios"]}


def _header(raw: bytes) -> tuple:
    return wire.HEADER_STRUCT.unpack_from(raw, 0)


def test_manifest_declares_the_exact_wire_contract(csharp_parity,
                                                   expected_vocab: Vocabulary) -> None:
    _, manifest = csharp_parity
    assert manifest["protocol"] == schema.PROTOCOL
    assert manifest["format_version"] == schema.FORMAT_VERSION
    assert manifest["header_bytes"] == wire.HEADER_BYTES == 176
    assert manifest["schema_hash_u64"] == schema.SCHEMA_HASH_U64
    assert manifest["encoder_sha_u64"] == schema.ENCODER_SHA_U64
    assert manifest["vocab_digest"] == expected_vocab.digest
    assert manifest["vocab_version"] == expected_vocab.version_token != 0
    assert manifest["vocab_file"] == "p1v3_vocab_v1.json"
    assert tuple(entry["name"] for entry in manifest["scenarios"]) == SCENARIOS
    assert len(manifest["scenarios"]) == len(SCENARIOS)
    for entry in manifest["scenarios"]:
        raw = (csharp_parity[0] / entry["file"]).read_bytes()
        assert len(raw) == entry["bytes"] > wire.HEADER_BYTES
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        header = _header(raw)
        assert header[0] == schema.MAGIC
        assert header[1] == schema.FORMAT_VERSION
        assert header[2] == wire.HEADER_BYTES
        assert header[3] == len(schema.TABLES) == 30
        assert header[4] == schema.NUMERIC_FORMAT_ID
        assert header[6] == schema.SCHEMA_HASH_U64
        assert header[7] == schema.ENCODER_SHA_U64
        assert header[8] == expected_vocab.version_token != 0
        assert entry["vocab_version"] == expected_vocab.version_token
        assert header[11] == len(raw) - wire.HEADER_BYTES
        assert header[12] == len(raw)
        assert header[13] == zlib.crc32(raw[wire.HEADER_BYTES:]) & 0xFFFFFFFF
        assert entry["total_bytes"] == len(raw)


def test_every_csharp_row_decodes_and_repacks_byte_identically(
        csharp_parity, expected_vocab: Vocabulary) -> None:
    data, manifest = csharp_parity
    raw_rows = _raw_fixtures(data, manifest)
    for name in SCENARIOS:
        raw = raw_rows[name]
        row = unpack_wire_row(raw, expected_vocab=expected_vocab)
        header = _header(raw)
        payload = raw[wire.HEADER_BYTES:]
        counts = [struct.unpack_from("<H", raw, wire.COUNT_OFFSET + 2 * index)[0]
                  for index in range(len(schema.TABLES))]
        text_bytes = struct.unpack_from("<I", raw, wire.TEXT_BYTES_OFFSET)[0]
        spans, payload_bytes, actions_offset, catalog_end = wire._layout(
            counts, text_bytes)
        assert payload_bytes == header[11]
        assert wire.HEADER_BYTES + payload_bytes == len(raw)
        observation, catalog = wire._header_digests(payload, actions_offset, catalog_end)
        assert header[9] == observation
        assert header[10] == catalog
        assert row.header.observation_sha256 == observation
        assert row.header.catalog_sha256 == catalog
        assert row.texts.text(0) == ""
        # This is the cross-language byte parity assertion: Python's canonical
        # encoder reconstructs exactly the bytes the C# writer emitted.
        assert wire.pack_wire_row(row) == raw, name
        entry = next(item for item in manifest["scenarios"] if item["name"] == name)
        assert entry["entities"] == row.entities.count
        assert entry["actions"] == row.actions.count
        assert entry["previews"] == row.previews.count
        assert entry["catalog_sha256"] == catalog.hex()
        assert entry["observation_sha256"] == observation.hex()


def test_hidden_draw_order_mutation_is_byte_identical(
        csharp_parity, expected_vocab: Vocabulary) -> None:
    data, manifest = csharp_parity
    raw_rows = _raw_fixtures(data, manifest)
    ordered = raw_rows["draw"]
    mutated = raw_rows["draw_mutated"]
    assert ordered == mutated
    left = unpack_wire_row(ordered, expected_vocab=expected_vocab)
    right = unpack_wire_row(mutated, expected_vocab=expected_vocab)
    assert left.header.catalog_sha256 == right.header.catalog_sha256
    assert left.header.observation_sha256 == right.header.observation_sha256
    for column in left.cards.COLUMNS:
        assert np.array_equal(getattr(left.cards, column.name),
                              getattr(right.cards, column.name)), column.name
    for column in left.views.COLUMNS:
        assert np.array_equal(getattr(left.views, column.name),
                              getattr(right.views, column.name)), column.name
    assert np.array_equal(left.actions.kind_id, right.actions.kind_id)


def test_scenario_shapes_are_real_surfaces(csharp_parity,
                                           expected_vocab: Vocabulary) -> None:
    data, manifest = csharp_parity
    raw_rows = _raw_fixtures(data, manifest)
    decoded = {name: unpack_wire_row(raw, expected_vocab=expected_vocab)
               for name, raw in raw_rows.items()}

    combat = decoded["combat"]
    assert combat.scene.family[0] == schema.SceneFamily.COMBAT
    assert combat.actions.count == 8 and combat.previews.count == 4
    assert combat.entities.count >= 15
    assert combat.run.ascension[0] == 10 and combat.run_bosses.count == 1
    assert combat.actions.operand_count.sum() == combat.operands.count

    preview = decoded["preview5"]
    five = np.flatnonzero(preview.actions.preview_count == 5)
    assert len(five) == 1
    action = int(five[0])
    assert int(preview.actions.operand_count[action]) == 6
    start = int(preview.actions.operand_count[:action].sum())
    count = int(preview.actions.operand_count[action])
    operands = preview.operands
    targets = operands.entity_idx[start:start + count][
        operands.role[start:start + count] == schema.OperandRole.TARGET]
    assert len(set(int(value) for value in targets)) == 5
    preview_rows = preview.previews.action_idx == action
    assert int(preview_rows.sum()) == 5
    assert np.all(preview.previews.damage[preview_rows] == 8.0)

    unknown = decoded["unknown"]
    unknown_cards = np.flatnonzero(unknown.cards.def_known == 0)
    assert unknown_cards.size >= 1
    unknown_actions = np.flatnonzero(unknown.actions.kind_known == 0)
    assert unknown_actions.size == 1
    action_index = int(unknown_actions[0])
    assert int(unknown.actions.kind_id[action_index]) == 0
    assert unknown.texts.text(int(unknown.actions.kind_ref[action_index])) == \
        "combat.future_action"
    assert unknown.extensions.count == 1
    assert int(unknown.extensions.dtype[0]) == schema.ExtensionDType.I64
    assert unknown.texts.text(int(unknown.extensions.field_ref[0])) == \
        "$.card.affliction_amount"

    # Two objects are inserted in reverse canonical-key order, so Build() swaps
    # their positions.  Both the owner slot and the REF payload must follow the
    # exact target entity; a stale draft index would point at the owner itself.
    remap = decoded["ref_remap"]
    assert remap.extensions.count == 1
    assert int(remap.extensions.dtype[0]) == schema.ExtensionDType.REF
    assert remap.texts.text(int(remap.extensions.field_ref[0])) == \
        "$.object.ref_target"
    owner_slot = int(remap.extensions.owner_entity_idx[0])
    target = int(remap.extensions.value[0])
    assert owner_slot == 2
    assert target == 0
    assert owner_slot - 1 != target
    names = {int(index): remap.texts.text(int(name_ref))
             for index, name_ref in zip(remap.objects.entity_idx,
                                        remap.objects.name_ref, strict=True)}
    assert names[owner_slot - 1] == "Ref Owner"
    assert names[target] == "Ref Target"
    keys = {int(index): int(key)
            for index, key in zip(remap.objects.entity_idx,
                                  remap.objects.public_key, strict=True)}
    assert keys[owner_slot - 1] > keys[target]

    reward = decoded["reward"]
    kinds = [reward.texts.text(int(reward.actions.label_ref[index]))
             for index in range(reward.actions.count)]
    assert reward.actions.count == 3
    assert reward.actions.operand_count.tolist() == [2, 2, 1]
    assert len(kinds) == 3

    assert decoded["shop"].actions.count == 4
    assert decoded["event"].actions.count == 3
    assert decoded["select"].actions.count == 4
    assert decoded["map"].actions.count == 2
    assert decoded["draw"].actions.count == 8
    assert decoded["draw_mutated"].actions.count == 8


def test_csharp_bytes_feed_the_gpu_batch_bridge(csharp_parity,
                                                expected_vocab: Vocabulary) -> None:
    data, manifest = csharp_parity
    raw_rows = _raw_fixtures(data, manifest)
    raw_list = [raw_rows[name] for name in SCENARIOS]
    decoded = [unpack_wire_row(raw, expected_vocab=expected_vocab)
               for raw in raw_list]
    config = Rl6ModelConfig.mfast_256()
    batch = wire_rows_to_gpu_batch(raw_list, config=config, validate=True)
    assert batch.entity_kind.shape[0] == len(SCENARIOS)
    assert int(batch.action_valid.sum()) == sum(row.actions.count for row in decoded)
    assert int(batch.scene_valid.sum()) == sum(
        row.entities.count + row.statuses.count + row.run_bosses.count + row.event.count
        for row in decoded
    )
    assert int(batch.entity_num_mask.max()) <= 2
    assert int(batch.action_num_mask.max()) <= 2
    assert batch.text_ids is not None and batch.text_ids.numel() > 0
    families = np.asarray([row.scene.family[0] for row in decoded], dtype=np.float32)
    assert np.array_equal(batch.global_nums[:, GLOBAL_SCENE_FAMILY_INDEX].numpy(),
                          families)
    floors = np.asarray([row.run.floor[0] for row in decoded], dtype=np.int64)
    assert np.array_equal(batch.floor.numpy(), floors)
    # Every row keeps explicit missing/N-A semantics; the C# writer never emits
    # a sentinel number in place of a tri-state.
    for row in decoded:
        assert int(row.cards.cost_state.max(initial=0)) <= 2
        assert int(row.enemies.incoming_state.max(initial=0)) <= 2


def test_mfast_256_forward_on_csharp_rows(csharp_parity) -> None:
    data, manifest = csharp_parity
    raw_rows = _raw_fixtures(data, manifest)
    batch = wire_rows_to_gpu_batch([raw_rows[name] for name in SCENARIOS],
                                   config=Rl6ModelConfig.mfast_256(), validate=True)
    torch.manual_seed(0)
    model = Rl6MFast(Rl6ModelConfig.mfast_256()).eval()
    with torch.no_grad():
        output = model(batch, validate=True)
    assert output.scores.shape == (len(SCENARIOS), batch.action_kind.shape[1])
    assert output.outcome_logits.shape[0] == len(SCENARIOS)
    valid = output.scores[batch.action_valid]
    invalid = output.scores[~batch.action_valid]
    assert valid.numel() > 0 and bool(torch.isfinite(valid).all())
    assert invalid.numel() == 0 or bool(torch.isneginf(invalid).all())
    assert bool(torch.isfinite(output.outcome_logits).any(dim=1).all())
    assert bool(torch.isfinite(output.hp).all())
    assert bool(torch.isfinite(output.pooled).all())


def test_mismatched_vocab_registration_order_is_rejected(
        csharp_parity, expected_vocab: Vocabulary) -> None:
    data, manifest = csharp_parity
    raw = _raw_fixtures(data, manifest)["combat"]
    # Keep every namespace and every entry identical; only swap the
    # registration order of two keys inside one namespace.  Identical integer
    # ids would otherwise be interpreted as different cards/actions, so an
    # order-only difference must still fail the version-token binding.
    document = expected_vocab.to_json()
    namespaces = {name: [dict(entry) for entry in entries]
                  for name, entries in document["namespaces"].items()}
    cards = namespaces["card"]
    assert len(cards) >= 2
    cards[0], cards[1] = cards[1], cards[0]
    reordered = Vocabulary(namespaces, version=document["version"])
    assert set(reordered.namespaces) == set(expected_vocab.namespaces)
    for name in namespaces:
        if name == "card":
            original = list(expected_vocab.entries(name)[1:])
            expected = [original[1], original[0], *original[2:]]
            assert list(reordered.entries(name)[1:]) == expected
        else:
            assert reordered.entries(name) == expected_vocab.entries(name)
    assert reordered.digest != expected_vocab.digest
    assert reordered.version_token != expected_vocab.version_token
    decoded = unpack_wire_row(raw, expected_vocab=expected_vocab)
    assert decoded.header.vocab_version == expected_vocab.version_token
    with pytest.raises(wire.WireError) as rejected:
        wire.unpack_wire_row(raw, vocabulary=reordered)
    assert rejected.value.code == "wire_vocabulary"
    with pytest.raises(ValueError, match="wire_vocabulary"):
        wire_rows_to_gpu_batch([decoded], vocabulary=reordered)


def test_second_emission_is_deterministic(csharp_parity, tmp_path: Path) -> None:
    dotnet = _dotnet()
    if dotnet is None:
        pytest.skip("dotnet SDK is unavailable")
    data, manifest = csharp_parity
    binaries = data.parent / "bin"
    second = tmp_path / "second"
    _run([dotnet, str(binaries / "EmitParityFixture.dll"), "--output", str(second)],
         timeout=120)
    first_rows = _raw_fixtures(data, manifest)
    second_manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    second_rows = _raw_fixtures(second, second_manifest)
    assert first_rows.keys() == second_rows.keys()
    for name in SCENARIOS:
        assert first_rows[name] == second_rows[name], name
