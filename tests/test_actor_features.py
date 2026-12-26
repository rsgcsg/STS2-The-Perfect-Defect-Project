"""Check MFast slot meanings on typed rows, independent of a P1 writer."""
from typing import get_type_hints

import numpy as np
import pytest

from spire.p1 import schema
from spire.players.actor import ActorConfig, NUM_MISSING, NUM_NA, NUM_PRESENT
from spire.players.features import BridgeError, _extract_row


def project(*paths, **tables):
    # Paths are literal text refs. No field IDs require a vocabulary lookup.
    data = [path.encode() for path in paths]
    texts = schema.TextTable(np.cumsum([0, 0, *map(len, data)]), b"".join(data))
    tables.setdefault("entities", dict(entity_kind=[schema.EntityKind.PLAYER]))
    tables.setdefault("actions", dict(mapped=[1]))
    row = dict(header=None, texts=texts)
    for name, cls in get_type_hints(schema.P1v3Row).items():
        if name in row:
            continue
        values = tables.pop(name, {})
        size = len(next(iter(values.values()), []))
        fields = {c.name: np.array(values.pop(c.name, [0] * size), dtype=c.dtype)
                  for c in cls.COLUMNS}
        assert not values
        row[name] = cls(**fields)
    assert not tables
    return _extract_row(schema.P1v3Row(**row), ActorConfig(), vocabulary=None)


def test_partial_previews_keep_distribution_and_target_but_not_total():
    c = project(actions=dict(preview_count=[3, 1, 0]), previews=dict(
        action_idx=[0, 0, 0, 1], target_entity_idx=[0] * 4,
        damage_state=[2, 1, 2, 0], damage=[2, 99, 6, 99], block_state=[1, 1, 1, 0]))
    assert c.action_number_mask[:, 6].tolist() == [NUM_MISSING, NUM_PRESENT, NUM_NA]
    assert c.action_numbers[:, 6].tolist() == [0, 0, 0]
    assert c.action_numbers[0, 8:12].tolist() == [1, 6, 2, 40]
    assert c.action_number_mask[0, 9:13].tolist() == [NUM_PRESENT] * 3 + [NUM_MISSING]
    assert c.number_mask[0, 16:18].tolist() == [NUM_PRESENT, NUM_MISSING]
    assert c.numbers[0, 16] == 8


@pytest.mark.parametrize("enchant", [0, 8])
def test_shop_copies_x_cost_and_prefers_enchant_to_affliction(enchant):
    c = project("$.card.cost_x", "$.card.affliction_id", "X",
                entities=dict(entity_kind=[schema.EntityKind.CARD, schema.EntityKind.OFFER]),
                cards=dict(entity_idx=[0], damage_state=[2], damage=[7], name_ref=[3],
                           enchant_known=[bool(enchant)], enchant_def_id=[enchant]),
                shop_offers=dict(entity_idx=[1], card_entity_idx=[0]),
                extensions=dict(field_ref=[1, 2], owner_entity_idx=[1, 1],
                                dtype=[1, 1], value=[1, 45]))
    assert c.aux_def.tolist() == [enchant or 45] * 2
    assert c.flags[1] & (1 << 10)
    assert c.numbers[1, 6] == 7
    assert c.numbers[0, 11:13].tolist() == [46, 1]
    assert c.text_owners == [0, 1]
    assert [v.tolist() for v in c.texts] == [[ord("X") + 1, 257], [ord("?") + 1]]


def test_select_purpose_overrides_mode():
    c = project("$.select.purpose", select=dict(mode=[2]),
                extensions=dict(field_ref=[1], dtype=[1], value=[5]))
    assert c.global_numbers[19] == 5


def test_map_only_counts_distinct_descendants():
    c = project(entities=dict(entity_kind=[schema.EntityKind.NODE] * 4),
                map_nodes=dict(entity_idx=[0, 1, 2, 3], kind=[1, 2, 7, 6]),
                map_edges=dict(from_entity_idx=[0, 0, 1, 2, 2], to_entity_idx=[1, 2, 3, 3, 0]))
    assert c.numbers[0, 30:].tolist() == [0, 1, 0, 0, 1, 1]
    assert not c.numbers[3, 30:].any()


@pytest.mark.parametrize(("level", "floor", "bosses", "reason"), [
    (11, 1, 0, "bridge_ascension"), (0, -1, 0, "bridge_floor"),
    (9, 40, 4, "bridge_bosses"), (10, 40, 4, None),
])
def test_progress_is_checked_even_without_outcome_head(level, floor, bosses, reason):
    def extract():
        return project("$.run.bosses_cleared", run=dict(
            ascension_state=[2], ascension=[level], floor_state=[2], floor=[floor]),
            extensions=dict(field_ref=[1], dtype=[1], value=[bosses]))

    if reason:
        with pytest.raises(BridgeError, match=reason):
            extract()
    else:
        assert extract().global_numbers[4:6].tolist() == [floor, level]


def test_position_limit():
    with pytest.raises(BridgeError, match="entity_pos"):
        project("$.orb.queue_index", extensions=dict(
            field_ref=[1], dtype=[1], value=[4096], owner_entity_idx=[1]))
