import hashlib
import json

import pytest

from spire.learning.status import _prefix


def test_prefix_and_short_terminal_arrive_across_lanes(tmp_path):
    update = json.dumps(dict(behavior_version=4, used=[32, 8], terminal=[False, True])).encode()
    (tmp_path / "update.json").write_bytes(update)
    plan = dict(recipe=dict(prefix_pages=1, action_retention_1000=.995),
                rows=40, used_per_game=[32, 8], sampled_rows=41,
                update_sha256=hashlib.sha256(update).hexdigest())
    journal = tmp_path / "pages.jsonl"
    lines = []
    for i, start, count, terminal in [(1, 0, 8, True), (0, 0, 32, False), (0, 32, 1, True)]:
        for event in ("offer", "accepted"):
            lines.append(json.dumps(dict(episode=["a", i], start=start, rows=count, terminal=terminal,
                                     version=4, behavior_retention=.995, event=event)))
    journal.write_text("\n".join(lines))
    assert _prefix(tmp_path, plan, [33, 8], 4) == [32, 8]
    with pytest.raises(ValueError):
        _prefix(tmp_path, plan | {"rows": 41}, [33, 8], 4)
    for bad in (lines[:-1], lines[:2]+lines, [line.replace('"a"', '"b"') for line in lines[:2]]+lines[2:]):
        journal.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            _prefix(tmp_path, plan, [33, 8], 4)
