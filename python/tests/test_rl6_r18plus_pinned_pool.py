"""R18+: bounded reusable pinned staging pool (no per-microbatch host churn).

The learner used to call ``pin_memory()`` on ~25 tensors for every microbatch,
which is ~400 ``cudaHostAlloc``/``cudaFreeHost`` pairs per 16-microbatch step on
the concurrent-lookahead path.  These tests pin the slot contract with a CPU
allocator stand-in: bounded reuse, no aliasing between live slots, exact value
isolation, and a clean release.
"""
from __future__ import annotations

import torch
from test_rl6_live_trainer import write_fixture_run

from stpd.rl.rl6_runner import (
    _LearnerPinnedPool,
    _pin_training_batch,
)


def _fixture(tmp_path):
    return write_fixture_run(tmp_path, rows=16, page_size=16, trajectory_rows=4)


def _batch(dataset, indices):
    return dataset.batch(indices)


def _clone_allocator():
    calls: list[int] = []

    def allocate(tensor: torch.Tensor) -> torch.Tensor:
        calls.append(int(tensor.numel()))
        return tensor.clone()

    return allocate, calls


def test_pinned_pool_reuses_one_slot_and_isolates_values(tmp_path):
    fixture = _fixture(tmp_path)
    dataset = fixture.dataset()
    try:
        first = _batch(dataset, [0, 1, 2, 3])
        second = _batch(dataset, [4, 5, 6, 7])
        allocate, calls = _clone_allocator()
        pool = _LearnerPinnedPool(max_slots=2, pin_fn=allocate)

        pooled_first = pool.fill(first)
        assert pooled_first is not None
        assert pooled_first.pool_slot is not None
        assert pooled_first.pin_memory is True
        assert pooled_first.pin_ms >= 0.0
        assert pooled_first.pool_slot.slot_id == 0

        pooled_second = pool.fill(second)
        assert pooled_second is not None
        assert pooled_second.pool_slot.slot_id == 1
        allocations_after_two_slots = len(calls)
        # Two live slots must never share storage.
        for name, value in pooled_first.batch.__dict__.items():
            other = getattr(pooled_second.batch, name)
            if value is None:
                assert other is None, name
                continue
            assert torch.equal(value, getattr(first.batch, name)), name
            assert torch.equal(other, getattr(second.batch, name)), name
            assert value.data_ptr() != other.data_ptr(), name

        # Mutating the source after staging must not touch the pinned slot.
        with torch.no_grad():
            first.batch.entity_kind.add_(7)
        assert torch.equal(
            pooled_first.batch.entity_kind,
            _batch(dataset, [0, 1, 2, 3]).batch.entity_kind)

        # Release and refill: the allocator is not called again for the same
        # signature, so the slot's pinned storage is genuinely reused.
        pool.release(pooled_first)
        assert pool.available() == 1
        refill = pool.fill(_batch(dataset, [8, 9, 10, 11]))
        assert refill is not None
        assert refill.pool_slot.slot_id == 0
        # Reuse allocates nothing: only the two initial slots were pinned.
        assert len(calls) == allocations_after_two_slots
        assert pool.slots == 2
        assert pool.stats()["fills"] == 3
        pool.release(pooled_second)
        pool.release(refill)
        assert pool.available() == 2
    finally:
        dataset.close()


def test_pinned_pool_is_bounded_and_falls_back(tmp_path):
    fixture = _fixture(tmp_path)
    dataset = fixture.dataset()
    try:
        allocate, calls = _clone_allocator()
        pool = _LearnerPinnedPool(max_slots=1, pin_fn=allocate)
        first = pool.fill(_batch(dataset, [0, 1, 2, 3]))
        assert first is not None
        second = pool.fill(_batch(dataset, [4, 5, 6, 7]))
        assert second is None
        assert pool.fallbacks == 1
        assert pool.slots == 1
        assert pool.stats()["live_slots"] == 1
        pool.release(first)
        third = pool.fill(_batch(dataset, [8, 9, 10, 11]))
        assert third is not None
        assert third.pool_slot.slot_id == 0
        assert len(calls) < 60  # one slot's tensors, not three slots'
        pool.release(third)
    finally:
        dataset.close()


def test_pinned_pool_close_is_clean_and_cpu_pin_is_a_noop(tmp_path):
    fixture = _fixture(tmp_path)
    dataset = fixture.dataset()
    try:
        prepared = _batch(dataset, [0, 1])
        # CPU keeps the frozen no-op behaviour: no pinned flag, no staging.
        assert _pin_training_batch(prepared) is prepared
        assert prepared.pin_memory is False

        pool = _LearnerPinnedPool(max_slots=2, pin_fn=lambda tensor: tensor.clone())
        pooled = pool.fill(prepared)
        assert pooled is not None
        pool.release(pooled)
        pool.close()
        assert pool.fill(prepared) is None
        assert pool.stats()["enabled"] is False
        assert pool.stats()["slots"] == 0
        assert pool.bytes == 0
    finally:
        dataset.close()


def test_pinned_pool_quarantines_slot_on_unknown_horizon(tmp_path):
    fixture = _fixture(tmp_path)
    dataset = fixture.dataset()
    try:
        allocate, _ = _clone_allocator()
        pool = _LearnerPinnedPool(max_slots=1, pin_fn=allocate)
        first = pool.fill(_batch(dataset, [0, 1, 2, 3]))
        assert first is not None
        pool.quarantine(first)
        assert pool.quarantined_slots == 1
        assert first.pool_slot.quarantined is True
        # A quarantined slot must never be recycled even when capacity is 1.
        assert pool.fill(_batch(dataset, [4, 5, 6, 7])) is None
        assert pool.fallbacks == 1
        # Calling release() after quarantine is a safe no-op.
        pool.release(first)
        assert pool.fill(_batch(dataset, [4, 5, 6, 7])) is None
    finally:
        dataset.close()
