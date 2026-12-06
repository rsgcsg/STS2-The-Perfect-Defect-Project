# DirectHost (native C# P1v3 host core)

Standalone .NET 9 class libraries and tests for the Paradigm-2/3 direct host:
the real C# STS2 process emits `stpd/p1-v3-wire-1` rows itself, without Node.js,
without the Python RowsEncoder, and without a game-DLL dependency at build/test
time.

```
components/direct-host/
  DirectHost.Core/       typed P1v3 writer, frame builder, catalog lowering, session
  DirectHost.Fixtures/   deterministic public frames used by C# and Python tests
  DirectHost.ParityTool/ EmitParityFixture CLI (manifest + raw .bin per scenario)
  DirectHost.Tests/      xUnit: allocation, byte invariants, lowering, Unix socket
  NativeSpeedAndMarkovSpec.md  current Sts2Headless bridge + ≤5 core·ms contract
```

## Build and test

```sh
dotnet test components/direct-host/

PYTHONPATH=python:python/tests:tools/friday/fastchain \
  python/.venv/bin/python -m pytest -q python/tests/test_p1_v3_csharp_parity.py
```

The checked-in suites are 57 xUnit tests and 7 pytest tests. The Python test
builds `DirectHost.ParityTool`, decodes every C# row with
`stpd.p1.v3.wire.unpack_wire_row`, asserts `pack_wire_row(row) == csharp_bytes`,
feeds the raw bytes into `wire_rows_to_gpu_batch` and runs an MFast-256 forward.

Emit fixtures by hand:

```sh
dotnet run --project components/direct-host/DirectHost.ParityTool -- \
  --output /tmp/direct-host-parity
```

## Wave 4A native seam

`NativeSpeedAndMarkovSpec.md` now describes the implemented contract:
`CommitAction(LoweredActionBinding)`, frozen `DefVocab.VersionToken`, the eight
Markov exports, the 64-frame `ShadowParityChecker` and `NativeSpeedBudget`.
The real `Sts2Headless` adapter is delivered as the opt-in stack patch
`components/host-runtime/experiments/managed-exact/patches/sts2-cli-rl6-direct-host-v1.patch`;
`dotnet test` covers shadow parity, the speed report (µs/row and 0 B/row wire
write), patch integrity and the fairness static guards.

## Invariants owned here

- **Exact wire format.** 176-byte header, 30 tables in `schema.py` order,
  natural alignment, zero padding, CRC-32 over the payload, SHA-256 observation
  and catalog digests. The action catalog is the contiguous
  `actions + operands + previews` range.
- **Canonical hidden-order independence.** Entities are ordered by
  `(kind, public_key, canonical_tag)`; `draw`/`deck` view ranks and the text
  table are canonical. Shuffling the hidden draw pile is byte-identical.
- **Explicit tri-state.** Optional numbers are `0=N/A`, `1=missing`, `2=value`;
  no sentinel value masquerades as data.
- **Catalog lowering is one-to-many.** A reward take becomes per-card
  `reward.take_card` alternatives plus `reward.skip`; combat cards can be
  targeted or untargeted; previews are never capped per target.
- **Fail closed.** Snapshot/control-token mismatch, non-finite previews,
  out-of-bounds refs, duplicate view ranks, operand/preview count mismatches and
  text-ref errors throw before bytes leave the host.
- **Receipts.** `unknown` is never retried by the session; `not_started` is
  separately tracked and retryable by the caller; `env_crash` faults and
  isolates the session. The K=4 rendered-intent ring has no hidden move id.
- **In-process save load.** `DirectHostSession.LoadMapSave` calls the bridge
  hook only; no process respawn and no socket reconnect.
- **Shadow parity.** `ShadowParityChecker` samples the first and every 64th
  frame, compares catalog digest and action count with the legacy JSON oracle,
  and is sticky fail-closed after any divergence.
- **Speed evidence.** `NativeSpeedBudget` reports `capture/markov/encode/step`
  p50/p95, `µs/row`, `bytes/row` and `allocated bytes/row`; an empty or
  partially measured run is not reported as a pass.

## Zero-allocation scope

`P1v3WireWriter.Encode` is allocation-free after warmup: pooled payload and
digest scratch buffers, pooled text arrays, stack-allocated header/counts.
Frame *assembly* (text interning, canonical sorting, entity remap) uses pooled
buffers but may allocate for genuinely new strings; that work is upstream of the
encoder and is measured separately in the perf spec.

The xUnit suite reports `µs/row`, `bytes allocated/row`, wire bytes and the
per-scenario row counts. Allocation is measured with
`GC.GetAllocatedBytesForCurrentThread`; the benchmark uses
`Stopwatch.GetTimestamp` so the timer itself does not allocate.

## Parity fixture scenarios

`combat`, `draw`, `draw_mutated`, `shop`, `event`, `select`, `map`, `unknown`,
`preview5`, `reward`. The tool writes `manifest.json` with per-scenario byte
lengths, SHA-256, CRC-32, header digests and row counts; `draw` and
`draw_mutated` are byte-identical by construction.
