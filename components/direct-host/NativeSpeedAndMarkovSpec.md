# Native speed + Markov: real `Sts2Headless` direct-host seam

Component: `components/direct-host/` · wire contract: `stpd/p1-v3-wire-1`
Base native patch: `components/host-runtime/experiments/managed-exact/patches/sts2-cli-d11aa88-v01110.patch`
Stack patch: `components/host-runtime/experiments/managed-exact/patches/sts2-cli-rl6-direct-host-v1.patch`

This is the Wave 4A blueprint **and the current implementation contract**. The
running game remains the real `Sts2Headless` process: STS2 owns rules, RNG,
effects, hooks, `TryManualPlay`, potion use and commit. The patch only bypasses
duplicate projection, JSON materialisation, frame pumping and UI work.

The seam is:

```text
[real C# STS2 + Sts2NativeBridge + P1v3FrameBuilder/WireWriter]
        --(≈2.4–2.9 KB binary / Unix socket)--> [aggregator -> GPU]
```

The legacy JSON path stays in the same process and is the golden oracle. A
native frame is admitted only when its catalog digest and action count match a
fresh legacy capture on the sampled frame, and the encoded frame is the exact
typed bytes.

## 1. Current `INativeGameBridge` contract

`components/direct-host/DirectHost.Core/Host/DirectHostContracts.cs` is the only
game seam. It uses the post-Fix-B contract; there is no bare action-index apply method:

```csharp
public interface INativeGameBridge
{
    ulong SnapshotId { get; }
    ulong ControlToken { get; }

    P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab);
    CommitResult CommitAction(LoweredActionBinding binding);
    bool LoadMapSave(ReadOnlySpan<byte> save);
    void Reset();
}
```

The bridge must call `builder.Build()` exactly once. The frame owns pooled
buffers and is valid until the session/builder is disposed or reused.

`CommitAction(LoweredActionBinding binding)` re-verifies the snapshot, control
token, action index, exact native handle, kind and split ordinal before it runs
the exact lowered native op. `CommitResult.Delivered` is true only after that
operation is confirmed; `SuccessorSnapshotId` is the verified state after commit.
A server-side `delivered` receipt alone does not settle a request.

`BuildFrame` lowers through the real `P1ActionLowering`:

```csharp
var catalog = NativeDirectProjector.BuildCatalog(capture); // native drafts
var binding = new ActionBinding(snapshotId, controlToken);
new P1ActionLowering(vocab).Lower(builder, catalog, binding, binding);
return builder.Build();
```

The vocabulary is frozen (`DefVocab.Frozen()`), has a canonical JSON digest and a
non-zero `VersionToken`; `DirectHostSession` rejects a frame whose header
`VersionToken` differs from the frozen value before the socket exchange.

## 2. The eight Markov fields: exact getters and P1v3 columns

| # | Field | Native getter | Fairness rule | P1v3 representation |
|---|---|---|---|---|
| 1 | `turn_number` | `PlayerCombatState.TurnNumber` | public countable turn; never inferred from hidden RNG | `combat.turn_state = VALUE`, `combat.turn` |
| 2 | `logical_amount` | `PowerModel.Amount` vs `PowerModel.DisplayAmount` | emit only when `Amount == DisplayAmount`; otherwise OMIT/MISSING | extension `$.status.logical_amount` (I64, owner=entity) |
| 3 | `affliction` | `CardModel.Affliction`, `AfflictionModel.Amount` | separate from enchant; no aliasing | extensions `$.card.affliction_id` (TEXT), `$.card.affliction_amount` (I64); `enchant_*` stays separate |
| 4 | `boss_id` / `is_second_boss` | `ActModel.BossEncounter` / `SecondBossEncounter`; `RunState.CurrentActIndex` | roster is not a cleared count; `bosses_cleared` is the cumulative current-act witness, never `Acts.Count` | `run_bosses.def_id/order_index`; extension `$.run.bosses_cleared` |
| 5 | `cards_played_this_turn` | `CombatManager.Instance.History.Entries`, whitelist `CardPlayStartedEntry`, reset at `CombatManager.TurnStarted` | never export draw/shuffle events | extensions `$.combat.cards_played_this_turn`, `$.combat.attacks_played_this_turn`, `$.combat.skills_played_this_turn`, `$.combat.powers_played_this_turn` |
| 6 | `free_travel` | `WingedBoots.TimesUsed` / `IsUsedUp` | counts are public; never hard-code 3 | `map.boots_state`/`map.boots`; extensions `$.map.free_travel_is_used_up` (only when true), `$.map.free_travel_times_used` |
| 7 | `replay_count` | `CardModel.BaseReplayCount`; `GetEnchantedReplayCount()` remains native card text | public card face; no effect-history derivation | extension `$.card.replay_count` (I64) |
| 8 | `preview_by_target` | `NativeCardRenderTransaction.PreviewNumbers(card, target, pile)` | game's own no-side-effect preview; `hits_known` explicit; uncapped targets | `previews.action_idx/target_entity_idx/damage(_state)/block(_state)/flags`; flags bit 0 = hits known |

The stack patch implements these in `NativeDirectCapture.cs` and
`NativeDirectProjection.cs`; the native capture methods live in
`RunSimulator.CaptureNativeMarkov()` and `CaptureCapturedIntents()`.

`NativeCardRenderTransaction.PreviewNumbers` sets `CardModel.CurrentTarget`
only for the duration of the native preview transaction and restores it in
`finally`. It restores every `DynamicVar` preview/base/enchant value exactly as
the existing render transaction does, so a preview cannot corrupt a later
`PlayCardAction`.

### 2.1 Fairness red lines (fail-closed)

- Never export `move_id`, hidden draw-pile order, shuffle seed, RNG state or a
  private cumulative relic counter (`Kusarigama`, `LastingCandy`). The rendered
  intent ring has no move id.
- The typed enemy hp/max_hp path requires `IsHealthBarVisible` **and**
  `ShowsNumbers()`; the projector re-checks `health_bar_visible` and
  `hp_numbers_available` and throws `hidden_hp` rather than publishing a value.
- `logical_amount` is emitted only when `Amount == DisplayAmount`.
- `affliction_*` never aliases `enchant_*`.
- Only `CardPlayStartedEntry` is whitelisted from `CombatHistory.Entries`; the
  counter is reset by the native turn-start event.
- A reward card is read only from an already-populated native reward
  (`RewardCardOption` is reached only behind `reward.IsPopulated`). The direct
  projector never calls `Populate`/`Generate`.
- `bosses_cleared` is `RunState.CurrentActIndex`, a cumulative witness. It is
  never `Acts.Count` or the act roster length.
- The old Node Host remains the admission oracle. Shadow parity compares the
  direct catalog digest and action count with a fresh legacy JSON capture every
  64th frame and fails closed on drift.

## 3. `Sts2NativeBridge` (real `Sts2Headless` binding)

`src/Sts2Headless/Sts2NativeBridge.cs` implements `INativeGameBridge` and
`INativeIntentSource`:

```csharp
internal sealed class Sts2NativeBridge : INativeGameBridge
{
    public ulong SnapshotId => _snapshot;
    public ulong ControlToken => _control;

    public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
    {
        var capture = _sim.CaptureNativeDirectDecision(); // public HUD + Markov
        var projection = NativeDirectProjector.Project(builder, vocab, capture,
            _snapshot, _control);
        _plans = projection.Plans;
        if (_shadow && _parity.ShouldSampleNext) RunShadowParity(capture, projection);
        return projection.Frame;
    }

    public CommitResult CommitAction(LoweredActionBinding binding)
    {
        if (binding.ExpectedSnapshotId != _snapshot || binding.ControlToken != _control)
            return new(false, _snapshot, "stale binding");
        var plan = _plans[binding.ActionIndex];
        if (plan.Handle != binding.NativeOp.Handle
            || plan.Kind != binding.ActionKind
            || binding.NativeOp.SplitOrdinal != 0)
            return new(false, _snapshot, "binding mismatch");
        var result = _sim.ExecuteNativeDirectAction(plan.Action, plan.Args);
        if (IsError(result)) return new(false, _snapshot, Detail(result));
        _snapshot++;
        return new(true, _snapshot, "committed");
    }

    public bool LoadMapSave(ReadOnlySpan<byte> save) { /* _sim.LoadSave(json) */ }
    public void Reset() { /* _sim.ResetRunInProcess(); no respawn */ }
}
```

`SnapshotId` starts non-zero and advances only after a confirmed native commit,
load or reset. `ControlToken` is a process-scoped random non-zero value and is
rotated on load/reset. A stale binding is refused before the native call.

### 3.1 The eight fields in one capture pass

`CaptureNativeMarkov()` performs one read-only pass over `CombatState.Creatures`
powers, the hand/all combat piles/master deck cards, `WingedBoots`, the turn
history since `TurnStarted`, and `RunState.CurrentActIndex`. The typed projector
then writes rows and extensions; it never mutates the game and never consumes
RNG.

### 3.2 Direct mode and in-process control

`NativeDirectMode` is opt-in (`STS2_HEADLESS_DIRECT=1`) and default off. When on:

- `Program.Main` calls `NativeDirectMode.Run(sim)` instead of the JSON loop.
- A persistent Unix socket carries one typed P1v3 request/response per decision.
- `<socket>.control` accepts newline JSON `{"cmd":"load_save","json":"..."}` and
  `{"cmd":"reset"}`. Both run on the native main thread between decisions; the
  bridge calls `LoadSave`/`ResetRunInProcess`, so there is zero process respawn
  and the binary socket stays connected.
- Shadow parity is on by default; `STS2_HEADLESS_SHADOW=0` disables only the
  sampled oracle comparison, never a safety guard.
- `STS2_HEADLESS_DIRECT_SELFTEST=<n>` and
  `STS2_HEADLESS_DIRECT_AUTO_ACTION=<index>` run the same bridge without a host
  socket for native evidence; the report includes core ms, µs/row, bytes/row,
  allocated bytes/row and shadow sample counts.

### 3.3 Stack patch wiring

The base single-patch ledger is unchanged. The stack patch is applied after
`sts2-cli-d11aa88-v01110.patch` in this order:

```bash
git apply patches/sts2-cli-d11aa88-v01110.patch
git apply patches/sts2-cli-rl6-direct-host-v1.patch
STPD_DIRECT_HOST_CORE=/path/to/components/direct-host/DirectHost.Core \
  bash scripts/link-direct-host-core.sh
```

`link-direct-host-core.sh` walks up for the repository's canonical
`components/direct-host/DirectHost.Core`, writes
`src/Sts2Headless/DirectHost.Core.paths.props`, and the csproj imports it only
when present. Without the props file the build is exactly the legacy JSON
oracle; with it, `STS2_DIRECT_HOST` compiles the bridge and links the canonical
`P1v3FrameBuilder`, `P1v3WireWriter`, `DefVocab`, `P1ActionLowering` and
`DirectHostSession`. `setup.sh` calls the script automatically. On Friday/Linux
and macOS the only prerequisite is .NET 9+ and the exact game DLLs; the script
does not need the game to write the props.

## 4. Performance levers and measured result

The stack patch implements the levers against the current post-base source:

| Lever | Implementation |
|---|---|
| Delete duplicate early `CombatPlayState` projection | `CombatPlayState` returns `CombatPlayStateDirect` in direct mode; one `NativeSelectorHud.Capture` supplies hand/enemies/statuses/piles |
| `RunContext(includeMap:false)` default | `RunContext(bool includeMap = false, NativeMapReadResult? currentMap = null)`; only map scenes pass `includeMap:true` |
| HUD/pile memoization | `NativeDirectMemo.Hud` keyed by the native generation; hand stays live because the generation advances on every commit |
| `PlayerSummary` deck/relic detail memo | `NativeDirectMemo.Deck/Relics` keyed by public card/relic/player-power state, not by every combat commit |
| Upgrade-preview/card-detail cache | direct mode enables the existing `NativeCardDetailCache`/`NativeCardProjectionMemo`; `PreviewNumbers` reuses the transactional preview and never renders a node |
| Typed P1v3 frame instead of JSON + compact rebuild | `NativeDirectProjector` → `P1ActionLowering` → `P1v3FrameBuilder` → `P1v3WireWriter`; no `Dictionary` → UTF-16 JSON → compact scan on the hot path |
| Remove pump/sleep/render callbacks | direct `WaitForNativeCommitDirect` uses `_syncCtx.Pump` + `Thread.SpinWait` with a five-second bound; no `Thread.Sleep`, no Godot frame pump, no render callback |
| Trim per-command revalidate/logging | direct mode enables the fast_chain patch-generation cache; `Program` never writes per-frame JSON/compact lines in direct mode |
| In-process load/reset | `<socket>.control` → `LoadSave`/`ResetRunInProcess`; no respawn, no reconnect |

Measured on the exact local v0.111.0 `sts2.dll` (Apple Silicon, .NET 9, Release,
seed `TESTSHADOW1`, 29 measured requests after warmup, shadow parity on):

| Segment | p50 | Gate |
|---|---:|---:|
| Capture (public HUD + eight Markov facts + previews) | 1.61 ms | ≤2.0 ms |
| Markov/preview projection + action lowering | included above | ≤0.4 ms |
| `P1v3WireWriter.Encode` | 41.8 µs | ≤60 µs |
| Socket/commit step (including native play) | 0.288 ms | ≤2.6 ms |
| **Total core ms/request** | **2.53 ms** | **≤5.0 ms** |

Wire frames were 2.4–2.9 KB; the encode allocated **0 B/row** after warmup.
P95 was 58.5 ms in this short sample because cold native card-reward rendering
transitions are included; the admission gate is the P50 core-ms target, and the
segments are reported separately rather than hidden in an average. These are
source/adapter measurements on one exact local tuple, not a new prepared
candidate artifact identity or a cross-platform qualification.

## 5. Shadow parity

`DirectHost.Core/Host/ShadowParity.cs` provides `ShadowParityChecker`:

- first frame and every 64th frame are sampled;
- the legacy JSON oracle is captured with the fast path temporarily disabled
  (`LegacyOracleActive`) so it is the real golden projection, not the fast path;
- direct `catalog_digest` and action count are compared with a fresh legacy
  projection; the encoded wire bytes are SHA-256 witnessed;
- any mismatch throws `shadow_parity_divergence` and the checker is sticky:
  every later frame is refused. `NativeDirectMode` exits non-zero; it never
  falls back to a different frame.

`NativeSpeedBudget` records `capture/markov/encode/step` timestamps and reports
p50/p95, µs/row, bytes/row and allocated bytes/row. `RequireWithinGate()` throws
`native_speed_gate` rather than reporting a pass for an empty or partial sample.

## 6. Rollout / rollback

1. The base patch remains the default build; no direct props file means no
   `STS2_DIRECT_HOST` symbol and the JSON oracle is byte-for-byte unchanged.
2. Apply the stack patch and link `DirectHost.Core`; build the direct candidate.
3. Run `STS2_HEADLESS_DIRECT_SELFTEST` and the 64-frame shadow parity on the
   exact seed/corpus before enabling a pool.
4. Enable `STS2_HEADLESS_DIRECT=1` for one pool; A/B `native_core_ms`,
   `env.core_ms_per_row` and `train.rows_h`.
5. Roll back by unsetting `STS2_HEADLESS_DIRECT` or removing the props/stack
   patch. The old JSON path and Python contract files are untouched.

## 7. Verification commands

```bash
dotnet test components/direct-host/ -c Release --nologo
node components/host-runtime/experiments/managed-exact/verify-direct-host-series.mjs
# exact native self-test (requires the exact prepared game tuple)
STS2_HEADLESS_DIRECT=1 STS2_HEADLESS_DIRECT_SELFTEST=80 \
  STS2_HEADLESS_DIRECT_AUTO_ACTION=0 STS2_HEADLESS_DIRECT_SEED=<seed> \
  dotnet src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll
```
