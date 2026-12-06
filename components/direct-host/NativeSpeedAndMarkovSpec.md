# Native speed + Markov gap: patch-ready C# blueprint

Component: `components/direct-host/` · contract: `stpd/p1-v3-wire-1`
Native oracle patch: `components/host-runtime/experiments/managed-exact/patches/sts2-cli-d11aa88-v01110.patch`
(19,916 lines; all `P:` references below are **patch line numbers**, not base-repo lines).

This document is a blueprint for binding the existing real `Sts2Headless` / Godot
game process to `DirectHost.Core`. It does **not** replace the game rules, the
Node Host, or the Python contract. The old Node Host remains the golden parity
oracle; a native frame is admitted only when it decodes, re-packs and produces
the same public action catalog.

The target is the Paradigm-2/3 seam:

```text
[real C# STS2 + DirectHost.Core + zero-alloc P1v3 writer]
        --(≈2–3 KB binary / Unix socket)--> [aggregator -> GPU]
```

Node.js (27.7 ms) and the Python RowsEncoder (10.7 ms) leave the hot path;
Python remains the batch/GPU consumer and the contract authority.

## 1. Budget: 23.6 ms native -> ≤5 core·ms/request

The RL5 baseline measured native 23.6 ms/request (A40 no-save 13.2, twocard
27.7; the difference is the save/short-episode amortisation flagged in
`final.md` §1.2/§5). The levers below remove repeated projection, not rules.
The numbers are code-inspection estimates until the instrumented A/B in §6.

| Lever | Patch anchor | Removed work | Est. ms |
|---|---|---|---:|
| Delete early `CombatPlayState` projection overwritten by HUD | P:15199–15417 (15300/15358/15404/15409) | duplicate hand/enemies/piles dictionaries | 1.8–2.8 |
| `RunContext(includeMap:false)` default | P:16839–16909 (16906); P:15070–15147 | `current_map` every decision (~12 KB) | 0.8–1.5 |
| HUD/pile projection memo, hand kept live | P:10342; P:10290/10338 | repeated `NativeSelectorHud.Capture` for memoizable piles | 2.0–3.5 |
| `PlayerSummary` deck/relic detail memo | P:16570; P:16652–16686 | repeated deck card render transactions | 1.0–2.0 |
| Upgrade-preview / card-detail cache by generation | P:5909–5945/6025–6057; P:9531–9549; P:8114–8141 | second `NativeCardRenderTransaction.Run` | 1.0–2.0 |
| Direct typed frame; remove full JSON + compact rebuild | P:12317; P:7452–7792 | 1.1 + 1.2 ms materialisation | 2.0–3.0 |
| Remove Godot frame pump / `WaitForActionExecutor` sleeps / render callbacks | P:12135; P:12991/13006/13114; P:9316 | main-thread pumping and sleep-quantised settle | 1.0–2.0 |
| Decision skeleton, patch revalidate, identity, stdout | P:14654; P:9316; P:12135; P:12416 | per-command full revalidate / logging | 0.5–1.5 |

The sum of the low ends is already >18.6 ms; reaching ≤5 core·ms is not one
"5-line" change. The implementable order is: (1) delete duplicate projection,
(2) remove JSON from the hot path and write the typed P1v3 frame, (3) remove the
pump/sleep, (4) memoise static deck/map/detail reads. Measure after each step.

**No simulator rewrite:** these hooks only bypass projection, serialisation,
frame-pump and UI work. `TryManualPlay`, effects, RNG, hooks and commit remain
the real game's code.

## 2. The eight Markov fields: exact getters and P1v3 columns

| # | Field | Native getter / patch anchor | Fairness rule | P1v3 representation |
|---|---|---|---|---|
| 1 | `turn_number` | `PlayerCombatState.TurnNumber`, read P:13209; HUD already emits `["round"]` at P:10372 | public countable turn; never infer from hidden RNG | `combat.turn_state = VALUE`, `combat.turn` |
| 2 | `logical_amount` | `PowerModel.Amount` vs already-rendered `PowerModel.DisplayAmount` at P:15175 / P:10338 | emit only when `Amount == DisplayAmount`; otherwise `null` / MISSING | extension `$.status.logical_amount` (I64, owner=entity) |
| 3 | `affliction` | `CardModel.Affliction`, `AfflictionModel.Amount` at P:15294–15295 (hand) and P:16710–16713 (deck) | card face shows the exact amount; do not alias to enchant | extension `$.card.affliction_amount` (I64) and `$.card.affliction_id` (REF/TEXT); keep `enchant_*` separate |
| 4 | `boss_id` / `is_second_boss` | `RewardSetState.is_boss` P:15598; `Act.BossEncounter`/`SecondBossEncounter` P:16871, P:16888–16905 | map/reward page is public; A10 floor 49+ needs both witnesses | `run_bosses.def_id` + `order_index`; reward surface extension `$.reward.boss_id`, `$.reward.is_second_boss` |
| 5 | `cards_played_this_turn` | `CombatManager.Instance.History.Entries` P:5422–5423, 19244; reset at `OnTurnStarted` P:18382; count after `delivery.Delivered` P:13126 | **whitelist only `CardPlayStartedEntry`**; never export draw/shuffle events | extension `$.combat.cards_played_this_turn`, `$.combat.attacks/skills/powers_played_this_turn` |
| 6 | `free_travel` | `WingedBoots.TimesUsed` / `IsUsedUp` P:9102/9056/9124; `NativeMapReadProjection` P:8988/9102/9125; `RunContext` P:16826 | use counts are public; never hard-code 3 | `map.boots_state = VALUE`, `map.boots`; `$.map.free_travel_is_used_up` only when true |
| 7 | `replay_count` | `CardModel.BaseReplayCount` / `GetEnchantedReplayCount()`; render qualification P:5880; HUD `Projection` P:10290 | public card face; do not derive from hidden effect history | extension `$.card.replay_count` (I64) |
| 8 | `preview_by_target` | `NativeCardRenderTransaction` P:6947–6982; `NativePublicCardDetails` P:9629; HUD P:10377; old `damage_by_target` deleted P:15206–15262/15298 | use the game's own no-side-effect preview path; `hits_known=false` is explicit | `previews.action_idx/target_entity_idx/damage(_state)/block(_state)/flags`, uncapped |

P1v3 has fixed typed columns for the common state; genuinely variable future
fields use the extension table with `field_id` when registered, otherwise
`field_id = 0` plus the field-path text. A new public field is never silently
dropped and never gains a default.

### Fairness red lines (must stay fail-closed)

- Never export draw-pile order, shuffle seed, RNG state or future move id.
  `draw`/`deck` are canonical public multisets; `intent_history[]` contains only
  already-rendered intents and has **no `move_id`**.
- Never export private cumulative relic counters (Kusarigama / LastingCandy);
  only the already-rendered `%3` / `%2` display counter.
- Never export a health value when `IsHealthBarVisible == false` or
  `ShowsNumbers() == false`.
- Never read an un-`Populated` reward card (it consumes RNG).
- Only whitelist `CardPlayStartedEntry` from `CombatHistory.Entries`.
- `logical_amount` only when `Amount == DisplayAmount`.
- Keep the old Node Host as the oracle; a native frame is not admitted on
  "it decoded" alone. Reconcile bytes + catalog digest + action count against
  the Node golden path for the same decision, then sample 64-frame shadow runs.

## 3. `Sts2Headless` implements `INativeGameBridge`

The adapter is intentionally thin. `BuildFrame` is the only place that reads
native models; it must not mutate the game or consume RNG.

```diff
--- a/src/Sts2Headless/RunSimulator.cs
+++ b/src/Sts2Headless/RunSimulator.cs
@@
+internal sealed class Sts2NativeBridge : INativeGameBridge, INativeIntentSource
+{
+    private readonly RunSimulator _sim;
+    private readonly DefVocab _vocab;
+    private readonly P1ActionLowering _lowering;
+    private ulong _snapshot;
+    private ulong _controlToken;
+
+    public ulong SnapshotId => _snapshot;
+    public ulong ControlToken => _controlToken;
+
+    public P1v3Frame BuildFrame(P1v3FrameBuilder builder, DefVocab vocab)
+    {
+        // 1. Public scene/player/combat rows: existing NativeSelectorHud.Capture,
+        //    NativeMapReadProjection.Capture, PlayerSummary, but into typed rows.
+        // 2. The eight Markov rows from §2.
+        // 3. The already-rendered catalog; one-to-many reward lowering.
+        var catalog = CapturePublicCatalog();          // no hidden move ids
+        _lowering.Lower(builder, catalog,
+            new ActionBinding(_snapshot, _controlToken),
+            new ActionBinding(_snapshot, _controlToken));
+        return builder.Build();
+    }
+
+    public bool ApplyAction(int actionIndex)
+    {
+        // Existing exact native execution, no re-derivation of operands.
+        var delivered = _sim.ApplyCatalogIndex(actionIndex);
+        if (delivered) _snapshot++;
+        return delivered;
+    }
+
+    public bool LoadMapSave(ReadOnlySpan<byte> save)
+    {
+        // In-process only; never respawn the game process or reconnect the socket.
+        return _sim.LoadMapSaveInProcess(save);
+    }
+
+    public void Reset() => _sim.ResetRunInProcess();
+
+    public IReadOnlyList<NativeRenderedIntent> RenderedIntents() =>
+        _sim.AlreadyRenderedEnemyIntents(); // kind/def/label/incoming/hits/turn, no move id
+}
```

Wiring (patch anchors P:16839, P:12135, P:13126):

```diff
-            result = HandleCommand(sim, cmd);
+            result = HandleCommand(sim, cmd); // legacy JSON path: oracle only
@@
+            if (NativeDirectMode.Enabled)
+            {
+                using var session = new DirectHostSession(bridge, transport, writer, vocab);
+                var outcome = session.Step(); // capture -> frame -> action_index -> commit
+                if (outcome.Status == DirectReceiptStatus.Unknown)
+                    return Error("delivery unknown; never retried");
+            }
```

`BuildFrame` must call `builder.Build()` exactly once. The frame owns pooled
buffers and is valid until the next write/session step.

### 3.1 The eight fields in one capture pass

```csharp
private void CaptureMarkov(P1v3FrameBuilder b, Player player, ICombatState combat)
{
    var pcs = player.PlayerCombatState
        ?? throw new InvalidOperationException("no player combat state");

    // 1. turn_number: the public per-combat turn, beside the already-exported round.
    b.AddCombat(new CombatRow {
        EntityIdx = NativeDraft(b, player),
        RoundState = TriState.Value, Round = combat.RoundNumber,
        TurnState  = TriState.Value, Turn  = pcs.TurnNumber, // P:13209
        EnergyState = TriState.Value, Energy = pcs.Energy,
        StarsState = pcs.Stars > 0 ? TriState.Value : TriState.Missing,
        Stars = pcs.Stars, HpState = TriState.Value, Hp = player.Creature.CurrentHp,
        MaxHpState = TriState.Value, MaxHp = player.Creature.MaxHp,
        BlockState = TriState.Value, Block = player.Creature.Block,
    });

    foreach (var power in player.Creature.Powers) // P:15175 / P:10338
        if (power.Amount == power.DisplayAmount)  // exact, no clamped leak
            AddI64(b, "status", NativeDraft(b, power.Owner),
                   "$.status.logical_amount", power.Amount);

    foreach (var card in pcs.Hand.Cards.Concat(pcs.DrawPile.Cards)
                 .Concat(pcs.DiscardPile.Cards).Concat(pcs.ExhaustPile.Cards))
    {
        var draft = NativeDraft(b, card);
        if (card.Affliction is { } affliction) // P:15294 / P:16710
            AddI64(b, "card", draft, "$.card.affliction_amount",
                   affliction.Amount);
        AddI64(b, "card", draft, "$.card.replay_count",
               card.BaseReplayCount); // P:10290
    }

    // 4. boss_id / is_second_boss: run_bosses already carries the ordered pair;
    //    the reward page adds the exact witness fields.
    var bosses = new[] { _runState.Act?.BossEncounter, _runState.Act?.SecondBossEncounter };
    for (var index = 0; index < bosses.Length; index++)
        if (bosses[index]?.Id.Entry is { Length: > 0 } id)
            b.AddRunBoss(new RunBossRow { DefId = (ushort)_vocab.Id("enemy", id),
                DefKnown = 1, OrderIndex = (byte)(index + 1),
                NameRef = (uint)b.Texts.Add(id) });

    // 5. cards_played_this_turn: whitelist only CardPlayStartedEntry.
    var plays = combat.History.Entries.OfType<CardPlayStartedEntry>().ToArray();
    AddI64(b, "combat", NativeDraft(b, player),
           "$.combat.cards_played_this_turn", plays.Length);
    AddI64(b, "combat", NativeDraft(b, player),
           "$.combat.attacks_played_this_turn",
           plays.Count(p => p.Card.Type == CardType.Attack));

    // 6. free_travel: map.boots is the public used count; add the boolean only
    //    when the native item says it is used up.
    var boots = player.Relics.OfType<WingedBoots>().FirstOrDefault();
    if (boots is not null)
        AddBool(b, "map", NativeDraft(b, player),
                "$.map.free_travel_is_used_up", boots.IsUsedUp);

    // 7. replay_count is emitted above.  8. preview_by_target is emitted by
    //    P1ActionLowering from NativeCardRenderTransaction.PreviewNumbers:
    //    one uncapped NativePreview per alive public target.
}
```

`AddI64`/`AddBool` write an `ExtensionRow` with the registered field id and
`OwnerEntityIdx = cardOrEntityDraft + 1` (the builder remaps draft ids). The
field registry is append-only; an unregistered future path uses `field_id = 0`
plus the path text.

## 4. Exact hooks that remove the remaining native overhead

### 4.1 Delete the early duplicate `CombatPlayState` projection

Patch P:15199–15417 builds hand/enemies/piles, then P:15404 calls
`NativeSelectorHud.Capture` and P:15409–15415 overwrites those keys. The direct
path keeps only fields HUD does **not** provide:

```diff
@@ P:15199..15417
-        var aliveEnemiesForTargeting = combatState?.Enemies?...
-        var hand = pcs?.Hand?.Cards?.Select(... full card detail ...)
-        var enemies = combatState?.Enemies?... full enemy detail ...
-        var draw = ...; var discard = ...; var exhaust = ...;
+        // HUD call below is the single public projection. Keep only:
+        // index/stats/valid_target_refs and the affliction extension.
+        var nonHud = CaptureNonHudFields(player, combatState);
@@ P:15404
         var hud = NativeSelectorHud.Capture(player, combatState);
@@ P:15409..15415
-        result["enemies"] = hud["enemies"]; // overwrite only
+        result["enemies"] = hud["enemies"];
+        result["non_hud"] = nonHud;
```

### 4.2 `RunContext` map is conditional

```diff
@@ P:16839
-    private Dictionary<string, object?> RunContext(NativeMapReadResult? currentMap = null)
+    private Dictionary<string, object?> RunContext(bool includeMap = false,
+                                                   NativeMapReadResult? currentMap = null)
@@ P:16906
-        ctx["current_map"] = MapReadSummary(currentMap ?? NativeMapReadProjection.Capture(_runState));
+        if (includeMap)
+            ctx["current_map"] = MapReadSummary(
+                currentMap ?? NativeMapReadProjection.Capture(_runState));
```

Map scene call sites pass `includeMap:true`; every other decision pays zero map
projection (≈0.8–1.5 ms and ~12 KB per frame).

### 4.3 HUD / deck / preview memoisation

```diff
@@ P:10342 NativeSelectorHud.Capture
-        var hand = pcs.Hand.Cards.Select(...).ToArray();
+        // hand is always live (ordered semantic); draw/discard/exhaust/deck are
+        // canonical public multisets and may reuse the previous frame when the
+        // public multiset digest is unchanged.
+        var piles = NativePileMemo.Capture(pcs, _generation);
@@ P:16570 PlayerSummary
-        ["deck"] = player.Deck?.Cards... full render transaction per card ...
+        ["deck"] = PlayerDeckMemo.Capture(player, _deckGeneration);
@@ P:9531 / P:6947
-        var preview = NativeCardRenderTransaction.Run(card, ...); // preflight+render
+        var preview = NativeCardRenderTransaction.PreviewNumbers(card, target); // no texture/render
```

Cache keys are public `(definition id, upgrade level, enchant id/amount,
visible modifiers, target)` and a patch generation. A generation change
invalidates the memo; no hidden state is a key.

### 4.4 Remove the Godot frame pump / sleep / UI callbacks

The direct path does not run a render loop, does not `await ProcessFrame`, and
does not sleep-poll `WaitForActionExecutor` (P:12991/13006/13114). Settle is a
single commit condition signalled by the native delivery path:

```diff
@@ P:12135 Program loop
-            while (true) { await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame); ... }
+            while (running)
+            {
+                MainThreadWorkQueue.Drain();      // host control only
+                NativeCommitSignal.Wait(_timeout); // signalled by delivery/commit
+            }
@@ P:12991/13006/13114
-        WaitForActionExecutor();
+        WaitForNativeCommit(); // condition variable, deterministic settle
@@ P:9531/9576
-        NativeCardRenderTransaction.Run(...); // Godot render callbacks in headless mode
+        NativeCardRenderTransaction.PreviewNumbers(...); // numbers only, no UI callback
```

The real `TryManualPlay`/effect/RNG/hook path stays. Only the frame pump,
sleep-quantised polling and UI render callbacks are removed in headless direct
mode. The old pipeline keeps the pump; it is still the oracle.

### 4.5 Replace JSON/compact materialisation

```diff
@@ P:12317
-        var json = NativeJsonLineWriter.Serialize(data); // full public basis
-        WriteFrame(json);
+        var encoded = _p1Writer.Encode(_p1Frame);        // typed P1v3 bytes
+        _transport.Exchange(encoded.Bytes, snapshot, token);
@@ P:7452..7792
-        NativeCompactStateWriter.Root(...);              // full JSON -> compact scan
+        // retired on the direct path; retained only for the Node oracle.
```

This removes the 1.1 ms full JSON serialisation + 1.2 ms compact rebuild and
stops allocating the 6.5–7.9 MB/decision object graph.

## 5. What the C# component already guarantees

- `P1v3WireWriter`: 176-byte header, 30 tables in schema order, natural
  alignment, zero padding, CRC-32, SHA-256 observation/catalog digests;
  byte-for-byte accepted by `python/stpd/p1/v3/wire.py::unpack_wire_row` and
  re-packs identically.
- Canonical entity ordering by `(kind, public_key, canonical_tag)` and
  canonical `draw`/`deck` view ranks; hidden draw-order mutation is byte-identical.
- Explicit tri-state `0=N/A, 1=missing, 2=value` in every optional numeric column.
- Variable-length `(role, entity_ref)` operands; uncapped per-target previews.
- `P1ActionLowering`: combat targeted/untargeted/potion/end-turn, reward
  take -> one `reward.take_card` per alternative + `reward.skip`, shop
  buy/purge/leave, event choose/continue, select pick/confirm/skip, map move;
  snapshot/control-token binding fails closed before a single action is written.
- `DirectHostSession`: one binary Unix-socket round trip per step, `unknown`
  never retried, `not_started` retryable and tracked separately, `env_crash`
  isolated; K=4 rendered-intent ring with **zero hidden move id**; in-process
  `LoadMapSave` with no process respawn or reconnect.

Measured on the checked-in combat fixture (Apple Silicon, .NET 9, Debug):
≈24 µs/row encode, **0 bytes allocated/row after warmup**, 2,249 wire bytes,
8 actions / 4 previews. A draw-pile combat frame is 2,393 bytes. These are
encoder numbers, not the end-to-end native budget; end-to-end ≤5 core·ms still
requires the §4 hooks and the instrumented A/B in §6.

## 6. Measurement gates before claiming ≤5 core·ms

Instrument one native process (no simulator rewrite):

| Segment | Stopwatch | Gate |
|---|---|---|
| `CapturePublicFrame` (scene/player/combat/status/intents) | `capture_us` | p50 ≤ 1,200 µs |
| Eight Markov getters + action lowering | `markov_us` | p50 ≤ 400 µs |
| `P1v3WireWriter.Encode` | `encode_us` | p50 ≤ 60 µs, 0 B alloc/row |
| Socket send + action receive + native apply/commit | `step_us` | p50 ≤ 2,600 µs |
| Total | `native_core_ms` | **p50 ≤ 5.0 core·ms/request** |

Also record `bytes/row` (target ≈2–3 KB), `GC.GetAllocatedBytesForCurrentThread`
per request, `unknown/not_started/env_crash` counts, and `LoadMapSave` latency.
A regression above the gate blocks the direct path; the Node Host stays the
fallback and the oracle.

## 7. Rollout / rollback

1. Land the typed writer + lowering behind `NativeDirectMode.Enabled = false`.
2. Shadow-reconcile 64 frames against the Node golden path: wire decodes, catalog
   digest equal, action count equal, no unknown delivery.
3. Enable for one pool; A/B `native_core_ms`, `env.core_ms_per_row`,
   `train.rows_h`.
4. Roll back by disabling `NativeDirectMode`; the old Node Host and Python
   contract files are untouched.
