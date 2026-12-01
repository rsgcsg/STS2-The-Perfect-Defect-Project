import { validateInitialProgress } from "./native-baseline.mjs";
import { captureManagedPublicBasis } from "./managed-public-basis.mjs";
import { randomBytes, randomUUID } from "node:crypto";
import { canonicalizeEpisodeSeed } from "./episode-provenance.mjs";
import { assertManagedMapReady, ManagedMapContinueFailure, ManagedMapContinueUnknown, saveManagedMapContinue,
  validateManagedMapContinue } from "./managed-map-continue.mjs";
import { ManagedTextMenuSessionAdapter, MANAGED_TEXT_MENU_PROFILE } from "./managed-text-menu-map.mjs";
import { ManagedTextMenuV2SessionAdapter, MANAGED_TEXT_MENU_V2_PROFILE,
  MANAGED_TEXT_MENU_V2_CONTEXT_SCHEMA, isManagedTextStateOwner }
  from "./managed-text-menu-v2.mjs";

const TEXT_CONTEXT_SCHEMA = "sts2.player-environment/text-menu-observation-context-1";

function taintError(reason) {
  if (reason === "successor_projection_failed") return "managed_session_tainted_after_successor_projection_failure";
  if (reason === "compact_state_divergence") return "managed_session_tainted_after_compact_state_divergence";
  if (reason === "projection_memo_divergence") return "managed_session_tainted_after_projection_memo_divergence";
  return "managed_session_tainted_after_unknown";
}

/** One JSONL driver's raw and text commands over one exact Managed session. */
export class ManagedPeDriverSession {
  #started;
  #text;
  #textV2;
  #timeoutMs;
  #mountAttempted = false;
  #available = false;
  #closed = false;
  #requestedSeed = null;
  #gameContinuityId = null;
  // The adapter owns same-episode replay. This fence prevents a request ID from
  // being reintroduced under a new game continuity after a successful reset.
  #textRequestContinuity = new Map();
  #mutationRoutes = new Map();
  #control = null;
  #textV2OwnerKey = null;
  #controlGeneration = 0;
  #tail = Promise.resolve();
  #captureOrdinal = 0;
  #normalShutdown = null;
  #forcedShutdown = null;
  #mapContinueFailure = null;
  #episodeOrigin = null;

  constructor(started, { requestTimeoutMs = 10_000 } = {}) {
    if (started?.session == null || started?.runtime == null) {
      throw new TypeError("Managed driver requires one started session and runtime.");
    }
    this.#started = started;
    this.#text = new ManagedTextMenuSessionAdapter(started.session);
    this.#textV2 = new ManagedTextMenuV2SessionAdapter(started.session);
    this.#timeoutMs = requestTimeoutMs;
  }

  get closed() { return this.#closed; }

  status() {
    return {
      closed: this.#closed,
      episode_available: this.#available && !this.#closed,
      game_continuity_id: this.#closed ? null : this.#gameContinuityId,
      control_held: this.#control != null,
      control: this.#control == null ? null : {
        control_epoch: this.#control.epoch,
        runtime_instance_id: this.#control.runtimeInstanceId,
        game_continuity_id: this.#control.gameContinuityId
      },
      tainted: this.#started.session.tainted === true,
      taint_reason: this.#started.session.taintReason ?? null,
      map_continue_failure: this.#mapContinueFailure
    };
  }

  // EOF and force-close must interrupt an in-flight native request, rather
  // than joining the JSONL mutation queue that request is waiting on.
  #clearTextV2Owner() {
    this.#textV2.resetSelection();
    this.#textV2OwnerKey = null;
    if (this.#control != null) this.#control.textStateOwnerKey = null;
  }

  #bindTextV2Owner(request, intent) {
    let ownerId = request.text_state_owner;
    if (ownerId !== undefined && !isManagedTextStateOwner(ownerId)) {
      throw new Error("managed_text_state_owner_invalid");
    }
    if (ownerId === undefined && intent.sharedService) {
      // An ownerless shared claim may still serve a legacy text-menu-v1
      // caller, but it cannot preserve another caller's v2 intent state.
      // Never treat absence as a stable shared legacy owner.
      this.#clearTextV2Owner();
      return { ownerId: null, ownerKey: null };
    }
    if (ownerId === undefined && !intent.sharedService) {
      // JSONL/stdio has one local consumer. Its implicit identity is scoped to
      // this driver lifetime and is never used for a shared HTTP attachment.
      ownerId = "stdio:single-consumer";
    }
    if (ownerId === undefined) return { ownerId: null, ownerKey: null };
    const ownerKey = JSON.stringify([
      intent.principal, this.#started.runtime.adapterRuntimeInstanceId,
      this.#gameContinuityId, ownerId
    ]);
    if (ownerKey !== this.#textV2OwnerKey) {
      this.#textV2.resetSelection();
      this.#textV2OwnerKey = ownerKey;
    }
    return { ownerId: request.text_state_owner ?? null, ownerKey };
  }

  #requireTextV2Owner(intent) {
    if (!intent.sharedService) return;
    const ownerKey = this.#control?.textStateOwnerKey;
    if (ownerKey == null || ownerKey !== this.#textV2OwnerKey) {
      throw new Error("managed_text_state_owner_required");
    }
  }

  shutdown({ force = false } = {}) {
    if (!this.#closed) {
      this.#closed = true;
      this.#available = false;
      this.#gameContinuityId = null;
      this.#clearTextV2Owner();
      // Shutdown interrupts the queue. It revokes local admission without
      // claiming that an in-flight native mutation or release was confirmed.
      this.#control = null;
      this.#controlGeneration += 1;
    }
    if (force) {
      this.#forcedShutdown ??= this.#started.session.close({ force: true, timeoutMs: 1_000 });
      return this.#forcedShutdown;
    }
    if (this.#forcedShutdown != null) return this.#forcedShutdown;
    this.#normalShutdown ??= this.#started.session.close();
    return this.#normalShutdown;
  }

  #requireEpisode() {
    if (this.#closed) throw new Error("driver_closed");
    if (!this.#available || this.#gameContinuityId == null) {
      throw new Error("managed_episode_unavailable_reset_required");
    }
  }

  #requireExpectedEpisode(request) {
    if (Object.hasOwn(request, "expected_runtime_instance_id")
      && request.expected_runtime_instance_id !== this.#started.runtime.adapterRuntimeInstanceId) {
      throw new Error("stale_managed_runtime_instance");
    }
    if (Object.hasOwn(request, "expected_game_continuity_id")
      && request.expected_game_continuity_id !== this.#gameContinuityId) {
      throw new Error("stale_game_continuity");
    }
  }

  #claimMutationRoute(requestId, route) {
    if (typeof requestId !== "string" || requestId.length === 0) return;
    const earlier = this.#mutationRoutes.get(requestId);
    if (earlier != null && earlier !== route) {
      throw new Error("mutation_request_id_conflict_between_routes");
    }
    this.#mutationRoutes.set(requestId, route);
  }

  #requireControlIntent(intent) {
    if (intent.generation !== this.#controlGeneration) {
      throw new Error("managed_control_intent_stale");
    }
    if (this.#control == null) {
      if (intent.token != null || intent.epoch != null) {
        throw new Error("managed_control_credential_stale");
      }
      return;
    }
    if (intent.token !== this.#control.token || intent.epoch !== this.#control.epoch
      || this.#control.runtimeInstanceId !== this.#started.runtime.adapterRuntimeInstanceId
      || this.#control.gameContinuityId !== this.#gameContinuityId) {
      throw new Error("managed_control_not_authorized");
    }
  }

  handle(request, { principal = "stdio", sharedService = false } = {}) {
    if (sharedService && principal !== "client" && principal !== "manager") {
      throw new TypeError("Managed shared service principal is invalid.");
    }
    // Capture admission before queuing. A request offered under an earlier
    // owner/free state must not become valid after release or a new claim.
    const intent = {
      generation: this.#controlGeneration,
      token: request?.control_token ?? null,
      epoch: request?.control_epoch ?? null,
      principal: sharedService ? principal : "stdio",
      sharedService
    };
    const next = this.#tail.then(() => this.#handle(request, intent));
    this.#tail = next.catch(() => undefined);
    return next;
  }

  async #handle(request, intent) {
    if (this.#closed) throw new Error("driver_closed");
    const requestId = request?.request_id ?? null;
    switch (request?.command) {
      case "performance": {
        if (intent.sharedService && intent.principal !== "manager")
          throw new Error("managed_performance_manager_required");
        this.#requireEpisode(); this.#requireExpectedEpisode(request);
        if (Object.keys(request).some(key => !["command", "request_id", "expected_runtime_instance_id", "expected_game_continuity_id"].includes(key)))
          throw new Error("managed_performance_fields_invalid");
        return { type: "performance_result", request_id: requestId,
          stages: this.#started.session.performance(),
          native_process: await this.#started.session.processMetrics(this.#timeoutMs) };
      }
      case "reset": {
        if (this.#mapContinueFailure) throw new Error(this.#mapContinueFailure);
        this.#requireControlIntent(intent);
        this.#requireExpectedEpisode(request);
        if (request.initial_progress != null && intent.sharedService && intent.principal !== "manager")
          throw new Error("managed_initial_progress_manager_required");
        const initialProgress = validateInitialProgress(request.initial_progress);
        const seed = canonicalizeEpisodeSeed(request.seed);
        // reset_run first destroys the old simulator. A failed/unknown reset
        // cannot leave either public action route bound to that old episode.
        const reset = this.#mountAttempted;
        this.#mountAttempted = true;
        this.#available = false;
        this.#gameContinuityId = null;
        this.#requestedSeed = null;
        this.#clearTextV2Owner();
        // A reset may replace the native simulator even when it fails. Neither
        // outcome can carry the old episode's controller into the new one.
        this.#control = null;
        this.#controlGeneration += 1;
        // compact_check_all (fast_chain R7 game): every compact frame gets the full check.
        const snapshot = await this.#started.session.mount({
          seed, reset, initialProgress, timeoutMs: this.#timeoutMs,
          ...(request.compact_check_all === true ? { compactCheckAll: true } : {})
        });
        if (this.#closed) throw new Error("driver_closed_during_reset");
        this.#requestedSeed = seed;
        this.#episodeOrigin = { kind: "seed" };
        this.#gameContinuityId = `managed_episode_${randomUUID().replaceAll("-", "")}`;
        this.#available = true;
        return { type: "reset_result", request_id: requestId, snapshot };
      }
      case "save_map": {
        if (this.#control != null) throw new Error("managed_control_held");
        this.#requireControlIntent(intent);
        this.#requireEpisode(); this.#requireExpectedEpisode(request);
        try {
          const save = await saveManagedMapContinue(this.#started, request.path, this.#timeoutMs);
          save.parent_runtime_instance_id = this.#started.runtime.adapterRuntimeInstanceId;
          save.parent_game_continuity_id = this.#gameContinuityId;
          return { type: "save_map_result", request_id: requestId, save,
            game_continuity_id: this.#gameContinuityId };
        } catch (cause) {
          if (cause instanceof ManagedMapContinueFailure) {
            this.#mapContinueFailure = cause.message;
            this.#available = false; this.#gameContinuityId = null;
            this.#clearTextV2Owner();
          }
          throw cause;
        }
      }
      case "load_map": {
        if (this.#mapContinueFailure) throw new Error(this.#mapContinueFailure);
        if (this.#mountAttempted) throw new Error("managed_map_continue_fresh_process_required");
        if (this.#control != null) throw new Error("managed_control_held");
        this.#requireControlIntent(intent); this.#requireExpectedEpisode(request);
        const save = validateManagedMapContinue(this.#started, request.save);
        this.#available = false; this.#gameContinuityId = null; this.#requestedSeed = null;
        this.#clearTextV2Owner(); this.#control = null; this.#controlGeneration += 1;
        this.#mountAttempted = true;
        let loaded = false;
        try {
          const snapshot = await this.#started.session.restoreMapSave({ path: save.path,
            timeoutMs: this.#timeoutMs, ...(request.compact_check_all === true ? { compactCheckAll: true } : {}) });
          loaded = true;
          await assertManagedMapReady(this.#started, this.#timeoutMs, save);
          validateManagedMapContinue(this.#started, save);
          if (this.#closed) throw new Error("driver_closed_during_map_restore");
          this.#requestedSeed = save.seed;
          this.#episodeOrigin = { kind: "map_continue_save", save_sha256: save.sha256,
            candidate: save.candidate, act: save.act, floor: save.floor,
            parent_runtime_instance_id: save.parent_runtime_instance_id,
            parent_game_continuity_id: save.parent_game_continuity_id };
          this.#gameContinuityId = `managed_episode_${randomUUID().replaceAll("-", "")}`;
          this.#available = true;
          return { type: "load_map_result", request_id: requestId, snapshot,
            game_continuity_id: this.#gameContinuityId, source: { kind: "map_continue_save", save } };
        } catch (cause) {
          const failure = loaded ? new ManagedMapContinueFailure("managed_map_continue_restored_unverified", { cause })
            : cause?.message === "managed_map_restore_not_map" ? new ManagedMapContinueFailure("managed_map_continue_native_load_failed", { cause })
            : new ManagedMapContinueUnknown(cause);
          this.#mapContinueFailure = failure.message;
          throw failure;
        }
      }
      case "capture": {
        if (Object.keys(request).some(key => !["command", "request_id", "expected_runtime_instance_id", "expected_game_continuity_id", "settled_relic_counters", "full_check", "refresh_incomplete_combat"].includes(key))
            || request.settled_relic_counters !== undefined && typeof request.settled_relic_counters !== "boolean"
            || request.full_check !== undefined && typeof request.full_check !== "boolean"
            || request.refresh_incomplete_combat !== undefined && typeof request.refresh_incomplete_combat !== "boolean")
          throw new Error("managed_capture_fields_invalid");
        this.#requireEpisode(); this.#requireExpectedEpisode(request);
        await this.#started.session.refreshSettling({ timeoutMs: this.#timeoutMs,
          refreshIncompleteCombat: request.refresh_incomplete_combat === true });
        this.#requireEpisode();
        const full = captureManagedPublicBasis(this.#started.session, {
          generationId: this.#started.runtime.adapterRuntimeInstanceId,
          gameContinuityId: this.#gameContinuityId, ordinal: ++this.#captureOrdinal,
          settledRelicCounters: request.settled_relic_counters === true, fullCheck: request.full_check !== false });
        return { type: "capture_result", request_id: requestId, full };
      }
      case "observe":
        this.#requireEpisode();
        await this.#started.session.refreshSettling({ timeoutMs: this.#timeoutMs });
        this.#requireEpisode();
        return { type: "observe_result", request_id: requestId,
          snapshot: this.#started.session.observe() };
      case "read":
        this.#requireEpisode();
        return { type: "read_result", request_id: requestId,
          read: this.#started.session.read({
            readId: request.read_id, expectedSnapshotId: request.expected_snapshot_id
          }) };
      case "step":
        if (Object.keys(request).some(key => !["command", "request_id", "mutation_request_id", "expected_snapshot_id", "bound_action_id", "control_token", "control_epoch", "expected_runtime_instance_id", "expected_game_continuity_id"].includes(key))) throw new Error("managed_step_fields_invalid");
        this.#requireExpectedEpisode(request);
        this.#requireControlIntent(intent);
        this.#requireEpisode();
        if (this.#started.session.tainted === true) {
          throw new Error(taintError(this.#started.session.taintReason));
        }
        this.#claimMutationRoute(request.mutation_request_id, "raw");
        this.#clearTextV2Owner();
        return { type: "step_result", request_id: requestId,
          receipt: await this.#started.session.submit({
            requestId: request.mutation_request_id,
            expectedSnapshotId: request.expected_snapshot_id,
            boundActionId: request.bound_action_id,
            timeoutMs: this.#timeoutMs
          }) };
      case "text_observe": {
        if (request.require_control === true) this.#requireControlIntent(intent);
        this.#requireEpisode();
        const profile = request.input_profile ?? MANAGED_TEXT_MENU_PROFILE;
        if (profile !== MANAGED_TEXT_MENU_PROFILE && profile !== MANAGED_TEXT_MENU_V2_PROFILE) {
          throw new TypeError("Unsupported text-menu input_profile.");
        }
        if (profile === MANAGED_TEXT_MENU_V2_PROFILE) this.#requireTextV2Owner(intent);
        await this.#started.session.refreshSettling({ timeoutMs: this.#timeoutMs });
        this.#requireEpisode();
        const context = {
          schema: profile === MANAGED_TEXT_MENU_V2_PROFILE
            ? MANAGED_TEXT_MENU_V2_CONTEXT_SCHEMA : TEXT_CONTEXT_SCHEMA,
          snapshot: profile === MANAGED_TEXT_MENU_V2_PROFILE
            ? this.#textV2.observe() : this.#text.observe(),
          game_continuity_id: this.#gameContinuityId
        };
        return { type: "text_observe_result", request_id: requestId, context };
      }
      case "text_submit": {
        this.#requireControlIntent(intent);
        this.#requireEpisode();
        const profile = request.input_profile ?? MANAGED_TEXT_MENU_PROFILE;
        if (profile !== MANAGED_TEXT_MENU_PROFILE && profile !== MANAGED_TEXT_MENU_V2_PROFILE) {
          throw new TypeError("Unsupported text-menu input_profile.");
        }
        if (request.expected_game_continuity_id !== this.#gameContinuityId) {
          throw new Error("stale_game_continuity");
        }
        if (profile === MANAGED_TEXT_MENU_V2_PROFILE) this.#requireTextV2Owner(intent);
        const mutationId = request.mutation_request_id;
        if (typeof mutationId !== "string" || mutationId.length === 0) {
          throw new TypeError("text_submit requires mutation_request_id.");
        }
        const earlier = this.#textRequestContinuity.get(mutationId);
        if (earlier != null && earlier !== this.#gameContinuityId) {
          throw new Error("text_request_id_conflict_across_episodes");
        }
        this.#claimMutationRoute(mutationId, profile);
        this.#textRequestContinuity.set(mutationId, this.#gameContinuityId);
        if (profile !== MANAGED_TEXT_MENU_V2_PROFILE) this.#clearTextV2Owner();
        let result;
        try {
          result = await (profile === MANAGED_TEXT_MENU_V2_PROFILE ? this.#textV2 : this.#text).submit({
            request_id: mutationId,
            expected_snapshot_id: request.expected_snapshot_id,
            action_id: request.action_id,
            input_profile: profile,
            timeout_ms: this.#timeoutMs
          });
        } catch (cause) {
          if (this.#started.session.tainted === true) this.#clearTextV2Owner();
          throw cause;
        }
        if (result.status === "unknown") this.#clearTextV2Owner();
        return { type: "text_submit_result", request_id: requestId, result };
      }
      case "claim_control": {
        this.#requireEpisode();
        this.#requireExpectedEpisode(request);
        if (this.#started.session.tainted === true) {
          throw new Error(taintError(this.#started.session.taintReason));
        }
        if (this.#control != null) throw new Error("managed_control_held");
        if (intent.generation !== this.#controlGeneration) {
          throw new Error("managed_control_intent_stale");
        }
        const runtimeInstanceId = this.#started.runtime.adapterRuntimeInstanceId;
        if (typeof runtimeInstanceId !== "string" || runtimeInstanceId.length === 0) {
          throw new Error("managed_control_runtime_identity_unavailable");
        }
        const { ownerId, ownerKey } = this.#bindTextV2Owner(request, intent);
        const control = {
          token: randomBytes(32).toString("hex"),
          epoch: randomUUID(),
          runtimeInstanceId,
          gameContinuityId: this.#gameContinuityId,
          textStateOwnerId: ownerId,
          textStateOwnerKey: ownerKey
        };
        this.#control = control;
        this.#controlGeneration += 1;
        return { type: "claim_control_result", request_id: requestId,
          control_token: control.token, control_epoch: control.epoch,
          runtime_instance_id: control.runtimeInstanceId,
          game_continuity_id: control.gameContinuityId,
          ...(request.text_state_owner === undefined ? {} : {
            text_state_owner: control.textStateOwnerId
          }) };
      }
      case "release_control": {
        if (intent.generation !== this.#controlGeneration) {
          throw new Error("managed_control_intent_stale");
        }
        if (this.#control == null) throw new Error("managed_control_not_held");
        this.#requireControlIntent(intent);
        const control = this.#control;
        this.#control = null;
        this.#controlGeneration += 1;
        return { type: "release_control_result", request_id: requestId,
          status: "released", control_epoch: control.epoch,
          runtime_instance_id: control.runtimeInstanceId,
          game_continuity_id: control.gameContinuityId };
      }
      case "episode_identity": {
        this.#requireEpisode();
        const runIdentity = await this.#started.runtime.process.request(
          { cmd: "run_identity" }, this.#timeoutMs
        );
        return { type: "episode_identity_result", request_id: requestId,
          identity: {
            candidate_build: this.#started.runtime.build,
            runtime_identity: this.#started.runtime.runtimeIdentity,
            adapter_runtime_instance_id: this.#started.runtime.adapterRuntimeInstanceId,
            environment_fingerprint: this.#started.environmentFingerprint,
            initial_progress: runIdentity?.initial_progress ?? null,
            episode_provenance: {
              origin: this.#episodeOrigin,
              verdict: runIdentity?.type === "run_identity"
                && runIdentity.active === true
                && runIdentity.seed === this.#requestedSeed
                ? "provenance_pass" : "provenance_incomplete",
              requested_seed: this.#requestedSeed,
              actual_seed: runIdentity?.seed ?? null,
              runtime_instance_id: this.#started.runtime.adapterRuntimeInstanceId
            }
          } };
      }
      case "close":
        return { type: "close_result", request_id: requestId,
          exit: await this.shutdown() };
      default:
        throw new Error(`Unsupported driver command: ${String(request?.command)}`);
    }
  }
}
