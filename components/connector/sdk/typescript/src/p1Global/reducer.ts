import { abandonIntention, boundAbandonIntention, completeAbandonConfirmation, completeAbandonIntention, matchesAbandonIntention, type AbandonIntention } from "./abandonForward.js";
import { reprojectSettledRelicCounters, type SettledRelicCounterProjection } from "../settledRelicCounters.js";
import { decodePlayerRead } from "../protocol.js";
import { decodePublicSourceSnapshot as decodePlayerSnapshot, passedPublicBasisLightCheck } from "../publicBasis.js";
import { hasFinitePublicNumbers } from "../publicCombat.js";
import { completeCombatSurface, completeCombat, completeDeck, completeMap, completePiles, completeSelector, completePublicUpgradePreview } from "./admission.js";
import { canonicalJson, canonicalJsonExceedsBytes, isObject } from "./canonical.js";
import { deepFrozen } from "./deepFrozen.js";
import { persistentVisibleStateSchema } from "../visibleState.js";
import { projectCombatContext } from "./combatProjection.js";
import { createPublicIdentityPolicy } from "./publicIdentity.js";
import { publicPath, type PublicPath } from "./publicPath.js";
import { completeSelectorFacts, selectorOperation, selectorIntention, matchesSelectorIntention,
  type SelectorIntention } from "./selectorForward.js";
import { completeRewardSurface, completeRewardGroup, structuralRewardGroup, completeCardRewardSurface, rewardGroupIntentions,
  rewardWorldFacts, matchesRewardIntention, type RewardIntention } from "./rewardForward.js";
import { shopWorldFacts } from "./shopForward.js";
import {
  P1G_INFORMATION_SHAPES, P1G_NONCOMBAT_POTION_SCENES, P1G_LIMITS, P1G_OBSERVATION_SCHEMA, P1G_PROFILE, P1G_REVISION,
  type Availability, type HostKind, type P1Choice, type P1Commitments, type P1Observation,
  type P1Part, type SceneFamily
} from "./contracts.js";

/**
 * The single shared P1 semantic core. Pure and deterministic: the live runner and the
 * offline converter call the same functions on the same recorded bytes and must
 * produce byte-identical observations. Hosts contribute native facts and bindings only.
 */

export interface ReadCapture {
  readonly read_id: string;
  readonly kind: string;
  /** Exact decoded read-1 response, or null when the read failed. */
  readonly response: unknown | null;
  readonly error: string | null;
}

export interface P1Basis {
  /** Exact snapshot-1 as delivered by the Host (observe result or receipt successor). */
  readonly snapshot: unknown;
  /** Optional PB3 same-capture native witness; ignored by frozen r1.5/r1.6. */
  readonly settled_relic_counters?: unknown;
  /** Every Read the snapshot advertises, captured against that snapshot id. */
  readonly reads: readonly ReadCapture[];
}

export interface RewardLedger {
  readonly page: number;
  readonly owner?: string | null;
  /** group key -> declined (irreversible P1 commitment for this reward page). */
  readonly declined: readonly string[];
  readonly left: boolean;
  /** Group key the Agent opened and whose card choice is currently displayed. */
  readonly open_group: string | null;
}

export interface P1SessionState {
  readonly revision: P1Observation["revision"];
  readonly episode_id: string;
  readonly host_kind: HostKind;
  readonly occurrence: number;
  readonly last_snapshot_id: string | null;
  /** Digest of the P1 commitments at the last observation: a commitment change is a new occurrence. */
  readonly last_commitments: string | null;
  readonly aliases: Readonly<Record<string, string>>;
  readonly alias_counts: Readonly<Record<string, number>>;
  readonly reward_pages: number;
  readonly reward: RewardLedger | null;
}

export interface NativeStep {
  readonly bound_action_id: string;
  readonly verb: string;
  readonly label: string;
}

/** A declared continuation inside one already chosen P1 intention. */
export interface FollowRule {
  readonly rule_id: "upgrade_confirm" | "enchant_confirm" | "card_reward_select" | "selector_preview_confirm" | "reward_completion_proceed" | "reward_intention" | "selector_intention" | "shop_leave" | "abandon_intention";
  readonly expect_native_kind: string;
  readonly expect_verb: string;
  /** Optional folds stop silently (intention completed) when the successor is not the expected stage. */
  readonly optional: boolean;
}

export type Commitment = "decline_group" | "consume_group" | "decline_open_group" | "leave_reward_page"
  | "open_group" | "consume_open_group";

export interface Lowering {
  /** Private continuation interpretation; absent on frozen revisions. */
  readonly p1_revision?: "r1.7" | "r1.8" | "r1.9";
  /** First native step; null for a pure P1 commitment that performs no native input. */
  readonly first: NativeStep | null;
  /** Offline execution evidence only; never a public dispatch binding. */
  readonly native_input_key?: string;
  readonly follow: readonly FollowRule[];
  /** Applied after the intention's native steps are known delivered (or at once for pure commitments). */
  readonly commitment: Commitment | null;
  readonly group_key: string | null;
  /** For reward.take_card: the previewed option to verify on the opened native selection. */
  readonly option_index: number | null;
  readonly option_definition: string | null;
  /** Private native entity of the previewed option, when the Host keeps it stable across pages. */
  readonly option_entity: string | null;
  /** Frozen full public card state for an exact stable-instance continuation. */
  readonly option_public: string | null;
  readonly abandon_intention?: AbandonIntention;
  readonly reward_intention?: RewardIntention;
  readonly selector_intention?: SelectorIntention;
  readonly shop_leave?: { readonly owner: string; readonly world: string; readonly context: string };
}

export interface ExcludedNative { readonly bound_action_id: string; readonly verb: string; readonly label: string; readonly rule: string }

export interface Reduction {
  /** Private derivation receipt, never included in observation/modelView. */
  readonly settled_relic_counter_projection?: SettledRelicCounterProjection;
  readonly state: P1SessionState;
  readonly observation: P1Observation;
  /** Private: never sent to the Agent. */
  readonly lowering: Readonly<Record<string, Lowering>>;
  /** Declared forced input (exactly one meaningful opportunity, mechanism-qualified). */
  readonly forced_choice_id: string | null;
  /** Private audit: native inputs not offered, with the declared rule. */
  readonly excluded: readonly ExcludedNative[];
  readonly complete: boolean;
  readonly missing: readonly string[];
}

export function createSession(episodeId: string, hostKind: HostKind, revision: P1Observation["revision"] = P1G_REVISION): P1SessionState {
  if (!["r1.5", "r1.6", "r1.7", "r1.8", "r1.9"].includes(revision)) throw new Error("unsupported_p1_revision");
  return { revision, episode_id: episodeId, host_kind: hostKind, occurrence: 0, last_snapshot_id: null, last_commitments: null,
    aliases: {}, alias_counts: {}, reward_pages: 0, reward: null };
}

const FAMILY: Readonly<Record<string, SceneFamily>> = {
  combat_turn: "combat",
  combat_hand_card_selection: "selector", card_selection: "selector", card_bundle_selection: "selector",
  native_combat_pile_selection: "selector", native_deck_card_selection: "selector", native_generated_card_choice: "selector",
  native_simple_card_selection: "selector", deck_transform_selection: "selector", deck_card_selection: "selector",
  deck_upgrade_selection: "upgrade", deck_enchant_selection: "enchant",
  card_reward_selection: "card_reward", reward_claim: "reward", reward_completion: "reward",
  map_navigation: "map", event_option: "event", event_dialogue: "event", abandon_run_confirmation: "event", crystal_sphere: "event",
  shop_inventory: "shop", shop_room: "shop", rest_site: "rest",
  treasure_room: "treasure", treasure_chest: "treasure", treasure_relic_selection: "treasure", treasure_completion: "treasure", relic_choice: "relic_choice", native_boss_relic_selection: "relic_choice",
  tutorial: "other", potion_popup: "other", game_over: "terminal"
};

/** Verb-level semantics per family, used when no exact (kind, verb, role) row exists. */
const FAMILY_VERB: Readonly<Record<string, Readonly<Record<string, string>>>> = {
  selector: { select: "selector.choose", skip: "selector.skip", confirm: "selector.confirm", cancel: "selector.cancel",
    deselect: "selector.deselect", close: "selector.cancel", activate: "selector.choose" },
  upgrade: { select: "upgrade.choose", confirm: "upgrade.confirm", cancel: "upgrade.back", close: "upgrade.back",
    deselect: "upgrade.deselect" },
  enchant: { select: "enchant.choose", confirm: "enchant.confirm", cancel: "enchant.back", close: "enchant.back",
    deselect: "enchant.deselect" },
  card_reward: { select: "card_reward.take", skip: "card_reward.decline", activate: "card_reward.alternative" },
  event: { activate: "event.choose", select: "event.choose", confirm: "event.continue" },
  shop: { activate: "shop.activate", close: "shop.leave", open: "shop.open" },
  rest: { activate: "rest.choose" },
  treasure: { activate: "treasure.activate", open: "treasure.open", skip: "treasure.skip", select: "treasure.take" },
  relic_choice: { select: "relic.choose", activate: "relic.choose", skip: "relic.skip" },
  map: { activate: "map.travel" },
  other: { activate: "other.continue", confirm: "other.continue", skip: "other.skip" }
};

/** (native kind, verb, subject role) -> P1 kind. Anything else stays offered as native.* (mapped=false). */
const KIND_TABLE: Readonly<Record<string, string>> = {
  "combat_turn|play|playable_card": "combat.play_card",
  "combat_turn|use|usable_potion": "potion.use",
  "combat_turn|discard|discardable_potion": "potion.discard",
  "combat_turn|activate|usable_potion": "potion.discard",
  "combat_turn|activate|discardable_potion": "potion.discard",
  "combat_turn|end_turn|": "combat.end_turn",
  "map_navigation|activate|option": "map.travel",
  "treasure_chest|activate|treasure_room": "treasure.open",
  "treasure_relic_selection|select|relic": "treasure.take",
  "treasure_relic_selection|skip|treasure_room": "treasure.skip",
  "treasure_completion|close|treasure_room": "treasure.proceed",
  "reward_claim|activate|reward": "reward.claim",
  "reward_claim|activate|discardable_potion": "potion.discard",
  "potion_popup|activate|potion": "potion.discard",
  "potion_popup|use|potion": "potion.use",
  "reward_claim|activate|": "reward.leave",
  "reward_claim|skip|": "reward.leave",
  "reward_completion|activate|combat_room": "reward.proceed",
  "card_reward_selection|select|card": "card_reward.take",
  "card_reward_selection|skip|card_reward_alternative": "card_reward.decline",
  "card_selection|select|card": "selector.choose",
  "card_selection|skip|": "selector.skip",
  "card_selection|confirm|": "selector.confirm",
  "card_selection|deselect|card": "selector.deselect",
  "card_selection|cancel|": "selector.cancel",
  "card_bundle_selection|select|bundle": "selector.choose",
  "card_bundle_selection|confirm|bundle": "selector.finish",
  "card_bundle_selection|confirm|selected_bundle": "selector.finish",
  "combat_hand_card_selection|select|card": "selector.choose",
  "combat_hand_card_selection|deselect|card": "selector.deselect",
  "combat_hand_card_selection|confirm|": "selector.confirm",
  "combat_hand_card_selection|cancel|": "selector.cancel",
  "deck_upgrade_selection|select|card": "upgrade.choose",
  "deck_upgrade_selection|open|card": "upgrade.preview",
  "deck_upgrade_selection|activate|": "upgrade.toggle_preview",
  "deck_card_selection|open|card": "selector.preview",
  "deck_enchant_selection|open|card": "enchant.preview",
  "deck_enchant_selection|select|card": "enchant.choose",
  "deck_enchant_selection|confirm|": "enchant.confirm",
  "deck_enchant_selection|cancel|": "enchant.back",
  "deck_upgrade_selection|confirm|": "upgrade.confirm",
  "deck_upgrade_selection|cancel|": "upgrade.back",
  "event_option|activate|option": "event.choose",
  "rest_site|activate|rest_option": "rest.choose",
  "rest_site|activate|rest_room": "rest.proceed",
  "shop_inventory|activate|shop_card": "shop.buy",
  "shop_inventory|activate|shop_potion": "shop.buy",
  "shop_inventory|activate|shop_relic": "shop.buy",
  "shop_inventory|activate|shop_service": "shop.service",
  "shop_inventory|close|": "shop.leave",
  // Reference spells the same native "Close shop inventory" input as cancel.
  "shop_inventory|cancel|": "shop.leave",
  "shop_room|activate|": "shop.leave"
};

// r1.2 selectors append originals irreversibly. Finish commits the current
// selection through a currently offered native completion; empty Finish declines.

/** Continue-only inputs: the native room/page referent they name carries no decision content. */
const SUBJECTLESS_KINDS: ReadonlySet<string> = new Set(["reward.proceed", "reward.leave", "reward.leave_remaining", "rest.proceed",
  "selector.finish", "upgrade.finish", "enchant.finish", "shop.open", "shop.leave"]);

// Singleton choices remain Agent choices; automatic mandatory input is not inferred from count.

/* The session alias table, copied on write. `base` is the previous state's table (or, for a table
 * this reducer did not build, an own-key copy of it as before); new aliases go to `added`. A lookup
 * answers exactly what the old per-reduction copy with every anonymous id deleted answered. */
interface AliasWork {
  base: Readonly<Record<string, string>>; baseOwn: boolean; added: Map<string, string>; counts: Record<string, number>;
  policy: ReturnType<typeof createPublicIdentityPolicy>; anonymous: Set<string>;
  anonymousViews: { root: string; label: string; aliases: Map<string, string> }[];
}

function aliasFor(work: AliasWork, id: string, path = ""): string {
  if (work.anonymous.has(id)) {
    const view = work.anonymousViews.find(view => path === view.root || path.startsWith(view.root + ".") || path.startsWith(view.root + "["));
    if (view) {
      const existing = view.aliases.get(id);
      if (existing) return existing;
      const alias = `a_${view.label}_${view.aliases.size + 1}`;
      view.aliases.set(id, alias);
      return alias;
    }
  }
  const existing = aliasOf(work, id);
  if (existing) return existing;
  // Source token spelling/counters never select a model-visible alias.
  const prefix = "e";
  const next = (work.counts[prefix] ?? 0) + 1;
  work.counts[prefix] = next;
  const alias = `${prefix}${next}`;
  work.added.set(id, alias);
  return alias;
}

const hasOwnId = Object.prototype.hasOwnProperty;
/** Alias tables built by this reducer: frozen plain objects of own enumerable string entries. */
const OWN_ALIAS_TABLES = new WeakSet<object>();
function aliasOf(work: AliasWork, id: string): string | undefined {
  const added = work.added.get(id);
  if (added !== undefined) return added;
  return !work.anonymous.has(id) && hasOwnId.call(work.base, id) ? work.base[id] : undefined;
}
/** The next state's table: the previous table minus anonymous ids, then the new aliases in order. */
function nextAliases(work: AliasWork): Readonly<Record<string, string>> {
  let unchanged = work.baseOwn && work.added.size === 0;
  if (unchanged) for (const id of work.anonymous) if (hasOwnId.call(work.base, id)) { unchanged = false; break; }
  if (unchanged) return work.base;
  const entries = Object.entries(work.base).filter(([id]) => !work.anonymous.has(id));
  for (const entry of work.added) if (!work.anonymous.has(entry[0])) entries.push(entry);
  // Frozen, so reusing the same table in the next state is exactly a fresh copy of it.
  const table = Object.freeze(Object.fromEntries(entries));
  OWN_ALIAS_TABLES.add(table);
  return table;
}

function collectIds(value: unknown, ids: Set<string>, policy: AliasWork["policy"], path: PublicPath, declarationsOnly = false): void {
  if (typeof value === "string") {
    const relation = policy.relationAt(path);
    if (relation && (!declarationsOnly || relation === "declared")) ids.add(value);
    return;
  }
  if (value === null || typeof value !== "object" || !policy.subtreeAt(path)) return;
  if (Array.isArray(value)) { value.forEach((item, index) => collectIds(item, ids, policy, path.item(index), declarationsOnly)); return; }
  if (isObject(value)) for (const key of Object.keys(value).sort())
    collectIds(value[key], ids, policy, path.field(key), declarationsOnly);
}

/** What aliasTree and stripIds give for a subtree where no path has a relation (subtreeAt false). */
function sortedCopy(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortedCopy);
  if (isObject(value)) {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value).sort()) out[key] = sortedCopy(value[key]);
    return out;
  }
  return value;
}

/** Alias only paths owned by the public schema; all other facts remain literal. */
function aliasTree(value: unknown, work: AliasWork, path: string | PublicPath): unknown {
  const node = typeof path === "string" ? publicPath(path) : path;
  if (typeof value === "string") return work.policy.relationAt(node) ? aliasFor(work, value, node.path) : value;
  if (value !== null && typeof value === "object" && !work.policy.subtreeAt(node)) return sortedCopy(value);
  if (Array.isArray(value)) return value.map((item, index) => aliasTree(item, work, node.item(index)));
  if (isObject(value)) {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value).sort()) out[key] = aliasTree(value[key], work, node.field(key));
    return out;
  }
  return value;
}

function stripIds(value: unknown, policy: AliasWork["policy"], path: string | PublicPath): unknown {
  const node = typeof path === "string" ? publicPath(path) : path;
  if (typeof value === "string") return policy.relationAt(node) ? "" : value;
  if (value !== null && typeof value === "object" && !policy.subtreeAt(node)) return sortedCopy(value);
  if (Array.isArray(value)) return value.map((item, index) => stripIds(item, policy, node.item(index)));
  if (isObject(value)) {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value).sort()) out[key] = stripIds(value[key], policy, node.field(key));
    return out;
  }
  return value;
}

/**
 * Unordered multisets are presented canonically so no hidden order survives: by public
 * content, then by an already assigned public alias (never by the Host's list position).
 */
function canonicalMultiset(cards: readonly unknown[], work: AliasWork, path: string): unknown[] {
  const key = (card: unknown) => {
    const entity = isObject(card) && typeof card.entity_id === "string" ? card.entity_id : "";
    const alias = work.anonymous.has(entity) ? "" : aliasOf(work, entity) ?? "";
    return `${canonicalJson(stripIds(card, work.policy, `${path}[0]`))}\u0000${alias.padStart(12, "0")}`;
  };
  // Each card's key is computed once; aliases do not change while sorting.
  const keys = new Map<unknown, string>();
  const keyOf = (card: unknown) => { let value = keys.get(card); if (value === undefined) keys.set(card, value = key(card)); return value; };
  return [...cards].sort((a, b) => { const left = keyOf(a); const right = keyOf(b); return left < right ? -1 : left > right ? 1 : 0; });
}

function part<T>(availability: Availability, content: T | null, source: string | null): P1Part<T> {
  return { availability, content, source };
}

interface NativeAction { bound_action_id: string; verb: string; subject_referent_id?: string | null;
  arguments: { role: string; referent_id: string }[]; label: string }
export interface NativeExecutionAction {
  readonly key: string;
  readonly verb: string;
  readonly subject_referent_id: string | null;
  readonly arguments: Readonly<Record<string, string>>;
  readonly native_legality_basis: string;
}
interface NativeReferent { referent_id: string; role: string }

/** Rich card details: the display owner is an entity relation (aliased by the identity
 * policy); the parent Read id is a transport locator with no game meaning and is dropped. */
function publicDetailContent(kind: string, content: unknown): unknown {
  if (kind !== "surface_card" || !isObject(content) || !Object.hasOwn(content, "public_details_revision")) return content;
  const { parent_read_id: _locator, ...rest } = content;
  return rest;
}

/** Fast-chain reduce decode policy (C1, off by default = today's strict decode on every call).
 * When on, a basis that passed checkPublicBasisLight in this process (same objects) skips the
 * repeated strict zod decode of its snapshot and Reads and the repeated finite-number walk.
 * The first such reduce of a configuration, and then each one with probability 1/strictInterval
 * (random per call, so the sample cannot alias with slot rotation), still decodes strictly as a
 * sample; a sample the strict decode rejects throws ReduceStrictSampleFailure, which the caller
 * must treat as a build stop (bad data may already have reached other rows), never as a plain crash.
 * A basis not light-checked here, or whose persistent part (the run/player tree copied into the
 * observation) fails the strict persistent schema, always decodes strictly, exactly as with the policy off.
 * Output is unchanged for valid input (the strict decode returns the same raw objects).
 * Known non-claim: on a non-sampled light reduce, shape errors outside the persistent part that the
 * zod schema would reject (enum values, unknown keys, protocol version literals) are accepted; only the
 * samples see them. */
export interface ReduceDecodeConfig { readonly strictInterval: number; readonly random?: () => number }
export interface ReduceDecodeStats { light: number; strict: number; sampled: number; persistent_rejects: number; sample_failures: number;
  persistent_parses: number; persistent_cache_hits: number }
export class ReduceStrictSampleFailure extends Error {
  constructor(cause: unknown) {
    super(`reduce_strict_sample_failed:${cause instanceof Error ? cause.message : String(cause)}`, { cause });
    this.name = "ReduceStrictSampleFailure";
  }
}
const zeroStats = (): ReduceDecodeStats => ({ light: 0, strict: 0, sampled: 0, persistent_rejects: 0, sample_failures: 0,
  persistent_parses: 0, persistent_cache_hits: 0 });
let reduceDecode: ReduceDecodeConfig | null = null;
let reduceDecodeCounts = zeroStats();
let reduceDecodeFirst = true;
export function configureReduceDecode(config: ReduceDecodeConfig | null): void {
  if (config !== null && (!Number.isInteger(config.strictInterval) || config.strictInterval < 1))
    throw new Error("reduce decode strictInterval must be a positive integer");
  reduceDecode = config; reduceDecodeCounts = zeroStats(); reduceDecodeFirst = true;
}
export function reduceDecodeStats(): ReduceDecodeStats { return { ...reduceDecodeCounts }; }

const persistentChecked = new WeakSet<object>();
/** The persistent part (the whole run/player tree that the observation copies through aliasTree)
 * against the same strict schema the strict decode uses: persistentVisibleStateSchema plus the
 * strict wrapper. A deep-frozen content object (the fast chain's Host freezes every capture) that
 * passed once is remembered by identity, so an unchanged persistent subtree is parsed only once. */
export function persistentContentValid(snapshot: unknown): boolean {
  if (!isObject(snapshot)) return false;
  const persistent = snapshot.persistent;
  if (persistent === null) return true;
  if (!isObject(persistent) || Object.keys(persistent).length !== 2
      || persistent.content_schema !== "sts2.player-environment/persistent/run-player-1" || !isObject(persistent.content)) return false;
  const content = persistent.content;
  if (persistentChecked.has(content)) { reduceDecodeCounts.persistent_cache_hits += 1; return true; }
  reduceDecodeCounts.persistent_parses += 1;
  if (!persistentVisibleStateSchema.safeParse(content).success) return false;
  if (deepFrozen(content)) persistentChecked.add(content);
  return true;
}

type DecodeMode = "strict" | "sampled" | "light";
function decodeMode(basis: P1Basis): DecodeMode {
  if (reduceDecode === null) return "strict";
  if (!passedPublicBasisLightCheck(basis)) { reduceDecodeCounts.strict += 1; return "strict"; }
  if (!persistentContentValid(basis.snapshot)) { reduceDecodeCounts.persistent_rejects += 1; reduceDecodeCounts.strict += 1; return "strict"; }
  const first = reduceDecodeFirst; reduceDecodeFirst = false;
  if (first || (reduceDecode.random ?? Math.random)() * reduceDecode.strictInterval < 1) {
    reduceDecodeCounts.strict += 1; reduceDecodeCounts.sampled += 1; return "sampled";
  }
  reduceDecodeCounts.light += 1; return "light";
}
function strictDecode<T>(mode: DecodeMode, decode: () => T): T {
  if (mode !== "sampled") return decode();
  try { return decode(); } catch (error) { reduceDecodeCounts.sample_failures += 1; throw new ReduceStrictSampleFailure(error); }
}

export function reduce(state: P1SessionState, basis: P1Basis): Reduction {
  return reduceCatalog(state, basis);
}

/** Same P1 projection over a separately retained native execution catalog.
 * The original public snapshot/catalog stays unchanged; no BoundAction is invented. */
export function reduceNativeExecution(state: P1SessionState, basis: P1Basis,
  actions: readonly NativeExecutionAction[], scope?: string): Reduction {
  return reduceCatalog(state, basis, actions, scope);
}

function reduceCatalog(state: P1SessionState, basis: P1Basis, execution?: readonly NativeExecutionAction[], executionScope?: string): Reduction {
  // Validate the original navigation capsule before counter projection. Its
  // unfurled PB remains literal capture provenance, not another model carrier.
  const mode = decodeMode(basis);
  const light = mode === "light";
  const checkedBasis = basis;
  const originalSnapshot = (light ? basis.snapshot : strictDecode(mode, () => decodePlayerSnapshot(basis.snapshot).raw)) as Record<string, any>;
  const settled = state.revision === "r1.7" ? reprojectSettledRelicCounters(basis) : null;
  if (settled) basis = settled.basis;
  const snapshot = settled ? basis.snapshot as Record<string, any> : originalSnapshot;
  let interaction = snapshot.interaction as Record<string, any>;
  const sourcePlayer = snapshot.interaction.content.context?.player;
  const nonCombatPotionExecution = executionScope === "potion_belt_non_combat_use"
    && snapshot.interaction.content.context?.kind !== "combat";
  const executionPotions = nonCombatPotionExecution ? snapshot.persistent?.content?.player?.potions : sourcePlayer?.potion_states;
  const knownIds = new Set((snapshot.referents as NativeReferent[]).map(ref => ref.referent_id));
  const invalidExecution = execution !== undefined && (
    new Set(execution.map(action => action.key)).size !== execution.length
    || execution.some(action => !action.key || !action.native_legality_basis
      || !["play", "use", "discard", "end_turn"].includes(action.verb)
      || action.arguments == null || typeof action.arguments !== "object" || Array.isArray(action.arguments)
      || Object.entries(action.arguments).some(([role, id]) => role !== "target" || !knownIds.has(id))
      || action.verb === "play" && !sourcePlayer?.hand?.some((card: any) => card.entity_id === action.subject_referent_id)
      || action.verb === "use" && !executionPotions?.some((potion: any) => potion.entity_id === action.subject_referent_id)
      || nonCombatPotionExecution && (action.verb !== "use" || Object.keys(action.arguments).length !== 0)
      || action.verb === "discard" && (!sourcePlayer?.potion_states?.some((potion: any) => potion.entity_id === action.subject_referent_id)
        || !snapshot.persistent?.content?.player?.potions?.some((potion: any) => potion.entity_id === action.subject_referent_id)
        || Object.keys(action.arguments).length !== 0)
      || action.verb === "end_turn" && (action.subject_referent_id != null || Object.keys(action.arguments).length !== 0)));
  // Invalid captured operands remain an incomplete observation, never a choice.
  if (invalidExecution) execution = undefined;
  if (execution && interaction.content.context?.kind === "combat"
      && ["combat_turn", "potion_popup"].includes(interaction.kind)
      && Array.isArray(sourcePlayer?.potion_states)) {
    const context = interaction.content.context;
    // A queued potion's public button is disabled in the original S. Its
    // exact native use in A(S) proves usability for the serial P1 view.
    // Preserve all original PB1 bytes and the independent delivery gate.
    interaction = { ...interaction, content: { ...interaction.content,
      context: { ...context, player: { ...sourcePlayer,
        potion_states: sourcePlayer.potion_states.map((potion: any) => ({ ...potion,
          can_use: potion.can_use || execution.some(action => action.verb === "use"
            && action.subject_referent_id === potion.entity_id) })) } } } };
  }
  if (execution && interaction.kind === "combat_turn") {
    const context = interaction.content.context;
    const options = (verb: string, items: Record<string, any>[]) => items.flatMap(item => {
      const selected = execution.filter(action => action.verb === verb && action.subject_referent_id === item.entity_id);
      return selected.length ? [{ entity_id: item.entity_id, name: item.name
        ?? snapshot.persistent?.content?.player?.potions?.find((potion: any) => potion.entity_id === item.entity_id)?.name,
        target_entity_ids: selected.map(action => action.arguments.target).filter((id): id is string => id !== undefined) }] : [];
    });
    // These are P1 semantic facts derived from the actual A(S), not a replacement PB1.
    interaction = { ...interaction, stage: "ready", content: { ...interaction.content,
      surface: { ...interaction.content.surface, can_end_turn: execution.some(action => action.verb === "end_turn"),
        playable_cards: options("play", context.player.hand),
        usable_potions: options("use", context.player.potion_states ?? []),
        ...(execution.some(action => action.verb === "discard") || Array.isArray(interaction.content.surface.discardable_potions) ? {
        // A(S) is an action inventory, not potion-slot presentation order.
        // Keep the same S's published potion order; exact A(S) membership
        // still decides whether each independent discard exists.
        discardable_potions: snapshot.persistent.content.player.potions
          .filter((potion: any) => execution.some(action => action.verb === "discard" && action.subject_referent_id === potion.entity_id))
          .map((potion: any) => {
          const action = execution.find(action => action.verb === "discard" && action.subject_referent_id === potion.entity_id)!;
          const current = context.player.potion_states.find((item: any) => item.entity_id === action.subject_referent_id);
          return { entity_id: potion.entity_id, definition_id: potion.definition_id, name: potion.name,
            description: potion.description, slot: potion.slot, target_type: current.target_type,
            can_use: false, automatic: current.automatic };
        }) } : {}) } } };
  }
  const nativeKind = String(interaction.kind);
  const family: SceneFamily = FAMILY[nativeKind] ?? "other";
  const missing: string[] = [...(settled?.receipt.missing ?? [])];
  if (invalidExecution) missing.push("required:native_execution_catalog_operands");
  const expansion = interaction.content?.surface;
  const hasAbandonIntention = isObject(expansion) && Object.hasOwn(expansion, "abandon_confirmation");
  const expandedInteraction = hasAbandonIntention || nativeKind === "abandon_run_confirmation"
    || expansion?.selector_request?.transformation_preview !== undefined;
  if (expandedInteraction && !["r1.8", "r1.9"].includes(state.revision)
      || expansion?.requires_profile_revision !== undefined && expansion.requires_profile_revision !== state.revision
        && !(expansion.requires_profile_revision === "r1.8" && state.revision === "r1.9"))
    missing.push("required:new_interaction_profile_r1.8");
  if ((nativeKind === "crystal_sphere"
      || nativeKind === "event_option" && interaction.content?.context?.event_id === "CRYSTAL_SPHERE")
      && state.revision !== "r1.9")
    missing.push("required:sphere_profile_r1.9");
  if (nativeKind === "abandon_run_confirmation" && (!completeAbandonConfirmation(expansion)
      || !["r1.8", "r1.9"].includes(state.revision))) missing.push("required:abandon_confirmation_public_facts");
  if (hasAbandonIntention && (nativeKind !== "event_option" || !completeAbandonIntention(expansion.abandon_confirmation)
      || !boundAbandonIntention(expansion, snapshot.bound_actions.actions)))
    missing.push("required:abandon_intention_public_facts_or_binding");
  if (!(light && basis === checkedBasis) && !hasFinitePublicNumbers(basis)) missing.push("required:finite_public_numbers");
  // An accepted combat input can execute while a different potion popup is
  // visible. Its same-capture combat context and A(S) still own the input;
  // preserve the actual popup as public information rather than invent a UI.
  const executionCombatBasis = interaction.content.context?.kind === "combat"
    && ["combat_turn", "potion_popup"].includes(nativeKind);
  if (execution && (!(executionCombatBasis || nonCombatPotionExecution) || snapshot.completeness?.status !== "complete"
      || execution.length === 0)) missing.push("required:complete_native_execution_combat_basis");

  if (!P1G_INFORMATION_SHAPES.includes(family)) missing.push(`required:scene_information_qualification:${family}`);
  if (!(nativeKind in FAMILY)) missing.push(`required:scene_contract:${nativeKind}`);
  if (interaction.content_schema !== `sts2.player-environment/surface/${nativeKind}-1`
      || interaction.content?.surface?.kind !== nativeKind) missing.push("required:scene:unsupported_schema_or_kind");
  if (snapshot.status === "interactive" && (snapshot.completeness?.status !== "complete"
      || snapshot.bound_actions?.status !== "complete")) missing.push("required:native_catalog_and_snapshot_complete");

  // Occurrence: the same frozen snapshot re-delivered is not a new decision point.
  const commitmentDigest = canonicalJson(state.reward ?? null);
  const sameSnapshot = state.last_snapshot_id === snapshot.snapshot_id && state.last_commitments === commitmentDigest;
  const occurrence = sameSnapshot ? state.occurrence : state.occurrence + 1;

  // The exact current owner occurrence, never entry order or screen reuse, scopes commitments.
  let rewardPages = state.reward_pages;
  let reward: RewardLedger | null = state.reward;
  const rewardSurface = interaction.content?.surface as Record<string, any> | undefined;
  const owner = typeof rewardSurface?.reward_set_id === "string" ? rewardSurface.reward_set_id : null;
  const inRewardFlow = family === "reward" || family === "card_reward" && rewardSurface?.parent_status === "bound";
  if (inRewardFlow) {
    if (reward === null || reward.owner !== owner) {
      rewardPages += 1; reward = { page: rewardPages, owner, declined: [], left: false, open_group: null };
    }
    if (family === "card_reward" && typeof rewardSurface?.parent_group_id === "string")
      reward = { ...reward, open_group: rewardSurface.parent_group_id };
    if (family === "reward" && reward.left) missing.push("reward_owner_reopened_after_leave");
  } else reward = null;

  // Preserve every advertised instance. An aggregate has no implicit last-wins rule.
  // Both sides are indexed once: an exact read_id map keeps the same instances and order,
  // without the quadratic scan of one array against the other (Wave 2B).
  const capturesById = new Map<string, Record<string, any>[]>();
  for (const item of basis.reads) {
    const list = capturesById.get(item.read_id);
    if (list === undefined) capturesById.set(item.read_id, [item]);
    else list.push(item);
  }
  const listedIds = new Set((snapshot.reads as Record<string, any>[]).map((listed) => listed.read_id));
  if (basis.reads.some(read => !listedIds.has(read.read_id))) missing.push("read:unadvertised_capture");
  const readInstances: { listed: Record<string, any>; read: Record<string, any> | null }[] = [];
  for (const listed of snapshot.reads as Record<string, any>[]) {
    const captures = capturesById.get(listed.read_id) ?? [];
    let read: Record<string, any> | null = null;
    if (captures.length !== 1 || captures[0]!.response == null || captures[0]!.error !== null || captures[0]!.kind !== listed.kind) missing.push(`read:${listed.kind}:${listed.read_id}:missing_or_ambiguous`);
    else {
      const decoded = (light ? captures[0]!.response : strictDecode(mode, () => decodePlayerRead(captures[0]!.response).raw)) as Record<string, any>;
      if (decoded.read_id !== listed.read_id || decoded.expected_snapshot_id !== snapshot.snapshot_id
          || decoded.observed_snapshot_id !== snapshot.snapshot_id || decoded.kind !== listed.kind
          || decoded.content_schema !== listed.content_schema || decoded.completeness?.status !== "complete"
          || (decoded.target_referent_id ?? null) !== (listed.target_referent_id ?? null)
          || canonicalJson(decoded.session) !== canonicalJson(snapshot.session)
          || canonicalJson(decoded.information_policy) !== canonicalJson(snapshot.information_policy))
        missing.push(`read:${listed.kind}:${listed.read_id}:not_complete_for_snapshot`);
      else read = decoded;
    }
    if (read && listed.kind === "surface_card" && read.content?.public_details_revision === "2"
        && !completePublicUpgradePreview(read.content.upgrade_preview))
      missing.push(`read:surface_card:${listed.read_id}:upgrade_preview_incomplete`);
    readInstances.push({ listed, read });
  }
  const aggregate = (kind: string): Record<string, any> | null | undefined => {
    const instances = readInstances.filter((item) => item.listed.kind === kind);
    if (instances.length > 1) { missing.push(`read:${kind}:unsupported_multiplicity`); return null; }
    const read = instances.length === 0 ? undefined : instances[0]!.read;
    if (read && read.content_schema !== `sts2.player-environment/read/${kind}-1`) {
      missing.push(`read:${kind}:unsupported_schema`); return null;
    }
    return read;
  };
  const persistent = snapshot.persistent?.content as Record<string, any> | undefined;
  const context: Record<string, any> = isObject(interaction.content.context) ? interaction.content.context : {};
  const rawSurface: Record<string, any> = isObject(interaction.content.surface) ? interaction.content.surface : {};
  // The transport admission tag is validated above; it is not a game fact.
  const surface = ["r1.8", "r1.9"].includes(state.revision) && Object.hasOwn(rawSurface, "requires_profile_revision")
    ? Object.fromEntries(Object.entries(rawSurface).filter(([key]) => key !== "requires_profile_revision")) : rawSurface;
  const nestedCombat = context.kind !== "combat" && isObject(context.combat) && context.combat.kind === "combat"
    ? context.combat as Record<string, any> : null;
  const combatSource = family === "combat" || context.kind === "combat" ? context : nestedCombat;
  const publicCombat = combatSource ? projectCombatContext(combatSource) : null;
  if (publicCombat) missing.push(...publicCombat.missing);
  const sceneContext = context.kind === "combat" || context.kind === "map" ? null
    : Object.fromEntries(Object.entries(context).filter(([key]) => !["run", "player"].includes(key) && !(nestedCombat && key === "combat")));
  const deckRead = aggregate("run_deck"); const pilesRead = aggregate("combat_piles"); const mapRead = aggregate("map");
  const extraReadSources = readInstances.filter(({ listed }) => !["run_deck", "combat_piles", "map"].includes(listed.kind))
    .map(({ listed, read }) => ({ kind: String(listed.kind), availability: (read ? "available" : "unknown") as Availability,
      content: publicDetailContent(String(listed.kind), read?.content ?? null) }));
  const policy = createPublicIdentityPolicy(nativeKind, extraReadSources, { surface, context: sceneContext }, state.revision);
  const rawFacts = {
    player: { content: persistent?.player }, run: { content: persistent?.run },
    scene: { content: { surface, context: sceneContext } }, combat: { content: publicCombat?.content },
    map: { content: context.kind === "map" ? context : mapRead?.content },
    extra_reads: extraReadSources,
    // An ordered native-visible discard/exhaust Read is a public witness too.
    piles: { content: { zones: Array.isArray(pilesRead?.content?.zones) ? pilesRead.content.zones.map((zone: unknown) =>
      isObject(zone) && zone.zone === "draw" ? { ...zone, cards: [] } : zone) : [] } }
  };
  // Allocate legitimate ordered public identities before any unordered view can
  // choose their aliases. Reference-only lists and unknown extensions are not witnesses.
  const distinguished = new Set<string>();
  const { extra_reads: detailWitnesses, ...orderedWitnesses } = rawFacts;
  collectIds(orderedWitnesses, distinguished, policy, publicPath(""), true);
  // Detail inventory order must not preempt the card's ordered owner presentation.
  collectIds(detailWitnesses, distinguished, policy, publicPath("extra_reads"), true);
  const anonymous = new Set<string>();
  const unorderedViews = [
    { root: "deck.content", path: "deck.content.cards", label: "deck", cards: deckRead?.content?.cards },
    ...(Array.isArray(pilesRead?.content?.zones) ? pilesRead.content.zones.flatMap((zone: unknown, index: number) =>
      isObject(zone) && zone.zone === "draw" ? [{ root: `piles.content.zones[${index}]`,
        path: `piles.content.zones[${index}].cards`, label: "draw", cards: zone.cards }] : []) : [])
  ];
  for (const view of unorderedViews) if (Array.isArray(view.cards)) {
      const cards: unknown[] = view.cards;
      const equal = new Map<string, string[]>();
      for (const card of cards) if (isObject(card) && typeof card.entity_id === "string") {
        const key = canonicalJson(stripIds(card, policy, `${view.path}[0]`));
        const members = equal.get(key) ?? []; members.push(card.entity_id); equal.set(key, members);
      }
      for (const members of equal.values()) if (members.length > 1)
        for (const id of members) if (!distinguished.has(id)) anonymous.add(id);
  }
  // Child preview identities of an anonymous occurrence are view-local as well.
  for (const view of unorderedViews) if (Array.isArray(view.cards))
    for (const card of view.cards) if (isObject(card) && anonymous.has(String(card.entity_id))) {
      const children = new Set<string>(); collectIds(card, children, policy, publicPath(`${view.path}[0]`));
      for (const id of children) if (!distinguished.has(id)) anonymous.add(id);
    }
  const baseOwn = OWN_ALIAS_TABLES.has(state.aliases);
  const work: AliasWork = { base: baseOwn ? state.aliases : Object.assign(Object.create(null) as Record<string, string>, state.aliases),
    baseOwn, added: new Map(), counts: { ...state.alias_counts, a: 0 }, policy, anonymous,
    anonymousViews: unorderedViews.map(view => ({ root: view.root, label: view.label, aliases: new Map() })) };
  for (const id of distinguished) aliasFor(work, id);

  const terminalScene = family === "terminal";
  const playerPart = persistent?.player
    ? part("available", aliasTree(persistent.player, work, "player.content"), "persistent.player")
    : part(terminalScene ? "terminal" : "unknown", null, null);
  if (!persistent?.player && !terminalScene) missing.push("persistent.player");
  const runPart = persistent?.run
    ? part("available", aliasTree(persistent.run, work, "run.content"), "persistent.run")
    : part(terminalScene ? "terminal" : "unknown", null, null);
  if (!persistent?.run && !terminalScene) missing.push("persistent.run");

  let deckPart: P1Part<unknown>;
  if (deckRead === undefined) deckPart = part(terminalScene ? "terminal" : "unsupported", null, null);
  else if (deckRead === null) deckPart = part("unknown", null, "read:run_deck");
  else {
    const content = deckRead.content as Record<string, any>;
    if (!completeDeck(content)) missing.push("required:deck:invalid_content");
    const cards = Array.isArray(content?.cards) ? canonicalMultiset(content.cards, work, "deck.content.cards") : [];
    deckPart = part("available", aliasTree({ ...content, cards, ordering: "unordered_multiset" }, work, "deck.content"), "read:run_deck");
  }

  let pilesPart: P1Part<unknown>;
  if (family !== "combat" && pilesRead === undefined) pilesPart = part("not_applicable", null, null);
  else if (pilesRead === undefined) pilesPart = part("unsupported", null, null);
  else if (pilesRead === null) pilesPart = part("unknown", null, "read:combat_piles");
  else {
    const content = pilesRead.content as Record<string, any>;
    if (!completePiles(content)) missing.push("required:piles:invalid_content");
    const zones = (Array.isArray(content?.zones) ? content.zones : []).map((zone: unknown, index: number) => {
      if (!isObject(zone)) return zone;
      const cards = Array.isArray(zone.cards) ? zone.cards : [];
      const draw = zone.zone === "draw";
      return { ...zone, cards: draw ? canonicalMultiset(cards, work, `piles.content.zones[${index}].cards`) : cards,
        ordering: draw ? "unordered_multiset" : zone.ordering_semantics === "native_visible_order" ? "native_visible_order" : "unsupported" };
    });
    pilesPart = part("available", aliasTree({ ...content, zones }, work, "piles.content"), "read:combat_piles");
  }

  if (!isObject(interaction.content.context)) missing.push("required:context:invalid_content");
  const combatPart = family === "combat" || context.kind === "combat"
    ? part("available", aliasTree(publicCombat!.content, work, "combat.content"), "interaction.context")
    : nestedCombat ? part("available", aliasTree(publicCombat!.content, work, "combat.content"), "interaction.context.combat")
    : part(terminalScene ? "terminal" : "not_applicable", null, null);
  const mapPart = context.kind === "map"
    ? part("available", aliasTree(context, work, "map.content"), "interaction.context")
    : mapRead?.content?.kind === "map"
      ? part("available", aliasTree(mapRead.content, work, "map.content"), "read:map")
      : part(terminalScene ? "terminal" : mapRead === null ? "unknown" : "unsupported", null, null);
  const combatRequired = family === "combat" || context.kind === "combat" || nestedCombat !== null
    || ["combat_hand_card_selection", "native_combat_pile_selection"].includes(nativeKind);
  if (combatRequired && pilesRead === undefined) pilesPart = part("unsupported", null, null);
  // Absence from the legacy advertised Reads is not evidence of native unavailability.
  if (!terminalScene) {
    if (mapPart.availability === "available" && !completeMap(mapPart.content, persistent?.run?.act_index ?? (Number(persistent?.run?.act) - 1)))
      missing.push("required:map:invalid_content");
    if (combatPart.availability === "available") {
      const combat = combatPart.content as Record<string, any>;
      if (!completeCombat(combat) || combat.player?.player_entity_id !== (playerPart.content as Record<string, any>)?.entity_id)
        missing.push("required:combat:invalid_content");
      if (pilesRead && Array.isArray(pilesRead.content?.zones) && pilesRead.content.zones.some((zone: unknown) => !isObject(zone)
          || combat.player?.[`${zone.zone}_pile_count`] !== zone.card_count))
        missing.push("required:piles:combat_count_mismatch");
    }
    if (deckPart.availability !== "available") missing.push("required:deck");
    if (mapPart.availability !== "available") missing.push("required:map");
    if (combatRequired && combatPart.availability !== "available") missing.push("required:combat");
    if (combatRequired && pilesPart.availability !== "available") missing.push("required:piles");
  }

  if (!isObject(interaction.content.surface)) missing.push("required:surface:invalid_content");
  if (Object.hasOwn(surface, "non_combat_discardable_potions")) {
    const belt = surface.non_combat_discardable_potions;
    if (!P1G_NONCOMBAT_POTION_SCENES.includes(nativeKind) || context.kind === "combat")
      missing.push("required:noncombat_potion_scope");
    if (!Array.isArray(belt) || new Set(belt.map((item: any) => item?.entity_id)).size !== belt.length
        || belt.some((item: any) => !isObject(item) || !Number.isSafeInteger(item.slot)
          || !persistent?.player?.potions?.some((potion: any) => potion.entity_id === item.entity_id && potion.slot === item.slot)
          || snapshot.bound_actions.actions.filter((action: any) => action.verb === "activate"
            && action.subject_referent_id === item.entity_id && action.arguments.length === 0).length !== 1))
      missing.push("required:noncombat_potion_belt_and_exact_catalog");
  }
  if (nativeKind === "combat_turn" && !completeCombatSurface(surface)) missing.push("required:combat_surface:invalid_content");
  if (["selector", "upgrade", "enchant"].includes(family) && !completeSelector(surface)) missing.push("required:selector:invalid_content");
  if (nativeKind === "reward_claim" && !completeRewardSurface(surface)) missing.push("required:reward:invalid_content");
  if (nativeKind === "card_reward_selection" && !completeCardRewardSurface(surface)) missing.push("required:card_reward:invalid_content");
  if (["shop_room", "shop_inventory"].includes(nativeKind)
      && !(typeof surface.shop_session_entity_id === "string" && surface.shop_session_entity_id.length > 0))
    missing.push("required:shop:session_identity");
  // Declared r1 exception (protocol §5): ordinary native open→Skip detaches a CardReward's
  // passive RelicObtained refresh. P1 does not offer that "freeze these candidates" input;
  // the subscription state stays public on the group (native_relic_refresh_subscription)
  // and taking/declining the aggregated group remains available.
  const sceneContent: Record<string, unknown> = { surface: aliasTree(surface, work, "scene.content.surface") };
  if (sceneContext && Object.keys(sceneContext).length > 1) sceneContent.context = aliasTree(sceneContext, work, "scene.content.context");

  const extraReads = extraReadSources.map((read, index) => ({ ...read,
    content: read.content === null ? null : aliasTree(read.content, work, `extra_reads[${index}].content`) }));

  // Reward groups: identity must come from the Host (stable group_id); never from labels or positions.
  const rewardItems: Record<string, any>[] = nativeKind === "reward_claim" && Array.isArray(surface.rewards) ? surface.rewards.filter(isObject) : [];
  const groupByReferent = new Map<string, Record<string, any>>();
  for (const item of rewardItems) if (typeof item.entity_id === "string") groupByReferent.set(item.entity_id, item);
  if (rewardItems.some(item => item.kind === "card" && !structuralRewardGroup(item))) missing.push("required:reward_card_group_qualification");
  const groupIdentityAvailable = rewardItems.length > 0 && rewardItems.every((item) => typeof item.group_id === "string" && item.group_id.length > 0);
  if (rewardItems.length > 0 && !groupIdentityAvailable) missing.push("reward_group_identity:unsupported");

  // Catalog: every native bound action is accounted for; only declared P1 commitments remove one.
  const roles = new Map((snapshot.referents as NativeReferent[]).map((item) => [item.referent_id, item.role]));
  const executionLabel = (action: NativeExecutionAction): string => {
    if (action.verb === "end_turn") return "End turn";
    const item = (action.verb === "play" ? context.player.hand : persistent?.player?.potions ?? [])
      .find((value: any) => value.entity_id === action.subject_referent_id);
    const label = `${action.verb === "play" ? "Play" : action.verb === "discard" ? "Discard" : "Use"} ${item?.name ?? action.subject_referent_id}`;
    const target = snapshot.referents.find((ref: any) => ref.referent_id === action.arguments.target)?.label;
    return target && !label.includes(target) ? `${label} -> ${target}` : label;
  };
  const catalogActions: (Omit<NativeAction, "bound_action_id"> & { bound_action_id: string | null; key?: string })[] = execution
    ? execution.map(action => ({ bound_action_id: null, key: action.key, verb: action.verb,
      subject_referent_id: action.subject_referent_id, arguments: Object.entries(action.arguments)
        .sort(([a], [b]) => a.localeCompare(b)).map(([role, referent_id]) => ({ role, referent_id })),
      label: executionLabel(action) }))
    : snapshot.bound_actions.actions;
  const lowering: Record<string, Lowering> = {};
  const candidates: { choice: Omit<P1Choice, "choice_id">; lowering: Lowering; sort: string }[] = [];
  const declined = new Set(reward?.declined ?? []);
  const excluded: ExcludedNative[] = [];
  const qualifiedSelector = completeSelectorFacts(surface, ["r1.8", "r1.9"].includes(state.revision));
  const bundleSelection = nativeKind === "card_bundle_selection" && completeSelector(surface);
  const selectionFamily = !["native_generated_card_choice", "card_bundle_selection"].includes(nativeKind)
    && ["selector", "upgrade", "enchant"].includes(family) && completeSelector(surface);
  const selectionCanFinish = surface.selected_count !== 0 || surface.can_confirm === true
    || qualifiedSelector && surface.selector_request.can_finish_now === true;
  const hasSelectionCompletion = selectionFamily && selectionCanFinish && (snapshot.bound_actions.actions as NativeAction[]).some(action =>
    action.verb === "confirm" || qualifiedSelector && ["open_preview", "confirm_selection", "confirm"]
      .includes(selectorOperation(surface, action.subject_referent_id ?? null) ?? ""));
  if (Object.hasOwn(surface, "selector_request") && !qualifiedSelector)
    missing.push("required:selector:public_facts_incomplete");
  const push = (choice: Omit<P1Choice, "choice_id">, low: Lowering) => candidates.push({ choice, lowering: low,
    sort: `${choice.kind}\u0000${choice.subject ?? ""}\u0000${choice.target ?? ""}\u0000${choice.option ?? ""}\u0000${low.group_key ?? ""}\u0000${low.option_index ?? ""}` });
  // rewardWorldFacts(basis), computed at most once for this basis.
  let rewardWorld: string | undefined;
  for (const action of catalogActions) {
    const subjectId = action.subject_referent_id ?? null;
    const role = execution ? action.verb === "play" ? "playable_card" : action.verb === "use" ? "usable_potion" : action.verb === "discard" ? "discardable_potion" : ""
      : subjectId ? roles.get(subjectId) ?? "" : "";
    const operation = qualifiedSelector ? selectorOperation(surface, subjectId) : null;
    const first = action.bound_action_id === null ? null
      : { bound_action_id: action.bound_action_id, verb: action.verb, label: action.label };
    const exclude = (rule: string) => {
      if (first) excluded.push({ ...first, rule });
      else missing.push(`required:execution_action_exclusion:${rule}`);
    };
    if (bundleSelection && action.verb === "cancel") {
      exclude("forward_profile:selection_append_only"); continue;
    }
    if (nativeKind === "potion_popup" && action.verb === "cancel" && subjectId === null) {
      exclude("forward_profile:complete_potion_public_presentation"); continue;
    }
    if (selectionFamily && (action.verb === "deselect" || operation === "cancel_preview"
        || !operation && ["cancel", "close"].includes(action.verb) && surface.stage === "preview")) {
      exclude("forward_profile:selection_append_only"); continue;
    }
    if (selectionFamily && action.verb === "select" && (surface.selected_count >= surface.max_select
        || surface.selected_card_entity_ids.includes(subjectId))) {
      exclude("forward_profile:selection_capacity_or_already_selected"); continue;
    }
    if (selectionFamily && !selectionCanFinish && (action.verb === "confirm"
        || ["open_preview", "confirm_selection", "confirm"].includes(operation ?? ""))) {
      exclude("forward_profile:selection_append_only"); continue;
    }
    const declineSelection = selectionFamily && (operation === "cancel_selection"
      || !operation && ["skip", "cancel", "close"].includes(action.verb));
    if (declineSelection && surface.selected_count !== 0) {
      exclude("forward_profile:keep_selected_originals"); continue;
    }
    if (declineSelection && hasSelectionCompletion) {
      exclude("forward_profile:empty_selection_uses_completion"); continue;
    }
    // A native Close may finish its await with an empty result and still return
    // to the parent choice (e.g. Smith). cancelable/can_decline_now describe the
    // availability of that control, not a forward whole-page refusal. Only an
    // explicitly advertised native Skip is a decline without a completion input.
    if (declineSelection && !(action.verb === "skip" && surface.can_skip === true && !operation)) {
      exclude("forward_profile:selection_append_only"); continue;
    }
    if (qualifiedSelector && (action.verb === "open" && role === "card"
        || operation === "toggle_upgrade_view")) {
      exclude("forward_profile:complete_selector_public_presentations"); continue;
    }
    if (nativeKind === "abandon_run_confirmation" && ["r1.8", "r1.9"].includes(state.revision)
        && completeAbandonConfirmation(surface)) {
      const control = surface.controls.find((value: any) => value.entity_id === subjectId);
      if (control?.semantic_id === "no" && action.verb === "cancel") {
        exclude("forward_profile:abandon_confirmation_return_navigation"); continue;
      }
    }
    const actionOwnerKind = execution ? "combat_turn" : nativeKind;
    const nonCombatDiscard = !execution && action.verb === "activate" && subjectId !== null
      && Array.isArray(surface.non_combat_discardable_potions)
      && surface.non_combat_discardable_potions.some((potion: any) => potion.entity_id === subjectId);
    let kind = nonCombatDiscard ? "potion.discard"
      : nonCombatPotionExecution && execution && action.verb === "use" ? "potion.use"
      : KIND_TABLE[`${actionOwnerKind}|${action.verb}|${role}`] ?? FAMILY_VERB[family]?.[action.verb];
    if (nativeKind === "abandon_run_confirmation" && ["r1.8", "r1.9"].includes(state.revision)
        && completeAbandonConfirmation(surface) && action.verb === "confirm"
        && surface.controls.some((value: any) => value.entity_id === subjectId && value.semantic_id === "yes")) kind = "event.choose";
    if (operation) kind = operation === "open_preview" ? `${family}.confirm`
      : operation === "cancel_selection" ? `${family}.cancel`
      : operation === "cancel_preview" ? `${family}.back` : `${family}.confirm`;
    if (selectionFamily && (declineSelection || action.verb === "confirm"
        || ["open_preview", "confirm_selection", "confirm"].includes(operation ?? ""))) kind = `${family}.finish`;
    if (selectionFamily && !qualifiedSelector && (kind?.endsWith(".preview") || kind?.endsWith(".toggle_preview"))
        && !missing.includes("required:selector:complete_public_presentations"))
      missing.push("required:selector:complete_public_presentations");
    const mapped = kind !== undefined;
    kind ??= `native.${nativeKind}.${action.verb}${role ? `.${role}` : ""}`;
    // The native result is final: inputs on the game-over page only navigate to the run summary.
    if (terminalScene) { exclude("terminal:post_result_navigation"); continue; }
    if (!mapped) missing.push(`required:action_mapping:${nativeKind}.${action.verb}`);
    const target = action.arguments.find((item) => item.role === "target")?.referent_id ?? null;
    const subjectAlias = subjectId ? aliasFor(work, subjectId) : null;
    const targetAlias = target ? aliasFor(work, target) : null;
    const base = { follow: [] as FollowRule[], commitment: null as Lowering["commitment"], group_key: null as string | null, option_index: null as number | null, option_definition: null as string | null, option_entity: null as string | null, option_public: null as string | null };
    const abandon = ["r1.8", "r1.9"].includes(state.revision) && nativeKind === "event_option" && kind === "event.choose"
      ? abandonIntention(surface.abandon_confirmation, subjectId, basis) : null;
    if (abandon) {
      push({ kind: "event.choose", subject: subjectAlias, target: null,
        label: `Confirm abandoning this run: ${surface.abandon_confirmation.title}. ${surface.abandon_confirmation.body}`, mapped: true },
      { ...base, first, abandon_intention: abandon,
        follow: [{ rule_id: "abandon_intention", expect_native_kind: "abandon_run_confirmation", expect_verb: "confirm", optional: false }] });
      continue;
    }
    if (kind === "reward.claim" && subjectId) {
      const group = groupByReferent.get(subjectId);
      const groupKey = groupIdentityAvailable ? String(group?.group_id) : null;
      if (groupKey && declined.has(groupKey)) {
        exclude("forward_profile:declined_exact_reward_group"); continue;
      }
      if (group?.kind === "card" && groupKey && owner && completeRewardGroup(group)) {
        const follow: FollowRule[] = [{ rule_id: "reward_intention", expect_native_kind: "card_reward_selection", expect_verb: "select", optional: false }];
        const subject = aliasFor(work, groupKey);
        const intention = rewardGroupIntentions(owner, group, basis, rewardWorld ??= rewardWorldFacts(basis));
        for (const card of group.card_options) {
          push({ kind: "reward.take_card", subject, target: aliasFor(work, card.entity_id), label: String(card.name), mapped: true },
            { ...base, first, follow, group_key: groupKey, option_entity: card.entity_id,
              reward_intention: intention("card", card.entity_id) });
        }
        for (const option of group.card_alternatives) {
          if (option.is_native_skip) {
            if (group.can_skip_selection && surface.can_leave_with_unclaimed_rewards)
              push({ kind: "reward.decline_group", subject, target: null, label: option.title, mapped: true },
                { ...base, first, follow, group_key: groupKey, commitment: "decline_group",
                  reward_intention: intention("decline", option.option_id) });
          } else push({ kind: "reward.alternative", subject, target: null, option: option.option_id, label: option.title, mapped: true },
            { ...base, first, follow, group_key: groupKey,
              reward_intention: intention("alternative", option.option_id) });
        }
        continue;
      }
      if (group?.kind === "card") {
        // card_options alone does not certify Skip/Reroll/hooks, group relationships,
        // native disposal or side-effect-free preview qualification. Preserve the native
        // open action until the producer exposes a complete typed aggregation contract.
        kind = "reward.open_card_group";
        push({ kind, subject: subjectAlias, target: null, label: action.label, mapped: true }, { ...base, first, group_key: groupKey, commitment: "open_group" });
        continue;
      }
      push({ kind, subject: groupKey ? aliasFor(work, groupKey) : subjectAlias, target: null, label: action.label, mapped },
        { ...base, first, group_key: groupKey, commitment: groupKey ? "consume_group" : null });
      continue;
    }
    // A reward page with nothing left to claim only continues: the same mechanical step one Host
    // shows as a separate completion page ("reward.proceed"), so both read as one forced proceed.
    const leavesEmptyPage = kind === "reward.leave" && nativeKind === "reward_claim" && rewardItems.length === 0;
    if (leavesEmptyPage) kind = "reward.proceed";
    let commitment: Lowering["commitment"] = null; let groupKey: string | null = null;
    if (kind === "reward.leave" || leavesEmptyPage) commitment = "leave_reward_page";
    if (kind === "reward.leave" && completeRewardSurface(surface)) kind = "reward.leave_remaining";
    // Native card-page Skip is a return, not an irrevocable group refusal.
    if (kind === "card_reward.decline" && reward?.open_group) kind = "card_reward.return";
    if (kind === "card_reward.take" && reward?.open_group) { commitment = "consume_open_group"; groupKey = reward.open_group; }
    const follow: FollowRule[] = [];
    const intention = qualifiedSelector ? selectorIntention(surface, basis, action.verb, subjectId, ["r1.8", "r1.9"].includes(state.revision)) : null;
    if (intention) follow.push({ rule_id: "selector_intention", expect_native_kind: nativeKind,
      expect_verb: "confirm", optional: false });
    const shopLeave = nativeKind === "shop_inventory" && kind === "shop.leave"
      && typeof surface.shop_session_entity_id === "string" && surface.shop_session_entity_id.length > 0
      ? { owner: surface.shop_session_entity_id, world: shopWorldFacts(basis),
        context: canonicalJson(snapshot.interaction.content.context) } : null;
    if (shopLeave) follow.push({ rule_id: "shop_leave", expect_native_kind: "shop_room",
      expect_verb: "activate", optional: false });
    push({ kind, subject: SUBJECTLESS_KINDS.has(kind) ? null : subjectAlias, target: targetAlias,
      label: selectionFamily && kind === `${family}.finish` ? "Finish selection" : action.label, mapped },
      { ...base, first, ...(action.key ? { native_input_key: action.key } : {}), follow, commitment, group_key: groupKey, ...(intention ? { selector_intention: intention } : {}),
        ...(shopLeave ? { shop_leave: shopLeave } : {}) });
  }
  candidates.sort((a, b) => (a.sort < b.sort ? -1 : a.sort > b.sort ? 1 : 0));
  if (candidates.length > P1G_LIMITS.catalog_choices) missing.push("catalog_over_limit");
  const catalog: P1Choice[] = candidates.map((item, index) => {
    const choice_id = `c${index + 1}`;
    lowering[choice_id] = item.lowering;
    return { choice_id, ...item.choice };
  });
  if (selectionFamily && completeSelector(surface)) {
    (sceneContent.surface as Record<string, any>).selection_progress = {
      mode: "forward_append_only",
      selected_card_entity_ids: (sceneContent.surface as Record<string, any>).selected_card_entity_ids,
      remaining_slots: surface.max_select - surface.selected_count,
      minimum_additional_cards: Math.max(0, surface.min_select - surface.selected_count),
      finish_available: catalog.some(choice => choice.kind === `${family}.finish`)
    };
  }

  // Hosts state the native result differently (Managed surface.victory, Reference context.result).
  const victory = surface?.victory ?? (context.result === "win" ? true : context.result === "loss" ? false : undefined);
  const terminal = terminalScene ? { outcome: (victory === true ? "win" : victory === false ? "loss" : "unknown") as "win" | "loss" | "unknown" } : null;
  const decision = (snapshot.status === "interactive" || execution !== undefined) && catalog.length > 0;
  const status: P1Observation["status"] = terminalScene ? "terminal" : decision ? "decision" : "unsupported";
  if (status === "unsupported") missing.push(`scene:${nativeKind}:${snapshot.status}`);

  const commitments: P1Commitments = {
    // Commitments name groups by public alias only (the Host group id never reaches the model).
    declined_reward_groups: [...(reward?.declined ?? [])].map((key) => aliasFor(work, key)).sort(),
    reward_page_left: reward?.left ?? false,
    reward_dispositions: (reward?.declined ?? []).map(group => ({ group: aliasFor(work, group),
      selection_cleanup: "delivered", native_disposition: "pending_owner_skip" }))
  };

  const observation: P1Observation = {
    schema: P1G_OBSERVATION_SCHEMA, profile: P1G_PROFILE, revision: state.revision,
    envelope: { episode_id: state.episode_id, occurrence, host_kind: state.host_kind,
      source_snapshot_id: String(snapshot.snapshot_id), source_sequence: Number(snapshot.sequence), required_information_complete: false,
      read_instances: readInstances.map(({ listed }) => ({ read_id: String(listed.read_id), kind: String(listed.kind),
        target_referent_id: listed.target_referent_id ?? null })) },
    status,
    scene: { family, native_kind: nativeKind, content_schema: String(interaction.content_schema), stage: String(interaction.stage),
      prompt: typeof interaction.prompt === "string" ? interaction.prompt : null, content: sceneContent },
    run: runPart, player: playerPart, deck: deckPart, map: mapPart, combat: combatPart, piles: pilesPart,
    extra_reads: extraReads, commitments,
    hidden_by_policy: [...new Set<string>([...(snapshot.completeness?.hidden_by_policy ?? []),
      ...readInstances.flatMap(({ read }) => read?.completeness?.hidden_by_policy ?? [])])].sort(),
    catalog, terminal
  };
  if (canonicalJsonExceedsBytes(observation, P1G_LIMITS.observation_bytes)) missing.push("observation_over_limit");

  // No current producer has a typed, mechanism-qualified mandatory proof.
  const forced: string | null = null;

  const nextState: P1SessionState = {
    ...state, occurrence, last_snapshot_id: String(snapshot.snapshot_id), last_commitments: canonicalJson(reward ?? null),
    aliases: nextAliases(work),
    alias_counts: { ...work.counts, a: 0 }, reward_pages: rewardPages, reward
  };
  if (["r1.7", "r1.8", "r1.9"].includes(state.revision)) for (const item of Object.values(lowering))
    (item as { p1_revision?: "r1.7" | "r1.8" | "r1.9" }).p1_revision = state.revision as "r1.7" | "r1.8" | "r1.9";
  const complete = missing.length === 0 || (status === "terminal" && missing.every((item) => item.startsWith("read:")));
  return { state: nextState, observation: { ...observation, envelope: { ...observation.envelope, required_information_complete: complete } },
    lowering, forced_choice_id: forced, excluded, complete, missing,
    ...(settled ? { settled_relic_counter_projection: settled.receipt } : {}) };
}

/** Full public protocol state after a delivered commitment, shared with replay. */
export function commitmentView(state: P1SessionState): P1Commitments {
  const group = (id: string): string => {
    const alias = state.aliases[id];
    if (!alias) throw new Error("reward_commitment_public_identity_missing");
    return alias;
  };
  return { declined_reward_groups: (state.reward?.declined ?? []).map(group).sort(),
    reward_page_left: state.reward?.left ?? false,
    reward_dispositions: (state.reward?.declined ?? []).map(id => ({ group: group(id),
      selection_cleanup: "delivered", native_disposition: "pending_owner_skip" })) };
}

/** Commitment bookkeeping after an intention's native steps finished (status known). */
export function applyCommitment(state: P1SessionState, lowering: Lowering, delivered: boolean): P1SessionState {
  if (!delivered || !lowering.commitment || !state.reward) return state;
  const reward = state.reward;
  const add = (key: string | null) => key ? [...new Set([...reward.declined, key])] : reward.declined;
  switch (lowering.commitment) {
    case "decline_group": return { ...state, reward: { ...reward, declined: add(lowering.group_key) } };
    case "consume_group": return { ...state, reward: { ...reward, open_group: null } };
    case "open_group": return { ...state, reward: { ...reward, open_group: lowering.group_key } };
    case "consume_open_group": return { ...state, reward: { ...reward, open_group: null } };
    case "decline_open_group": return { ...state, reward: { ...reward, open_group: null, declined: add(lowering.group_key) } };
    case "leave_reward_page": return { ...state, reward: { ...reward, left: true, open_group: null } };
    default: return state;
  }
}

/** Mechanical selection metadata is not card state; all other public fields must match. */
function publicCardState(card: Record<string, any>): string {
  const { index: _index, is_selected: _selected, ...publicState } = card;
  return canonicalJson(publicState);
}

/** Follow-up native step for a declared fold, taken only from the successor's own catalog. */
export function resolveFollow(rule: FollowRule, lowering: Lowering, successor: unknown): NativeStep | null {
  const snapshot = decodePlayerSnapshot(successor).raw as Record<string, any>;
  if (snapshot.status !== "interactive" || snapshot.interaction.kind !== rule.expect_native_kind
      || snapshot.bound_actions.status !== "complete" || snapshot.completeness.status !== "complete"
      || snapshot.interaction.content_schema !== `sts2.player-environment/surface/${rule.expect_native_kind}-1`
      || snapshot.interaction.content.surface?.kind !== rule.expect_native_kind) return null;
  const actions = snapshot.bound_actions.actions as NativeAction[];
  if (rule.rule_id === "card_reward_select") {
    // Verify the opened native choice is exactly the previewed option before selecting it.
    const cards = snapshot.interaction.content.surface?.cards as Record<string, any>[] | undefined;
    const byEntity = Array.isArray(cards) && lowering.option_entity
      ? cards.filter((card) => card.entity_id === lowering.option_entity) : [];
    const option = byEntity.length === 1 ? byEntity[0] : undefined;
    if (!option || lowering.option_public == null || publicCardState(option) !== lowering.option_public) return null;
    const matches = actions.filter((item) => item.verb === "select" && item.subject_referent_id === option.entity_id);
    if (matches.length !== 1) return null;
    const only = matches[0]!;
    return { bound_action_id: only.bound_action_id, verb: only.verb, label: only.label };
  }
  // A matching kind plus a unique confirm/continue is not an intention/owner proof.
  // Selector/shop folds require a complete sealed basis; a snapshot alone is not that proof.
  return null;
}

/** Resolve a continuation only from a complete sealed successor basis. */
export function resolveFollowBasis(rule: FollowRule, lowering: Lowering, basis: P1Basis): NativeStep | null {
  const next = reduce(createSession("continuation-check", "reference", lowering.p1_revision ?? P1G_REVISION), basis);
  if (lowering.p1_revision === "r1.7") basis = reprojectSettledRelicCounters(basis).basis;
  if (!next.complete || next.observation.status !== "decision") return null;
  // reduce above validated the original source; do not revalidate a derived
  // persistent counter against the untouched raw navigation provenance.
  const currentSnapshot = () => lowering.p1_revision === "r1.7"
    ? basis.snapshot as Record<string, any> : decodePlayerSnapshot(basis.snapshot).raw as Record<string, any>;
  if (rule.rule_id === "abandon_intention" && ["r1.8", "r1.9"].includes(lowering.p1_revision ?? "") && lowering.abandon_intention
      && !rule.optional && rule.expect_native_kind === "abandon_run_confirmation" && rule.expect_verb === "confirm"
      && matchesAbandonIntention(lowering.abandon_intention, basis)) {
    const snapshot = currentSnapshot();
    const surface = snapshot.interaction.content.surface;
    const yes = surface.controls.find((control: any) => control.semantic_id === "yes" && control.enabled);
    const actions = snapshot.bound_actions.actions.filter((action: NativeAction) => action.verb === "confirm"
      && action.subject_referent_id === yes?.entity_id);
    if (actions.length !== 1) return null;
    return { bound_action_id: actions[0].bound_action_id, verb: actions[0].verb, label: actions[0].label };
  }
  if (rule.rule_id === "shop_leave" && lowering.shop_leave && !rule.optional
      && rule.expect_native_kind === "shop_room" && rule.expect_verb === "activate") {
    const snapshot = basis.snapshot as Record<string, any>;
    const surface = snapshot.interaction.content.surface;
    if (snapshot.interaction.kind !== "shop_room" || surface.shop_session_entity_id !== lowering.shop_leave.owner
        || surface.can_proceed !== true || shopWorldFacts(basis) !== lowering.shop_leave.world
        || canonicalJson(snapshot.interaction.content.context) !== lowering.shop_leave.context) return null;
    const choices = next.observation.catalog.filter(choice => choice.kind === "shop.leave");
    const first = choices.length === 1 ? next.lowering[choices[0]!.choice_id]?.first : null;
    return first?.verb === "activate" ? first : null;
  }
  if (rule.rule_id === "selector_intention" && lowering.selector_intention && !rule.optional
      && rule.expect_native_kind === lowering.selector_intention.native_kind
      && rule.expect_verb === "confirm" && matchesSelectorIntention(lowering.selector_intention, basis, ["r1.8", "r1.9"].includes(lowering.p1_revision ?? ""))) {
    const snapshot = currentSnapshot();
    const surface = snapshot.interaction.content.surface;
    const controls = surface.current_controls.filter((c: Record<string, any>) => (c.operation === "confirm" || c.operation === "confirm_selection"));
    if (controls.length !== 1) return null;
    const actions = snapshot.bound_actions.actions.filter((a: NativeAction) => a.verb === "confirm"
      && a.subject_referent_id === controls[0].entity_id);
    if (actions.length !== 1) return null;
    const action = actions[0];
    return { bound_action_id: action.bound_action_id, verb: action.verb, label: action.label };
  }
  if (rule.rule_id !== "reward_intention" || !lowering.reward_intention
      || rule.expect_native_kind !== "card_reward_selection" || rule.optional) return null;
  const plan = lowering.reward_intention;
  if (!matchesRewardIntention(plan, basis)) return null;
  const snapshot = currentSnapshot();
  const surface = snapshot.interaction.content.surface;
  const actions = snapshot.bound_actions.actions as NativeAction[];
  let matches: NativeAction[];
  if (plan.kind === "card") {
    if (!surface.selectable_card_entity_ids.includes(plan.option)) return null;
    matches = actions.filter(a => a.verb === "select" && a.subject_referent_id === plan.option);
  } else {
    const options = surface.alternatives.filter((o: Record<string, any>) => o.option_id === plan.option && o.enabled
      && (plan.kind !== "decline" || o.is_native_skip === true));
    if (options.length !== 1) return null;
    matches = actions.filter(a => ["skip", "activate"].includes(a.verb) && a.subject_referent_id === options[0].entity_id);
  }
  if (matches.length !== 1) return null;
  const action = matches[0]!;
  return { bound_action_id: action.bound_action_id, verb: action.verb, label: action.label };
}

/** Model-visible view: the envelope is binding metadata only. */
export function modelView(observation: P1Observation): Omit<P1Observation, "envelope"> {
  const { envelope: _envelope, ...rest } = observation;
  return rest;
}
