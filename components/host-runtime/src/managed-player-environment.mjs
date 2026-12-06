import { validateInitialProgress } from "./native-baseline.mjs";
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";
import {
  SUPPORTED_PLAYER_ENVIRONMENT_PROTOCOL,
  decodePlayerRead,
  decodePlayerReceipt,
  decodePlayerSnapshot
} from "@rsgcsg/sts2-connector-client";
import { completePublicUpgradePreview } from "@rsgcsg/sts2-connector-client/p1-global";
import { crystalSphereSurface } from "./managed-crystal-sphere.mjs";
import { startManagedCandidateRuntime } from "./managed-candidate.mjs";
import { RAW_LINE, isNativeCompactDivergence } from "./json-line-process.mjs";
import {
  COMPACT_FORMAT, CompactStateDivergence, CompactStateReconstructor, compactSampleSchedule,
  DEFAULT_RECONCILE_INTERVAL, DEFAULT_SAMPLE_RATE
} from "./managed-native-compact.mjs";
import { ProjectionMemo, ProjectionMemoDivergence, validateProjectionMemo } from "./managed-projection-memo.mjs";

const ACTION_LIMIT = 512;
const CARD_ALTERNATIVE_OUTCOMES = new Set(["do_nothing", "end_selection_and_complete_reward", "end_selection_and_do_not_complete_reward"]);
// Pinned native TargetType values supported by the current Managed combat
// inputs. AnyAlly lacks a complete published single-player target domain.
// Potion values must also agree with the exact native binding switch; its
// TargetedNoCreature case needs a non-creature target referent not projected here.
const SUPPORTED_MANAGED_CARD_TARGET_TYPES = new Set([
  "None", "Self", "AnyEnemy", "AllEnemies", "RandomEnemy", "AnyPlayer",
  "AllAllies", "TargetedNoCreature", "Osty"
]);
const SUPPORTED_MANAGED_POTION_TARGET_TYPES = new Set([
  "None", "Self", "AnyEnemy", "AllEnemies", "RandomEnemy", "AllAllies", "AnyPlayer"
]);
const INFORMATION_POLICY = Object.freeze({
  id: "player_visible_v1",
  scope: "Information currently presented by, or normally inspectable through, the local player's game UI.",
  includes_hidden_information: false,
  unknown_field_behavior: "omit_and_mark_incomplete"
});

function plainObject(value) {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

function canonicalValue(value) {
  if (Array.isArray(value)) return value.map(canonicalValue);
  if (!plainObject(value)) return value;
  return Object.fromEntries(Object.keys(value).sort()
    .map((key) => [key, canonicalValue(value[key])]));
}

function digest(value) {
  return createHash("sha256").update(JSON.stringify(canonicalValue(value))).digest("hex");
}

// A frozen native value (shared by the compact reconstructor) is immutable public data
// already; under the E5 memo it is shared instead of copied. Same JSON either way.
function cloneOrShare(value) {
  return activeMemo === null ? structuredClone(value) : activeMemo.share(value);
}

function stableId(prefix, ...parts) {
  return `${prefix}_${digest(parts).slice(0, 24)}`;
}

function supportsManagedCardTargetType(targetType) {
  return SUPPORTED_MANAGED_CARD_TARGET_TYPES.has(targetType);
}

function supportsManagedPotionTargetType(targetType) {
  return SUPPORTED_MANAGED_POTION_TARGET_TYPES.has(targetType);
}

function definitionId(value) {
  const text = String(value ?? "UNKNOWN");
  const entry = text.includes(".") ? text.slice(text.lastIndexOf(".") + 1) : text;
  return entry.trim().replace(/[^a-z0-9]+/giu, "_").replace(/^_+|_+$/gu, "").toUpperCase() || "UNKNOWN";
}

function visibleState({ enabled = null, selected = null } = {}) {
  return {
    visible: true,
    ...(enabled == null ? {} : { enabled }),
    ...(selected == null ? {} : { selected }),
    observation_basis: "native_visible_fact"
  };
}

// Reserved key of the session alias map that holds the A1 derived-id table (entity
// keys are JSON arrays, so this key never collides with one).
const DERIVED_ALIAS_TABLE = "derived-id-table";

function createProjectionContext({
  state, runtimeInstanceId, sequence, identityMode = "crypto", publicEntityAliases
}) {
  if (!["crypto", "sequence"].includes(identityMode)) {
    throw new TypeError("Managed projection identityMode must be crypto or sequence.");
  }
  // The private raw-state digest is only carried in bindings and the projection's own
  // accessor. It is computed on first read, from the same bytes, and never eagerly: the
  // fast chain reads it only for the sampled memo check (Wave 2B).
  let rawStateShaValue, rawStateShaDone = false;
  const rawStateSha = () => {
    if (!rawStateShaDone) { rawStateShaValue = identityMode === "crypto" ? digest(state) : null; rawStateShaDone = true; }
    return rawStateShaValue;
  };
  // This is the existing profile's projection version, not a P1 semantic
  // occurrence. Private state (including hidden order/RNG) never enters it.
  const snapshotId = `managed_${runtimeInstanceId}_s${sequence}`;
  const interactionId = `interaction_${runtimeInstanceId}_s${sequence}`;
  const referents = [];
  // First referent per id: same answer as referents.find(r => r.referent_id === id), in O(1).
  const firstReferents = new Map();
  const actions = [];
  const bindings = new Map();
  const projectionAliases = new Map();

  function publicId(prefix, scope, ordinal) {
    return identityMode === "crypto"
      ? stableId(prefix, runtimeInstanceId, scope, ordinal)
      : `${prefix}_${runtimeInstanceId}_${scope}_${ordinal}`;
  }

  function makeId(prefix, ...parts) {
    // Private operands can key a lookup, never a public digest or identifier.
    // First use follows public projection order; Draw is normalized before it.
    const key = JSON.stringify(canonicalValue([prefix, ...parts]));
    if (!projectionAliases.has(key)) {
      projectionAliases.set(key, publicId(prefix, `s${sequence}`, projectionAliases.size + 1));
    }
    return projectionAliases.get(key);
  }

  function entityId(kind, nativeRef) {
    if (typeof nativeRef !== "string" || nativeRef.length === 0) {
      return makeId(kind, "unbound", projectionAliases.size);
    }
    const key = JSON.stringify([kind, nativeRef]);
    if (!publicEntityAliases.has(key)) {
      // Only a first PUBLIC appearance allocates this alias. The native token's
      // value/allocation counter is a private map key, not an alias ingredient.
      publicEntityAliases.set(key, publicId(kind, `visible_s${sequence}`, entityOrdinal()));
    }
    return publicEntityAliases.get(key);
  }

  // Entity ordinals count entity aliases only: the derived table below lives under
  // one reserved key, so adding derived ids never renumbers a later entity id.
  function entityOrdinal() {
    return publicEntityAliases.size + 1 - (publicEntityAliases.has(DERIVED_ALIAS_TABLE) ? 1 : 0);
  }

  // A1 (stable derived ids): an id that lives inside a parent's public content
  // (hover/tooltip card, a position whose native object has no unique ref) is
  // keyed by its parent's stable identity plus a public position, so the same
  // public position keeps its id from step to step. Allocation follows the entityId
  // rule (first public appearance) with its own table and ordinals, so entity ids
  // keep exactly their previous values. The parent key is the parent's public
  // id or its native token; like entityId's token it is only a private map key,
  // never an alias ingredient. Positions are public UI facts (preview index,
  // tooltip ordinal, offered slot index); no native-internal order is a key.
  // Without a stable parent key the id stays snapshot-scoped exactly as before,
  // so two different screens can never share an identity.
  function derivedId(kind, parentKey, ...position) {
    if (!position.every(part => part === null || typeof part === "string" || typeof part === "boolean"
        || Number.isSafeInteger(part))) throw new TypeError("derived id position must be public scalars");
    if (typeof parentKey !== "string" || parentKey.length === 0) return makeId(kind, ...position);
    let table = publicEntityAliases.get(DERIVED_ALIAS_TABLE);
    if (table === undefined) publicEntityAliases.set(DERIVED_ALIAS_TABLE, table = new Map());
    const key = JSON.stringify([kind, parentKey, ...position]);
    if (!table.has(key)) table.set(key, publicId(kind, `derived_s${sequence}`, table.size + 1));
    return table.get(key);
  }

  // A non-entity referent whose id is also its content entity_id (rest option, card
  // reward alternative): derived the same way under the "ref" prefix; without a
  // stable parent it keeps today's snapshot-scoped id (null = referent() default).
  function stableReferentId(role, parentKey, index) {
    return typeof parentKey === "string" && parentKey.length > 0 ? derivedId("ref", parentKey, role, index) : null;
  }

  function referent({
    role,
    label,
    properties,
    enabled = null,
    selected = null,
    occurrence = 0,
    id = null,
    includeEntityId = true,
    kind = "entity"
  }) {
    const referentId = id ?? makeId("ref", snapshotId, role, properties, occurrence);
    // E5: a session-stable referent over memoized (frozen) properties is itself kept.
    const value = referentValue(id === null ? null : activeMemo,
      [referentId, role, kind, label == null ? null : String(label), enabled, selected, includeEntityId], properties);
    referents.push(value);
    if (!firstReferents.has(referentId)) firstReferents.set(referentId, value);
    return value;
  }

  function action({ verb, subject = null, arguments: actionArguments = [], label, raw }) {
    const descriptor = {
      verb,
      subject_referent_id: subject?.referent_id ?? null,
      arguments: actionArguments.map(({ role, referent }) => ({
        role,
        referent_id: referent.referent_id
      })),
      label
    };
    const boundActionId = makeId("action", snapshotId, descriptor, raw);
    const value = {
      bound_action_id: boundActionId,
      verb,
      interaction_id: interactionId,
      subject_referent_id: descriptor.subject_referent_id,
      arguments: descriptor.arguments,
      label
    };
    actions.push(value);
    bindings.set(boundActionId, Object.freeze({
      get expected_raw_state_sha256() { return rawStateSha(); },
      raw_request: canonicalValue(raw),
      action: value
    }));
    return value;
  }

  return {
    state,
    sequence,
    get rawStateSha() { return rawStateSha(); },
    snapshotId,
    interactionId,
    referents,
    hasReferent: id => firstReferents.has(id),
    referentById: id => firstReferents.get(id),
    actions,
    bindings,
    detailReads: [],
    catalogReads: [],
    id: makeId,
    entityId,
    derivedId,
    stableReferentId,
    existingEntityId: (kind, nativeRef) => publicEntityAliases.get(JSON.stringify([kind, nativeRef])) ?? null,
    referent,
    action
  };
}

function withoutDeck(player) {
  if (!plainObject(player)) return null;
  const {
    deck: _deck,
    settled_relic_counter_game_mvid: _settledGameMvid,
    native_ref: _nativeRef,
    relics = [],
    potions = [],
    ...visible
  } = player;
  const publicPersistentItem = (item) => {
    const {
      native_ref: _nativeItemRef,
      valid_target_refs: _validTargetRefs,
      binding_supported: _bindingSupported,
      hover_facts_complete: _hoverFactsComplete,
      vars: _dynamicVariables,
      settled_relic_counter: _settledCounter,
      ...publicItem
    } = item;
    return publicItem;
  };
  return {
    ...visible,
    relics: relics.map(publicPersistentItem),
    potions: potions.map(publicPersistentItem)
  };
}

function cardProperties(card) {
  return {
    definition_id: definitionId(card?.id ?? card?.name),
    name: card?.name ?? null,
    type: card?.type ?? "Unknown",
    cost: String(card?.cost ?? "?"),
    rarity: card?.rarity ?? "Unknown",
    is_upgraded: card?.upgraded === true || card?.is_upgraded === true,
    description: card?.description ?? null,
    target_type: card?.target_type ?? null,
    can_play: card?.can_play ?? null,
    stats: card?.stats ?? null,
    keywords: card?.keywords ?? null,
    after_upgrade: card?.after_upgrade ?? null
  };
}

function mapPointType(value) {
  return String(value ?? "unknown").toLowerCase();
}

function mapCoordinateKey(col, row) {
  return `${col},${row}`;
}

function buildPersistentVisibleState(state, entityId) {
  const run = state.context;
  const player = state.player;
  if (!plainObject(run) || !plainObject(player)) {
    return { content: null, complete: false, missing: ["canonical_persistent_run_identity"] };
  }
  const bosses = Array.isArray(run.bosses) ? run.bosses : [];
  const modifiers = Array.isArray(run.modifiers) ? run.modifiers : [];
  const relics = Array.isArray(player.relics) ? player.relics : [];
  const potions = Array.isArray(player.potions) ? player.potions : [];
  const requiredScalars = [
    run.act,
    run.act_definition_id,
    run.act_name,
    run.total_floor,
    run.ascension,
    player.native_ref,
    player.character_id,
    player.name,
    player.hp,
    player.max_hp,
    player.gold,
    player.max_potion_slots
  ];
  const scalarIdentityComplete = requiredScalars.every((value) => value != null)
    && bosses.every((boss) => typeof boss?.id === "string" && Number.isSafeInteger(boss?.order));
  const entityIdentityComplete = relics.every((relic) =>
    typeof relic?.native_ref === "string" && typeof relic?.id === "string")
    && potions.every((potion) =>
      typeof potion?.native_ref === "string" && typeof potion?.id === "string");
  const hasCompleteHoverFacts = (item) => item?.hover_facts_complete === true
    && Array.isArray(item?.keywords)
    && Array.isArray(item?.card_previews);
  const stableDetailsComplete = [...relics, ...potions, ...modifiers].every(hasCompleteHoverFacts);
  const complete = scalarIdentityComplete && entityIdentityComplete && stableDetailsComplete;
  if (!complete) {
    return {
      content: null,
      complete: false,
      missing: [
        ...(scalarIdentityComplete ? [] : ["canonical_persistent_run_identity"]),
        ...(entityIdentityComplete ? [] : ["native_persistent_entity_identity"]),
        ...(stableDetailsComplete ? [] : ["persistent_hover_or_modifier_facts"])
      ]
    };
  }
  const playerEntityId = entityId("player", player.native_ref);
  return {
    complete: true,
    missing: [],
    content: {
      content_schema: "sts2.player-environment/persistent/run-player-1",
      content: {
        scope: "active_single_player_run",
        run: {
          act: run.act,
          act_definition_id: definitionId(run.act_definition_id),
          act_name: run.act_name,
          floor: run.total_floor,
          ascension: run.ascension,
          bosses: bosses.map((boss) => ({
            definition_id: definitionId(boss.id),
            name: boss.name ?? null,
            order: boss.order
          })),
          // Wave 2B: WingedBoots' public use count (no hard-coded 3), omitted when the native
          // does not send the fact.
          ...(plainObject(run.free_travel)
            && (Number.isSafeInteger(run.free_travel.times_used) || typeof run.free_travel.is_used_up === "boolean")
            ? { free_travel: {
              ...(Number.isSafeInteger(run.free_travel.times_used) ? { times_used: run.free_travel.times_used } : {}),
              ...(typeof run.free_travel.is_used_up === "boolean" ? { is_used_up: run.free_travel.is_used_up } : {})
            } } : {}),
          modifiers: modifiers.map(modifier => ({
            definition_id: definitionId(modifier.id ?? modifier.name),
            name: modifier.name ?? null,
            description: visibleText(modifier.description),
            keywords: visibleHoverKeywords(modifier.keywords),
            card_previews: visibleHoverCards(modifier.card_previews, "modifier", modifier.native_ref, entityId)
          }))
        },
        player: {
          entity_id: playerEntityId,
          character_definition_id: definitionId(player.character_id),
          character_name: player.name,
          hp: player.hp,
          max_hp: player.max_hp,
          gold: player.gold,
          // Memo key = the item's alias plus its preview aliases (allocated here, in the original order).
          relics: relics.map(relic => {
            const id = entityId("relic", relic.native_ref);
            const previewIds = hoverCardIds(relic.card_previews, "relic", relic.native_ref, entityId);
            return memoized("persistent_relic", relic, JSON.stringify([id, previewIds]), () => ({
              entity_id: id,
              definition_id: definitionId(relic.id),
              name: relic.name ?? null,
              description: relic.description ?? null,
              ...(relic.counter == null ? {} : { counter: relic.counter }),
              keywords: visibleHoverKeywords(relic.keywords),
              card_previews: visibleHoverCards(relic.card_previews, "relic", relic.native_ref, entityId)
            }));
          }),
          potions: potions.map(potion => {
            const id = entityId("potion", potion.native_ref);
            const previewIds = hoverCardIds(potion.card_previews, "potion", potion.native_ref, entityId);
            return memoized("persistent_potion", potion, JSON.stringify([id, previewIds]), () => ({
              entity_id: id,
              definition_id: definitionId(potion.id),
              name: potion.name ?? null,
              description: potion.description ?? null,
              slot: potion.slot,
              keywords: visibleHoverKeywords(potion.keywords),
              card_previews: visibleHoverCards(potion.card_previews, "potion", potion.native_ref, entityId)
            }));
          }),
          max_potion_slots: player.max_potion_slots
        },
        completeness: {
          player_visible_semantics: "complete_for_strategy_relevant_persistent_single_player_hud",
          sources: [
            "RunState.CurrentActIndex+Act+TotalFloor+AscensionLevel+Modifiers",
            "NTopBar+NTopBarBossIcon+NTopBarFloorIcon+NTopBarHp+NTopBarGold",
            "NRelicInventory+NPotionContainer+LocalContext.GetMe"
          ],
          missing: []
        }
      }
    }
  };
}

function currentMapContent(raw, entityId) {
  if (!plainObject(raw) || raw.status !== "captured" || raw.kind !== "map" || !Array.isArray(raw.nodes)
    || !Array.isArray(raw.visited) || !Number.isSafeInteger(raw.act_index) || !("current_position" in raw)) return null;
  const coordinate = value => plainObject(value) && Number.isSafeInteger(value.col) && Number.isSafeInteger(value.row)
    && (value.point_type === null || typeof value.point_type === "string");
  const keys = new Set(), refs = new Set();
  if (raw.nodes.length === 0 || raw.nodes.some(node => !coordinate(node) || typeof node.native_ref !== "string"
      || node.native_ref.length === 0 || typeof node.point_type !== "string" || !node.point_type
      || !["none", "untravelable", "traveled", "travelable"].includes(node.state) || !Array.isArray(node.children)
      || node.children.some(child => !coordinate(child)) || keys.has(mapCoordinateKey(node.col,node.row))
      || refs.has(node.native_ref) || !keys.add(mapCoordinateKey(node.col,node.row)) || !refs.add(node.native_ref))) return null;
  const types = new Map(raw.nodes.map(node => [mapCoordinateKey(node.col,node.row),node.point_type]));
  const typeMatches = value => !types.has(mapCoordinateKey(value.col,value.row)) ? value.point_type === null
    : value.point_type === types.get(mapCoordinateKey(value.col,value.row));
  if (raw.nodes.some(node => node.children.some(child => !keys.has(mapCoordinateKey(child.col,child.row)) || !typeMatches(child)))
    || raw.visited.some(value => !coordinate(value) || !typeMatches(value))
    || raw.current_position !== null && (!coordinate(raw.current_position) || !typeMatches(raw.current_position))) return null;
  const copyCoordinate = value => ({ col: value.col, row: value.row, point_type: value.point_type });
  return { kind: "map", act_index: raw.act_index,
    current_position: raw.current_position === null ? null : copyCoordinate(raw.current_position),
    visited: raw.visited.map(copyCoordinate), nodes: raw.nodes.map(node => {
      const id = entityId("map_point",node.native_ref);
      return memoized("map_node", node, id, () => ({ entity_id: id,
        col: node.col, row: node.row, point_type: node.point_type, state: node.state,
        children: node.children.map(copyCoordinate) }));
    }) };
}

function mapRead(snapshotId, state, makeId, entityId) {
  if (!plainObject(state.context) || !("current_map" in state.context) || state.decision === "game_over") return null;
  const content = currentMapContent(state.context.current_map, entityId);
  return { descriptor: { read_id: makeId("read",snapshotId,"map"), kind: "map", target_referent_id: null,
      content_schema: "sts2.player-environment/read/map-1", visibility_basis: "player_openable_current_generated_map",
      snapshot_bound: true, ordering_semantics: "native_map_topology", hidden_by_policy: [] },
    content: content ?? { kind: "map" }, completeness: { status: content ? "complete" : "partial",
      visible_information: "current_generated_map_without_action_authority", interaction_discovery: "read_only",
      missing: content ? [] : ["current_native_map_read_unavailable"], hidden_by_policy: [] } };
}

function buildVisibleMap(state, ctx) {
  if (plainObject(state.context?.current_map)) {
    const raw = state.context.current_map;
    const context = currentMapContent(raw, ctx.entityId);
    if (context === null || !Array.isArray(state.choices)) return null;
    const travelable = raw.nodes.filter(node => node.state === "travelable");
    const exact = state.choices.length === travelable.length && state.choices.every(choice =>
      travelable.filter(node => node.native_ref === choice.native_ref && node.col === choice.col && node.row === choice.row).length === 1);
    const nextOptions = exact ? state.choices.map(choice => {
      const node = context.nodes.find(node => node.col === choice.col && node.row === choice.row);
      const item = ctx.referent({ role: "option", id: node.entity_id, label: null,
        properties: { col: node.col, row: node.row, point_type: node.point_type } });
      ctx.action({ verb: "activate", subject: item, label: `Choose ${node.point_type} at (${node.col},${node.row})`,
        raw: { cmd: "action", action: "select_map_node", args: { col: node.col, row: node.row, map_point_ref: choice.native_ref } } });
      return item.properties;
    }) : [];
    return { context, surface: { kind: "map_navigation", travel_enabled: true, traveling: false,
      drawing_mode: "none", next_options: nextOptions, can_exit_annotation: false }, complete: exact,
      missing: exact ? [] : ["current_map_choices_do_not_match_same_native_capture"] };
  }
  const map = state.visible_map;
  if (!plainObject(map) || map.type !== "map" || !Array.isArray(map.rows)) return null;
  const choices = Array.isArray(state.choices) ? state.choices : [];
  const choicesByCoord = new Map(choices.map((choice) => [
    mapCoordinateKey(choice.col, choice.row),
    choice
  ]));
  const rows = map.rows.flatMap((row) => Array.isArray(row) ? row : []);
  const nodesByCoord = new Map(rows.map((node) => [
    mapCoordinateKey(node.col, node.row),
    node
  ]));
  for (const choice of choices) {
    const key = mapCoordinateKey(choice.col, choice.row);
    nodesByCoord.set(key, { ...(nodesByCoord.get(key) ?? {}), ...choice });
  }
  if (plainObject(map.boss)) {
    const key = mapCoordinateKey(map.boss.col, map.boss.row);
    nodesByCoord.set(key, { ...(nodesByCoord.get(key) ?? {}), ...map.boss, children: [] });
  }
  const rawNodes = [...nodesByCoord.values()];
  const typeByCoord = new Map(rawNodes.map((node) => [
    mapCoordinateKey(node.col, node.row),
    mapPointType(node.type)
  ]));
  const nodes = [];
  const nextOptions = [];
  let nativeIdentityComplete = true;
  let topologyComplete = true;
  for (const node of rawNodes.sort((left, right) => left.row - right.row || left.col - right.col)) {
    const key = mapCoordinateKey(node.col, node.row);
    const choice = choicesByCoord.get(key);
    const children = [...(node.children ?? [])]
      .sort((left, right) => left.row - right.row || left.col - right.col)
      .map((child) => {
      const childKey = mapCoordinateKey(child.col, child.row);
      const pointType = mapPointType(child.type ?? typeByCoord.get(childKey));
      if (child.type == null && !typeByCoord.has(childKey)) topologyComplete = false;
      return { col: child.col, row: child.row, point_type: pointType };
      });
    const pointType = mapPointType(node.type);
    const nodeState = choice != null
      ? "travelable"
      : node.current === true || node.visited === true ? "traveled" : "untravelable";
    let referent;
    if (choice != null) {
      nativeIdentityComplete = nativeIdentityComplete
        && typeof choice.native_ref === "string" && choice.native_ref.length > 0;
      referent = ctx.referent({
        role: "option",
        label: null,
        properties: { col: node.col, row: node.row, point_type: pointType }
      });
      nextOptions.push(referent.properties);
      ctx.action({
        verb: "activate",
        subject: referent,
        label: `Choose ${pointType} at (${node.col},${node.row})`,
        raw: {
          cmd: "action",
          action: "select_map_node",
          args: { col: node.col, row: node.row, map_point_ref: choice.native_ref }
        }
      });
    } else {
      referent = ctx.referent({
        role: "node",
        label: null,
        properties: {
          col: node.col,
          row: node.row,
          point_type: pointType,
          state: nodeState,
          children
        }
      });
    }
    nodes.push({
      col: node.col,
      row: node.row,
      point_type: pointType,
      state: nodeState,
      children,
      entity_id: referent.referent_id
    });
  }
  const coordinate = (value) => value == null ? null : ({
    col: value.col,
    row: value.row,
    point_type: typeByCoord.get(mapCoordinateKey(value.col, value.row)) ?? null
  });
  const current = coordinate(map.current_coord);
  const visited = rawNodes.filter((node) => node.visited === true).map(coordinate);
  return {
    surface: {
      kind: "map_navigation",
      travel_enabled: true,
      traveling: false,
      drawing_mode: "none",
      next_options: nextOptions,
      can_exit_annotation: false
    },
    context: {
      kind: "map",
      act_index: state.context?.act_index,
      current_position: current,
      visited,
      nodes
    },
    complete: nativeIdentityComplete && topologyComplete && rawNodes.length > 1,
    missing: [
      ...(nativeIdentityComplete ? [] : ["native_map_point_identity"]),
      ...(topologyComplete && rawNodes.length > 1 ? [] : ["full_visible_map_topology"])
    ]
  };
}

function visibleText(value, preserveLines = false) {
  return value == null
    ? null
    : String(value)
      // Same inline-icon text as NativeVisibleText.Strip in the Reference Host.
      .replace(/\[img\]([\s\S]*?)\[\/img\]/gu, (_match, asset) => `[${asset.slice(asset.lastIndexOf("/") + 1)}]`)
      .replace(/\[\/?[a-z_][a-z0-9_=]*\]/giu, "").replace(/\n/gu, preserveLines ? "\n" : " ");
}

function visibleHoverKeywords(keywords) {
  return keywords.map((keyword) => ({
    name: visibleText(keyword?.name),
    description: visibleText(keyword?.description)
  }));
}

function hoverCardIds(cards, ownerKind, ownerRef, entityId) {
  return cards.map((card, index) =>
    entityId("tooltip_card", JSON.stringify([ownerKind, ownerRef, index, card?.id, card?.is_upgraded])));
}

function visibleHoverCards(cards, ownerKind, ownerRef, entityId) {
  const ids = hoverCardIds(cards, ownerKind, ownerRef, entityId);
  return cards.map((card, index) => {
    const { target_type: _target, can_play: _play, unplayable_reason: _reason, ...visible } = visibleCombatCard(card, ids[index]);
    return visible;
  });
}

/** One referent from its scalar fields and its properties. The memo key is exactly the field tuple
 * the referent is built from, so no field that reaches the output can be missing from the key; with
 * memo (null = build) a frozen properties object and an equal tuple give back the same frozen referent. */
export function referentValue(memo, fields, properties) {
  const build = () => {
    const [referentId, role, kind, label, enabled, selected, includeEntityId] = fields;
    return {
      referent_id: referentId,
      role,
      kind,
      label,
      state: visibleState({ enabled, selected }),
      properties_schema: properties === null ? null : `sts2.player-environment/referent/${role.replace(/[^a-z0-9_]+/giu, "_").toLowerCase()}-1`,
      properties: properties === null ? null : { ...properties, ...(includeEntityId ? { entity_id: referentId } : {}) }
    };
  };
  return memo == null ? build() : memo.value("referent", properties, JSON.stringify(fields), build);
}

/** E5: build() through the active projection memo (kept identity for a frozen input and the same
 * scalar key), or directly when no memo runs. Every public id the output holds must be computed by
 * the caller and be part of `key`, so a hit allocates nothing and skips no allocation. */
function memoized(site, input, key, build) {
  return activeMemo === null ? build() : activeMemo.value(site, input, key, build);
}

function visibleCombatCard(card, entityId, depth = 0) {
  return memoized("visible_combat_card", card, `${entityId}\u0000${depth}`, () => buildVisibleCombatCard(card, entityId, depth));
}

function buildVisibleCombatCard(card, entityId, depth) {
  return {
    entity_id: entityId,
    definition_id: definitionId(card?.id ?? card?.name),
    name: card?.name ?? null,
    type: card?.type ?? "Unknown",
    cost: String(card?.cost ?? "?"),
    ...(card?.star_cost == null ? (depth > 0 ? { star_cost: null } : {}) : { star_cost: String(card.star_cost) }),
    description: visibleText(card?.description),
    rarity: card?.rarity ?? "Unknown",
    is_upgraded: card?.is_upgraded === true || card?.upgraded === true,
    is_selected: false,
    ...(card?.enchantment == null ? {} : {
      existing_enchantment: {
        definition_id: definitionId(card.enchantment_id ?? card.enchantment),
        name: card.enchantment,
        description: card.enchantment_description ?? null,
        amount: card.enchantment_amount ?? 0,
        observation_source: "card_hover_semantics"
      }
    }),
    // Wave 2B: the native already renders the affliction (id/title/exact amount) on hand and
    // deck cards; legacy cards without one omit the field, so their bytes are unchanged.
    ...(card?.affliction == null ? {} : {
      affliction: {
        id: definitionId(card.affliction_id ?? card.affliction),
        name: card.affliction,
        amount: Number.isSafeInteger(card.affliction_amount) ? card.affliction_amount : 0
      }
    }),
    ...(Number.isSafeInteger(card?.replay_count) ? { replay_count: card.replay_count } : {}),
    target_type: card?.target_type ?? null,
    can_play: card?.can_play ?? null,
    ...(card?.unplayable_reason == null ? {} : { unplayable_reason: card.unplayable_reason }),
    ...(Array.isArray(card?.keywords) ? { keywords: card.keywords.map((tip) => ({
      name: visibleText(tip?.name), description: visibleText(tip?.description)
    })) } : {}),
    ...(depth < 16 && Array.isArray(card?.card_previews) ? { card_previews: card.card_previews.map((preview) =>
      visibleCombatCard(preview, null, depth + 1)) } : {})
  };
}

function visibleCardBase(card, entityId) {
  const build = () => {
    const { keywords: _keywords, card_previews: _previews, ...base } = visibleCombatCard(card, entityId);
    return base;
  };
  return memoized("visible_card_base", card, String(entityId), build);
}

function visibleStatus(status) {
  return {
    definition_id: definitionId(status?.id ?? status?.name),
    name: status?.name ?? null,
    amount: status?.amount ?? 0,
    type: status?.type ?? "Unknown",
    description: visibleText(status?.description),
    // Wave 2B: the native sends the exact stack only when it equals the displayed amount; a
    // different display value (clamps, animations) stays out and the field is omitted.
    ...(status?.logical_amount == null ? {} : { logical_amount: status.logical_amount })
  };
}

function visibleIntent(intent) {
  return {
    type: intent?.type ?? "Unknown",
    label: visibleText(intent?.label),
    title: visibleText(intent?.title),
    description: visibleText(intent?.description)
  };
}

/** Wave 2B: the native's public per-turn play counters, each omitted when the native does not send it. */
const COMBAT_TURN_COUNTERS = ["cards_played_this_turn", "attacks_played_this_turn", "skills_played_this_turn", "powers_played_this_turn"];
function combatTurnCounters(source) {
  return Object.fromEntries(COMBAT_TURN_COUNTERS
    .filter((key) => Number.isSafeInteger(source?.[key]))
    .map((key) => [key, source[key]]));
}

/** The rendered public intent fields only: no move id, no future transition, no hidden state. */
const PUBLIC_INTENT_FIELDS = ["type", "label", "title", "description"];
const sameVisibleIntent = (left, right) => PUBLIC_INTENT_FIELDS.every((field) => left[field] === right[field]);

/** Wave 2B: a bounded ring of the last K rendered public intents per enemy, per combat. It sees
 * only `visibleIntent` output (the labels the player was shown), so no native move identity can
 * enter it. The combat lifecycle identity is (act, floor, published `combat_id`, epoch): any
 * non-combat projection ends the epoch, and a different act/floor or combat id always starts a
 * new one even when the native reuses the same combat_id. The live enemy list is never part of
 * it, so a death, summon or reorder inside one combat cannot erase a surviving enemy's ring.
 * Intents are recorded per (enemy entity, published round or turn): re-reading one turn replaces
 * that turn's slot only when the render changed (never double counted), while an identical
 * intent on the next turn is a new record for that turn. */
export const PUBLIC_INTENT_HISTORY_LIMIT = 4;
export class PublicIntentHistory {
  #epoch = 0;           // moves on every combat enter/leave (part of the identity)
  #base = null;         // [act, floor, player] of the current act/floor lifecycle
  #combatId = null;     // published combat identity, once one is seen
  #turn = null;         // highest published round/turn seen in this lifecycle
  #inCombat = false;
  #byEnemy = new Map(); // native enemy ref -> { entries: [{ turn, intent }] }

  reset() {
    this.#epoch = 0; this.#base = null; this.#combatId = null;
    this.#turn = null; this.#inCombat = false; this.#byEnemy.clear();
  }

  /** How many combat lifecycles this instance has observed; it moves only when combat starts or
   * ends and when the run floor changes, never when an enemy dies, is summoned or reorders. */
  get combatEpoch() { return this.#epoch; }

  /** The published combat identity, when the native sends one. Never derived from the enemy list. */
  #publishedCombatId(state, context) {
    for (const value of [state?.combat_id, context?.combat_id, state?.combat_context?.combat_id, state?.context?.combat_id]) {
      if (Number.isSafeInteger(value) && value >= 0) return value;
      if (typeof value === "string" && value.length > 0) return value;
    }
    return null;
  }

  /** The published turn: the exact turn when the native sends one, else the combat round. */
  #publishedTurn(state, context) {
    for (const value of [context?.turn_number, state?.turn_number, context?.round, state?.round])
      if (Number.isSafeInteger(value) && value >= 0) return value;
    return null;
  }

  #enter(base, combatId, turn) {
    this.#epoch += 1;
    this.#byEnemy.clear();
    this.#inCombat = true;
    this.#base = base;
    this.#combatId = combatId;
    this.#turn = turn;
  }

  #leaveCombat() {
    if (!this.#inCombat) return;
    this.#epoch += 1;
    this.#base = null; this.#combatId = null; this.#turn = null;
    this.#inCombat = false;
    this.#byEnemy.clear();
  }

  /** Records this frame's rendered intents and returns Map<native enemy ref, readonly intent list>
   * for the enemies that already have at least one rendered intent. Null means "no combat". */
  observeCombat(state, context, enemies) {
    if (!plainObject(context) || !Array.isArray(enemies)) { this.#leaveCombat(); return null; }
    const combatId = this.#publishedCombatId(state, context);
    const turn = this.#publishedTurn(state, context);
    const base = JSON.stringify([
      state?.context?.act_index ?? state?.context?.act ?? context?.act_index ?? context?.act ?? null,
      state?.context?.floor ?? state?.context?.total_floor ?? context?.floor ?? context?.total_floor ?? null,
      state?.player?.native_ref ?? context?.player_ref ?? context?.player?.native_ref ?? null
    ]);
    const identityChanged = this.#combatId !== null && combatId !== null && combatId !== this.#combatId;
    const turnedBack = this.#turn !== null && turn !== null && turn < this.#turn;
    // Act/floor is part of the combat identity even when the native keeps publishing the same
    // combat_id: a new floor (or act) is a new combat epoch and must empty the intent rings.
    const actFloorChanged = this.#base !== null && base !== this.#base;
    if (!this.#inCombat || identityChanged || turnedBack || actFloorChanged) {
      this.#enter(base, combatId, turn);
    } else {
      if (this.#combatId === null && combatId !== null) this.#combatId = combatId;
      if (turn !== null) this.#turn = Math.max(this.#turn ?? turn, turn);
    }
    const turnKey = turn === null ? null : String(turn);
    const out = new Map();
    for (const enemy of enemies) {
      if (typeof enemy?.native_ref !== "string") continue;
      const intents = (Array.isArray(enemy.intents) ? enemy.intents : []).map(visibleIntent);
      if (intents.length > 0) this.#record(enemy.native_ref, turnKey, intents);
      const entry = this.#byEnemy.get(enemy.native_ref);
      if (entry !== undefined && entry.entries.length > 0)
        out.set(enemy.native_ref, entry.entries.map((item) => item.intent));
    }
    return out;
  }

  /** One published turn is one slot: a repeated read replaces it only when the render changed, so a
   * duplicate read is never counted twice and unchanged renders keep their frozen objects. */
  #record(nativeRef, turn, intents) {
    let entry = this.#byEnemy.get(nativeRef);
    if (entry === undefined) { entry = { entries: [] }; this.#byEnemy.set(nativeRef, entry); }
    if (turn === null) {
      for (const intent of intents) {
        const last = entry.entries.at(-1);
        if (last !== undefined && last.turn === null && sameVisibleIntent(last.intent, intent)) continue;
        entry.entries.push({ turn: null, intent: Object.freeze(intent) });
      }
    } else {
      const kept = entry.entries.filter((item) => item.turn === turn);
      const same = kept.length === intents.length
        && intents.every((intent, index) => sameVisibleIntent(kept[index].intent, intent));
      if (!same) {
        entry.entries = entry.entries.filter((item) => item.turn !== turn);
        for (const intent of intents) entry.entries.push({ turn, intent: Object.freeze(intent) });
      }
    }
    if (entry.entries.length > PUBLIC_INTENT_HISTORY_LIMIT)
      entry.entries.splice(0, entry.entries.length - PUBLIC_INTENT_HISTORY_LIMIT);
  }
}

/** Wave 2B: a native public per-target preview (damage/block/hits) for a card. Kept out of the
 * output unless the native sent rows and every target resolves to a current public enemy: a
 * partial preview is not a prediction. */
function visiblePreviewByTarget(value, targetEntityId) {
  if (!Array.isArray(value) || value.length === 0) return null;
  const rows = [];
  for (const row of value) {
    if (!plainObject(row)) return null;
    const nativeRef = [row.target_ref, row.target, row.enemy_ref].find((item) => typeof item === "string");
    const target = nativeRef == null ? null : targetEntityId(nativeRef);
    if (typeof target !== "string" || target.length === 0) return null;
    rows.push({
      target_entity_id: target,
      ...(Number.isFinite(row.damage) ? { damage: row.damage } : {}),
      ...(Number.isFinite(row.block) ? { block: row.block } : {}),
      ...(Number.isFinite(row.hits) ? { hits: row.hits } : {}),
      hits_known: row.hits_known === true
    });
  }
  return rows;
}

/** A hand card plus the native per-target preview, when the native sent one. */
function withPreviewByTarget(card, raw, targetEntityId) {
  const preview = visiblePreviewByTarget(raw?.preview_by_target, targetEntityId);
  return preview === null ? card : { ...card, preview_by_target: preview };
}

function visibleHealth(creature) {
  return Object.fromEntries(["hp", "max_hp", "block", "health_bar_visible", "hp_display_mode",
    "hp_numbers_available", "health_display"].map((key) => [key, creature[key]]));
}
function visibleOrb(orb, ctx, selectorProfile = false) {
  return { entity_id: ctx.entityId("orb", orb.native_ref), definition_id: definitionId(orb.id),
    name: visibleText(orb.name), description: visibleText(orb.description),
    passive_value: orb.passive_value, evoke_value: orb.evoke_value,
    queue_index: orb.queue_index, is_next_to_evoke: orb.is_next_to_evoke,
    passive: orb.passive, evoke: orb.evoke,
    ...(selectorProfile ? { keywords: (orb.keywords ?? []).map(tip => ({ name: visibleText(tip.name),
      description: visibleText(tip.description) })) } : {}) };
}
function visibleCompanion(pet, ctx) {
  return { entity_id: ctx.entityId("companion", pet.native_ref), definition_id: definitionId(pet.id),
    name: visibleText(pet.name), is_alive: pet.is_alive, alive: pet.alive, ...visibleHealth(pet),
    statuses: (pet.statuses ?? []).map(visibleStatus) };
}
function canonicalHealthComplete(creature) {
  return plainObject(creature) && typeof creature.health_bar_visible === "boolean"
    && ["normal", "infinite_with_numbers", "infinite_without_numbers"].includes(creature.hp_display_mode)
    && typeof creature.hp_numbers_available === "boolean" && Number.isFinite(creature.block)
    && creature.hp_numbers_available === (creature.health_bar_visible && creature.hp_display_mode !== "infinite_without_numbers")
    && (creature.hp_numbers_available ? Number.isFinite(creature.hp) && Number.isFinite(creature.max_hp)
      : creature.hp === null && creature.max_hp === null);
}
function canonicalHudComplete(hud) {
  return plainObject(hud) && typeof hud.encounter_type === "string" && typeof hud.is_play_phase === "boolean"
    && Number.isSafeInteger(hud.round) && hud.round >= 1 && typeof hud.turn_owner === "string" && hud.turn_owner.length > 0
    && ["energy", "max_energy", "orb_slots"].every(key => Number.isSafeInteger(hud[key]))
    && ["draw_pile_count", "discard_pile_count", "exhaust_pile_count"].every(key => Number.isSafeInteger(hud[key]) && hud[key] >= 0)
    && (hud.stars === null || Number.isSafeInteger(hud.stars))
    && Number.isFinite(plainObject(hud.player) ? hud.player.block : hud.block)
    && Array.isArray(hud.potion_states) && hud.potion_states.every((potion) => typeof potion.native_ref === "string"
      && typeof potion.target_type === "string" && typeof potion.can_use === "boolean" && typeof potion.automatic === "boolean")
    && Array.isArray(hud.orbs) && hud.orbs.every((orb, index) => typeof orb.native_ref === "string"
      && typeof orb.id === "string" && typeof orb.description === "string" && Number.isFinite(orb.passive_value)
      && Number.isFinite(orb.evoke_value) && orb.queue_index === index && orb.is_next_to_evoke === (index === 0))
    && Array.isArray(hud.companions) && hud.companions.every((pet) => canonicalHealthComplete(pet)
      && typeof pet.native_ref === "string" && typeof pet.id === "string" && typeof pet.is_alive === "boolean")
    && Array.isArray(hud.enemies) && hud.enemies.every((enemy) => canonicalHealthComplete(enemy)
      && (enemy.combat_id === null || Number.isSafeInteger(enemy.combat_id) && enemy.combat_id >= 0 && enemy.combat_id <= 4_294_967_295));
}

function canonicalSelectorSurface(state, ctx, commonContext) {
  const facts = state.selector_public;
  const request = facts.selector_request;
  const rawCards = Array.isArray(state.cards) ? state.cards : [];
  const options = Array.isArray(facts.preview_options) ? facts.preview_options : [];
  const selectedRefs = Array.isArray(state.selected_refs) ? state.selected_refs : [];
  const cardRefs = rawCards.map(card => card.native_ref);
  const text = value => typeof value === "string" && value.length > 0;
  const exact = plainObject(request) && text(state.selector_ref)
    && text(request.entity_id) && request.owner_entity_id === state.selector_ref
    && ["deck_upgrade", "deck_card", "deck_enchant", "deck_transform", "simple", "combat_pile"].includes(request.family)
    && request.family === (state.decision === "native_card_select" ? "combat_pile" : state.decision === "simple_card_select" ? "simple" : state.decision === "deck_upgrade_select" ? "deck_upgrade"
      : state.origin === "deck_enchant" ? "deck_enchant" : state.origin === "deck_transform" ? "deck_transform" : "deck_card")
    && request.stage === state.stage && ["selecting", "preview"].includes(state.stage)
    && Number.isSafeInteger(state.min_select) && state.min_select >= 0
    && Number.isSafeInteger(state.max_select) && state.max_select >= state.min_select
    && request.min_select === state.min_select && request.max_select === state.max_select
    && request.require_manual_confirmation === state.require_manual_confirmation
    && (!["deck_upgrade", "deck_transform"].includes(request.family) || typeof state.showing_upgrade_previews === "boolean")
    && rawCards.length === options.length && rawCards.length <= ACTION_LIMIT - 4
    && cardRefs.every(text) && new Set(cardRefs).size === cardRefs.length
    && selectedRefs.every(ref => cardRefs.includes(ref)) && new Set(selectedRefs).size === selectedRefs.length
    && JSON.stringify(request.selected_entity_ids) === JSON.stringify(selectedRefs)
    && options.every((option, index) => option?.subject_entity_id === cardRefs[index]
      && plainObject(option.before) && option.before.entity_id === cardRefs[index]
      && option.before.is_selected === selectedRefs.includes(cardRefs[index])
      && (option.after === null || plainObject(option.after) && option.after.entity_id === cardRefs[index])
      && Array.isArray(option.missing))
    && rawCards.every(card => typeof card.is_selectable === "boolean" && typeof card.is_deselectable === "boolean")
    && Array.isArray(facts.current_controls) && request.mechanics_qualified === true;
  const missing = [...new Set([...(Array.isArray(facts.missing) ? facts.missing : []),
    ...(Array.isArray(request?.missing) ? request.missing : []),
    ...(exact ? [] : ["exact_current_native_selector_public_binding"])])];
  const ownerId = ctx.entityId("screen", state.selector_ref);
  const requestId = ctx.entityId("native_selector_request", request?.entity_id);
  const previewOptions = options.map((option, index) => {
    const entityId = ctx.entityId("card", cardRefs[index]);
    const before = { ...structuredClone(option.before), entity_id: entityId };
    const after = option.after === null ? null : { ...structuredClone(option.after), entity_id: entityId };
    const subject = ctx.referent({ role: "card", id: entityId, label: before.name,
      selected: before.is_selected, enabled: exact && (rawCards[index].is_selectable || rawCards[index].is_deselectable),
      properties: before });
    if (exact) for (const [field, verb, action] of [
      ["is_selectable", "select", ["simple_card_select", "native_card_select"].includes(state.decision) ? "select_native_card" : state.decision === "deck_upgrade_select" ? "select_upgrade_card" : "select_deck_card"],
      ["is_deselectable", "deselect", ["simple_card_select", "native_card_select"].includes(state.decision) ? "deselect_native_card" : state.decision === "deck_upgrade_select" ? "deselect_upgrade_card" : "deselect_deck_card"]
    ]) if (rawCards[index][field]) ctx.action({ verb, subject, label: `${verb === "select" ? "Select" : "Deselect"} ${before.name}`,
      raw: { cmd: "action", action, args: { selector_ref: state.selector_ref, card_ref: cardRefs[index] } } });
    for (const [card, context, renderMissing] of [[before, `selector_original:${request?.family}`, option.before_missing ?? option.missing],
      ...(after === null ? [] : [[after, option.display_context, option.after_missing ?? option.missing]])]) {
      const { keywords, card_previews: cardPreviews, ...base } = card;
      ctx.detailReads.push(publicCardDetailRead(ctx, Object.fromEntries(Object.entries(base).filter(([, value]) => value !== null)),
        { keywords, card_previews: cardPreviews }, renderMissing, context, ownerId));
    }
    return { subject_entity_id: entityId, before, after, display_context: option.display_context,
      after_availability: option.after_availability, missing: [...option.missing] };
  });
  const controls = [];
  const confirmAction = ["simple_card_select", "native_card_select"].includes(state.decision) ? "confirm_native_selection"
    : state.decision === "deck_upgrade_select" ? "confirm_upgrade_selection" : "confirm_deck_selection";
  const operations = {
    open_preview: ["open", "preview_deck_selection"],
    toggle_upgrade_view: ["open", state.decision === "deck_upgrade_select" ? "toggle_upgrade_view" : "toggle_deck_upgrade_view"],
    confirm: ["confirm", confirmAction],
    confirm_selection: ["confirm", confirmAction],
    cancel_preview: ["cancel", state.decision === "deck_upgrade_select" ? "cancel_upgrade_preview" : "cancel_deck_preview"],
    cancel_selection: ["cancel", state.decision === "deck_upgrade_select" ? "cancel_upgrade_selection" : "cancel_deck_selection"]
  };
  if (exact) for (const control of facts.current_controls) {
    const operation = control.operation;
    if (!operations[operation]) { missing.push("unregistered_native_selector_control"); continue; }
    const [verb, action] = operations[operation];
    const id = ctx.entityId("selector_control", `${state.selector_ref}:${operation}`);
    const label = ({
      open_preview: "Preview the selected cards",
      toggle_upgrade_view: state.showing_upgrade_previews ? "Show current card versions" : "Show upgraded card previews",
      confirm: request.family === "deck_upgrade" ? "Confirm card upgrade"
        : ["simple", "combat_pile"].includes(request.family) ? "Confirm selected cards" : "Confirm the selected cards",
      confirm_selection: ["simple", "combat_pile"].includes(request.family) ? "Confirm selected cards" : "Confirm the selected cards",
      cancel_preview: "Return to card selection",
      cancel_selection: request.family === "deck_upgrade" ? "Cancel card upgrade selection" : "Cancel card selection"
    })[operation];
    const subject = ctx.referent({ role: "selector_control", id, label,
      enabled: true, kind: "control", properties: null });
    controls.push({ entity_id: id, operation });
    ctx.action({ verb, subject, label, raw: { cmd: "action", action,
      args: { selector_ref: state.selector_ref,
        ...(verb === "confirm" ? { selected_refs: selectedRefs.join(",") } : {}) } } });
  }
  const kind = request?.family === "combat_pile" ? "native_combat_pile_selection" : request?.family === "simple" ? "native_simple_card_selection" : request?.family === "deck_upgrade" ? "deck_upgrade_selection"
    : request?.family === "deck_enchant" ? "deck_enchant_selection"
      : request?.family === "deck_transform" ? "deck_transform_selection" : "native_deck_card_selection";
  const selectedIds = selectedRefs.map(ref => ctx.entityId("card", ref));
  const parentCatalog = plainObject(state.shop_catalog)
    ? canonicalShopSurface(state.shop_catalog, ctx, state.shop_catalog.decision === "shop", false) : null;
  if (parentCatalog) missing.push(...parentCatalog.missing);
  const complete = exact && missing.length === 0 && request.preview_information_complete === true
    && request.preview_projection_qualified === true;
  return {
    kind, stage: state.stage, prompt: state.prompt ?? null,
    surface: { kind, stage: state.stage, screen_entity_id: ownerId, request_entity_id: requestId,
      prompt: state.prompt ?? null, cards: previewOptions.map(option => option.before),
      selector_request: { ...structuredClone(request), entity_id: requestId, owner_entity_id: ownerId,
        selected_entity_ids: selectedIds }, preview_options: previewOptions,
      enchantment_summary: structuredClone(facts.enchantment_summary ?? null),
      min_select: state.min_select, max_select: state.max_select,
      require_manual_confirmation: state.require_manual_confirmation, selected_count: selectedIds.length,
      selected_card_entity_ids: selectedIds,
      selectable_card_entity_ids: rawCards.filter(card => exact && card.is_selectable).map(card => ctx.entityId("card", card.native_ref)),
      deselectable_card_entity_ids: rawCards.filter(card => exact && card.is_deselectable).map(card => ctx.entityId("card", card.native_ref)),
      can_confirm: controls.some(control => ["confirm", "confirm_selection"].includes(control.operation)),
      cancelable: exact ? state.cancelable : null, current_controls: controls,
      is_peeking: false, showing_upgrade_previews: state.showing_upgrade_previews === true,
      ordering_basis: "exact_current_native_grid_logical_list" },
    context: selectorParentContext(state.selector_context, commonContext), complete, actionComplete: exact,
    visibleInformation: "complete_entered_native_logical_grid_list",
    interactionDiscovery: "registered_native_card_model_callbacks_and_current_controls", missing
  };
}

function selectorParentContext(context, commonContext) {
  if (plainObject(context) && context.kind === "event") return {
    kind: "event", event_id: context.event_id, name: visibleText(context.name),
    ancient: context.ancient, in_dialogue: context.in_dialogue,
    ...(context.body == null ? {} : { body: visibleText(context.body) })
  };
  return plainObject(context) && ["rest", "shop"].includes(context.kind)
    ? { kind: context.kind } : { ...commonContext, kind: "selection" };
}

function canonicalShopSurface(state, ctx, inventoryOpen = true, surfaceActive = true) {
  const arrays = [state.cards, state.relics, state.potions];
  const rawEntries = arrays.flatMap(value => Array.isArray(value) ? value : []);
  if (plainObject(state.card_removal)) rawEntries.push(state.card_removal);
  const owner = state.presentation_owner;
  const refs = rawEntries.map(entry => entry?.native_ref);
  const slotRefs = rawEntries.map(entry => entry?.slot_ref);
  const exact = state.shop_public === true && plainObject(owner) && owner.kind === "managed_merchant_presentation" && owner.stage === (inventoryOpen ? "inventory" : "room")
    && owner.room_ref === state.room_ref && state.shop_ref === state.room_ref
    && owner.inventory_ref === state.inventory_ref && owner.player_ref === state.player?.native_ref
    && arrays.every(Array.isArray) && Object.hasOwn(state, "card_removal")
    && rawEntries.length + 1 <= ACTION_LIMIT && new Set(refs).size === refs.length
    && slotRefs.every(ref => typeof ref === "string" && ref.length > 0) && new Set(slotRefs).size === slotRefs.length
    && rawEntries.every((entry, index) => typeof entry.native_ref === "string" && entry.native_ref.length > 0
      && entry.inventory_index === index && Number.isSafeInteger(entry.cost) && entry.cost >= 0
      && ["is_stocked", "visible", "affordable", "can_purchase"].every(key => typeof entry[key] === "boolean")
      && (inventoryOpen || entry.can_purchase === false)
      && (!entry.can_purchase || entry.is_stocked && entry.visible && entry.affordable));
  const missing = [...(Array.isArray(state.shop_missing) ? state.shop_missing : ["native_shop_capture_missing"]),
    ...(exact ? [] : ["exact_current_native_shop_public_binding"])];
  const base = entry => ({ slot_entity_id: ctx.entityId("shop_slot", entry.slot_ref), inventory_index: entry.inventory_index, price: entry.cost, stocked: entry.is_stocked,
    visible: entry.visible, affordable: entry.affordable, can_purchase: exact && entry.can_purchase,
    ...(entry.blocked_reason == null ? {} : { blocked_reason: entry.blocked_reason }) });
  const bind = (entry, kind, properties, label, action, index = 0) => {
    const item = ctx.referent({ role: "shop_entry", id: typeof entry.native_ref === "string" && refs.filter(ref => ref === entry.native_ref).length === 1
      ? ctx.entityId("shop_entry", entry.native_ref) : ctx.derivedId("unbound_shop_entry", state.shop_ref, kind, index), label,
      enabled: exact && entry.can_purchase, properties });
    // Labels follow the Reference native-UI descriptors, including the removal selector opener.
    if (surfaceActive && inventoryOpen && exact && entry.can_purchase) ctx.action({ verb: action === "remove_card" ? "open" : "activate", subject: action === "remove_card" ? null : item,
      label: action === "remove_card" ? `Choose a card to remove for ${entry.cost} gold` : `Buy ${label} for ${entry.cost} gold`,
      raw: { cmd: "action", action, args: { entry_ref: entry.native_ref,
        ...(action === "remove_card" ? { room_ref: state.room_ref } : {}) } } });
    return item.properties;
  };
  const cards = (Array.isArray(state.cards) ? state.cards : []).map((entry, index) => {
    let card = null;
    if (plainObject(entry.card)) {
      const raw = entry.card;
      const { target_type: _target, can_play: _play, ...display } = visibleCardBase(raw, ctx.entityId("card", raw.native_ref));
      card = display;
      ctx.referent({ role: "card", id: card.entity_id, label: card.name, properties: card });
      ctx.detailReads.push(publicCardDetailRead(ctx, card, raw.public_details,
        Array.isArray(raw.public_details_missing) ? raw.public_details_missing : ["native_shop_card_details"], "shop_offer",
        ctx.entityId("shop_entry", entry.native_ref), surfaceActive && inventoryOpen ? null : ctx.id("read", ctx.snapshotId, "shop_catalog")));
    } else if (entry.is_stocked) missing.push("native_shop_stocked_card_display");
    return bind(entry, "shop_card", { ...base(entry), on_sale: entry.on_sale, ...(card == null ? {} : { card }) }, card?.name ?? "Sold card", "buy_card", index);
  });
  const relics = (Array.isArray(state.relics) ? state.relics : []).map((entry, index) => {
    const raw = entry.relic;
    const relic = raw == null ? null : { entity_id: ctx.entityId("relic", raw.native_ref), definition_id: raw.id,
      name: raw.name, description: visibleText(raw.description), keywords: visibleHoverKeywords(raw.keywords),
      ...(raw.counter == null ? {} : { counter: raw.counter }),
      card_previews: visibleHoverCards(raw.card_previews, "relic", raw.native_ref, ctx.entityId) };
    if (entry.is_stocked && relic == null) missing.push("native_shop_stocked_relic_display");
    return bind(entry, "shop_relic", { ...base(entry), ...(relic == null ? {} : { relic }) }, relic?.name ?? "Sold relic", "buy_relic", index);
  });
  const potions = (Array.isArray(state.potions) ? state.potions : []).map((entry, index) => bind(entry, "shop_potion", { ...base(entry),
    definition_id: entry.id, name: entry.name, description: visibleText(entry.description), rarity: entry.rarity },
    entry.name ?? "Sold potion", "buy_potion", index));
  const removal = state.card_removal == null ? null : bind(state.card_removal, "shop_service",
    { ...base(state.card_removal), next_price_increase: state.card_removal.next_price_increase }, "card removal", "remove_card");
  if (surfaceActive && inventoryOpen && exact) ctx.action({ verb: "close", label: "Close shop inventory", raw: { cmd: "action", action: "close_shop_inventory",
    args: { room_ref: state.room_ref, inventory_ref: state.inventory_ref } } });
  const catalogReadId = ctx.id("read", ctx.snapshotId, "shop_catalog");
  const complete = exact && missing.length === 0;
  ctx.catalogReads.push({
    descriptor: { read_id: catalogReadId, kind: "shop_catalog", target_referent_id: null,
      content_schema: "sts2.player-environment/read/shop_catalog-1", visibility_basis: "normal_player_read",
      snapshot_bound: true, ordering_semantics: "fixed_ui_slots", hidden_by_policy: [] },
    content: { kind: "shop_catalog", access_state: inventoryOpen ? "inventory_open" : "inventory_closed_open_to_inspect",
      cards, relics, potions, card_removal: removal },
    completeness: { status: complete ? "complete" : "partial",
      visible_information: "complete_for_player_openable_standard_merchant_catalog_without_action_authority",
      interaction_discovery: "read_only", missing, hidden_by_policy: [] }
  });
  // Open inventory has both directly visible offers and their inspectable catalog.
  if (surfaceActive && inventoryOpen) for (const entry of state.cards ?? []) if (plainObject(entry.card)) {
    const raw = entry.card;
    const { target_type: _target, can_play: _play, ...card } = visibleCardBase(raw, ctx.entityId("card", raw.native_ref));
    ctx.detailReads.push(publicCardDetailRead(ctx, card, raw.public_details,
      Array.isArray(raw.public_details_missing) ? raw.public_details_missing : ["native_shop_card_details"],
      "shop_offer", ctx.entityId("shop_entry", entry.native_ref), catalogReadId));
  }
  // Reference projects visible offers without slot relations; only its catalog Read carries them.
  const offer = value => { if (value == null) return value; const { slot_entity_id: _slot, ...visible } = value; return visible; };
  return { kind: "shop_inventory", stage: "ready", prompt: null,
    surface: { kind: "shop_inventory", shop_session_entity_id: ctx.entityId("shop_session", state.shop_ref),
      cards: cards.map(offer), relics: relics.map(offer), potions: potions.map(offer), card_removal: offer(removal), can_close: exact },
    context: { kind: "shop" }, complete: exact && missing.length === 0, actionComplete: exact,
    visibleInformation: "current_original_native_merchant_inventory_and_formatted_product_displays",
    interactionDiscovery: "same_original_native_inventory_entries_and_pending_presentation_owner", missing };
}

function gameOverSurface(state, ctx) {
  const value = state.terminal_public;
  const ref = (x) => typeof x === "string" && x.length > 0;
  const missing = [];
  const owner = plainObject(value) && value.kind === "managed_game_over_presentation"
    && [value.owner_ref, value.run_ref, value.player_ref, value.ended_run_ref,
      value.history_ref, value.continue_control_ref].every(ref)
    && value.player_ref === state.player?.native_ref && value.game_mode === "standard"
    && ["loss", "win"].includes(value.result) && ["intro", "summary"].includes(value.stage);
  if (!owner) missing.push("native_game_over_original_end_and_presentation_owner");
  const controls = [];
  if (!Array.isArray(value?.other_controls)) missing.push("native_game_over_visible_controls");
  else for (const control of value.other_controls) {
    if (!plainObject(control) || !ref(control.control_ref) || !ref(control.semantic_id)
      || typeof control.label !== "string" || typeof control.enabled !== "boolean"
      || control.action_support !== "visible_unsupported" || typeof control.blocked_reason !== "string") {
      missing.push("native_game_over_visible_control_facts");
      continue;
    }
    const entityId = ctx.entityId("game_over_control", control.control_ref);
    const fact = { entity_id: entityId, semantic_id: control.semantic_id, label: control.label,
      enabled: control.enabled, action_support: control.action_support, blocked_reason: control.blocked_reason };
    controls.push(fact);
    ctx.referent({ id: entityId, role: "other_control", label: control.label,
      enabled: control.enabled, properties: fact, includeEntityId: false });
  }
  if (Array.isArray(value?.missing)) missing.push(...value.missing);
  else missing.push("native_game_over_completion_facts");
  const complete = owner && value.complete === true && value.stage === "intro"
    && value.can_advance_summary === true && value.can_return === false && missing.length === 0;
  if (complete) ctx.action({ verb: "activate", label: "Continue to the run summary", raw: {
    cmd: "action", action: "advance_game_over_summary", args: { owner_ref: value.owner_ref, control_ref: value.continue_control_ref }
  } });
  const context = { kind: "game_over",
    ...(owner ? { result: value.result, game_mode: value.game_mode } : {}) };
  if (owner && value.stage === "summary") {
    for (const key of ["score", "floors_climbed", "ascension"]) {
      if (Number.isSafeInteger(value[key])) context[key] = value[key];
      else missing.push(`native_game_over_${key}`);
    }
  }
  return { kind: "game_over", stage: value?.stage ?? "unavailable", prompt: null,
    surface: { kind: "game_over", stage: value?.stage ?? "unavailable",
      can_advance_summary: complete, can_return: false, other_controls: controls }, context,
    complete, actionComplete: complete || owner && value.stage === "summary",
    missing: [...new Set(missing)],
    visibleInformation: "contract_complete_for_current_game_over_intro_and_executable_summary_advance",
    interactionDiscovery: "derived_from_original_native_end_and_current_headless_presentation_owner"
  };
}

function nativeSelectorText(value) { return typeof value === "string" && value.trim().length > 0
    && !/[{}]|\[img/iu.test(value); }
function nativeSelectorCardComplete(card, depth = 0) { return depth < 16 && plainObject(card)
    && ["id", "name", "type", "cost", "rarity", "description", "target_type"].every((key) => nativeSelectorText(card[key]))
    && typeof card.is_upgraded === "boolean"
    && Array.isArray(card.keywords) && card.keywords.every((tip) => nativeSelectorText(tip?.name) && nativeSelectorText(tip?.description))
    && Array.isArray(card.card_previews) && card.card_previews.every((preview) => nativeSelectorCardComplete(preview, depth + 1))
    && (card.enchantment == null || nativeSelectorText(card.enchantment) && nativeSelectorText(card.enchantment_description)); }
function publicNativeSelectorCard(card, id, ctx, depth = 0) { return ({
        ...visibleCombatCard(card, id), is_selected: card?.is_selected === true,
        is_selectable: card?.is_selectable === true, is_deselectable: card?.is_deselectable === true,
        keywords: Array.isArray(card?.keywords) ? card.keywords.map((tip) => ({ name: visibleText(tip?.name), description: visibleText(tip?.description) })) : [],
        card_previews: depth < 16 && Array.isArray(card?.card_previews) ? card.card_previews.map((preview, index) =>
          publicNativeSelectorCard(preview, ctx.derivedId("hover_card", id, depth, index), ctx, depth + 1)) : []
      });
}

function projectNativeSelectorHud(state, ctx, baseCards, intentHistory = null) {
  const hud = state.combat_context;
  const statusComplete = (values) => Array.isArray(values) && values.every((value) =>
    nativeSelectorText(value?.id) && nativeSelectorText(value?.name) && nativeSelectorText(value?.description) && Number.isFinite(value?.amount));
  const complete = canonicalHudComplete(hud) && hud.player_ref === state.player?.native_ref
    && Number.isSafeInteger(hud.round) && hud.round >= 1 && nativeSelectorText(hud.turn_owner)
    && ["hp", "max_hp", "block", "energy", "max_energy", "draw_pile_count", "discard_pile_count",
      "exhaust_pile_count", "orb_slots"].every((key) => Number.isFinite(hud[key]))
    && Array.isArray(hud.hand) && hud.hand.every((card) => nativeSelectorText(card?.native_ref)
      && card.render_complete === true && nativeSelectorCardComplete(card))
    && new Set(hud.hand.map((card) => card.native_ref)).size === hud.hand.length
    && Array.isArray(state.combat_piles) && state.combat_piles.length === 3
    && ["draw", "discard", "exhaust"].every((pile) => {
      const zones = state.combat_piles.filter((zone) => zone?.pile === pile);
      return zones.length === 1 && zones[0].ordering_semantics === (pile === "draw" ? "unordered_multiset" : "native_visible_order")
        && Array.isArray(zones[0].cards) && zones[0].cards.length === hud[`${pile}_pile_count`]
        && zones[0].cards.every((card) => card?.render_complete === true && nativeSelectorCardComplete(card));
    })
    && statusComplete(hud.statuses) && Array.isArray(hud.orbs) && hud.orbs.every((orb) => nativeSelectorText(orb?.native_ref)
      && nativeSelectorText(orb?.id) && nativeSelectorText(orb?.name) && Number.isFinite(orb.passive) && Number.isFinite(orb.evoke)
      && Array.isArray(orb.keywords) && orb.keywords.every((tip) => nativeSelectorText(tip?.name) && nativeSelectorText(tip?.description)))
    && Array.isArray(hud.companions) && hud.companions.every((pet) => nativeSelectorText(pet?.native_ref) && nativeSelectorText(pet?.id)
      && typeof pet.alive === "boolean" && typeof pet.health_bar_visible === "boolean" && nativeSelectorText(pet.health_display)
      && (pet.hp === null || Number.isFinite(pet.hp)) && (pet.max_hp === null || Number.isFinite(pet.max_hp))
      && Number.isFinite(pet.block) && statusComplete(pet.statuses))
    && Array.isArray(hud.enemies) && hud.enemies.every((enemy) => nativeSelectorText(enemy?.native_ref) && nativeSelectorText(enemy?.id)
      && nativeSelectorText(enemy?.name) && typeof enemy?.health_bar_visible === "boolean" && nativeSelectorText(enemy?.health_display)
      && (enemy.hp === null || Number.isFinite(enemy.hp)) && (enemy.max_hp === null || Number.isFinite(enemy.max_hp))
      && Number.isFinite(enemy.block) && statusComplete(enemy.statuses)
      && Array.isArray(enemy.intents) && enemy.intents.every((intent) =>
        ["type", "title", "description"].every((key) => nativeSelectorText(intent?.[key]))
        && (intent.label === "" || nativeSelectorText(intent.label))));
  // A null hud is a non-combat projection: it ends the current combat lifecycle (a later combat
  // on the same floor must start a new one).
  const histories = intentHistory?.observeCombat(state, hud ?? null, hud?.enemies ?? null) ?? null;
  const turnNumber = Number.isSafeInteger(hud?.turn_number) ? hud.turn_number
    : Number.isSafeInteger(state.turn_number) ? state.turn_number : null;
  const context = complete ? {
        kind: "combat", encounter_type: hud.encounter_type, is_play_phase: hud.is_play_phase,
        round: hud.round, turn_owner: hud.turn_owner,
        ...(turnNumber === null ? {} : { turn_number: turnNumber }),
        ...combatTurnCounters(state), ...combatTurnCounters(hud),
        player: { player_entity_id: ctx.entityId("player", hud.player_ref),
          hand: hud.hand.map((card) => baseCards
            ? visibleCardBase(card, ctx.entityId("card", card.native_ref)) : publicNativeSelectorCard(card, ctx.entityId("card", card.native_ref), ctx)),
          ...Object.fromEntries(["hp", "max_hp", "block", "energy", "max_energy", "stars", "draw_pile_count",
            "discard_pile_count", "exhaust_pile_count", "orb_slots"].filter(key => !(baseCards && ["hp", "max_hp"].includes(key))
              && (!baseCards || key !== "stars" || hud.stars != null)).map((key) => [key, hud[key]])),
          statuses: hud.statuses.map(visibleStatus), orbs: hud.orbs.map((orb) => visibleOrb(orb, ctx, !baseCards)),
          potion_states: hud.potion_states.map((potion) => ({ entity_id: ctx.entityId("potion", potion.native_ref),
            target_type: potion.target_type, can_use: potion.can_use, automatic: potion.automatic })),
          companions: hud.companions.map((pet) => visibleCompanion(pet, ctx)) },
        enemies: hud.enemies.map((enemy) => ({ entity_id: ctx.entityId("enemy", enemy.native_ref),
          definition_id: definitionId(enemy.id), name: visibleText(enemy.name), combat_id: enemy.combat_id, ...visibleHealth(enemy),
          statuses: enemy.statuses.map(visibleStatus), intents: enemy.intents.map(visibleIntent),
          ...(histories?.get(enemy.native_ref)?.length ? { intent_history: histories.get(enemy.native_ref) } : {}) }))
      } : null;
  return { complete, context };
}

/** Decisions that can carry the live combat HUD. Every other surface is a combat boundary:
 * projecting a reward/map/event/shop/rest/treasure page must end the active combat epoch so a
 * later combat on the same floor (even with a reused native combat_id) starts empty. */
const COMBAT_PROJECTION_DECISIONS = new Set(["combat_play", "native_hand_select", "native_card_select"]);

function currentSurface(state, ctx, intentHistory = null) {
  if (intentHistory !== null && !COMBAT_PROJECTION_DECISIONS.has(state.decision))
    intentHistory.observeCombat(null, null, null);
  const commonContext = {
    kind: "run",
    run: plainObject(state.context) ? {
      ...Object.fromEntries(Object.entries(state.context).filter(([key]) => key !== "current_map")),
      ...(Array.isArray(state.context.modifiers) ? { modifiers: state.context.modifiers.map(({ native_ref: _nativeModifier, ...visible }) => visible) } : {})
    } : null,
    player: withoutDeck(state.player)
  };
  const supported = {
    complete: true,
    missing: [],
    visibleInformation: "contract_complete_for_current_native_interaction",
    interactionDiscovery: "derived_from_same_current_native_interaction_as_execution"
  };

  switch (state.decision) {
    case "crystal_sphere": return { ...supported, ...crystalSphereSurface(state, ctx) };
    case "map_select": {
      const visibleMap = buildVisibleMap(state, ctx);
      if (visibleMap == null) {
        return {
          kind: "map_navigation",
          stage: "ready",
          prompt: null,
          surface: { kind: "map_navigation", stage: "ready", next_options: [] },
          context: { kind: "map", nodes: [], visited: [] },
          complete: false,
          missing: ["full_visible_map_topology"]
        };
      }
      return {
        kind: "map_navigation",
        stage: "ready",
        prompt: null,
        ...visibleMap,
        visibleInformation: "contract_complete_for_visible_singleplayer_map_navigation",
        interactionDiscovery: "derived_from_exact_current_travelable_map_point_controls"
      };
    }
    case "simple_card_select": return canonicalSelectorSurface(state, ctx, commonContext);
    case "abandon_confirm": {
      const controls = Array.isArray(state.controls) ? state.controls : [];
      const complete = state.complete === true && state.stage === "awaiting_confirmation"
        && state.modal_kind === "abandon_run_confirmation" && state.input_owner_ref === state.modal_ref
        && ["run_ref", "room_ref", "event_ref", "parent_option_ref", "modal_ref", "header", "body"].every(key =>
          typeof state[key] === "string" && state[key].trim().length > 0)
        && controls.length === 2 && new Set(controls.map(control => control?.control_ref)).size === 2
        && controls.every(control => plainObject(control) && typeof control.control_ref === "string"
          && control.control_ref.trim().length > 0 && typeof control.label === "string" && control.label.trim().length > 0
          && typeof control.enabled === "boolean" && (control.semantic_id === "yes" && control.operation === "confirm_abandon"
            || control.semantic_id === "no" && control.operation === "cancel_abandon"))
        && controls.filter(control => control.semantic_id === "yes").length === 1
        && controls.filter(control => control.semantic_id === "no").length === 1;
      const visibleControls = controls.filter(plainObject).map(control => {
        const item = ctx.referent({ role: "control", id: ctx.entityId("control", control.control_ref),
          label: control.label, enabled: complete && control.enabled, properties: {
            semantic_id: control.semantic_id, operation: control.operation, label: control.label, enabled: control.enabled } });
        if (complete && control.enabled) ctx.action({ verb: control.semantic_id === "yes" ? "confirm" : "cancel",
          subject: item, label: control.label, raw: { cmd: "action", action: control.operation, args: {
            run_ref: state.run_ref, room_ref: state.room_ref, event_ref: state.event_ref,
            modal_ref: state.modal_ref, control_ref: control.control_ref } } });
        return item.properties;
      });
      return { kind: "abandon_run_confirmation", stage: state.stage, prompt: visibleText(state.header),
        surface: { kind: "abandon_run_confirmation", stage: state.stage, requires_profile_revision: "r1.8",
          modal_entity_id: ctx.entityId("modal", state.modal_ref), event_entity_id: ctx.entityId("event", state.event_ref),
          room_entity_id: ctx.entityId("room", state.room_ref), parent_option_entity_id: ctx.entityId("option", state.parent_option_ref),
          title: visibleText(state.header), body: visibleText(state.body), controls: visibleControls },
        context: { kind: "event", event_id: "TRIAL" }, ...supported, complete,
        missing: complete ? [] : ["exact_current_abandon_confirmation"] };
    }
    case "event_choice": {
      const currentOptions = Array.isArray(state.options) ? state.options : [];
      const optionRefs = new Set();
      const abandon = state.abandon_confirmation;
      const abandonComplete = abandon == null || plainObject(abandon) && abandon.kind === "abandon_run_confirmation"
        && abandon.event_ref === state.event_ref && abandon.room_ref === state.room_ref
        && ["event_ref", "room_ref", "parent_option_ref", "title", "body"].every(key =>
          typeof abandon[key] === "string" && abandon[key].trim().length > 0)
        && currentOptions.filter(option => option?.native_ref === abandon.parent_option_ref).length === 1;
      const complete = abandonComplete && state.event_public_complete === true
        && typeof state.room_ref === "string" && state.room_ref.length > 0
        && typeof state.event_ref === "string" && state.event_ref.length > 0
        && typeof state.event_id === "string" && typeof state.event_name === "string"
        && typeof state.ancient === "boolean" && typeof state.in_dialogue === "boolean"
        && currentOptions.length > 0 && currentOptions.length <= ACTION_LIMIT
        && currentOptions.every((option, index) => option?.index === index
          && typeof option.native_ref === "string" && option.native_ref.length > 0
          && !optionRefs.has(option.native_ref) && optionRefs.add(option.native_ref)
          && ["is_locked", "is_enabled", "is_proceed", "was_chosen", "will_kill_player"].every(key => typeof option[key] === "boolean")
          && Array.isArray(option.tooltips) && typeof option.title === "string" && option.title.length > 0);
      const options = currentOptions.map((option, index) => {
        const unlocked = option?.is_locked === false && option?.is_enabled === true;
        const optionId = typeof option?.native_ref === "string" && option.native_ref.length > 0
          && currentOptions.filter(entry => entry?.native_ref === option.native_ref).length === 1
          ? ctx.entityId("option", option.native_ref) : ctx.derivedId("unbound_option", state.event_ref, index);
        let cardOrdinal = 0;
        const tooltips = (option?.tooltips ?? []).map(tip => {
          if (tip.kind === "text") return { kind: "text", name: visibleText(tip.name), description: visibleText(tip.description) };
          if (tip.kind !== "card" || !tip.card) throw new Error("unsupported_managed_event_tooltip");
          const { can_play: _canPlay, target_type: _targetType, ...card } =
            visibleCardBase(tip.card, ctx.derivedId("tooltip_card", optionId, tip.card.id ?? null, cardOrdinal++));
          return { kind: "card", card };
        });
        const item = ctx.referent({ role: "option", id: optionId,
          label: option?.title ?? `Unavailable option ${index + 1}`,
          enabled: unlocked && complete, occurrence: index,
          properties: {
            index: option?.index ?? index, title: visibleText(option?.title), description: visibleText(option?.description),
            is_enabled: option?.is_enabled ?? null, is_locked: option?.is_locked ?? null,
            is_proceed: option?.is_proceed ?? null, was_chosen: option?.was_chosen ?? null,
            will_kill_player: option?.will_kill_player ?? null,
            ...(option?.relic_name == null ? {} : { relic_name: visibleText(option.relic_name) }),
            ...(option?.relic_description == null ? {} : { relic_description: visibleText(option.relic_description) }),
            tooltips
          }
        });
        if (unlocked && complete) ctx.action({ verb: "activate", subject: item, label: String(option.title),
          raw: { cmd: "action", action: "choose_option", args: {
            option_index: option.index, room_ref: state.room_ref, event_ref: state.event_ref, option_ref: option.native_ref } } });
        return item.properties;
      });
      return {
        kind: "event_option", stage: "ready", prompt: null,
        surface: { kind: "event_option", options,
          ...(state.event_id === "CRYSTAL_SPHERE" ? { requires_profile_revision: "r1.9" } : {}),
          ...(state.abandon_confirmation == null ? {} : { requires_profile_revision: "r1.8", abandon_confirmation: {
            kind: state.abandon_confirmation.kind,
            event_entity_id: ctx.entityId("event", state.abandon_confirmation.event_ref),
            room_entity_id: ctx.entityId("room", state.abandon_confirmation.room_ref),
            parent_option_entity_id: ctx.entityId("option", state.abandon_confirmation.parent_option_ref),
            title: visibleText(state.abandon_confirmation.title), body: visibleText(state.abandon_confirmation.body) } }) },
        context: { kind: "event", event_id: state.event_id ?? null, name: visibleText(state.event_name),
          ancient: state.ancient ?? null, in_dialogue: state.in_dialogue ?? null,
          ...(state.description == null ? {} : { body: visibleText(state.description) }) },
        ...supported, complete,
        missing: complete ? [] : ["exact_current_event_public_facts",
          ...(Array.isArray(state.event_public_missing) ? state.event_public_missing.filter(value => typeof value === "string") : [])]
      };
    }
    case "rest_site": {
      const exactOptions = (state.options ?? []).every((option, index) =>
        option.index === index && typeof option.native_ref === "string" && option.native_ref.length > 0);
      const canProceed = state.can_proceed === true;
      const exactProceed = !canProceed || (typeof state.room_ref === "string" && state.room_ref.length > 0);
      const complete = exactOptions && exactProceed;
      const options = (state.options ?? []).map((option, index) => {
        const enabled = option.is_enabled !== false;
        const item = ctx.referent({
          role: "rest_option", id: ctx.stableReferentId("rest_option", state.room_ref, index),
          label: option.name ?? option.option_id ?? `Option ${index + 1}`,
          enabled,
          occurrence: index,
          properties: {
            index: option.index,
            option_id: option.option_id ?? null,
            name: option.name ?? null,
            description: visibleText(option.description, true),
            enabled
          }
        });
        if (enabled && complete) {
          ctx.action({
            verb: "activate",
            subject: item,
            label: String(option.name ?? option.option_id ?? `Choose option ${index + 1}`),
            raw: { cmd: "action", action: "choose_option", args: {
              option_index: option.index, option_ref: option.native_ref
            } }
          });
        }
        return item.properties;
      });
      if (canProceed && complete) {
        ctx.action({
          verb: "activate", label: "Proceed to map",
          raw: { cmd: "action", action: "proceed", args: { room_ref: state.room_ref } }
        });
      }
      return {
        kind: "rest_site",
        stage: "ready",
        prompt: null,
        surface: { kind: "rest_site", options, can_proceed: canProceed },
        context: { ...commonContext, kind: "rest" },
        ...supported,
        complete,
        missing: [
          ...(exactOptions ? [] : ["exact_current_rest_option_identity"]),
          ...(exactProceed ? [] : ["exact_current_rest_room_identity"])
        ]
      };
    }
    case "treasure_chest":
    case "treasure_relic":
    case "treasure_complete": {
      const choosing = state.decision === "treasure_relic";
      const closed = state.decision === "treasure_chest";
      const currentRelics = choosing && Array.isArray(state.relics) ? state.relics : [];
      const refs = currentRelics.map(relic => relic?.native_ref);
      const roomComplete = typeof state.room_ref === "string" && state.room_ref.length > 0;
      const relicsComplete = !choosing || Array.isArray(state.relics) && currentRelics.length > 0 && currentRelics.length < ACTION_LIMIT
        && new Set(refs).size === refs.length
        && currentRelics.every((relic,index) => relic?.index === index && typeof relic.native_ref === "string"
          && typeof relic.id === "string" && typeof relic.name === "string" && typeof relic.description === "string"
          && relic.hover_facts_complete === true && Array.isArray(relic.keywords) && Array.isArray(relic.card_previews));
      const skipComplete = !choosing || typeof state.can_skip === "boolean";
      const complete = roomComplete && relicsComplete && skipComplete;
      const stage = closed ? "closed" : choosing ? "relic_choice" : "completed";
      const relics = currentRelics.map((relic,index) => {
        const unique = typeof relic?.native_ref === "string" && refs.filter(ref => ref === relic.native_ref).length === 1;
        const item = ctx.referent({ role: "relic", id: unique ? ctx.entityId("relic",relic.native_ref) : ctx.derivedId("unbound_treasure_relic",state.room_ref,index),
          label: relic?.name ?? "Unavailable relic", enabled: complete, properties: {
            definition_id: relic == null ? null : definitionId(relic.id), name: relic?.name ?? null,
            description: visibleText(relic?.description), rarity: relic?.rarity ?? null,
            keywords: Array.isArray(relic?.keywords) ? visibleHoverKeywords(relic.keywords) : [],
            card_previews: Array.isArray(relic?.card_previews) ? visibleHoverCards(relic.card_previews,"relic",relic.native_ref,ctx.entityId) : [] } });
        if (complete) ctx.action({ verb: "activate", subject: item, label: `Take ${relic.name}`,
          raw: { cmd: "action", action: "select_treasure_relic", args: { room_ref: state.room_ref,relic_ref: relic.native_ref } } });
        return item.properties;
      });
      if (complete && closed) ctx.action({ verb: "open", label: "Open the treasure chest",
        raw: { cmd: "action", action: "open_treasure", args: { room_ref: state.room_ref } } });
      if (complete && choosing && state.can_skip) ctx.action({ verb: "skip", label: "Skip the visible treasure relic",
        raw: { cmd: "action", action: "skip_treasure_relic", args: { room_ref: state.room_ref } } });
      if (complete && !choosing && !closed) ctx.action({ verb: "activate", label: "Continue from the treasure room",
        raw: { cmd: "action", action: "leave_room", args: { room_ref: state.room_ref } } });
      return { kind: "treasure_room", stage, prompt: null,
        surface: { kind: "treasure_room",stage,chest_opened: !closed,relics,
          can_choose: choosing && complete, can_skip: choosing && complete && state.can_skip, can_proceed: !closed && !choosing && complete },
        context: { kind: "treasure" }, complete,
        visibleInformation: "current_native_treasure_lifecycle_and_formatted_original_relics",
        interactionDiscovery: "original_native_treasure_room_controls_and_current_relic_synchronizer",
        missing: [...(roomComplete ? [] : ["native_treasure_room_identity"]),
          ...(relicsComplete ? [] : ["complete_current_native_treasure_relic_facts"]),
          ...(skipComplete ? [] : ["native_treasure_skip_actionability"])] };
    }
    case "reward_set": {
      const potionSlotsFull = state.potion_slots_full === true;
      const hasPotionReward = (state.rewards ?? []).some((reward) => reward.kind === "potion");
      const nativeIdentityComplete = (state.rewards ?? []).every((reward) =>
        typeof reward.native_ref === "string" && reward.native_ref.length > 0);
      const rewards = (state.rewards ?? []).map((reward, index) => {
        const enabled = !(reward.kind === "potion" && potionSlotsFull);
        const kind = reward.kind === "card_choice" ? "card" : reward.kind ?? "unknown";
        const label = reward.name ?? kind ?? `Reward ${index + 1}`;
        const item = ctx.referent({
          role: "reward",
          id: ctx.entityId("reward_group", reward.native_ref),
          label,
          enabled,
          occurrence: index,
          properties: {
            kind,
            label,
            description: visibleText(reward.description),
            enabled,
            // Public stable group identity (alias of the private native reward ref).
            group_id: ctx.entityId("reward_group", reward.native_ref),
            group_relation: ["independent", "linked"].includes(reward.group_relation) ? reward.group_relation : "unavailable",
            ...(kind !== "card" ? { card_alternatives_complete: false,
              native_relic_refresh_subscription: "unavailable" } : {}),
            // Lawfully viewable candidates of an offered, populated card reward (P1 aggregation).
            ...(kind === "card" ? { card_options: Array.isArray(reward.card_options)
              ? reward.card_options.map(card => rewardCardBase(card, ctx.entityId("card", card?.native_ref)))
              : null,
              card_alternatives: Array.isArray(reward.card_alternatives) ? reward.card_alternatives.map(option => ({
                option_id: option.option_id, title: option.title, after_selected: option.after_selected, is_native_skip: option.is_native_skip === true })) : null,
              card_alternatives_complete: reward.card_alternatives_complete === true
                && Array.isArray(reward.card_alternatives)
                && reward.card_alternatives.every(option => typeof option?.option_id === "string" && option.option_id.length > 0
                  && typeof option.title === "string" && option.title.length > 0 && CARD_ALTERNATIVE_OUTCOMES.has(option.after_selected))
                && new Set(reward.card_alternatives.map(option => option.option_id)).size === reward.card_alternatives.length
                && ["can_skip_selection", "can_reroll", "selection_completes_reward"].every(key => typeof reward[key] === "boolean"),
              can_skip_selection: reward.can_skip_selection ?? null,
              can_reroll: reward.can_reroll ?? null,
              selection_completes_reward: reward.selection_completes_reward ?? null,
              native_relic_refresh_subscription: ["attached", "absent"].includes(reward.native_relic_refresh_subscription)
                ? reward.native_relic_refresh_subscription : "unavailable" } : {})
          }
        });
        if (enabled) {
          ctx.action({
            verb: "activate",
            subject: item,
            label: `Claim ${label}`,
            raw: {
              cmd: "action",
              action: "select_reward",
              args: { reward_ref: reward.native_ref }
            }
          });
        }
        if (kind === "card" && Array.isArray(reward.card_options))
          for (const card of reward.card_options) ctx.detailReads.push(rewardCandidateDetailRead(
            ctx, card, ctx.entityId("card", card.native_ref), item.properties.group_id));
        return item.properties;
      });
      const rawPotions = Array.isArray(state.player?.potions)
        ? state.player.potions.filter((potion) => potion != null)
        : [];
      const discardablePotions = hasPotionReward && potionSlotsFull
        ? rawPotions.map((potion, index) => {
          const entityId = ctx.entityId("potion", potion.native_ref);
          const visiblePotion = {
            entity_id: entityId,
            definition_id: definitionId(potion.id ?? potion.name),
            name: potion.name ?? null,
            description: potion.description ?? null,
            slot: potion.slot ?? index,
            target_type: potion.target_type ?? "Unknown",
            can_use: false,
            automatic: potion.usage === "Automatic"
          };
          const item = ctx.referent({
            role: "potion",
            label: potion.name ?? `Potion ${index + 1}`,
            id: entityId,
            occurrence: index,
            properties: visiblePotion
          });
          ctx.action({
            verb: "activate",
            subject: item,
            label: `Discard ${item.label} from slot ${visiblePotion.slot + 1} to make room`,
            raw: {
              cmd: "action",
              action: "discard_potion",
              args: { potion_slot: visiblePotion.slot, potion_ref: potion.native_ref }
            }
          });
          return visiblePotion;
        })
        : [];
      if (state.can_proceed === true) {
        ctx.action({
          verb: "activate",
          label: rewards.length === 0 ? "Continue from rewards" : "Skip remaining rewards and continue",
          raw: state.is_terminal === true
            ? { cmd: "action", action: "proceed", args: { room_ref: state.room_ref } }
            : { cmd: "action", action: "skip_rewards" }
        });
      }
      const terminalIdentityComplete = state.is_terminal !== true
        || (typeof state.room_ref === "string" && state.room_ref.length > 0);
      const potionIdentityComplete = discardablePotions.length === 0
        || rawPotions.every((potion) => typeof potion.native_ref === "string" && potion.native_ref.length > 0);
      return {
        kind: "reward_claim",
        stage: "ready",
        prompt: null,
        surface: {
          kind: "reward_claim",
          reward_set_id: typeof state.reward_set_ref === "string" ? ctx.entityId("reward_set", state.reward_set_ref) : null,
          rewards,
          potion_slots_full: potionSlotsFull,
          discardable_potions: discardablePotions,
          can_proceed: state.can_proceed === true,
          can_leave_with_unclaimed_rewards: state.can_leave_with_unclaimed_rewards ?? null,
          proceed_skips_remaining_rewards: rewards.length > 0
        },
        context: { kind: "reward_flow", reward_kind: "room_rewards" },
        complete: nativeIdentityComplete && terminalIdentityComplete && potionIdentityComplete,
        visibleInformation: "contract_complete_for_reward_claim",
        interactionDiscovery: "derived_from_same_current_ui_controls_as_execution",
        missing: [
          ...(nativeIdentityComplete ? [] : ["native_reward_identity"]),
          ...(terminalIdentityComplete ? [] : ["terminal_reward_room_identity"]),
          ...(potionIdentityComplete ? [] : ["native_potion_identity"])
        ]
      };
    }
    case "relic_choice": {
      const relics = Array.isArray(state.relics) ? state.relics : [];
      const exact = state.native_relic_complete === true && typeof state.selector_ref === "string" && state.selector_ref.length > 0
        && state.stage === "choosing" && state.can_skip === true && relics.length > 0 && relics.length + 1 <= ACTION_LIMIT
        && relics.every((relic, index) => relic?.index === index && typeof relic.native_ref === "string" && relic.native_ref.length > 0
          && ["id", "name", "description"].every(key => typeof relic[key] === "string" && relic[key].trim().length > 0)
          && relic.hover_facts_complete === true && Array.isArray(relic.keywords) && Array.isArray(relic.card_previews))
        && new Set(relics.map(relic => relic.native_ref)).size === relics.length;
      const offered = relics.map((relic, index) => {
        const unique = typeof relic?.native_ref === "string" && relics.filter(option => option?.native_ref === relic.native_ref).length === 1;
        const item = ctx.referent({ role: "relic", id: unique ? ctx.entityId("relic", relic.native_ref) : ctx.derivedId("unbound_relic", state.selector_ref, index),
          label: relic.name, occurrence: index, enabled: exact,
          properties: { definition_id: definitionId(relic.id), name: visibleText(relic.name), description: visibleText(relic.description),
            counter: relic.counter ?? null, keywords: visibleHoverKeywords(relic.keywords ?? []),
            card_previews: visibleHoverCards(relic.card_previews ?? [], "relic", relic.native_ref, ctx.entityId) } });
        if (exact) ctx.action({ verb: "select", subject: item, label: `Choose ${relic.name}`,
          raw: { cmd: "action", action: "select_native_relic", args: { selector_ref: state.selector_ref, relic_ref: relic.native_ref } } });
        return item.properties;
      });
      if (exact) ctx.action({ verb: "skip", label: "Skip relic selection", raw: {
        cmd: "action", action: "skip_native_relic", args: { selector_ref: state.selector_ref } } });
      return { kind: "native_boss_relic_selection", stage: "choosing", prompt: null,
        surface: { kind: "native_boss_relic_selection", stage: "choosing", selector_profile: "managed-native-relic-presentation-1",
          relics: offered, selectable_relic_entity_ids: exact ? offered.map(relic => relic.entity_id) : [], can_skip: exact && state.can_skip },
        context: { ...commonContext, kind: "relic_choice" }, complete: exact,
        missing: exact ? [] : ["exact_current_native_relic_presentation", ...(state.native_relic_gap ? [state.native_relic_gap] : [])],
        visibleInformation: "complete_original_native_relic_offer_and_current_public_display",
        interactionDiscovery: "exact_synchronous_RelicSelectCmd_presentation_and_original_object_completion" };
    }
    case "card_reward": {
      const rawCards = state.cards;
      const rawAlternatives = state.alternatives;
      const options = [...(Array.isArray(rawCards) ? rawCards : []),
        ...(Array.isArray(rawAlternatives) ? rawAlternatives : [])];
      const exact = Array.isArray(rawCards) && Array.isArray(rawAlternatives)
        && options.length > 0 && options.length <= ACTION_LIMIT
        && options.every((option) => typeof option?.native_ref === "string"
          && option.native_ref.length > 0
          && Number.isSafeInteger(option.index)
          && option.index >= 0)
        && rawCards.every((option, index) => option.index === index
          && typeof option.id === "string" && option.id.length > 0
          && typeof option.name === "string" && option.name.length > 0)
        && rawAlternatives.every((option, index) => option.index === index
          && typeof option.id === "string" && option.id.length > 0
          && typeof option.name === "string" && option.name.length > 0)
        && new Set(options.map((option) => option.native_ref)).size === options.length;
      if (!exact) return {
        kind: "card_reward_selection", stage: "choosing", prompt: null,
        surface: { kind: "card_reward_selection", stage: "choosing",
          cards: [], alternatives: [], can_skip: false },
        context: { ...commonContext, kind: "reward" },
        complete: false,
        visibleInformation: "native_card_reward_options_incomplete",
        interactionDiscovery: "derived_from_same_current_native_card_reward_callback_as_execution",
        missing: ["exact_current_card_reward_choices"]
      };
      const cardIdentityComplete = rawCards.every(card => typeof card.card_entity_ref === "string" && card.card_entity_ref.length > 0);
      const parentComplete = typeof state.parent_reward_ref === "string" && state.parent_reward_ref.length > 0
        && state.parent_status === "bound" && typeof state.reward_set_ref === "string" && state.reward_set_ref.length > 0
        && typeof state.selection_completes_reward === "boolean";
      const renderMissing = rawCards.flatMap((card, index) => card.render_complete === true
          && ["id", "name", "type", "rarity", "description"].every(key => typeof card[key] === "string" && card[key].length > 0)
          && (typeof card.cost === "string" || Number.isFinite(card.cost)) && typeof card.is_upgraded === "boolean"
          && Array.isArray(card.keywords) && Array.isArray(card.card_previews) ? [] : [
            `card_reward_render:${index}:incomplete`,
            ...(Array.isArray(card.render_missing) ? card.render_missing.map(reason => `card_reward_render:${index}:${reason}`) : [])
          ]);
      const metadataComplete = cardIdentityComplete && parentComplete && renderMissing.length === 0;
      const cards = rawCards.map((card, index) => {
        const item = ctx.referent({
          role: "card",
          id: typeof card.card_entity_ref === "string" ? ctx.entityId("card", card.card_entity_ref) : ctx.derivedId("unbound_card", state.parent_reward_ref, index),
          label: card?.name ?? `Card ${index + 1}`,
          occurrence: index,
          properties: rewardCardBase(card, typeof card.card_entity_ref === "string" ? ctx.entityId("card", card.card_entity_ref) : ctx.derivedId("unbound_card", state.parent_reward_ref, index))
        });
        if (parentComplete) ctx.detailReads.push(rewardCandidateDetailRead(ctx, card,
          item.referent_id, ctx.entityId("reward_group", state.parent_reward_ref)));
        ctx.action({
          verb: "select", subject: item, label: `Take ${card.name ?? `card ${index + 1}`}`,
          raw: { cmd: "action", action: "select_card_reward", args: { card_ref: card.native_ref } }
        });
        return item.properties;
      });
      const alternatives = rawAlternatives.map((alternative, index) => {
        const item = ctx.referent({
          role: "card_reward_alternative", id: ctx.stableReferentId("card_reward_alternative", state.parent_reward_ref, index),
          label: alternative?.name ?? `Alternative ${index + 1}`,
          occurrence: index,
          properties: { option_id: alternative?.option_id ?? alternative?.id ?? null,
            index, label: alternative?.name ?? null, enabled: true, title: alternative?.title ?? null,
            after_selected: alternative?.after_selected ?? null, is_native_skip: alternative?.is_native_skip === true }
        });
        ctx.action({
          // Reference's native alternative provider uses activate for every
          // button, including the alternative whose typed outcome is Skip.
          verb: "activate",
          subject: item, label: alternative.name,
          raw: { cmd: "action", action: "select_card_reward_alternative",
            args: { alternative_ref: alternative.native_ref } }
        });
        return item.properties;
      });
      return {
        kind: "card_reward_selection",
        stage: "ready",
        prompt: null,
        surface: { kind: "card_reward_selection", cards, alternatives,
          parent_status: ["bound", "standalone"].includes(state.parent_status) ? state.parent_status : "unavailable",
          parent_group_id: typeof state.parent_reward_ref === "string" ? ctx.entityId("reward_group", state.parent_reward_ref) : null,
          reward_set_id: typeof state.reward_set_ref === "string" ? ctx.entityId("reward_set", state.reward_set_ref) : null,
          selection_completes_reward: typeof state.selection_completes_reward === "boolean" ? state.selection_completes_reward : null,
          native_relic_refresh_subscription: ["attached", "absent"].includes(state.native_relic_refresh_subscription)
            ? state.native_relic_refresh_subscription : "unavailable",
          // Same fact as the Reference card reward page: every offered card has its select input.
          selectable_card_entity_ids: cards.map((card) => card.entity_id) },
        context: { kind: "reward_flow", reward_kind: "card_reward" },
        complete: metadataComplete,
        visibleInformation: "contract_complete_for_current_native_card_reward",
        interactionDiscovery: "derived_from_same_current_native_card_reward_callback_as_execution",
        missing: metadataComplete ? [] : ["exact_card_reward_parent_and_card_identity",
          ...(cardIdentityComplete ? [] : ["native_card_reward_card_identity"]),
          ...(parentComplete ? [] : ["native_card_reward_parent_identity"]),
          ...renderMissing]
      };
    }
    case "combat_rewards_complete": {
      const room = ctx.referent({
        role: "combat_room",
        label: state.is_boss === true ? "Completed boss combat" : "Completed combat",
        properties: {
          room_type: state.is_boss === true ? "boss" : "combat",
          rewards_complete: true
        }
      });
      ctx.action({
        verb: "activate",
        subject: room,
        label: state.is_boss === true ? "Proceed from boss rewards" : "Proceed to map",
        raw: { cmd: "action", action: "proceed", args: { room_ref: state.room_ref } }
      });
      return {
        kind: "reward_completion",
        stage: "ready",
        prompt: null,
        surface: {
          kind: "reward_completion",
          stage: "ready",
          is_boss: state.is_boss === true,
          // Wave 2B: the public boss identity (A10's second boss included) when the native sends it.
          ...(typeof state.boss_id === "string" && state.boss_id.length > 0 ? { boss_id: definitionId(state.boss_id) } : {}),
          ...(typeof state.is_second_boss === "boolean" ? { is_second_boss: state.is_second_boss } : {})
        },
        context: { ...commonContext, kind: "reward" },
        complete: typeof state.room_ref === "string",
        visibleInformation: "contract_complete_for_current_native_reward_completion",
        interactionDiscovery: "derived_from_same_current_native_reward_interaction_as_execution",
        missing: typeof state.room_ref === "string" ? [] : ["native_combat_room_identity"]
      };
    }
    case "bundle_select": {
      const rawBundles = Array.isArray(state.bundles) ? state.bundles : [];
      const preview = state.stage === "preview";
      const refs = rawBundles.map(bundle => bundle.native_ref);
      const exact = state.bundle_public === true && typeof state.selector_ref === "string"
        && ["choosing", "preview"].includes(state.stage) && rawBundles.length > 0
        && refs.every(ref => typeof ref === "string" && ref.length > 0)
        && new Set(refs).size === refs.length
        && (preview ? rawBundles.length === 1 && state.selected_bundle_ref === refs[0] : state.selected_bundle_ref === null)
        && rawBundles.every(bundle => Array.isArray(bundle.cards) && bundle.cards.length > 0
          && bundle.cards.every(card => typeof card.native_ref === "string"));
      const missing = [...(Array.isArray(state.bundle_missing) ? state.bundle_missing : ["native_bundle_public_capture"]),
        ...(exact ? [] : ["exact_current_native_bundle_binding"])];
      const bundles = rawBundles.map((bundle, index) => {
        const id = ctx.entityId("card_bundle", bundle.native_ref);
        const cards = (bundle.cards ?? []).map(raw => {
          const { target_type: _targetType, ...card } = rewardCardBase(raw, ctx.entityId("card", raw.native_ref));
          ctx.detailReads.push(publicCardDetailRead(ctx, card, raw.public_details,
            Array.isArray(raw.public_details_missing) ? raw.public_details_missing : ["native_bundle_card_details"],
            "bundle_preview", id));
          ctx.referent({ role: "card", id: card.entity_id, label: card.name, properties: card });
          return card;
        });
        const subject = ctx.referent({ role: "bundle", id, label: `Bundle ${index + 1}`,
          enabled: exact, properties: { cards } });
        const args = { selector_ref: state.selector_ref, bundle_ref: bundle.native_ref };
        if (exact && !preview) ctx.action({ verb: "select", subject,
          label: `Preview bundle: ${cards.map(card => card.name ?? card.definition_id).join(", ")}`,
          raw: { cmd: "action", action: "preview_bundle", args } });
        if (exact && preview) {
          ctx.action({ verb: "confirm", subject, label: "Add the previewed bundle to the run deck",
            raw: { cmd: "action", action: "confirm_bundle", args } });
          ctx.action({ verb: "cancel", subject, label: "Return to bundle choices",
            raw: { cmd: "action", action: "cancel_bundle_preview", args } });
        }
        return { entity_id: id, cards };
      });
      const context = state.selector_context;
      return {
        kind: "card_bundle_selection", stage: state.stage, prompt: state.prompt,
        surface: { kind: "card_bundle_selection", stage: state.stage, prompt: state.prompt, bundles,
          ...(preview ? { selected_bundle_entity_id: bundles[0]?.entity_id } : {}),
          selectable_bundle_entity_ids: preview ? [] : bundles.map(bundle => bundle.entity_id),
          can_confirm: exact && preview, can_cancel_preview: exact && preview },
        context: selectorParentContext(context, commonContext),
        complete: exact && missing.length === 0, actionComplete: exact,
        visibleInformation: "contract_complete_for_two_stage_visible_card_bundle_selection",
        interactionDiscovery: "exact_original_bundle_request_and_current_preview_controls", missing
      };
    }
    case "deck_upgrade_select": {
      if (plainObject(state.selector_public)) return canonicalSelectorSurface(state, ctx, commonContext);
      const cards = Array.isArray(state.cards) ? state.cards : [];
      const selectedRefs = Array.isArray(state.selected_refs) ? state.selected_refs : [];
      const cardRefs = cards.map((card) => card.native_ref);
      const stage = state.stage;
      const exact = typeof state.selector_ref === "string" && state.selector_ref.length > 0
        && (stage === "selecting" || stage === "preview")
        && typeof state.prompt === "string" && state.prompt.length > 0
        && Number.isSafeInteger(state.min_select) && state.min_select >= 0
        && Number.isSafeInteger(state.max_select) && state.max_select >= state.min_select
        && cards.every((card, index) => card.index === index
          && typeof card.native_ref === "string" && card.native_ref.length > 0
          && typeof card.is_selected === "boolean"
          && typeof card.is_selectable === "boolean"
          && typeof card.is_deselectable === "boolean")
        && new Set(cardRefs).size === cards.length
        && selectedRefs.every((ref) => typeof ref === "string" && cardRefs.includes(ref))
        && new Set(selectedRefs).size === selectedRefs.length
        && selectedRefs.length <= state.max_select
        && cards.every((card) => card.is_selected === selectedRefs.includes(card.native_ref))
        && typeof state.cancelable === "boolean"
        && typeof state.require_manual_confirmation === "boolean"
        && typeof state.can_cancel_selection === "boolean"
        && typeof state.can_cancel_preview === "boolean"
        && typeof state.can_confirm === "boolean"
        && state.can_cancel_selection === (stage === "selecting" && state.cancelable)
        && state.can_cancel_preview === (stage === "preview")
        && (!state.can_confirm || stage === "preview")
        && (stage !== "preview" || cards.every((card) =>
          !card.is_selectable && !card.is_deselectable));
      const referents = cards.map((card, index) => ctx.referent({
        role: "card",
        label: card.name ?? `Card ${index + 1}`,
        occurrence: index,
        enabled: card.is_selectable || card.is_deselectable,
        selected: card.is_selected,
        id: typeof card.native_ref === "string"
          ? ctx.entityId("card", card.native_ref) : null,
        properties: { index, ...cardProperties(card), is_selected: card.is_selected }
      }));
      if (exact) {
        for (const [index, card] of cards.entries()) {
          const subject = referents[index];
          if (card.is_selectable) ctx.action({
            verb: "select", subject, label: `Select ${subject.label}`,
            raw: { cmd: "action", action: "select_upgrade_card", args: {
              selector_ref: state.selector_ref, card_ref: card.native_ref
            } }
          });
          if (card.is_deselectable) ctx.action({
            verb: "deselect", subject, label: `Deselect ${subject.label}`,
            raw: { cmd: "action", action: "deselect_upgrade_card", args: {
              selector_ref: state.selector_ref, card_ref: card.native_ref
            } }
          });
        }
        if (state.can_cancel_selection) ctx.action({
          verb: "cancel", label: "Cancel card upgrade selection",
          raw: { cmd: "action", action: "cancel_upgrade_selection", args: {
            selector_ref: state.selector_ref
          } }
        });
        if (state.can_cancel_preview) ctx.action({
          verb: "cancel", label: "Return to card selection",
          raw: { cmd: "action", action: "cancel_upgrade_preview", args: {
            selector_ref: state.selector_ref
          } }
        });
        if (state.can_confirm) ctx.action({
          verb: "confirm", label: "Confirm card upgrade",
          raw: { cmd: "action", action: "confirm_upgrade_selection", args: {
            selector_ref: state.selector_ref, selected_refs: selectedRefs.join(",")
          } }
        });
      }
      return {
        kind: "deck_upgrade_selection", stage,
        prompt: state.prompt ?? null,
        surface: {
          kind: "deck_upgrade_selection", stage,
          cards: referents.map((item) => item.properties),
          min_select: state.min_select, max_select: state.max_select,
          selected_count: selectedRefs.length,
          selected_card_entity_ids: referents.filter((_, index) => cards[index].is_selected)
            .map((item) => item.referent_id),
          cancelable: state.cancelable,
          require_manual_confirmation: state.require_manual_confirmation,
          can_cancel_selection: state.can_cancel_selection,
          can_cancel_preview: state.can_cancel_preview,
          can_confirm: state.can_confirm
        },
        context: { ...commonContext, kind: "selection" },
        ...supported,
        complete: exact,
        missing: exact ? [] : ["exact_current_deck_upgrade_selection_binding"]
      };
    }
    case "deck_card_select": {
      if (plainObject(state.selector_public)) return canonicalSelectorSurface(state, ctx, commonContext);
      const cards = Array.isArray(state.cards) ? state.cards : [];
      const selectedRefs = Array.isArray(state.selected_refs) ? state.selected_refs : [];
      const cardRefs = cards.map((card) => card?.native_ref);
      const stage = state.stage;
      const selectedCount = selectedRefs.length;
      // The exact FromDeckForEnchantment callback reuses this selector and is
      // presented as the native enchant screen, naming the enchantment it applies.
      const enchant = state.origin === "deck_enchant";
      const enchantment = enchant && plainObject(state.enchantment)
        && typeof state.enchantment.id === "string" && state.enchantment.id.length > 0
        && typeof state.enchantment.name === "string" && state.enchantment.name.length > 0
        && Number.isSafeInteger(state.enchantment.amount)
        ? { definition_id: state.enchantment.id, name: state.enchantment.name,
          description: typeof state.enchantment.description === "string" ? state.enchantment.description : null,
          amount: state.enchantment.amount }
        : null;
      const selectionKind = enchant ? "deck_enchant_selection" : "deck_card_selection";
      const exact = (state.origin === "deck_generic" || (enchant && enchantment !== null))
        && typeof state.selector_ref === "string" && state.selector_ref.length > 0
        && (stage === "selecting" || stage === "preview")
        && typeof state.prompt === "string" && state.prompt.length > 0
        && cards.length > 0 && cards.length <= ACTION_LIMIT - 3
        && Number.isSafeInteger(state.min_select) && state.min_select >= 0
        && Number.isSafeInteger(state.max_select) && state.max_select >= state.min_select
        && state.max_select <= cards.length
        && cards.every((card, index) => card?.index === index
          && typeof card.native_ref === "string" && card.native_ref.length > 0
          && typeof card.name === "string" && card.name.length > 0
          && typeof card.is_selected === "boolean"
          && typeof card.is_selectable === "boolean"
          && typeof card.is_deselectable === "boolean")
        && new Set(cardRefs).size === cards.length
        && selectedRefs.every((ref) => typeof ref === "string" && cardRefs.includes(ref))
        && new Set(selectedRefs).size === selectedCount
        && selectedCount <= state.max_select
        && cards.every((card) => card.is_selected === selectedRefs.includes(card.native_ref))
        && typeof state.cancelable === "boolean"
        && typeof state.require_manual_confirmation === "boolean"
        && typeof state.can_cancel_selection === "boolean"
        && typeof state.can_preview === "boolean"
        && typeof state.can_cancel_preview === "boolean"
        && typeof state.can_confirm === "boolean"
        && state.can_cancel_selection === (stage === "selecting" && state.cancelable)
        && state.can_preview === (stage === "selecting"
          && state.min_select !== state.max_select && selectedCount >= state.min_select)
        && state.can_cancel_preview === (stage === "preview")
        && state.can_confirm === (stage === "preview"
          && selectedCount >= state.min_select && selectedCount <= state.max_select)
        && cards.every((card) => card.is_selectable === (stage === "selecting"
          && !card.is_selected && selectedCount < state.max_select)
          && card.is_deselectable === (stage === "selecting" && card.is_selected));
      const referents = cards.map((card, index) => ctx.referent({
        role: "card",
        label: card?.name ?? `Unavailable card ${index + 1}`,
        occurrence: index,
        enabled: exact && (card.is_selectable || card.is_deselectable),
        selected: card?.is_selected === true,
        id: exact && typeof card?.native_ref === "string"
          ? ctx.entityId("card", card.native_ref) : null,
        properties: { index, ...(card == null ? {} : cardProperties(card)),
          is_selected: card?.is_selected === true }
      }));
      if (exact) {
        for (const [index, card] of cards.entries()) {
          const subject = referents[index];
          if (card.is_selectable) ctx.action({
            verb: "select", subject, label: `Select ${subject.label}`,
            raw: { cmd: "action", action: "select_deck_card", args: {
              selector_ref: state.selector_ref, card_ref: card.native_ref
            } }
          });
          if (card.is_deselectable) ctx.action({
            verb: "deselect", subject, label: `Deselect ${subject.label}`,
            raw: { cmd: "action", action: "deselect_deck_card", args: {
              selector_ref: state.selector_ref, card_ref: card.native_ref
            } }
          });
        }
        if (state.can_preview) ctx.action({
          // Same wire meaning as Reference's open_player_environment_deck_preview.
          // This opens the native confirmation stage; it does not commit the cards.
          verb: "open", label: "Preview card selection",
          raw: { cmd: "action", action: "preview_deck_selection", args: {
            selector_ref: state.selector_ref
          } }
        });
        if (state.can_cancel_selection) ctx.action({
          verb: "cancel", label: "Cancel card selection",
          raw: { cmd: "action", action: "cancel_deck_selection", args: {
            selector_ref: state.selector_ref
          } }
        });
        if (state.can_cancel_preview) ctx.action({
          verb: "cancel", label: "Return to card selection",
          raw: { cmd: "action", action: "cancel_deck_preview", args: {
            selector_ref: state.selector_ref
          } }
        });
        if (state.can_confirm) ctx.action({
          verb: "confirm", label: "Confirm card selection",
          raw: { cmd: "action", action: "confirm_deck_selection", args: {
            selector_ref: state.selector_ref, selected_refs: selectedRefs.join(",")
          } }
        });
      }
      return {
        kind: selectionKind, stage, prompt: state.prompt ?? null,
        surface: { kind: selectionKind, stage,
          ...(enchant ? { enchantment } : {}),
          cards: referents.map((item) => item.properties),
          min_select: state.min_select, max_select: state.max_select,
          selected_count: selectedCount,
          selected_card_entity_ids: referents.filter((_, index) => cards[index]?.is_selected)
            .map((item) => item.referent_id),
          cancelable: state.cancelable,
          require_manual_confirmation: state.require_manual_confirmation,
          can_cancel_selection: state.can_cancel_selection,
          can_preview: state.can_preview,
          can_cancel_preview: state.can_cancel_preview,
          can_confirm: state.can_confirm },
        context: { ...commonContext, kind: "selection" },
        ...supported,
        complete: exact,
        missing: exact ? [] : [`exact_current_${selectionKind}_binding`]
      };
    }
    case "native_hand_select": {
      const cards = Array.isArray(state.cards) ? state.cards : [];
      const selected = Array.isArray(state.selected_refs) ? state.selected_refs : [];
      const refs = cards.map(card => card?.native_ref);
      const upgrade = state.selection_mode === "upgrade_select";
      const { complete: hudComplete, context } = projectNativeSelectorHud(state, ctx, true, intentHistory);
      const complete = state.native_hand_complete === true && Array.isArray(state.native_hand_missing)
        && state.native_hand_missing.length === 0 && nativeSelectorText(state.selector_ref)
        && nativeSelectorText(state.prompt) && state.stage === "ready"
        && ["simple_select", "upgrade_select"].includes(state.selection_mode)
        && Number.isSafeInteger(state.min_select) && state.min_select >= 0
        && Number.isSafeInteger(state.max_select) && state.max_select >= Math.max(1, state.min_select)
        && (!upgrade || state.min_select === 1 && state.max_select === 1)
        && state.require_manual_confirmation === true && state.is_peeking === false && state.can_close_peek === false
        && cards.length > 0 && cards.length * 2 + 1 <= ACTION_LIMIT && new Set(refs).size === cards.length
        && selected.length <= state.max_select && new Set(selected).size === selected.length
        && selected.every(ref => refs.includes(ref))
        && state.can_confirm === (selected.length >= state.min_select && selected.length <= state.max_select)
        && cards.every(card => nativeSelectorText(card?.native_ref) && nativeSelectorCardComplete(card)
          && card.render_complete === true && card.is_selected === selected.includes(card.native_ref)
          && card.is_selectable === !card.is_selected && card.is_deselectable === (!upgrade && card.is_selected)
          && plainObject(card.public_details) && Array.isArray(card.public_details.keywords)
          && Array.isArray(card.public_details.card_previews) && Array.isArray(card.public_details_missing)
          && card.public_details_missing.length === 0)
        && hudComplete;
      const items = cards.map((card, index) => {
        const id = nativeSelectorText(card?.native_ref) && refs.filter(ref => ref === card.native_ref).length === 1
          ? ctx.entityId("card", card.native_ref) : ctx.derivedId("unbound_hand_card", state.selector_ref, index);
        const { target_type: _target, can_play: _play, unplayable_reason: _reason, ...base } = visibleCardBase(card, id);
        const visible = { ...base, is_selected: card?.is_selected === true };
        const item = ctx.referent({ role: "card", id, label: visible.name,
          enabled: complete && (card.is_selectable || card.is_deselectable), selected: visible.is_selected, properties: visible });
        ctx.detailReads.push(publicCardDetailRead(ctx, visible, card.public_details,
          Array.isArray(card.public_details_missing) ? card.public_details_missing : ["current_native_hand_card_details"],
          "surface:combat_hand_card_selection", null));
        return item;
      });
      const selectedIds = items.filter((_, index) => cards[index]?.is_selected).map(item => item.referent_id).sort();
      const selectableIds = items.filter((_, index) => cards[index]?.is_selectable).map(item => item.referent_id).sort();
      const deselectableIds = items.filter((_, index) => cards[index]?.is_deselectable).map(item => item.referent_id).sort();
      if (complete) {
        for (const [ids, verb, operation] of [[selectableIds, "select", "select_native_card"], [deselectableIds, "deselect", "deselect_native_card"]]) {
          for (const id of ids) {
            const index = items.findIndex(item => item.referent_id === id); const item = items[index];
            const replace = verb === "select" && (upgrade ? selected.length > 0 : selected.length >= state.max_select);
            ctx.action({ verb, subject: item, label: `${replace ? "Replace current selection with" : verb === "select" ? "Select" : "Deselect"} ${item.label}`,
              raw: { cmd: "action", action: operation, args: { selector_ref: state.selector_ref, card_ref: cards[index].native_ref } } });
          }
        }
        if (state.can_confirm) ctx.action({ verb: "confirm", label: "Confirm selected cards",
          raw: { cmd: "action", action: "confirm_native_selection", args: { selector_ref: state.selector_ref, selected_refs: selected.join(",") } } });
      }
      return { kind: "combat_hand_card_selection", stage: "ready", prompt: state.prompt ?? null,
        surface: { kind: "combat_hand_card_selection", prompt: state.prompt ?? null, selection_mode: state.selection_mode,
          min_select: state.min_select, max_select: state.max_select, selected_count: selected.length,
          selected_card_entity_ids: selectedIds, require_manual_confirmation: state.require_manual_confirmation,
          is_peeking: state.is_peeking, selectable_card_entity_ids: selectableIds, deselectable_card_entity_ids: deselectableIds,
          can_confirm: state.can_confirm, can_close_peek: state.can_close_peek, cards: items.map(item => item.properties) },
        context: context ?? { ...commonContext, kind: "selection" }, complete,
        missing: complete ? [] : ["exact_current_native_hand_selection_and_details"],
        visibleInformation: "original_native_hand_selection_and_current_combat_hud",
        interactionDiscovery: "original_native_hand_callback_task_and_offered_objects",
        hiddenByPolicy: ["hidden_rng", "draw_pile_true_order", "future_enemy_moves", "future_rewards", "future_events"] };
    }
    case "native_card_select": {
      const cards = Array.isArray(state.cards) ? state.cards : [];
      const selected = Array.isArray(state.selected_refs) ? state.selected_refs : [];
      const refs = cards.map((card) => card?.native_ref);
      const choose = state.origin === "choose_card";
      const combat = state.origin === "combat_pile";
      const manual = state.require_manual_confirmation;
      const hud = state.combat_context;
      const runChoice = choose && state.selector_domain === "run" && hud === null && state.combat_piles === null;
      const text = nativeSelectorText;
      const cardComplete = nativeSelectorCardComplete;
      const { complete: hudComplete, context: publicHud } = projectNativeSelectorHud(state, ctx, choose || plainObject(state.selector_public), intentHistory);
      const exact = (choose || combat) && state.native_selector_complete === true
        && Array.isArray(state.native_selector_missing) && state.native_selector_missing.length === 0
        && text(state.selector_ref) && text(state.prompt) && state.stage === "choosing" && state.cancelable === false
        && typeof manual === "boolean" && typeof state.can_skip === "boolean" && typeof state.can_confirm === "boolean"
        && cards.length > 0 && cards.length + 2 <= ACTION_LIMIT && new Set(refs).size === cards.length
        && cards.every((card) => text(card?.native_ref) && card.render_complete === true && cardComplete(card)
          && typeof card.is_selected === "boolean" && typeof card.is_selectable === "boolean"
          && typeof card.is_deselectable === "boolean")
        && selected.length <= 1 && new Set(selected).size === selected.length && selected.every((ref) => refs.includes(ref))
        && cards.every((card) => card.is_selected === selected.includes(card.native_ref)
          && card.is_selectable === (!card.is_selected && selected.length === 0)
          && card.is_deselectable === (manual && card.is_selected))
        && state.max_select === 1 && state.can_confirm === (manual && selected.length === 1)
        && (choose ? !manual && selected.length === 0 && cards.length <= 3 && state.display_pile === "none"
          && state.min_select === (state.can_skip ? 0 : 1)
          : !state.can_skip && state.min_select === 1 && ["draw", "discard", "exhaust"].includes(state.display_pile))
        && (runChoice || hudComplete);
      const publicCard = (card, id, depth = 0) => publicNativeSelectorCard(card, id, ctx, depth);
      if (plainObject(state.selector_public)) {
        const canonical = canonicalSelectorSurface(state, ctx, commonContext);
        return { ...canonical, context: publicHud ?? canonical.context,
          hiddenByPolicy: ["hidden_rng", "draw_pile_true_order", "future_enemy_moves", "future_rewards", "future_events"],
          complete: canonical.complete && hudComplete,
          missing: [...canonical.missing, ...(hudComplete ? [] : ["complete_current_post_prefix_combat_hud"])] };
      }
      if (choose) {
        const complete = exact && cards.every(card => plainObject(card.public_details)
          && Array.isArray(card.public_details.keywords) && Array.isArray(card.public_details.card_previews)
          && Array.isArray(card.public_details_missing) && card.public_details_missing.length === 0);
        const generated = cards.map((card,index) => {
          const unique = typeof card?.native_ref === "string" && refs.filter(ref => ref === card.native_ref).length === 1;
          const id = unique ? ctx.entityId("card",card.native_ref) : ctx.derivedId("unbound_generated_card",state.selector_ref,index);
          const { target_type: _target, can_play: _play, ...visible } = visibleCardBase(card,id);
          const item = ctx.referent({ role: "card",id,label: visible.name,enabled: complete,properties: visible });
          ctx.detailReads.push(publicCardDetailRead(ctx,visible,card.public_details,
            Array.isArray(card.public_details_missing) ? card.public_details_missing : ["current_native_generated_card_details"],
            "surface:native_generated_card_choice",null));
          if (complete) ctx.action({ verb: "select",subject: item,label: `Choose ${visible.name}`,
            raw: { cmd: "action",action: "select_native_card",args: { selector_ref: state.selector_ref,card_ref: card.native_ref } } });
          return item.properties;
        });
        if (complete && state.can_skip) ctx.action({ verb: "skip",label: "Skip",
          raw: { cmd: "action",action: "skip_native_selection",args: { selector_ref: state.selector_ref } } });
        return { kind: "native_generated_card_choice",stage: "choosing",prompt: state.prompt ?? null,
          surface: { kind: "native_generated_card_choice",stage: "choosing",prompt: state.prompt ?? null,
            cards: generated,selectable_card_entity_ids: complete ? generated.map(card => card.entity_id) : [],
            is_peeking: false,can_skip: complete && state.can_skip },
          context: publicHud ?? selectorParentContext(state.selector_context, commonContext),complete,
          missing: complete ? [] : ["exact_current_native_generated_choice_and_details"],
          visibleInformation: "same_capture_original_native_generated_cards_and_post_prefix_combat_hud",
          interactionDiscovery: "original_native_choose_callback_task_and_offered_objects",
          hiddenByPolicy: runChoice ? ["hidden_rng", "future_rewards", "future_events"]
            : ["hidden_rng", "draw_pile_true_order", "future_enemy_moves", "future_rewards", "future_events"] };
      }
      const referents = cards.map((card, index) => {
        const unique = typeof card?.native_ref === "string" && refs.filter((ref) => ref === card.native_ref).length === 1;
        const id = unique ? ctx.entityId("card", card.native_ref) : ctx.derivedId("unbound_card", state.selector_ref, index);
        return ctx.referent({ role: "card", label: card?.name ?? "Unavailable card", occurrence: index, id,
          enabled: exact && (card.is_selectable || card.is_deselectable), selected: card?.is_selected === true,
          properties: publicCard(card, id) });
      });
      if (exact) {
        for (let index = 0; index < cards.length; index++) {
          const card = cards[index]; const referent = referents[index];
          for (const [available, verb, operation] of [[card.is_selectable, "select", "select_native_card"],
            [card.is_deselectable, "deselect", "deselect_native_card"]]) if (available) ctx.action({
              verb, subject: referent, label: `${verb === "select" ? "Select" : "Deselect"} ${referent.label}`,
              raw: { cmd: "action", action: operation, args: { selector_ref: state.selector_ref, card_ref: card.native_ref } }
            });
        }
        if (state.can_skip) ctx.action({ verb: "skip", label: "Skip generated card choice",
          raw: { cmd: "action", action: "skip_native_selection", args: { selector_ref: state.selector_ref } } });
        if (state.can_confirm) ctx.action({ verb: "confirm", label: "Confirm card selection",
          raw: { cmd: "action", action: "confirm_native_selection", args: {
            selector_ref: state.selector_ref, selected_refs: selected.join(",") } } });
      }
      return { kind: "card_selection", stage: "choosing", prompt: state.prompt ?? null,
        surface: { kind: "card_selection", selector_profile: "managed-command-selector-1", selector_kind: state.origin ?? "unknown", stage: "choosing",
          display_context: state.display_pile ?? null, cards: referents.map((item) => item.properties),
          native_option_count: cards.length, min_select: state.min_select, max_select: state.max_select,
          selected_count: selected.length, selected_card_entity_ids: referents.filter((_, index) => cards[index]?.is_selected).map((item) => item.referent_id),
          require_manual_confirmation: manual, can_skip: state.can_skip, can_confirm: state.can_confirm, cancelable: false },
        context: { kind: "selection", combat: publicHud }, complete: exact,
        missing: exact ? [] : ["exact_native_selector_context_display_or_domain", ...(Array.isArray(state.native_selector_missing) ? state.native_selector_missing : [])],
        visibleInformation: "current_native_selector_cards_and_current_post_prefix_combat_hud",
        interactionDiscovery: "exact_synchronous_native_command_context_and_execute_time_current_domain",
        hiddenByPolicy: ["hidden_rng", "draw_pile_true_order", "unoffered_draw_cards", "future_enemy_moves"] };
    }
    case "card_select": {
      const cards = Array.isArray(state.cards) ? state.cards : [];
      const referents = cards.map((card, index) => ctx.referent({
        role: "card", label: card?.name ?? `Unavailable card ${index + 1}`,
        occurrence: index, enabled: false,
        properties: { index, ...(card == null ? {} : cardProperties(card)) }
      }));
      return {
        kind: "card_selection", stage: "choosing", prompt: null,
        surface: { kind: "card_selection", stage: "choosing",
          cards: referents.map((item) => item.properties),
          min_select: state.min_select, max_select: state.max_select },
        context: { ...commonContext, kind: "selection" },
        complete: false, missing: ["unknown_native_card_selector_purpose_and_preferences"]
      };
    }
    case "combat_play": {
      const rawHand = state.hand ?? [];
      const rawEnemies = state.enemies ?? [];
      const rawPotions = state.player?.potions ?? [];
      const histories = intentHistory?.observeCombat(state, state, rawEnemies) ?? null;
      const identityComplete = typeof state.player?.native_ref === "string"
        && [...rawHand, ...rawEnemies, ...rawPotions].every((item) =>
          typeof item?.native_ref === "string" && item.native_ref.length > 0);
      const unsupportedCardTarget = rawHand.some((card) =>
        card.can_play === true && !supportsManagedCardTargetType(card.target_type));
      const unsupportedPotionTarget = rawPotions.some((potion) =>
        potion.binding_supported !== true || !supportsManagedPotionTargetType(potion.target_type)
        || (potion.target_type === "AnyPlayer"
          && (typeof potion.can_use !== "boolean"
            || !Array.isArray(potion.valid_target_refs)
            || potion.valid_target_refs.length > 1
            || potion.valid_target_refs.some((nativeRef) => nativeRef !== state.player?.native_ref)
            || (potion.can_use === true && potion.valid_target_refs.length !== 1))));
      const playWindowOpen = state.is_play_phase === true;
      const semanticFactsComplete = state.combat_hud_complete === true && canonicalHudComplete(state)
        && typeof state.encounter_type === "string"
        && typeof state.turn_owner === "string"
        && typeof state.is_play_phase === "boolean"
        && Number.isSafeInteger(state.exhaust_pile_count)
        && Number.isSafeInteger(state.orb_slots)
        && Array.isArray(state.orbs)
        && Array.isArray(state.companions)
        && Array.isArray(state.player_statuses)
        && rawEnemies.every((enemy) => typeof enemy.id === "string"
          && (enemy.combat_id === null || Number.isSafeInteger(enemy.combat_id))
          && Array.isArray(enemy.statuses)
          && (enemy.intents ?? []).every((intent) =>
            typeof intent.label === "string"
            && typeof intent.title === "string"
            && typeof intent.description === "string"));

      const enemyEntries = rawEnemies.map((enemy, index) => {
        const properties = {
          entity_id: ctx.entityId("enemy", enemy.native_ref),
          combat_id: enemy.combat_id,
          definition_id: definitionId(enemy.id),
          name: enemy.name ?? null,
          ...visibleHealth(enemy),
          statuses: (enemy.statuses ?? []).map(visibleStatus),
          intents: (enemy.intents ?? []).map(visibleIntent),
          ...(histories?.get(enemy.native_ref)?.length ? { intent_history: histories.get(enemy.native_ref) } : {})
        };
        return {
          raw: enemy,
          referent: ctx.referent({
            role: "enemy",
            label: enemy.name ?? `Enemy ${index + 1}`,
            id: properties.entity_id,
            occurrence: index,
            properties
          })
        };
      });
      const enemyReferentByNative = new Map(enemyEntries.map((entry) => [
        entry.raw.native_ref,
        entry.referent
      ]));
      const handEntries = rawHand.map((card, index) => {
        const entityId = ctx.entityId("card", card.native_ref);
        // Wave 2B: the native's public per-target preview (omitted when it sent none).
        const visibleCard = withPreviewByTarget(visibleCardBase(card, entityId), card,
          (nativeRef) => enemyReferentByNative.get(nativeRef)?.referent_id ?? null);
        const playable = card.can_play === true;
        const validTargets = (card.valid_target_refs ?? [])
          .map((nativeRef) => enemyReferentByNative.get(nativeRef)?.referent_id)
          .filter(Boolean);
        const option = {
          entity_id: entityId,
          name: card.name ?? null,
          target_entity_ids: validTargets
        };
        return {
          raw: card,
          card: visibleCard,
          option,
          referent: ctx.referent({
            role: playable ? "playable_card" : "hand",
            label: card.name ?? `Card ${index + 1}`,
            id: entityId,
            occurrence: index,
            selected: playable ? null : visibleCard.is_selected,
            properties: playable ? option : visibleCard
          })
        };
      });

      for (const { raw: card, referent } of handEntries.filter(({ raw: item }) =>
        item.can_play === true)) {
        if (card.target_type === "AnyEnemy") {
          const validTargets = new Set(card.valid_target_refs ?? []);
          for (const { raw: enemy, referent: target } of enemyEntries.filter(({ raw: item }) =>
            (item.hp ?? 0) > 0)) {
            if (!validTargets.has(enemy.native_ref)) continue;
            ctx.action({
              verb: "play",
              subject: referent,
              arguments: [{ role: "target", referent: target }],
              label: `Play ${referent.label} -> ${target.label}`,
              raw: {
                cmd: "action",
                action: "play_card",
                args: { card_ref: card.native_ref, target_ref: enemy.native_ref }
              }
            });
          }
        } else if (supportsManagedCardTargetType(card.target_type)) {
          ctx.action({
            verb: "play",
            subject: referent,
            label: `Play ${referent.label}`,
            raw: { cmd: "action", action: "play_card", args: { card_ref: card.native_ref } }
          });
        }
      }

      ctx.action({
        verb: "end_turn",
        label: "End turn",
        raw: { cmd: "action", action: "end_turn", args: { player_ref: state.player?.native_ref } }
      });

      const playerEntityId = ctx.entityId("player", state.player?.native_ref);
      const playerContext = {
        player_entity_id: playerEntityId,
        block: state.player?.block,
        energy: state.energy,
        max_energy: state.max_energy,
        ...(state.stars == null ? {} : { stars: state.stars }),
        hand: handEntries.map((entry) => entry.card),
        draw_pile_count: state.draw_pile_count,
        discard_pile_count: state.discard_pile_count,
        exhaust_pile_count: state.exhaust_pile_count,
        statuses: (state.player_statuses ?? []).map(visibleStatus),
        companions: (state.companions ?? []).map((pet) => visibleCompanion(pet, ctx)),
        potion_states: (state.potion_states ?? []).map((potion) => ({
          entity_id: ctx.entityId("potion", potion.native_ref),
          target_type: potion.target_type,
          can_use: potion.can_use,
          automatic: potion.automatic
        })),
        orbs: (state.orbs ?? []).map((orb) => visibleOrb(orb, ctx)),
        orb_slots: state.orb_slots
      };
      const playerReferent = ctx.referent({
        role: "player",
        label: null,
        id: playerEntityId,
        properties: playerContext,
        includeEntityId: false
      });
      const targetEntriesForPotion = (potion) => potion.target_type === "AnyPlayer"
        ? [{ raw: state.player, referent: playerReferent }]
        : enemyEntries;
      const targetRefsForPotion = (potion) => potion.target_type === "AnyPlayer"
        ? (Array.isArray(potion.valid_target_refs) ? potion.valid_target_refs : [])
        : (potion.valid_target_refs ?? []);
      const targetIdsForPotion = (potion) => {
        const byNative = new Map(targetEntriesForPotion(potion).map((entry) => [
          entry.raw.native_ref, entry.referent.referent_id
        ]));
        return targetRefsForPotion(potion)
          .map((nativeRef) => byNative.get(nativeRef)).filter(Boolean);
      };

      for (const [index, potion] of rawPotions.entries()) {
        const targetIds = targetIdsForPotion(potion);
        const visiblePotion = {
          entity_id: ctx.entityId("potion", potion.native_ref),
          name: potion.name ?? null,
          target_entity_ids: targetIds
        };
        const potionReferent = ctx.referent({
          role: "usable_potion",
          label: potion.name ?? `Potion ${index + 1}`,
          id: visiblePotion.entity_id,
          occurrence: index,
          properties: visiblePotion
        });
        if (potion.can_use === true && potion.binding_supported === true) {
          if (potion.target_type === "AnyEnemy" || potion.target_type === "AnyPlayer") {
            const validTargets = new Set(targetRefsForPotion(potion));
            for (const { raw: candidate, referent: target } of targetEntriesForPotion(potion)) {
              if (!validTargets.has(candidate.native_ref)) continue;
              ctx.action({
                verb: "use",
                subject: potionReferent,
                arguments: [{ role: "target", referent: target }],
                label: target.label ? `Use ${potionReferent.label} -> ${target.label}` : `Use ${potionReferent.label}`,
                raw: {
                  cmd: "action",
                  action: "use_potion",
                  args: {
                    potion_slot: potion.slot,
                    potion_ref: potion.native_ref,
                    target_ref: candidate.native_ref
                  }
                }
              });
            }
          } else if (supportsManagedPotionTargetType(potion.target_type)) {
            ctx.action({
              verb: "use",
              subject: potionReferent,
              label: `Use ${potionReferent.label}`,
              raw: {
                cmd: "action",
                action: "use_potion",
                args: { potion_slot: potion.slot, potion_ref: potion.native_ref }
              }
            });
          }
        }
        if (potion.can_discard === true) {
          ctx.action({
            verb: "activate",
            subject: potionReferent,
            label: `Discard ${potionReferent.label}`,
            raw: {
              cmd: "action",
              action: "discard_potion",
              args: { potion_slot: potion.slot, potion_ref: potion.native_ref }
            }
          });
        }
      }

      const complete = identityComplete
        && semanticFactsComplete
        && !unsupportedCardTarget
        && !unsupportedPotionTarget;
      const actionComplete = identityComplete
        && !unsupportedCardTarget
        && !unsupportedPotionTarget;
      if (!playWindowOpen) {
        ctx.actions.length = 0;
        ctx.bindings.clear();
      }
      return {
        kind: "combat_turn",
        stage: playWindowOpen ? "ready" : "settling",
        prompt: null,
        surface: {
          kind: "combat_turn",
          can_end_turn: playWindowOpen,
          playable_cards: playWindowOpen
            ? handEntries.filter((entry) => entry.raw.can_play === true)
              .map((entry) => entry.option)
            : [],
          usable_potions: playWindowOpen
            ? rawPotions.filter((potion) => potion.can_use === true)
            .map((potion) => ({
              entity_id: ctx.entityId("potion", potion.native_ref),
              name: potion.name ?? null,
              target_entity_ids: targetIdsForPotion(potion)
            }))
            : [],
          discardable_potions: playWindowOpen ? rawPotions.filter(potion => potion.can_discard === true)
            .map(potion => ({
              entity_id: ctx.entityId("potion", potion.native_ref),
              definition_id: definitionId(potion.id ?? potion.name),
              name: potion.name ?? null,
              description: potion.description ?? null,
              slot: potion.slot,
              target_type: potion.target_type ?? "Unknown",
              can_use: false,
              automatic: potion.usage === "Automatic"
            })) : []
        },
        context: {
          kind: "combat",
          encounter_type: state.encounter_type,
          round: state.round,
          ...(Number.isSafeInteger(state.turn_number) ? { turn_number: state.turn_number } : {}),
          ...combatTurnCounters(state),
          turn_owner: state.turn_owner,
          is_play_phase: state.is_play_phase,
          player: playerContext,
          enemies: enemyEntries.map(({ referent }) => referent.properties),
        },
        actionComplete,
        complete,
        missing: [
          ...(identityComplete ? [] : ["native_combat_operand_identity"]),
          ...(semanticFactsComplete ? [] : ["complete_visible_combat_context",
            ...(typeof state.combat_hud_gap === "string" ? [`combat_hud_gap:${state.combat_hud_gap}`] : [])]),
          ...(unsupportedCardTarget ? ["native_unsupported_card_target_type"] : []),
          ...(unsupportedPotionTarget ? ["native_unsupported_potion_target_type_or_binding"] : [])
        ],
        visibleInformation: "contract_complete_for_immediate_combat_turn_including_visible_companions; pile contents available through a separate read-only Player Environment Read",
        interactionDiscovery: "derived_from_same_validator_as_execution",
        hiddenByPolicy: [
          "hidden_rng",
          "draw_pile_true_order",
          "future_enemy_moves",
          "future_rewards",
          "future_events"
        ]
      };
    }
    case "game_over":
      return gameOverSurface(state, ctx);
    case "shop_room": {
      const catalog = canonicalShopSurface(state, ctx, false);
      const owner = state.presentation_owner;
      const exact = plainObject(owner) && owner.kind === "managed_merchant_presentation" && owner.stage === "room"
        && typeof state.room_ref === "string" && state.room_ref.length > 0
        && typeof state.inventory_ref === "string" && state.inventory_ref.length > 0
        && state.shop_ref === state.room_ref
        && typeof owner.player_ref === "string" && owner.player_ref.length > 0
        && owner.room_ref === state.room_ref && owner.inventory_ref === state.inventory_ref
        && owner.player_ref === state.player?.native_ref
        && typeof state.can_open_inventory === "boolean" && typeof state.can_proceed === "boolean";
      if (exact && state.can_open_inventory) ctx.action({
        verb: "open", label: "Open shop inventory", raw: { cmd: "action", action: "open_shop_inventory",
          args: { room_ref: state.room_ref, inventory_ref: state.inventory_ref } }
      });
      if (exact && state.can_proceed) ctx.action({
        verb: "activate", label: "Leave shop and open map", raw: { cmd: "action", action: "leave_shop",
          args: { room_ref: state.room_ref } }
      });
      return { kind: "shop_room", stage: "ready", prompt: null,
        surface: { kind: "shop_room", shop_session_entity_id: ctx.entityId("shop_session", state.shop_ref),
          can_open_inventory: state.can_open_inventory, can_proceed: state.can_proceed },
        context: { kind: "shop" }, complete: exact && catalog.complete,
        visibleInformation: "contract_complete_for_visible_normal_merchant_room_controls",
        interactionDiscovery: "derived_from_exact_merchant_presentation_owner",
        missing: [...catalog.missing, ...(exact ? [] : ["exact_current_merchant_presentation_owner"])] };
    }
    case "shop": return canonicalShopSurface(state, ctx);
    default:
      return {
        kind: String(state.decision ?? "unknown"),
        stage: "unknown",
        prompt: state.message ?? null,
        surface: { kind: String(state.decision ?? "unknown"), stage: "unknown" },
        context: commonContext,
        complete: false,
        missing: ["unsupported_managed_decision"]
      };
  }
}

function capabilities(actions, referents) {
  const roles = new Map(referents.map((item) => [item.referent_id, item.role]));
  const values = new Map();
  for (const action of actions) {
    const value = {
      verb: action.verb,
      ...(action.subject_referent_id == null ? {} : { subject_role: roles.get(action.subject_referent_id) }),
      arguments: action.arguments.map((argument) => ({ role: argument.role, required: true })),
      availability_basis: "current_native_interaction"
    };
    values.set(JSON.stringify(value), value);
  }
  return [...values.values()];
}

function runDeckRead(snapshotId, state, makeId, entityId) {
  if (!Array.isArray(state.player?.deck)) return null;
  const nativeIdentityComplete = state.player.deck.every((card) =>
    typeof card?.native_ref === "string" && card.native_ref.length > 0);
  const renderedTextComplete = state.player.deck.every((card) =>
    typeof card?.description === "string"
    && card.description.length > 0
    && !/\{[^{}]+\}/u.test(card.description));
  const cardDetailsComplete = state.player.deck.every((card) =>
    typeof card?.name === "string"
    && card.name.length > 0
    && typeof card?.rarity === "string"
    && card.rarity !== "Unknown");
  const complete = nativeIdentityComplete && renderedTextComplete && cardDetailsComplete;
  const missing = [
    ...(nativeIdentityComplete ? [] : ["native_card_entity_identity"]),
    ...(renderedTextComplete ? [] : ["fully_rendered_localized_dynamic_text"]),
    ...(cardDetailsComplete ? [] : ["visible_card_details"])
  ];
  return {
    descriptor: {
      read_id: makeId("read", snapshotId, "run_deck"),
      kind: "run_deck",
      target_referent_id: null,
      content_schema: "sts2.player-environment/read/run_deck-1",
      visibility_basis: "player_openable_run_deck_view",
      snapshot_bound: true,
      ordering_semantics: "unordered_multiset",
      hidden_by_policy: []
    },
    content: {
      kind: "run_deck",
      card_count: state.player.deck.length,
      cards: state.player.deck.map((card) => {
        const cardEntityId = entityId("card", card.native_ref);
        // The Reference deck DTO contains no combat legality or inline hover
        // extensions. Rich hover facts are separate same-snapshot Reads below.
        return memoized("run_deck_card", card, String(cardEntityId), () => {
          const { target_type: _targetType, can_play: _canPlay,
            keywords: _keywords, card_previews: _previews, ...visible } = visibleCombatCard(card, cardEntityId);
          return visible;
        });
      })
    },
    completeness: {
      status: complete ? "complete" : "partial",
      visible_information: complete
        ? "complete_for_player_openable_run_deck_view"
        : "managed_candidate_run_deck_projection_incomplete",
      interaction_discovery: "read_only",
      missing,
      hidden_by_policy: []
    }
  };
}

function publicCardDetailRead(ctx, visible, details, missing, displayContext, ownerId = null, parentReadId = null) {
  const gaps = [...missing];
  if (!plainObject(details)) gaps.push("current_native_public_card_details_not_captured");
  else for (const field of ["keywords", "card_previews"])
    if (!Array.isArray(details[field])) gaps.push(`current_native_public_card_${field}_not_captured`);
  if (plainObject(details) && Object.hasOwn(details, "upgrade_preview")
      && !completePublicUpgradePreview(details.upgrade_preview))
    gaps.push("current_native_public_card_upgrade_preview_not_captured");
  return {
    descriptor: {
      read_id: ctx.id("read", ctx.snapshotId, "surface_card", displayContext, parentReadId, ownerId, visible.entity_id),
      kind: "surface_card", target_referent_id: visible.entity_id,
      content_schema: "sts2.player-environment/read/surface_card-1",
      visibility_basis: "normal_player_visible_surface_card", snapshot_bound: true,
      ordering_semantics: "single_entity", hidden_by_policy: []
    },
    content: { ...visible,
      ...(plainObject(visible.existing_enchantment) && Object.hasOwn(visible.existing_enchantment, "visibility_basis")
        ? { existing_enchantment: Object.fromEntries(Object.entries(visible.existing_enchantment)
          .map(([key, value]) => [key === "visibility_basis" ? "observation_source" : key, value])) } : {}),
      public_details_revision: plainObject(details) && Object.hasOwn(details, "upgrade_preview") ? "2" : "1", display_context: displayContext,
      parent_read_id: parentReadId, display_owner_entity_id: ownerId,
      ...(Array.isArray(details?.keywords) ? { keywords: cloneOrShare(details.keywords) } : {}),
      ...(Array.isArray(details?.card_previews) ? { card_previews: cloneOrShare(details.card_previews) } : {}),
      ...(details?.upgrade_preview !== undefined ? { upgrade_preview: cloneOrShare(details.upgrade_preview) } : {}) },
    completeness: { status: gaps.length === 0 ? "complete" : "partial",
      visible_information: "complete_current_player_visible_card_detail", interaction_discovery: "read_only",
      missing: [...new Set(gaps)], hidden_by_policy: [] }
  };
}

function rewardCardBase(raw, entityId) {
  // Match the native VisibleCard DTO; hover facts remain in their complete
  // same-instance surface_card Read rather than a second inline representation.
  return Object.fromEntries(Object.entries(visibleCardBase(raw, entityId))
    .filter(([, value]) => value !== null));
}

// The populated outer reward and its opened child expose the same captured
// native card instance and hover facts; Reference publishes both as reward_candidate.
function rewardCandidateDetailRead(ctx, raw, entityId, ownerId) {
  const { keywords, card_previews: cardPreviews, ...base } = visibleCombatCard(raw, entityId);
  if (!ctx.hasReferent(entityId))
    ctx.referent({ role: "card", id: entityId, label: base.name, properties: base });
  const missing = Array.isArray(raw.render_missing) ? [...raw.render_missing] : [];
  if (raw.render_complete !== true && missing.length === 0)
    missing.push("current_native_reward_card_render_incomplete");
  return publicCardDetailRead(ctx,
    Object.fromEntries(Object.entries(base).filter(([, value]) => value !== null)),
    raw.public_details, missing, "reward_candidate", ownerId);
}

function deckCardDetailReads(ctx, state, deckRead) {
  if (deckRead === null) return [];
  return state.player.deck.map((card, index) => {
    const visible = deckRead.content.cards[index];
    if (!ctx.hasReferent(visible.entity_id))
      ctx.referent({ role: "card", id: visible.entity_id, label: visible.name, properties: visible });
    const details = card.public_details;
    const missing = Array.isArray(card.public_details_missing) ? [...card.public_details_missing] : [];
    if (!plainObject(details)) missing.push("current_native_public_card_details_not_captured");
    else for (const field of ["keywords", "card_previews"])
      if (!Array.isArray(details[field])) missing.push(`current_native_public_card_${field}_not_captured`);
    if (plainObject(details) && Object.hasOwn(details, "upgrade_preview")
        && !completePublicUpgradePreview(details.upgrade_preview))
      missing.push("current_native_public_card_upgrade_preview_not_captured");
    if (card.public_details_complete !== true && missing.length === 0)
      missing.push("current_native_public_card_detail_incomplete");
    return {
      descriptor: {
        read_id: ctx.id("read", ctx.snapshotId, "surface_card", "deck", visible.entity_id),
        kind: "surface_card",
        target_referent_id: visible.entity_id,
        content_schema: "sts2.player-environment/read/surface_card-1",
        visibility_basis: "normal_player_visible_surface_card",
        snapshot_bound: true,
        ordering_semantics: "single_entity",
        hidden_by_policy: []
      },
      content: {
        ...visible,
        public_details_revision: plainObject(details) && Object.hasOwn(details, "upgrade_preview") ? "2" : "1",
        display_context: "deck",
        parent_read_id: deckRead.descriptor.read_id,
        display_owner_entity_id: null,
        ...(Array.isArray(details?.keywords) ? { keywords: cloneOrShare(details.keywords) } : {}),
        ...(Array.isArray(details?.card_previews) ? { card_previews: cloneOrShare(details.card_previews) } : {}),
      ...(details?.upgrade_preview !== undefined ? { upgrade_preview: cloneOrShare(details.upgrade_preview) } : {})
      },
      completeness: {
        status: missing.length === 0 ? "complete" : "partial",
        visible_information: "complete_current_player_visible_card_detail",
        interaction_discovery: "read_only",
        missing: [...new Set(missing)],
        hidden_by_policy: []
      }
    };
  });
}

/** Wave 2B: with compact sharing a frozen pile card object repeats across steps; its rendered
 * pile view and draw sort text are kept by raw identity. Only a frozen raw card is cached, so a
 * mutable legacy state never reads a stale view. */
const pileCardViews = new WeakMap();
function pileCardView(raw, withSort) {
  if (!Object.isFrozen(raw)) return null;
  let view = pileCardViews.get(raw);
  if (view === undefined) { view = { base: visibleCardBase(raw, null), sort: undefined }; pileCardViews.set(raw, view); }
  if (withSort && view.sort === undefined) view.sort = JSON.stringify(canonicalValue(visibleCombatCard(raw, null)));
  return view;
}

function combatPilesRead(ctx, state) {
  if (!Array.isArray(state.combat_piles)) return null;
  const { snapshotId, id: makeId } = ctx;
  const nativeIdentityComplete = state.combat_piles.every(zone => Array.isArray(zone.cards)
    && zone.cards.every(card => typeof card.native_ref === "string" && card.native_ref.length > 0)
    && new Set(zone.cards.map(card => card.native_ref)).size === zone.cards.length);
  const parentReadId = makeId("read", snapshotId, "combat_piles");
  return {
    descriptor: {
      read_id: parentReadId,
      kind: "combat_piles",
      target_referent_id: null,
      content_schema: "sts2.player-environment/read/combat_piles-1",
      visibility_basis: "player_openable_draw_discard_exhaust_pile_views",
      snapshot_bound: true,
      ordering_semantics: "per_zone",
      hidden_by_policy: ["draw_pile_true_order"]
    },
    content: {
      kind: "combat_piles",
      zones: state.combat_piles.map((zone) => {
        // Project the complete allowed card facts BEFORE ordering/aliasing.
        // A stable tie between equal visible values carries no hidden identity:
        // equal occurrences receive separate public slots, without deduplication.
        // The canonical sort text is computed once per card (same order as comparing it per pair).
        const cards = (zone.cards ?? []).map((raw) => {
          const cached = pileCardView(raw, zone.pile === "draw");
          return { raw, visible: cached?.base ?? visibleCardBase(raw, null),
            sort: zone.pile === "draw" ? cached?.sort ?? JSON.stringify(canonicalValue(visibleCombatCard(raw, null))) : null };
        });
        if (zone.pile === "draw") {
          cards.sort((left, right) => left.sort < right.sort ? -1 : left.sort > right.sort ? 1 : 0);
        }
        // Allocate from normalized public order, then use only those public
        // aliases to break ties. A previously visible original keeps its identity
        // across hand, selector and pile views without revealing a draw ordinal.
        for (const card of cards) card.entityId = ctx.entityId("card", card.raw.native_ref);
        if (zone.pile === "draw") cards.sort((left, right) =>
          left.sort < right.sort ? -1 : left.sort > right.sort ? 1 : left.entityId.localeCompare(right.entityId));
        return {
          zone: zone.pile,
          card_count: cards.length,
          ordering_semantics: zone.pile === "draw" ? "unordered_multiset" : "native_visible_order",
          cards: cards.map(({ raw, visible }, index) => {
            const { target_type: _target, can_play: _canPlay, ...base } = visible;
            const card = { ...base, entity_id: cards[index].entityId };
            if (!ctx.hasReferent(card.entity_id))
              ctx.referent({ role: "card", id: card.entity_id, label: card.name, properties: card });
            ctx.detailReads.push(publicCardDetailRead(ctx, card, raw.public_details,
              Array.isArray(raw.public_details_missing) ? raw.public_details_missing : [], zone.pile, null, parentReadId));
            return card;
          })
        };
      })
    },
    completeness: {
      status: nativeIdentityComplete ? "complete" : "partial",
      visible_information: "complete_for_player_visible_combat_pile_contents_without_draw_order",
      interaction_discovery: "read_only",
      missing: nativeIdentityComplete ? [] : ["exact_native_combat_pile_card_identity"],
      hidden_by_policy: ["draw_pile_true_order"]
    }
  };
}

function handCardDetailReads(ctx, state) {
  const hand = state.decision === "combat_play" ? state.hand : state.combat_context?.hand;
  const playerRef = state.decision === "combat_play" ? state.player?.native_ref : state.combat_context?.player_ref;
  if (!Array.isArray(hand)) return [];
  const owner = ctx.entityId("player", playerRef);
  return hand.map(raw => {
    const card = withPreviewByTarget(visibleCardBase(raw, ctx.entityId("card", raw.native_ref)), raw,
      (nativeRef) => ctx.existingEntityId("enemy", nativeRef));
    if (!ctx.hasReferent(card.entity_id))
      ctx.referent({ role: "card", id: card.entity_id, label: card.name, properties: card });
    return publicCardDetailRead(ctx, Object.fromEntries(Object.entries(card).filter(([, value]) => value !== null)),
      raw.public_details, Array.isArray(raw.public_details_missing) ? raw.public_details_missing : [], "hand", owner);
  });
}

// The E5 memo of the projection now running (projection is synchronous), else null.
let activeMemo = null;

export function projectManagedCandidateDecision(options) {
  const memo = options.memo ?? null;
  if (memo !== null && !(memo instanceof ProjectionMemo)) throw new TypeError("memo must be a ProjectionMemo or null.");
  if (activeMemo !== null) throw new Error("managed projection is not reentrant");
  activeMemo = memo;
  try {
    return projectDecision(options);
  } finally {
    activeMemo = null;
  }
}

function projectDecision({
  state,
  runtimeInstanceId,
  environmentFingerprint,
  sequence,
  identityMode = "crypto",
  validateSdk = true,
  publicEntityAliases = new Map(),
  intentHistory = null
}) {
  if (!plainObject(state) || state.type !== "decision") {
    throw new TypeError("Managed Player Environment projection requires a raw decision state.");
  }
  if (typeof runtimeInstanceId !== "string" || runtimeInstanceId.length === 0) {
    throw new TypeError("Managed Player Environment projection requires runtimeInstanceId.");
  }
  if (typeof environmentFingerprint !== "string" || environmentFingerprint.length === 0) {
    throw new TypeError("Managed Player Environment projection requires environmentFingerprint.");
  }
  if (!Number.isSafeInteger(sequence) || sequence < 1) {
    throw new TypeError("Managed Player Environment projection requires a positive sequence.");
  }
  if (intentHistory !== null && typeof intentHistory?.observeCombat !== "function") {
    throw new TypeError("intentHistory must be a PublicIntentHistory or null.");
  }

  const totalStarted = performance.now();
  let stageStarted = totalStarted;
  const ctx = createProjectionContext({ state, runtimeInstanceId, sequence, identityMode, publicEntityAliases });
  const contextMs = performance.now() - stageStarted;
  stageStarted = performance.now();
  const surface = currentSurface(state, ctx, intentHistory);
  // Same noncombat decision boundary as the Reference public-basis producer.
  // The native DTO already supplies exact belt refs and discard eligibility.
  if (["event_option", "event_dialogue", "map_navigation", "rest_site", "shop_room", "shop_inventory",
      "treasure_room", "reward_claim", "card_reward_selection"].includes(surface.kind) && !state.combat_context) {
    const potions = (state.player?.potions ?? []).filter(potion => potion?.can_discard === true);
    surface.surface.non_combat_discardable_potions = potions.map(potion => {
      const id = ctx.entityId("potion", potion.native_ref);
      const subject = ctx.referentById(id)
        ?? ctx.referent({ role: "potion", id, label: potion.name, properties: { entity_id: id, slot: potion.slot } });
      // Replace only the old reward-room discard carrier; retain all room actions.
      for (let i = ctx.actions.length - 1; i >= 0; i--) {
        const action = ctx.actions[i];
        if (action.subject_referent_id === id && ctx.bindings.get(action.bound_action_id)?.raw_request.action === "discard_potion") {
          ctx.bindings.delete(action.bound_action_id); ctx.actions.splice(i, 1);
        }
      }
      ctx.action({ verb: "activate", subject, label: `Discard ${potion.name}`,
        raw: { cmd: "action", action: "discard_potion", args: { potion_slot: potion.slot, potion_ref: potion.native_ref } } });
      return { entity_id: id, slot: potion.slot };
    });
  }
  const surfaceMs = performance.now() - stageStarted;
  stageStarted = performance.now();
  const persistent = buildPersistentVisibleState(state, ctx.entityId);
  const persistentMs = performance.now() - stageStarted;
  const terminal = state.decision === "game_over";
  const actionProjectionComplete = (surface.actionComplete ?? surface.complete) === true
    && ctx.actions.length <= ACTION_LIMIT;
  if (!actionProjectionComplete) {
    ctx.actions.length = 0;
    ctx.bindings.clear();
  }
  stageStarted = performance.now();
  const deckRead = runDeckRead(ctx.snapshotId, state, ctx.id, ctx.entityId);
  const reads = [
    deckRead,
    mapRead(ctx.snapshotId, state, ctx.id, ctx.entityId),
    combatPilesRead(ctx, state),
    ...ctx.catalogReads,
    ...deckCardDetailReads(ctx, state, deckRead),
    ...handCardDetailReads(ctx, state),
    ...ctx.detailReads
  ]
    .filter(Boolean);
  const readsMs = performance.now() - stageStarted;
  stageStarted = performance.now();
  const missing = [...new Set([
    ...persistent.missing,
    ...(surface.missing ?? [])
  ])];
  const contractComplete = persistent.complete
    && surface.complete === true
    && missing.length === 0
    && typeof surface.visibleInformation === "string"
    && typeof surface.interactionDiscovery === "string";
  const snapshot = {
    protocol_version: SUPPORTED_PLAYER_ENVIRONMENT_PROTOCOL,
    schema: "sts2.player-environment/snapshot-1",
    snapshot_id: ctx.snapshotId,
    sequence,
    observed_at: new Date().toISOString(),
    status: surface.kind === "combat_turn" && surface.stage === "settling" && contractComplete
      ? "settling" : actionProjectionComplete && ctx.actions.length > 0
      ? "interactive"
      : terminal && contractComplete ? "observed" : "visible_unsupported",
    persistent: persistent.content,
    interaction: {
      interaction_id: ctx.interactionId,
      kind: surface.kind,
      stage: surface.stage,
      prompt: surface.prompt,
      content_schema: `sts2.player-environment/surface/${surface.kind.replace(/[^a-z0-9_]+/giu, "_").toLowerCase()}-1`,
      content: { surface: surface.surface, context: surface.context },
      capabilities: actionProjectionComplete ? capabilities(ctx.actions, ctx.referents) : []
    },
    referents: ctx.referents,
    bound_actions: {
      schema: "sts2.player-environment/bound-actions-1",
      status: actionProjectionComplete ? "complete" : "unavailable",
      materialized_count: actionProjectionComplete ? ctx.actions.length : 0,
      total_count: actionProjectionComplete ? ctx.actions.length : (surface.totalCount ?? 0),
      limit: ACTION_LIMIT,
      ordering_semantics: "candidate_id_then_operand_name_then_referent_id",
      actions: actionProjectionComplete ? ctx.actions : []
    },
    reads: reads.map((read) => read.descriptor),
    completeness: {
      status: contractComplete ? "complete" : "partial",
      visible_information: contractComplete
        ? surface.visibleInformation
        : "managed_candidate_projection_is_not_yet_cross_host_qualified",
      interaction_discovery: contractComplete
        ? surface.interactionDiscovery
        : "derived_from_exact_build_managed_decision_state",
      missing,
      hidden_by_policy: surface.hiddenByPolicy ?? ["hidden_rng", "future_rewards", "future_events"]
    },
    session: { runtime_instance_id: runtimeInstanceId, environment_fingerprint: environmentFingerprint },
    information_policy: INFORMATION_POLICY
  };
  const assemblyMs = performance.now() - stageStarted;
  stageStarted = performance.now();
  if (validateSdk) decodePlayerSnapshot(snapshot);
  const validationMs = performance.now() - stageStarted;
  return Object.freeze({
    snapshot,
    bindings: ctx.bindings,
    captureSettledRelicCounters: () => managedSettledRelicCounterWitness(state, ctx, snapshot, reads),
    get raw_state_sha256() { return ctx.rawStateSha; },
    reads: new Map(reads.map((read) => [read.descriptor.read_id, read])),
    performance: Object.freeze({
      context_ms: contextMs,
      surface_ms: surfaceMs,
      persistent_ms: persistentMs,
      reads_ms: readsMs,
      assembly_ms: assemblyMs,
      validation_ms: validationMs,
      total_ms: performance.now() - totalStarted
    })
  });
}

function unknownAction(boundActionId) {
  return { bound_action_id: boundActionId, verb: "activate", subject_referent_id: null, arguments: [] };
}

function receipt({ requestId, delivery, action, reasonCode, detail, retry, successor, validateSdk = true }) {
  const value = {
    protocol_version: SUPPORTED_PLAYER_ENVIRONMENT_PROTOCOL,
    schema: "sts2.player-environment/receipt-1",
    request_id: requestId,
    delivery,
    action: {
      bound_action_id: action.bound_action_id,
      verb: action.verb,
      subject_referent_id: action.subject_referent_id ?? null,
      arguments: action.arguments ?? []
    },
    reason_code: reasonCode,
    detail,
    retry,
    successor
  };
  if (validateSdk) decodePlayerReceipt(value);
  return value;
}

/** fast_chain only: null keeps today's full native output byte for byte. */
function validateCompactOutput(value) {
  if (value == null) return null;
  if (!plainObject(value)) throw new TypeError("compactOutput must be an object or null.");
  const reconcileInterval = value.reconcileInterval ?? DEFAULT_RECONCILE_INTERVAL;
  const sampleRate = value.sampleRate ?? DEFAULT_SAMPLE_RATE;
  if (!Number.isSafeInteger(reconcileInterval) || reconcileInterval < 1 || reconcileInterval > 1024)
    throw new TypeError("compactOutput.reconcileInterval must be an integer in 1..1024.");
  if (typeof sampleRate !== "number" || !(sampleRate >= 0 && sampleRate <= 1))
    throw new TypeError("compactOutput.sampleRate must be in [0, 1].");
  // Design C: unchanged subtrees stay the same frozen object between steps.
  const shareUnchanged = value.shareUnchanged ?? false;
  if (typeof shareUnchanged !== "boolean") throw new TypeError("compactOutput.shareUnchanged must be a boolean.");
  // Wave 2B: unchanged inline piles keep the previous frozen subtree. Kept out of the getter unless
  // named, so a compactOutput built before this option keeps exactly its old shape.
  const reusePiles = value.reusePiles;
  if (reusePiles !== undefined && typeof reusePiles !== "boolean") throw new TypeError("compactOutput.reusePiles must be a boolean.");
  return Object.freeze({ reconcileInterval, sampleRate, shareUnchanged, ...(reusePiles === undefined ? {} : { reusePiles }) });
}

function validateManagedAscension(ascension) {
  if (!Number.isSafeInteger(ascension) || ascension < 0 || ascension > 10)
    throw new Error("managed_ascension_invalid");
}

function managedSettledRelicCounterWitness(state, ctx, snapshot, reads) {
  const supported = new Set(["KUSARIGAMA", "LASTING_CANDY"]);
  const carriers = new Map(), native = new Map(), missing = [];
  const visit = (value, accept) => {
    if (Array.isArray(value)) { for (const item of value) visit(item, accept); return; }
    if (!plainObject(value)) return;
    accept(value);
    for (const child of Object.values(value)) visit(child, accept);
  };
  const publicCarrier = item => {
    if (!supported.has(item.definition_id) || item.counter == null) return;
    if (typeof item.entity_id !== "string" || !Number.isSafeInteger(item.counter)) {
      missing.push("invalid_public_relic_carrier"); return;
    }
    const previous = carriers.get(item.entity_id);
    if (previous && (previous.definition_id !== item.definition_id || previous.counter !== item.counter))
      missing.push(`inconsistent_public_relic_carrier:${item.entity_id}`);
    carriers.set(item.entity_id, { definition_id: item.definition_id, counter: item.counter });
  };
  visit(snapshot, publicCarrier);
  for (const read of reads) visit(read.content, publicCarrier);
  visit(state, item => {
    if (!supported.has(item.id) || typeof item.native_ref !== "string") return;
    // This lookup never creates an alias for a hidden/unpresented native object.
    const id = ctx.existingEntityId("relic", item.native_ref);
    if (!carriers.has(id)) return;
    const value = item.settled_relic_counter;
    if (!plainObject(value)) { missing.push(`native_logical_value_unavailable:${id}`); return; }
    const previous = native.get(id);
    if (previous && digest(previous) !== digest(value)) missing.push(`inconsistent_native_logical_value:${id}`);
    native.set(id, value);
  });
  const facts = [];
  for (const [id, original] of [...carriers].sort(([a], [b]) => a.localeCompare(b))) {
    const value = native.get(id);
    if (!value || !Array.isArray(value.missing) || value.missing.length
        || value.definition_id !== original.definition_id || value.display_counter !== original.counter
        || !Number.isSafeInteger(value.logical_counter)) {
      missing.push(`native_logical_value_unavailable:${id}`); continue;
    }
    facts.push({ entity_id: id, definition_id: value.definition_id, display_counter: value.display_counter,
      logical_counter: value.logical_counter, rule_id: value.rule_id });
  }
  return { schema: "sts2.player-environment/settled-relic-counters-1", source_snapshot_id: snapshot.snapshot_id,
    session: structuredClone(snapshot.session), game_mvid: state.player?.settled_relic_counter_game_mvid ?? "unavailable",
    source_kind: "native_same_capture", facts, missing: [...new Set(missing)] };
}

export class ManagedPlayerEnvironmentSession {
  #process;
  #runtimeInstanceId;
  #environmentFingerprint;
  #character;
  #language;
  #ascension;
  #sequence = 0;
  #projection = null;
  #ledger = new Map();
  #tainted = false;
  #taintReason = null;
  #identityMode;
  #validateSdk;
  #performance = new Map();
  #publicEntityAliases = new Map();
  #stateDigest = null;
  #stateValue = null;
  #compact = null;
  #compactConfigured = false;
  #compactInstance = null;
  #compactCheckAll = false;
  #compactInstances = new Set();
  #compactLineTap = null;
  #memo = null;
  /** Opt-in (publicIntentHistory): the rendered-public intent rings of the current combat. */
  #intentHistory = null;

  constructor({
    process,
    runtimeInstanceId,
    environmentFingerprint,
    character = "Ironclad",
    language = "en",
    ascension = 0,
    identityMode = "crypto",
    validateSdk = true,
    compactOutput = null,
    projectionMemo = null,
    publicIntentHistory = false
  }) {
    if (process == null || typeof process.request !== "function") {
      throw new TypeError("ManagedPlayerEnvironmentSession requires a JSON-line process.");
    }
    this.#process = process;
    this.#runtimeInstanceId = runtimeInstanceId;
    this.#environmentFingerprint = environmentFingerprint;
    this.#character = character;
    this.#language = language;
    validateManagedAscension(ascension);
    this.#ascension = ascension;
    this.#identityMode = identityMode;
    this.#validateSdk = validateSdk;
    this.#compact = validateCompactOutput(compactOutput);
    if (typeof publicIntentHistory !== "boolean") throw new TypeError("publicIntentHistory must be a boolean.");
    this.#intentHistory = publicIntentHistory ? new PublicIntentHistory() : null;
    const memo = validateProjectionMemo(projectionMemo, this.#compact);
    this.#memo = memo === null ? null : new ProjectionMemo(memo);
  }

  /** E5 projection memo counters (null when off). */
  get projectionMemo() {
    return this.#memo?.stats() ?? null;
  }

  /** The native episode instance of the current compact run (null on the old chain). */
  get episodeInstance() {
    return this.#compactInstance?.reconstructor.episodeInstance ?? null;
  }

  /** Evidence hook (fast_chain): called with the exact emitted line of every compact
   * frame, before it is checked, so a diverging frame reaches the originals too. */
  set compactLineTap(listener) {
    if (listener != null && typeof listener !== "function") throw new TypeError("compactLineTap must be a function or null");
    this.#compactLineTap = listener ?? null;
  }

  /** How the native says the current compact instance began (its first full frame's `start`); null on the old chain. */
  get episodeStart() {
    return this.#compactInstance?.reconstructor.start ?? null;
  }

  get compactOutput() {
    return this.#compact == null ? null : { ...this.#compact, configured: this.#compactConfigured };
  }

  get tainted() {
    return this.#tainted;
  }

  get taintReason() {
    return this.#taintReason;
  }

  performance() {
    return Object.fromEntries([...this.#performance.entries()].map(([name, value]) => [name, { ...value }]));
  }

  async processMetrics(timeoutMs = 10_000) {
    return this.#process.request({ cmd: "process_metrics" }, timeoutMs);
  }

  #record(name, milliseconds) {
    const value = this.#performance.get(name) ?? { count: 0, total_ms: 0, max_ms: 0 };
    value.count += 1;
    value.total_ms += milliseconds;
    value.max_ms = Math.max(value.max_ms, milliseconds);
    this.#performance.set(name, value);
  }

  #makeReceipt(options) {
    const started = performance.now();
    const value = receipt({ ...options, validateSdk: this.#validateSdk });
    this.#record("receipt", performance.now() - started);
    return value;
  }

  async mount({ seed, reset = false, initialProgress = null, timeoutMs = 10_000, compactCheckAll = false }) {
    if (typeof seed !== "string" || seed.length === 0) throw new TypeError("mount requires seed.");
    if (this.#tainted) throw new Error("A tainted Managed Player Environment session cannot mount another run.");
    const mountStarted = performance.now();
    initialProgress = validateInitialProgress(initialProgress);
    this.#compactCheckAll = compactCheckAll === true;
    try {
      const state = await this.#nativeState({
        cmd: reset ? "reset_run" : "start_run",
        character: this.#character,
        seed,
        lang: this.#language,
        ascension: this.#ascension,
        ...(initialProgress == null ? {} : { initial_progress: initialProgress })
      }, timeoutMs, { startsInstance: "new_run" });
      this.#record("mount_transport_and_native", performance.now() - mountStarted);
      this.#ledger.clear();
      this.#publicEntityAliases.clear();
      this.#memo?.reset();
      this.#intentHistory?.reset();
      const snapshot = await this.#setState(state, timeoutMs);
      // The run the native started must be at the requested level: the learner labels
      // and values the game with this session's ascension (never a default).
      const actualAscension = state?.context?.ascension;
      if (actualAscension !== this.#ascension)
        throw new Error(actualAscension == null ? "managed_ascension_unverified" : "managed_ascension_mismatch");
      if (initialProgress != null) {
        const identity = await this.#request({ cmd: "run_identity" }, timeoutMs);
        const proof = identity?.initial_progress;
        if (identity?.type !== "run_identity" || identity.active !== true
            || proof?.recipe !== initialProgress.recipe || proof.progress_sha256 !== initialProgress.progress_sha256
            || proof.run_unlock_state_matches !== true)
          throw new Error("managed_initial_progress_unverified");
      }
      return snapshot;
    } catch (cause) {
      if (cause instanceof CompactStateDivergence) this.#taintCompact();
      else if (cause instanceof ProjectionMemoDivergence) { /* tainted with its own reason by #setState */ }
      else if (initialProgress != null) {
        this.#tainted = true;
        this.#taintReason = "initial_progress_mount_failed_replace_process";
        this.#projection = null;
      }
      throw cause;
    }
  }

  async restoreMapSave({ path, timeoutMs = 10_000, compactCheckAll = false }) {
    if (this.#tainted) throw new Error("A tainted Managed Player Environment session cannot restore a run.");
    this.#compactCheckAll = compactCheckAll === true;
    this.#projection = null;
    this.#ledger.clear();
    this.#publicEntityAliases.clear();
    this.#memo?.reset();
    this.#intentHistory?.reset();
    try {
      const state = await this.#nativeState({ cmd: "load_save", path, lang: this.#language }, timeoutMs,
        { startsInstance: "from_save" });
      if (state?.type !== "decision" || state.decision !== "map_select") {
        throw new Error("managed_map_restore_not_map");
      }
      // A save of another level would be labelled at this session's ascension.
      if (state.context?.ascension !== this.#ascension)
        throw new Error(state.context?.ascension == null ? "managed_ascension_unverified" : "managed_ascension_mismatch");
      return await this.#setState(state, timeoutMs);
    } catch (cause) {
      if (cause instanceof CompactStateDivergence) { this.#taintCompact(); throw cause; }
      if (cause instanceof ProjectionMemoDivergence) throw cause;
      this.#tainted = true;
      this.#taintReason = "map_restore_failed";
      throw cause;
    }
  }

  async close({ force = false, timeoutMs = 5_000 } = {}) {
    return this.#process.stop({ request: force ? null : { cmd: "quit" }, timeoutMs, force });
  }

  observe() {
    if (this.#taintReason === "successor_projection_failed")
      throw new Error("managed_session_tainted_after_successor_projection_failure");
    if (this.#taintReason === "compact_state_divergence")
      throw new Error("managed_session_tainted_after_compact_state_divergence");
    if (this.#taintReason === "projection_memo_divergence")
      throw new Error("managed_session_tainted_after_projection_memo_divergence");
    if (this.#projection == null) throw new Error("No managed run is mounted.");
    return this.#projection.snapshot;
  }

  async refreshSettling({ timeoutMs = 10_000, refreshIncompleteCombat = false } = {}) {
    const snapshot = this.observe();
    const pendingCombat = refreshIncompleteCombat && snapshot.interaction.kind === "combat_turn"
      && (snapshot.interaction.stage === "settling"
        || snapshot.completeness.missing.includes("complete_visible_combat_context"));
    if (this.#tainted || snapshot.status !== "settling" && !pendingCombat) return snapshot;
    let state;
    try {
      state = await this.#nativeState({ cmd: "observe_decision" }, timeoutMs);
    } catch (cause) {
      if (cause instanceof CompactStateDivergence) this.#taintCompact();
      throw cause;
    }
    if (state?.type !== "decision") throw new Error("managed_observe_decision_failed");
    try {
      return await this.#setState(state, timeoutMs, true);
    } catch (cause) {
      if (cause instanceof CompactStateDivergence) this.#taintCompact();
      throw cause;
    }
  }

  settledRelicCounters(expectedSnapshotId) {
    const snapshot = this.observe();
    if (snapshot.snapshot_id !== expectedSnapshotId) throw new Error("stale_snapshot");
    return this.#projection.captureSettledRelicCounters();
  }

  read({ readId, expectedSnapshotId }) {
    const snapshot = this.observe();
    if (expectedSnapshotId !== snapshot.snapshot_id) {
      throw new Error("stale_snapshot");
    }
    const read = this.#projection.reads.get(readId);
    if (read == null) throw new Error("unknown_read");
    const value = {
      protocol_version: SUPPORTED_PLAYER_ENVIRONMENT_PROTOCOL,
      schema: "sts2.player-environment/read-1",
      read_id: readId,
      expected_snapshot_id: expectedSnapshotId,
      observed_snapshot_id: this.#projection.snapshot.snapshot_id,
      observed_at: new Date().toISOString(),
      kind: read.descriptor.kind,
      target_referent_id: read.descriptor.target_referent_id,
      visibility_basis: read.descriptor.visibility_basis,
      ordering_semantics: read.descriptor.ordering_semantics,
      content_schema: read.descriptor.content_schema,
      content: read.content,
      completeness: read.completeness,
      session: this.#projection.snapshot.session,
      information_policy: INFORMATION_POLICY
    };
    const validationStarted = performance.now();
    if (this.#validateSdk) decodePlayerRead(value);
    this.#record("read_validation", performance.now() - validationStarted);
    return value;
  }

  async submit({ requestId, expectedSnapshotId, boundActionId, timeoutMs = 10_000 }) {
    if (this.#projection == null) throw new Error("No managed run is mounted.");
    for (const [name, value] of Object.entries({ requestId, expectedSnapshotId, boundActionId })) {
      if (typeof value !== "string" || value.length === 0) throw new TypeError(`submit requires ${name}.`);
    }
    const requestKey = JSON.stringify({ expectedSnapshotId, boundActionId });
    const previous = this.#ledger.get(requestId);
    if (previous != null) {
      if (previous.requestKey === requestKey) return previous.receipt;
      return this.#makeReceipt({
        requestId,
        delivery: "not_delivered",
        action: unknownAction(boundActionId),
        reasonCode: "request_id_conflict",
        detail: "The request id was already used for different snapshot/action operands.",
        retry: { allowed: false, reason: "request_identity_is_immutable" },
        successor: this.#projection.snapshot
      });
    }
    if (this.#tainted) {
      const projectionFailed = this.#taintReason === "successor_projection_failed";
      const diverged = this.#taintReason === "compact_state_divergence";
      const memoDiverged = this.#taintReason === "projection_memo_divergence";
      const value = this.#makeReceipt({
        requestId,
        delivery: "not_delivered",
        action: unknownAction(boundActionId),
        reasonCode: diverged ? "runtime_tainted_after_compact_state_divergence"
          : memoDiverged ? "runtime_tainted_after_projection_memo_divergence" : projectionFailed
            ? "runtime_tainted_after_successor_projection_failure" : "runtime_tainted_after_unknown",
        detail: "Mutation authority is closed until the process is replaced.",
        retry: { allowed: false, reason: diverged ? "compact_state_divergence_requires_process_replacement"
          : memoDiverged ? "projection_memo_divergence_requires_process_replacement"
            : projectionFailed ? "successor_projection_failure_requires_process_replacement"
              : "unknown_delivery_requires_process_replacement" },
        successor: null
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    if (expectedSnapshotId !== this.#projection.snapshot.snapshot_id) {
      const value = this.#makeReceipt({
        requestId,
        delivery: "not_delivered",
        action: unknownAction(boundActionId),
        reasonCode: "stale_snapshot",
        detail: "The current snapshot no longer matches the request.",
        retry: { allowed: true, reason: "observe_current_snapshot_and_choose_again" },
        successor: this.#projection.snapshot
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    const binding = this.#projection.bindings.get(boundActionId);
    if (binding == null) {
      const value = this.#makeReceipt({
        requestId,
        delivery: "not_delivered",
        action: unknownAction(boundActionId),
        reasonCode: "unknown_bound_action",
        detail: "The action is not part of the complete current projection.",
        retry: { allowed: false, reason: "unadvertised_actions_are_not_authorized" },
        successor: this.#projection.snapshot
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    // The native answered, so the exact input was delivered; the state it would have
    // answered with cannot be trusted, so nothing is ever sent on it (fail closed).
    const diverged = (detail) => {
      this.#taintCompact();
      const value = this.#makeReceipt({
        requestId,
        delivery: "delivered",
        action: binding.action,
        reasonCode: "compact_state_divergence",
        detail,
        retry: { allowed: false, reason: "compact_state_divergence_requires_process_replacement" },
        successor: null
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    };
    let successor;
    try {
      const transportStarted = performance.now();
      successor = await this.#process.request(binding.raw_request, timeoutMs);
      this.#record("action_transport_native_and_raw_extraction", performance.now() - transportStarted);
    } catch (error) {
      this.#tainted = true;
      this.#taintReason = "unknown";
      const value = this.#makeReceipt({
        requestId,
        delivery: "unknown",
        action: binding.action,
        reasonCode: "managed_transport_unknown",
        detail: error instanceof Error ? error.message : String(error),
        retry: { allowed: false, reason: "unknown_delivery_must_not_be_retried" },
        successor: null
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    // The fast_chain native found its own output diverged while answering this action
    // (it writes this one line, then exits 70): delivered, never retried, no successor.
    if (isNativeCompactDivergence(successor)) return diverged(this.#nativeDivergence(successor).message);
    if (this.#compactConfigured && plainObject(successor)
        && (successor.type === "compact_state" || successor.type === "decision")) {
      try {
        if (successor.type === "decision") throw new CompactStateDivergence("legacy_state_after_configure");
        successor = this.#compactState(successor, { startsInstance: false });
      } catch (error) {
        if (!(error instanceof CompactStateDivergence)) throw error;
        return diverged(error.message);
      }
    }
    if (!plainObject(successor) || successor.type !== "decision") {
      this.#tainted = true;
      this.#taintReason = "unknown";
      const value = this.#makeReceipt({
        requestId,
        delivery: "unknown",
        action: binding.action,
        reasonCode: "managed_execution_unknown",
        detail: plainObject(successor) && successor.type === "error"
          ? String(successor.message ?? "Managed action returned an error after dispatch.")
          : "Managed action did not return a successor decision.",
        retry: { allowed: false, reason: "unknown_delivery_must_not_be_retried" },
        successor: null
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    let next;
    try {
      next = await this.#setState(successor, timeoutMs);
    } catch (error) {
      // The native reported divergence on the successor's enrichment read.
      if (error instanceof CompactStateDivergence) return diverged(error.message);
      // The sampled memo check found a memoized projection differing from a fresh
      // one: its own reason code, never mixed into a projection failure.
      if (error instanceof ProjectionMemoDivergence) {
        const value = this.#makeReceipt({
          requestId,
          delivery: "delivered",
          action: binding.action,
          reasonCode: "projection_memo_divergence",
          detail: error.message,
          retry: { allowed: false, reason: "projection_memo_divergence_requires_process_replacement" },
          successor: null
        });
        this.#ledger.set(requestId, { requestKey, receipt: value });
        return value;
      }
      // A decision returned from the native action confirms delivery, but a
      // failed successor projection leaves no trustworthy current binding.
      this.#tainted = true;
      this.#taintReason = "successor_projection_failed";
      const value = this.#makeReceipt({
        requestId,
        delivery: "delivered",
        action: binding.action,
        reasonCode: "managed_successor_projection_failed",
        detail: error instanceof Error ? error.message : String(error),
        retry: { allowed: false, reason: "delivered_action_requires_process_replacement" },
        successor: null
      });
      this.#ledger.set(requestId, { requestKey, receipt: value });
      return value;
    }
    const value = this.#makeReceipt({
      requestId,
      delivery: "delivered",
      action: binding.action,
      reasonCode: null,
      detail: "The exact bound input was delivered; no business completion is claimed.",
      retry: { allowed: false, reason: "request_already_delivered" },
      successor: next
    });
    this.#ledger.set(requestId, { requestKey, receipt: value });
    return value;
  }

  /** A native request whose reply may be the fast_chain native's own divergence report:
   * that line goes to the evidence tap (an original) and becomes a CompactStateDivergence. */
  async #request(payload, timeoutMs) {
    const reply = await this.#process.request(payload, timeoutMs);
    if (isNativeCompactDivergence(reply)) throw this.#nativeDivergence(reply);
    return reply;
  }

  #nativeDivergence(reply) {
    this.#compactLineTap?.(reply[RAW_LINE] ?? null, reply);
    return new CompactStateDivergence("native_reported", typeof reply.message === "string" ? reply.message : null);
  }

  #taintCompact() {
    // observe/read refuse on this reason and submit refuses on taint, so no
    // binding of the last trusted projection can be used again.
    this.#tainted = true;
    this.#taintReason = "compact_state_divergence";
  }

  /** A state-returning native request. Without compactOutput it is exactly the old
   * request. With it, the first mount turns compact output on and every state reply
   * must be a compact frame; it is rebuilt to the full state before anything reads it. */
  async #nativeState(payload, timeoutMs, { startsInstance = false } = {}) {
    if (this.#compact == null) return this.#request(payload, timeoutMs);
    let reply = await this.#request(payload, timeoutMs);
    if (!this.#compactConfigured) {
      if (!startsInstance) throw new Error("managed_compact_output_not_configured");
      // Today's full reply to the first mount is never projected: the run is
      // re-read as a compact full frame so one writer serves the whole game.
      if (!plainObject(reply) || reply.type !== "decision") return reply;
      const configureStarted = performance.now();
      reply = await this.#request({
        cmd: "configure_output", format: COMPACT_FORMAT, reconcile_interval: this.#compact.reconcileInterval
      }, timeoutMs);
      this.#record("compact_configure_output", performance.now() - configureStarted);
      if (!plainObject(reply) || reply.type !== "compact_state") {
        throw new CompactStateDivergence("configure_output_refused",
          plainObject(reply) ? String(reply.type ?? "unknown") : "non_object");
      }
      this.#compactConfigured = true;
    }
    if (plainObject(reply) && reply.type === "compact_state") return this.#compactState(reply, { startsInstance });
    if (plainObject(reply) && reply.type === "decision") {
      // A full-format state after configure_output would be a silent fallback.
      throw new CompactStateDivergence("legacy_state_after_configure");
    }
    return reply;
  }

  #compactState(frame, { startsInstance }) {
    const started = performance.now();
    this.#compactLineTap?.(frame[RAW_LINE] ?? null, frame);
    if (frame.frame === "full") {
      if (!startsInstance) throw new CompactStateDivergence("unexpected_full_frame");
      // The native says how this instance began; it must be what was asked, under a fresh instance id.
      if (frame.start?.kind !== startsInstance) throw new CompactStateDivergence("start_mismatch", String(frame.start?.kind ?? "missing"));
      if (this.#compactInstances.has(frame.episode_instance)) throw new CompactStateDivergence("instance_reused");
      if (typeof frame.episode_instance === "string") this.#compactInstances.add(frame.episode_instance);
      // A new instance gets a new table and its own check schedule, drawn now,
      // before any of its content has been read.
      this.#compactInstance = {
        reconstructor: new CompactStateReconstructor({ reconcileInterval: this.#compact.reconcileInterval,
          shareUnchanged: this.#compact.shareUnchanged, reusePiles: this.#compact.reusePiles !== false }),
        sampled: compactSampleSchedule({ rate: this.#compact.sampleRate, all: this.#compactCheckAll })
      };
    } else if (startsInstance) {
      throw new CompactStateDivergence("instance_start_not_full");
    }
    if (this.#compactInstance == null) throw new CompactStateDivergence("base_mismatch", "no_instance");
    const sampled = this.#compactInstance.sampled(frame.seq);
    const state = this.#compactInstance.reconstructor.accept(frame, { line: frame[RAW_LINE] ?? null, sampled });
    this.#record(sampled ? "compact_reconstruct_sampled" : "compact_reconstruct", performance.now() - started);
    return state;
  }

  async #setState(state, timeoutMs, preserveUnchanged = false) {
    let enriched = state;
    if (state?.decision === "map_select" && !plainObject(state.context?.current_map)) {
      const mapReadStarted = performance.now();
      try {
        const visibleMap = await this.#request({ cmd: "get_map" }, timeoutMs);
        if (plainObject(visibleMap) && visibleMap.type === "map") {
          enriched = { ...state, visible_map: visibleMap };
        }
      } catch (error) {
        // A failed read-only enrichment never changes known mutation delivery; a
        // native divergence report is not a failed read and is never swallowed.
        if (error instanceof CompactStateDivergence) throw error;
      } finally {
        this.#record("map_enrichment", performance.now() - mapReadStarted);
      }
    }
    // The state digest only decides preserveUnchanged; compute it only then (same bytes).
    if (preserveUnchanged && this.#stateValue !== null) {
      this.#stateDigest ??= digest(this.#stateValue);
      if (digest(enriched) === this.#stateDigest) return this.#projection.snapshot;
    }
    this.#sequence += 1;
    const projectionStarted = performance.now();
    const options = {
      state: enriched,
      runtimeInstanceId: this.#runtimeInstanceId,
      environmentFingerprint: this.#environmentFingerprint,
      sequence: this.#sequence,
      identityMode: this.#identityMode,
      validateSdk: this.#validateSdk,
      intentHistory: this.#intentHistory
    };
    // A due memo check projects the same state fresh, on copies of the alias tables
    // taken before the memoized run, and compares the public bytes.
    const check = this.#memo?.checkDue() === true ? copyAliasTables(this.#publicEntityAliases) : null;
    const projection = projectManagedCandidateDecision({ ...options, publicEntityAliases: this.#publicEntityAliases, memo: this.#memo });
    this.#record("projection_total", performance.now() - projectionStarted);
    if (check !== null) {
      const checkStarted = performance.now();
      const fresh = projectManagedCandidateDecision({ ...options, publicEntityAliases: check, memo: null });
      const problem = projectionDifference(projection, fresh) ?? aliasTableDifference(this.#publicEntityAliases, check);
      this.#record("projection_memo_check", performance.now() - checkStarted);
      if (problem !== null) {
        // Loud: no fallback to the fresh projection. The session needs a new process.
        this.#tainted = true;
        this.#taintReason = "projection_memo_divergence";
        throw new ProjectionMemoDivergence(problem);
      }
    }
    this.#projection = projection;
    this.#stateValue = enriched; this.#stateDigest = null;
    for (const [name, milliseconds] of Object.entries(this.#projection.performance)) {
      if (name === "total_ms") continue;
      this.#record(`projection_${name.replace(/_ms$/u, "")}`, milliseconds);
    }
    return this.#projection.snapshot;
  }
}

function copyAliasTables(aliases) {
  const copy = new Map(aliases);
  const derived = aliases.get(DERIVED_ALIAS_TABLE);
  if (derived !== undefined) copy.set(DERIVED_ALIAS_TABLE, new Map(derived));
  return copy;
}

function aliasTableDifference(memoized, fresh) {
  const flat = table => [...table].map(([key, value]) => [key, value instanceof Map ? [...value] : value]);
  return JSON.stringify(flat(memoized)) === JSON.stringify(flat(fresh)) ? null : "public_entity_alias_tables";
}

/** Public bytes of a projection (snapshot without its clock, Reads, bound requests). */
function projectionBytes(projection) {
  const { observed_at: _clock, ...snapshot } = projection.snapshot;
  return {
    snapshot: JSON.stringify(snapshot),
    reads: JSON.stringify([...projection.reads.values()]),
    bindings: JSON.stringify([...projection.bindings].map(([id, binding]) =>
      [id, binding.raw_request, binding.action, binding.expected_raw_state_sha256]))
  };
}

function projectionDifference(memoized, fresh) {
  const left = projectionBytes(memoized), right = projectionBytes(fresh);
  for (const part of ["snapshot", "reads", "bindings"]) if (left[part] !== right[part]) return part;
  return null;
}

export async function startManagedPlayerEnvironmentSession({
  root,
  candidateDirectory,
  diskIdentity,
  character = "Ironclad",
  language = "en",
  ascension = 0,
  requestTimeoutMs = 10_000,
  identityMode = "crypto",
  validateSdk = true,
  quietDiagnostics = false,
  compactOutput = null,
  projectionMemo = null,
  fastChain = false,
  deckMemo = false,
  hudMemo = false,
  publicIntentHistory = false
}) {
  validateManagedAscension(ascension);
  compactOutput = validateCompactOutput(compactOutput);
  if (projectionMemo != null && fastChain !== true) throw new TypeError("projectionMemo is fast_chain only.");
  validateProjectionMemo(projectionMemo, compactOutput);
  const runtime = await startManagedCandidateRuntime({
    root,
    candidateDirectory,
    diskIdentity,
    requestTimeoutMs,
    quietDiagnostics,
    fastChain,
    deckMemo,
    hudMemo
  });
  const environmentFingerprint = digest({
    candidate_id: runtime.manifest.candidate_id,
    source_patch_sha256: runtime.build.source_patch_sha256,
    host_artifact_sha256: runtime.build.artifact_sha256,
    runtime_sts2_sha256: runtime.build.runtime_sts2_sha256,
    exact_game: runtime.exactGame
  });
  return {
    session: new ManagedPlayerEnvironmentSession({
      process: runtime.process,
      runtimeInstanceId: runtime.adapterRuntimeInstanceId,
      environmentFingerprint,
      character,
      language,
      ascension,
      identityMode,
      validateSdk,
      compactOutput,
      projectionMemo,
      publicIntentHistory
    }),
    runtime,
    environmentFingerprint
  };
}
