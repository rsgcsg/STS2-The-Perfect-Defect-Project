import { createHash } from "node:crypto";
import { markParsedLine, parsedFromLine } from "./line-provenance.mjs";

/**
 * Host consumer of managed-native-compact-1 (contracts/managed-native/README.md).
 *
 * Opt-in for the P-REWRITE fast_chain only: the Host sends configure_output and
 * then rebuilds every full native state from compact frames. It never decides
 * what the state means; it only proves the frames are a faithful encoding of
 * today's full writer and fails closed otherwise. Downstream code reads only the
 * reconstructed state, never delta membership, digests or facts.
 */

export const COMPACT_FORMAT = "managed-native-compact-1";
export const DEFAULT_RECONCILE_INTERVAL = 64;
export const DEFAULT_SAMPLE_RATE = 0.01;

const REF = /^native-[1-9][0-9]*$/u;
const KEY = /^native-[1-9][0-9]*#[a-z][a-z0-9_]{0,31}$/u;
const PILE_VIEW = /#[a-z0-9_]*(pile|draw|discard|exhaust)[a-z0-9_]*$/u;
const SHA = /^[0-9a-f]{64}$/u;
const INSTANCE = /^[A-Za-z0-9._:-]{8,96}$/u;
const PILES = new Set(["draw_pile", "discard_pile", "exhaust_pile"]);

/** compact_state_divergence: no action on this state, the game is closed, originals
 * are kept and this build's output stops. Never resync-and-continue. */
export class CompactStateDivergence extends Error {
  constructor(reason, detail = null) {
    super(`compact_state_divergence:${reason}${detail == null ? "" : `:${detail}`}`);
    this.name = "CompactStateDivergence";
    this.code = "compact_state_divergence";
    this.reason = reason;
  }
}

function diverge(reason, detail) { throw new CompactStateDivergence(reason, detail); }

const plain = (value) => value != null && typeof value === "object" && !Array.isArray(value);
const isJsonSpace = (code) => code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d;
const isPlaceholder = (value) => plain(value) && typeof value.$obj === "string" && Object.keys(value).length === 1;
const sha256 = (text) => createHash("sha256").update(text, "utf8").digest("hex");
const nonNegative = (value) => Number.isSafeInteger(value) && value >= 0;

export function objectsRoot(digests) {
  const hash = createHash("sha256");
  for (const key of [...digests.keys()].sort(byteOrder)) hash.update(`${key}\t${digests.get(key)}\n`, "utf8");
  return hash.digest("hex");
}

function byteOrder(left, right) {
  // Keys are ASCII by the key pattern, so UTF-16 order is byte order.
  return left < right ? -1 : left > right ? 1 : 0;
}

/** Table placeholders reachable directly from a value (not through other bodies).
 * A frozen subtree was checked when it was built (the reused pile objects never carry a
 * placeholder: a pile container is never tabled), so it is skipped by identity. */
function placeholders(value, found = []) {
  if (Object.isFrozen(value)) return found;
  if (Array.isArray(value)) {
    for (const item of value) placeholders(item, found);
  } else if (plain(value)) {
    if (isPlaceholder(value)) found.push(value.$obj);
    else for (const key in value) placeholders(value[key], found);
  }
  return found;
}

function validStart(start) {
  if (!plain(start)) return false;
  if (start.kind === "new_run") return Object.keys(start).length === 1;
  return start.kind === "from_save" && Object.keys(start).length === 2 && typeof start.save_sha256 === "string" && SHA.test(start.save_sha256);
}

/** Fair piles carry no instance: no table placeholder inside any pile container.
 * A frozen pile subtree is the previous frame's checked value, kept by raw identity, so
 * it is already verified and is skipped (Wave 2B). */
function checkPiles(value, inPile = false) {
  if (Object.isFrozen(value)) return;
  if (Array.isArray(value)) {
    for (const item of value) checkPiles(item, inPile);
  } else if (plain(value)) {
    if (inPile && isPlaceholder(value)) diverge("pile_placeholder");
    const pile = inPile || Object.hasOwn(value, "ordering_semantics");
    for (const key in value) checkPiles(value[key], pile || PILES.has(key));
  }
}

// --- unchanged pile reuse (shareUnchanged path) ---------------------------------

/** Pile member names are the writer's inline names: anything naming a pile, draw, discard or exhaust. */
const PILE_MEMBER = /(?:pile|draw|discard|exhaust)/u;

/** Where the skeleton value starts in one frame line (compact or spaced JSON). */
function skeletonTextStart(line) {
  if (typeof line !== "string") return -1;
  const at = line.indexOf('"skeleton":');
  return at < 0 ? -1 : skipWhitespace(line, at + '"skeleton":'.length);
}

/**
 * Reuses a top-level pile member (draw_pile/discard_pile/exhaust_pile, or the combat_piles
 * array) whose emitted text equals the previous frame's: the frozen subtree that frame
 * produced is kept instead of rebuilding and re-freezing the whole inline pile.
 *
 * Two exact keys are possible:
 *  - A frame proven to be `JSON.parse(line)` (the streaming process or `acceptLine`) can use
 *    the depth-1 member text: a depth-1 slice of the source line is by construction the value
 *    the parsed root carries, so a cache hit is one string comparison and no value walk. The
 *    member's start is found at depth 1 only, so a nested same-name key can never stand for
 *    the root member.
 *  - Any other `(frame, line)` pair may be stale or poisoned, so the line is not trusted for
 *    piles at all: the parsed root value's own JSON text is the key. A mutated parsed value
 *    therefore always produces a different key (and a different frozen subtree); a raw slice
 *    that disagrees with the parsed value can never be restored.
 *
 * The changed pile keeps its parsed object in `pending`, so the shared walk stores the frozen
 * result under its member name for the next frame. The returned JSON is identical either way.
 */
function reuseSkeletonPiles(skeleton, line, cache, pending, next, trustedLine) {
  let out = null;
  const keys = Object.keys(skeleton).filter(key => PILE_MEMBER.test(key)
    && skeleton[key] !== null && typeof skeleton[key] === "object");
  if (keys.length === 0) return skeleton;
  const skeletonStart = trustedLine ? skeletonTextStart(line) : -1;
  // With a proven line the top-level member starts are located from the parsed skeleton's
  // own key order and serialized prefix, so a depth-1 position is known without rescanning
  // the (possibly large) pile value. A writer that formats differently falls back to the
  // depth-1 textual walk below; both are exact, the prefix path is the fast one.
  const trustedStarts = skeletonStart < 0 ? null : canonicalPileStarts(skeleton, line, skeletonStart);
  for (const key of keys) {
    const value = skeleton[key];
    const previous = cache.get(key);
    let text = null;
    if (trustedStarts !== null) {
      let start = trustedStarts.get(key);
      if (start === undefined) start = topLevelMemberStart(line, skeletonStart, key);
      if (start >= 0) {
        // Provenance makes the depth-1 slice exactly this parsed root member; the previous
        // frozen subtree can be kept on the flat text equality alone.
        if (previous !== undefined
            && line.slice(start, start + previous.text.length) === previous.text
            && memberSeparatorAt(line, start + previous.text.length)) {
          text = previous.text;
        } else {
          text = line.slice(start, skipValue(line, start));
        }
      }
    }
    // A caller-supplied line has no provenance: compare the canonical text of the parsed
    // value, never the raw bytes that may belong to a different value.
    if (text === null) text = JSON.stringify(value);
    if (previous !== undefined && previous.text === text) {
      next.set(key, previous);
      if (out === null) out = { ...skeleton };
      out[key] = previous.value;
      continue;
    }
    pending.set(value, key);
    // The frozen value is filled in by #shared once it has built and frozen this pile.
    next.set(key, { text, value: null });
  }
  return out ?? skeleton;
}

/** Depth-1 value starts for the pile members of a line proven to be `JSON.parse(line)`.
 * The skeleton keys are exactly the emitted order; each member start is the serialized prefix
 * of the preceding members plus its own key. A mismatch (a differently formatted writer) yields
 * no entry and the caller uses the textual depth walk instead. */
function canonicalPileStarts(skeleton, line, skeletonStart) {
  const keys = Object.keys(skeleton);
  const starts = new Map();
  let prefix = "{";
  let first = true;
  for (let index = 0; index < keys.length; index += 1) {
    const key = keys[index];
    const value = skeleton[key];
    const keyText = JSON.stringify(key) + ":";
    const pile = PILE_MEMBER.test(key) && value !== null && typeof value === "object";
    const before = (first ? "" : ",") + keyText;
    if (pile) {
      const at = skeletonStart + prefix.length + before.length;
      if (line.startsWith(prefix + before, skeletonStart)) starts.set(key, at);
      // Later members only need an exact prefix when another pile follows. Otherwise stop:
      // serializing the pile we just located would defeat the point.
      const laterPile = keys.slice(index + 1).some((later) => PILE_MEMBER.test(later)
        && skeleton[later] !== null && typeof skeleton[later] === "object");
      if (!laterPile) break;
      const end = skipValue(line, at);
      prefix = line.slice(skeletonStart, end);
      first = false;
      continue;
    }
    prefix += before + JSON.stringify(value);
    first = false;
  }
  return starts;
}

/** The first depth-1 `"key":` member of the skeleton object at `skeletonStart`, or -1.
 * Occurrences inside nested containers or strings are skipped by the depth/string walk. */
function topLevelMemberStart(line, skeletonStart, key) {
  const marker = `"${key}":`;
  let at = line.indexOf(marker, skeletonStart);
  while (at >= 0) {
    if (isTopLevelMemberAt(line, skeletonStart, at)) return skipWhitespace(line, at + marker.length);
    at = line.indexOf(marker, at + marker.length);
  }
  return -1;
}

function isTopLevelMemberAt(line, skeletonStart, keyAt) {
  let depth = 0;
  let i = skeletonStart;
  while (i < keyAt) {
    const code = line.charCodeAt(i);
    if (code === 0x22) { i = skipString(line, i); continue; }
    if (code === 0x7b || code === 0x5b) depth += 1;
    else if (code === 0x7d || code === 0x5d) depth -= 1;
    i += 1;
  }
  if (depth !== 1) return false;
  let previous = keyAt - 1;
  while (previous >= skeletonStart && isJsonSpace(line.charCodeAt(previous))) previous -= 1;
  const code = line.charCodeAt(previous);
  return code === 0x7b || code === 0x2c;
}

function memberSeparatorAt(line, index) {
  const at = skipWhitespace(line, index);
  const code = line.charCodeAt(at);
  return code === 0x2c || code === 0x7d;
}

// --- raw-byte slicing (sampled path) --------------------------------------------

function skipWhitespace(text, index) {
  let i = index;
  for (;;) {
    const code = text.charCodeAt(i);
    if (code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d) i += 1;
    else return i;
  }
}

function skipString(text, index) {
  // index points at the opening quote.
  let i = index + 1;
  for (;;) {
    const next = text.indexOf("\"", i);
    if (next < 0) diverge("schema_invalid", "unterminated_string");
    let slashes = 0;
    for (let j = next - 1; j >= index + 1 && text.charCodeAt(j) === 0x5c; j -= 1) slashes += 1;
    if (slashes % 2 === 0) return next + 1;
    i = next + 1;
  }
}

function skipValue(text, index) {
  const i = skipWhitespace(text, index);
  const code = text.charCodeAt(i);
  if (code === 0x22) return skipString(text, i);
  if (code === 0x7b || code === 0x5b) {
    let depth = 0;
    let j = i;
    while (j < text.length) {
      const c = text.charCodeAt(j);
      if (c === 0x22) { j = skipString(text, j); continue; }
      if (c === 0x7b || c === 0x5b) depth += 1;
      else if (c === 0x7d || c === 0x5d) {
        depth -= 1;
        if (depth === 0) return j + 1;
      }
      j += 1;
    }
    diverge("schema_invalid", "unterminated_container");
  }
  let j = i;
  while (j < text.length) {
    const c = text.charCodeAt(j);
    if (c === 0x2c || c === 0x7d || c === 0x5d || c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d) break;
    j += 1;
  }
  if (j === i) diverge("schema_invalid", "empty_value");
  return j;
}

/** [key, valueStart, valueEnd] of the members of the JSON object starting at text[index]. */
function members(text, index) {
  const out = [];
  let i = skipWhitespace(text, index);
  if (text.charCodeAt(i) !== 0x7b) diverge("schema_invalid", "object_expected");
  i = skipWhitespace(text, i + 1);
  if (text.charCodeAt(i) === 0x7d) return out;
  for (;;) {
    if (text.charCodeAt(i) !== 0x22) diverge("schema_invalid", "key_expected");
    const keyEnd = skipString(text, i);
    const key = JSON.parse(text.slice(i, keyEnd));
    i = skipWhitespace(text, keyEnd);
    if (text.charCodeAt(i) !== 0x3a) diverge("schema_invalid", "colon_expected");
    const start = skipWhitespace(text, i + 1);
    const end = skipValue(text, start);
    out.push([key, start, end]);
    i = skipWhitespace(text, end);
    const code = text.charCodeAt(i);
    if (code === 0x2c) { i = skipWhitespace(text, i + 1); continue; }
    if (code === 0x7d) return out;
    diverge("schema_invalid", "separator_expected");
  }
}

/** The exact UTF-8 bytes (as a string slice) of every table body in one emitted line. */
export function compactBodySlices(line) {
  const objects = members(line, 0).find(([key]) => key === "objects");
  if (objects == null) diverge("schema_invalid", "objects_missing");
  return new Map(members(line, objects[1]).map(([key, start, end]) => [key, line.slice(start, end)]));
}

// --- structural schema (sampled path) --------------------------------------------

const FRAME_BASE = ["type", "schema", "frame", "episode_instance", "seq", "skeleton", "objects", "object_digests",
  "objects_root_sha256", "facts", "diagnostics"];
const FRAME_KIND = {
  full: new Set([...FRAME_BASE, "base_seq", "start"]),
  delta: new Set([...FRAME_BASE, "base_seq", "removed"]),
  reconcile: new Set([...FRAME_BASE, "base_seq", "upserted", "removed"])
};
const COMBAT_END = {
  combat_index: [1], act: [1], floor: [0], hp_start: [0], hp_end: [0], max_hp_start: [1], max_hp_end: [1],
  potions_used: [0], turns: [0]
};

function objectKey(value) { return typeof value === "string" && KEY.test(value) && !PILE_VIEW.test(value); }

function uniqueKeys(value) {
  return Array.isArray(value) && value.every(objectKey) && new Set(value).size === value.length;
}

/** Hand-written equivalent of managed-native-compact-1.schema.json for frames (the
 * Host carries no JSON-Schema engine). Returns a reason or null. */
export function compactFrameSchemaError(frame) {
  if (!plain(frame)) return "frame";
  if (frame.type !== "compact_state" || frame.schema !== COMPACT_FORMAT) return "type_or_schema";
  const allowed = FRAME_KIND[frame.frame];
  if (allowed == null) return "frame_kind";
  for (const key of Object.keys(frame)) if (!allowed.has(key)) return `property:${key}`;
  for (const key of ["episode_instance", "seq", "skeleton", "objects", "object_digests", "objects_root_sha256", "base_seq"])
    if (!Object.hasOwn(frame, key)) return `required:${key}`;
  if (typeof frame.episode_instance !== "string" || !INSTANCE.test(frame.episode_instance)) return "episode_instance";
  if (!nonNegative(frame.seq)) return "seq";
  if (!plain(frame.skeleton) || frame.skeleton.type !== "decision"
      || typeof frame.skeleton.decision !== "string" || frame.skeleton.decision.length === 0) return "skeleton";
  if (!plain(frame.objects)) return "objects";
  for (const [key, body] of Object.entries(frame.objects)) {
    if (!objectKey(key)) return `object_key:${key}`;
    if (!plain(body) || typeof body.native_ref !== "string" || !REF.test(body.native_ref)) return `object_body:${key}`;
  }
  if (!plain(frame.object_digests)) return "object_digests";
  for (const [key, digest] of Object.entries(frame.object_digests))
    if (!objectKey(key) || typeof digest !== "string" || !SHA.test(digest)) return `object_digest:${key}`;
  if (typeof frame.objects_root_sha256 !== "string" || !SHA.test(frame.objects_root_sha256)) return "objects_root_sha256";
  if (Object.hasOwn(frame, "facts")) {
    const facts = frame.facts;
    if (!plain(facts) || Object.keys(facts).some(key => key !== "combat_end")) return "facts";
    if (Object.hasOwn(facts, "combat_end")) {
      if (!Array.isArray(facts.combat_end) || facts.combat_end.length > 4) return "facts.combat_end";
      for (const fact of facts.combat_end) {
        const keys = [...Object.keys(COMBAT_END), "room_kind", "encounter_id", "result"];
        if (!plain(fact) || Object.keys(fact).length !== keys.length || keys.some(key => !Object.hasOwn(fact, key)))
          return "combat_end_fields";
        for (const [key, [minimum]] of Object.entries(COMBAT_END))
          if (!Number.isSafeInteger(fact[key]) || fact[key] < minimum) return `combat_end.${key}`;
        if (!["monster", "elite", "boss", "event"].includes(fact.room_kind)) return "combat_end.room_kind";
        if (typeof fact.encounter_id !== "string" || fact.encounter_id.length === 0) return "combat_end.encounter_id";
        if (!["victory", "defeat"].includes(fact.result)) return "combat_end.result";
      }
    }
  }
  if (Object.hasOwn(frame, "diagnostics")) {
    const diagnostics = frame.diagnostics;
    const names = ["text_cache_hits", "text_cache_misses", "write_microseconds"];
    if (!plain(diagnostics) || Object.entries(diagnostics).some(([key, value]) => !names.includes(key) || !nonNegative(value)))
      return "diagnostics";
  }
  if (frame.frame === "full") {
    if (frame.base_seq !== null) return "base_seq";
    const start = frame.start;
    if (!plain(start)) return "start";
    if (start.kind === "new_run") { if (Object.keys(start).length !== 1) return "start"; }
    else if (start.kind === "from_save") {
      if (Object.keys(start).length !== 2 || typeof start.save_sha256 !== "string" || !SHA.test(start.save_sha256)) return "start";
    } else return "start";
  } else {
    if (!nonNegative(frame.base_seq)) return "base_seq";
    if (!uniqueKeys(frame.removed)) return "removed";
    if (frame.frame === "reconcile" && !uniqueKeys(frame.upserted)) return "upserted";
  }
  return null;
}

// --- reconstruction ----------------------------------------------------------

/**
 * One episode instance's carried table. accept() takes a parsed frame and, on the
 * sampled path, the exact emitted line; it returns the reconstructed full state or
 * throws CompactStateDivergence. After a divergence the reconstructor stays failed.
 */
export class CompactStateReconstructor {
  #interval;
  #table = new Map();       // key -> body (parsed, never mutated)
  #digests = new Map();     // key -> carried digest
  #root = null;             // cached objectsRoot of #digests (invalidated on every map change)
  #children = new Map();    // key -> placeholder keys directly inside the body
  #held = null;
  #anchor = 0;
  #instance = null;
  #start = null;
  #failed = null;
  #frames = 0;
  #share;
  /** shareUnchanged: unchanged inline piles keep the previous frame's frozen subtree (Wave 2B). */
  #reuse;
  /** shareUnchanged: key -> { digest, value } of the last frame's frozen inlined objects. */
  #inlined = new Map();
  /** shareUnchanged: top-level pile member -> { text, value } of the last frame (Wave 2B). */
  #piles = new Map();
  /** shareUnchanged, inside accept(): this frame's parsed pile value -> its member name. */
  #pendingPiles = null;
  /** shareUnchanged, inside accept(): this frame's pile member -> { text, value }. */
  #nextPiles = null;

  /**
   * shareUnchanged (design C): the returned state is deep-frozen, and an object whose
   * carried digest and whose children are unchanged is the same frozen object as in
   * the previous state, so consumers can cache by identity. Off: a fresh mutable copy
   * every frame (the old behaviour). Both give the same JSON.
   */
  constructor({ reconcileInterval = DEFAULT_RECONCILE_INTERVAL, shareUnchanged = false, reusePiles = true } = {}) {
    if (!Number.isSafeInteger(reconcileInterval) || reconcileInterval < 1 || reconcileInterval > 1024)
      throw new TypeError("reconcileInterval must be an integer in 1..1024.");
    if (typeof shareUnchanged !== "boolean") throw new TypeError("shareUnchanged must be a boolean.");
    if (typeof reusePiles !== "boolean") throw new TypeError("reusePiles must be a boolean.");
    this.#interval = reconcileInterval;
    this.#share = shareUnchanged;
    this.#reuse = reusePiles;
  }

  get episodeInstance() { return this.#instance; }
  get start() { return this.#start; }
  get failed() { return this.#failed; }
  get frames() { return this.#frames; }
  get tableSize() { return this.#table.size; }

  accept(frame, { line = null, sampled = false } = {}) {
    if (this.#failed != null) throw this.#failed;
    try {
      return this.#accept(frame, line, sampled);
    } catch (error) {
      this.#failed = error instanceof CompactStateDivergence ? error : new CompactStateDivergence("consumer_error", error?.message);
      throw this.#failed;
    }
  }

  /** Parse one compact frame line and accept it with exact line provenance.  This is the
   * streaming path: the depth-1 pile slice is guaranteed to be the parsed root value, so an
   * unchanged pile is reused on one flat text comparison (no per-card walk). */
  acceptLine(line, { sampled = false } = {}) {
    if (typeof line !== "string") throw new TypeError("acceptLine requires the raw frame line.");
    if (this.#failed != null) throw this.#failed;
    let frame;
    try {
      frame = markParsedLine(JSON.parse(line), line);
    } catch {
      this.#failed = new CompactStateDivergence("schema_invalid", "raw_line_parse");
      throw this.#failed;
    }
    return this.accept(frame, { line, sampled });
  }

  #accept(frame, line, sampled) {
    if (!plain(frame) || frame.type !== "compact_state") diverge("not_compact_frame");
    if (sampled) {
      const schema = compactFrameSchemaError(frame);
      if (schema != null) diverge("schema_invalid", schema);
      if (typeof line !== "string") diverge("raw_line_unavailable");
      for (const [key, raw] of compactBodySlices(line))
        if (frame.object_digests[key] !== sha256(raw)) diverge("object_digest_mismatch", key);
    }
    if (!plain(frame.objects) || !plain(frame.object_digests) || !plain(frame.skeleton)) diverge("schema_invalid", "frame_members");
    const kind = frame.frame;
    if (kind === "full") {
      // Every instance starts at seq 0 (the sample schedule always checks it) and says how it began.
      if (frame.seq !== 0) diverge("full_seq_nonzero");
      if (!validStart(frame.start)) diverge("start_invalid");
      this.#table = new Map(); this.#digests = new Map(); this.#children = new Map();
      this.#root = null;
      this.#instance = frame.episode_instance; this.#anchor = frame.seq; this.#start = { ...frame.start };
    } else if (kind !== "delta" && kind !== "reconcile") {
      diverge("schema_invalid", "frame_kind");
    } else if (this.#held == null || frame.episode_instance !== this.#instance || frame.base_seq !== this.#held) {
      diverge("base_mismatch");
    } else if (frame.seq !== this.#held + 1) {
      diverge("seq_gap");
    } else if (kind === "delta" && frame.seq - this.#anchor >= this.#interval) {
      diverge("reconcile_overdue");
    }
    const upserts = Object.entries(frame.objects);
    for (const [key, body] of upserts) {
      if (!plain(body) || typeof key !== "string" || body.native_ref !== key.split("#")[0]) diverge("object_key_ref_mismatch", key);
      // A pile container is never tabled: its own instance ref must not reach the reader.
      if (Object.hasOwn(body, "ordering_semantics")) diverge("pile_tabled", key);
    }
    const digestKeys = Object.keys(frame.object_digests);
    if (digestKeys.length !== upserts.length || digestKeys.some(key => !Object.hasOwn(frame.objects, key)))
      diverge("digest_set_mismatch");

    if (kind === "delta") {
      if (!Array.isArray(frame.removed)) diverge("schema_invalid", "removed");
      for (const key of frame.removed) {
        if (!this.#digests.has(key)) diverge("removed_not_held", key);
        if (Object.hasOwn(frame.objects, key)) diverge("removed_and_upserted", key);
      }
      // Rule 5 is an iff: a key is upserted exactly when its digest changed.
      for (const [key] of upserts) if (this.#digests.get(key) === frame.object_digests[key]) diverge("noop_upsert", key);
      // The Host forgets a removed key; an object that comes back must be upserted again.
      for (const key of frame.removed) { this.#table.delete(key); this.#digests.delete(key); this.#children.delete(key); this.#root = null; }
      for (const [key, body] of upserts) this.#put(key, body, frame.object_digests[key]);
    } else if (kind === "reconcile") {
      if (!Array.isArray(frame.removed) || !Array.isArray(frame.upserted)) diverge("schema_invalid", "reconcile_lists");
      const removed = new Set(frame.removed), upserted = new Set(frame.upserted);
      for (const key of removed)
        if (!this.#digests.has(key) || Object.hasOwn(frame.objects, key)) diverge("reconcile_mismatch", `removed:${key}`);
      for (const key of upserted)
        if (!Object.hasOwn(frame.objects, key) || this.#digests.get(key) === frame.object_digests[key])
          diverge("reconcile_mismatch", `upserted:${key}`);
      for (const [key, digest] of this.#digests) {
        if (removed.has(key)) continue;
        if (!Object.hasOwn(frame.object_digests, key)) diverge("reconcile_mismatch", `missing:${key}`);
        if (!upserted.has(key) && frame.object_digests[key] !== digest) diverge("reconcile_mismatch", `digest:${key}`);
      }
      for (const key of digestKeys)
        if (!upserted.has(key) && (removed.has(key) || !this.#digests.has(key))) diverge("reconcile_mismatch", `new:${key}`);
      this.#table = new Map(); this.#digests = new Map(); this.#children = new Map();
      this.#root = null;
      for (const [key, body] of upserts) this.#put(key, body, frame.object_digests[key]);
      this.#anchor = frame.seq;
    } else {
      for (const [key, body] of upserts) this.#put(key, body, frame.object_digests[key]);
    }

    // shareUnchanged only: an unchanged pile's exact skeleton text reuses the frozen subtree of
    // the previous frame (no rebuild, no re-freeze, no re-walk below).
    let skeleton = frame.skeleton;
    if (this.#share && this.#reuse) {
      if (kind === "full" || kind === "reconcile") this.#piles = new Map();
      this.#nextPiles = new Map();
      this.#pendingPiles = new WeakMap();
      // Only our own JSON.parse(line) makes the depth-1 member slice exact; an arbitrary
      // (frame, line) pair is compared through the parsed value's canonical text instead.
      const trustedLine = typeof line === "string" && parsedFromLine(frame, line);
      skeleton = reuseSkeletonPiles(skeleton, line, this.#piles, this.#pendingPiles, this.#nextPiles, trustedLine);
    }
    checkPiles(skeleton);
    // Stored bodies are immutable; each was pile-checked when it was upserted.
    for (const [, body] of upserts) checkPiles(body);
    this.#reachableOrDiverge(skeleton);
    const root = this.#root ?? (this.#root = objectsRoot(this.#digests));
    if (root !== frame.objects_root_sha256) diverge("root_mismatch");
    this.#held = frame.seq;
    this.#frames += 1;
    if (!this.#share) return this.#inline(skeleton);
    // A reconcile re-anchors on the bodies it carries: nothing is shared across it, so an
    // unsampled reconcile whose body changed under an unchanged digest gives the same
    // output with sharing on as off (review S1 of #437).
    if (kind === "full" || kind === "reconcile") this.#inlined = new Map();
    const current = new Map();
    const state = this.#shared(skeleton, current);
    // Every held key is reachable (checked above), so this drops exactly the removed ones.
    this.#inlined = current;
    this.#piles = new Map([...(this.#nextPiles ?? new Map())].filter(([, entry]) => entry.value !== null));
    this.#pendingPiles = null;
    this.#nextPiles = null;
    return state;
  }

  /** One held key's frozen inlined object: last frame's when its digest and every child are unchanged. */
  #sharedKey(key, current) {
    const done = current.get(key);
    if (done) return done.value;
    const digest = this.#digests.get(key), previous = this.#inlined.get(key);
    let same = previous !== undefined && previous.digest === digest;
    for (const child of this.#children.get(key)) {
      const value = this.#sharedKey(child, current);
      if (same && value !== this.#inlined.get(child)?.value) same = false;
    }
    const value = same ? previous.value : this.#shared(this.#table.get(key), current);
    current.set(key, { digest, value });
    return value;
  }

  #shared(value, current) {
    // A reused pile is the previous frame's frozen (already checked) subtree, kept by raw text.
    if (Object.isFrozen(value)) return value;
    if (Array.isArray(value)) {
      const frozen = Object.freeze(value.map(item => this.#shared(item, current)));
      this.#recordPile(value, frozen);
      return frozen;
    }
    if (!plain(value)) return value;
    if (isPlaceholder(value)) return this.#sharedKey(value.$obj, current);
    const out = {};
    for (const key in value) out[key] = this.#shared(value[key], current);
    const frozen = Object.freeze(out);
    this.#recordPile(value, frozen);
    return frozen;
  }

  /** The frozen result of this frame's parsed pile value becomes next frame's reusable subtree. */
  #recordPile(input, frozen) {
    const key = this.#pendingPiles?.get(input);
    if (key === undefined) return;
    const entry = this.#nextPiles?.get(key);
    if (entry != null) entry.value = frozen;
  }

  #put(key, body, digest) {
    this.#table.set(key, body);
    this.#digests.set(key, digest);
    this.#children.set(key, placeholders(body));
    this.#root = null;
  }

  #reachableOrDiverge(skeleton) {
    // white = absent, 1 = on the current path, 2 = done.
    const color = new Map();
    const visit = (key) => {
      const state = color.get(key);
      if (state === 2) return;
      if (state === 1) diverge("placeholder_cycle", key);
      if (!this.#table.has(key)) diverge("unresolved_placeholder", key);
      color.set(key, 1);
      for (const child of this.#children.get(key)) visit(child);
      color.set(key, 2);
    };
    for (const key of placeholders(skeleton)) visit(key);
    if (color.size !== this.#table.size) {
      const orphan = [...this.#table.keys()].find(key => !color.has(key));
      diverge("orphan_object", orphan);
    }
  }

  #inline(value) {
    if (Array.isArray(value)) return value.map(item => this.#inline(item));
    if (!plain(value)) return value;
    if (isPlaceholder(value)) return this.#inline(this.#table.get(value.$obj));
    const out = {};
    for (const key in value) out[key] = this.#inline(value[key]);
    return out;
  }
}

/** Pre-drawn sampled-check schedule for one episode instance: decided when the
 * instance starts (before any of its content is seen), never from game content. */
export function compactSampleSchedule({ rate = DEFAULT_SAMPLE_RATE, all = false, random = Math.random } = {}) {
  if (!(typeof rate === "number" && rate >= 0 && rate <= 1)) throw new TypeError("sample rate must be in [0, 1].");
  if (all || rate >= 1) return () => true;
  if (rate === 0) return (seq) => seq === 0;
  const offset = Math.floor(random() * 0x1_0000_0000) >>> 0;
  const threshold = Math.round(rate * 0x1_0000_0000);
  // Full frames (seq 0 of the instance) are always checked; others by a fixed hash of seq.
  return (seq) => seq === 0 || ((Math.imul(seq ^ offset, 0x9e3779b1) >>> 0) < threshold);
}
