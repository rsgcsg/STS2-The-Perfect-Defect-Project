/**
 * Exact provenance for one parsed JSON line.  A frame is trusted for raw-byte slicing only
 * when this module itself parsed that same line into that same object: `JSON.parse(line)`
 * guarantees every nested member is the value carried by the line, so a depth-1 member
 * slice can stand for the parsed member without re-walking it.
 *
 * A WeakMap keeps the line string without retaining the frame beyond its normal life; the
 * caller's own objects are never mutated or marked with a public (forgeable) symbol.
 */
const parsedLines = new WeakMap();

/** Records that `value` is exactly `JSON.parse(line)`.  Returns `value` for chaining. */
export function markParsedLine(value, line) {
  if (value !== null && typeof value === "object" && typeof line === "string")
    parsedLines.set(value, line);
  return value;
}

/** True only for the object returned by `JSON.parse(line)` in this module. */
export function parsedFromLine(value, line) {
  return value !== null && typeof value === "object" && typeof line === "string"
    && parsedLines.get(value) === line;
}
