#!/usr/bin/env node
// Verify the RL6 direct-host stack patch without the proprietary game.
//
// Always: manifest/integrity checks, safe added paths and the exact SHA pins.
// Optional: when STS2_CLI_BASE points at a checkout of wuhao21/sts2-cli, create
// a detached worktree, apply base then stack with `git apply --check`, and
// remove the worktree.  This is the local/Friday admission check; hosted CI has
// no upstream checkout and still runs the SHA/path checks.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..", "..");
const MANIFEST = path.join(HERE, "manifest.json");

function sha256(file) {
  return createHash("sha256").update(readFileSync(file)).digest("hex");
}

function fail(message) {
  console.error(`[direct-series] ${message}`);
  process.exitCode = 1;
  throw new Error(message);
}

const manifest = JSON.parse(readFileSync(MANIFEST, "utf8"));
const series = manifest.rl6_direct_host;
if (series == null) fail("manifest has no rl6_direct_host block");
if (series.base_source_patch !== manifest.source_patch) {
  fail("stack base_source_patch differs from the primary source_patch");
}
if (manifest.expected_build?.source_patch_sha256 !== series.base_source_patch_sha256) {
  fail("stack base SHA differs from expected_build.source_patch_sha256");
}

const basePath = path.join(HERE, series.base_source_patch);
const stackPath = path.join(HERE, series.stack_patch);
for (const [name, file, expected] of [
  ["base", basePath, series.base_source_patch_sha256],
  ["stack", stackPath, series.stack_patch_sha256]
]) {
  if (!existsSync(file)) fail(`${name} patch missing: ${file}`);
  const actual = sha256(file);
  if (actual !== expected) fail(`${name} patch SHA ${actual} != ${expected}`);
  console.log(`[direct-series] ${name} ${actual}`);
}

const patch = readFileSync(stackPath, "utf8").replaceAll("\r\n", "\n");
const added = [...patch.matchAll(/^diff --git a\/(\S+) b\/(\S+)\nnew file mode [0-7]{6}$/gmu)]
  .map((match) => {
    if (match[1] !== match[2] || path.posix.isAbsolute(match[2])
        || match[2].split("/").includes("..")) {
      fail(`unsafe added path ${match[2]}`);
    }
    return match[2];
  });
const expectedAdded = [
  "scripts/link-direct-host-core.sh",
  "src/Sts2Headless/NativeDirectCapture.cs",
  "src/Sts2Headless/NativeDirectControl.cs",
  "src/Sts2Headless/NativeDirectMemo.cs",
  "src/Sts2Headless/NativeDirectMode.cs",
  "src/Sts2Headless/NativeDirectProjection.cs",
  "src/Sts2Headless/NativeDirectTypedCapture.cs",
  "src/Sts2Headless/NativeDirectTypedProjection.cs",
  "src/Sts2Headless/Sts2NativeBridge.cs"
];
for (const file of added) {
  if (!expectedAdded.includes(file)) fail(`unreviewed added path ${file}`);
}
for (const file of expectedAdded) {
  if (!added.includes(file)) fail(`missing reviewed added path ${file}`);
}
console.log(`[direct-series] ${added.length} reviewed added paths`);

const additions = patch.split("\n")
  .filter((line) => line.startsWith("+") && !line.startsWith("+++"))
  .map((line) => line.slice(1))
  .join("\n");
for (const forbidden of ["move_id", "shuffle_seed", "rng_state", "Kusarigama",
  "LastingCandy", "Thread.Sleep", "ApplyAction("]) {
  if (additions.toLowerCase().includes(forbidden.toLowerCase())) {
    fail(`forbidden token in stack additions: ${forbidden}`);
  }
}
for (const required of ["IsHealthBarVisible", "ShowsNumbers()",
  "fact.Amount == fact.DisplayAmount", "OfType<CardPlayStartedEntry>()", "IsPopulated",
  "PreviewNumbers", "CommitAction(LoweredActionBinding"]) {
  if (!additions.includes(required)) {
    fail(`required fairness/contract guard missing: ${required}`);
  }
}
if (/^\+.*ApplyAction\s*\(/mu.test(patch)) {
  fail("stack additions contain a bare ApplyAction call");
}
for (const guard of [
  "_rewardWait is { IsSet: false }",
  "ClearPublishedRewardOptionsLocked",
  "original native Skip binding completes callback without republishing or duplicate resolution",
  "resolved card reward is not republished or pending before callback finally",
  "cancellation unpublishes pending reward before callback finally",
  "TestRewardPublication",
  "exact Managed reward publication checks passed"
]) {
  if (!additions.includes(guard)) {
    fail(`card reward publication guard missing: ${guard}`);
  }
}
console.log("[direct-series] fairness, contract and reward publication guards present");

const upstream = process.env.STS2_CLI_BASE;
if (upstream) {
  const worktree = mkdtempSync(path.join(os.tmpdir(), "sts2-direct-series-"));
  rmSync(worktree, { recursive: true, force: true });
  try {
    execFileSync("git", ["-C", upstream, "worktree", "add", "--detach", worktree,
      series.base_git_revision], { stdio: "pipe" });
    execFileSync("git", ["-C", worktree, "apply", "--check", basePath],
      { cwd: worktree, stdio: "pipe" });
    execFileSync("git", ["-C", worktree, "apply", basePath], { cwd: worktree, stdio: "pipe" });
    execFileSync("git", ["-C", worktree, "apply", "--check", stackPath],
      { cwd: worktree, stdio: "pipe" });
    console.log("[direct-series] base + stack apply cleanly to the pinned revision");
  } catch (error) {
    fail(`series application failed: ${error.stderr?.toString() ?? error.message}`);
  } finally {
    try {
      execFileSync("git", ["-C", upstream, "worktree", "remove", "--force", worktree],
        { stdio: "pipe" });
    } catch {
      rmSync(worktree, { recursive: true, force: true });
    }
  }
} else {
  console.log("[direct-series] STS2_CLI_BASE unset; apply check skipped (SHA checks only)");
}
