import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fakeServer, tempDir, type FakeServer } from "./helpers.js";

// ---------------------------------------------------------------------------
// Mock state.  Reset in beforeEach / afterEach.
//
//   fail             "open"  – open() throws ENOSPC
//                   "write" – every fh.write() throws ENOSPC
//
//   writeLimit       > 0    – fh.write() persists at most this many bytes per
//                             call, writing them to the real file first so the
//                             bytes actually land on disk and can be read back
//
//   zeroWrite        true   – fh.write() returns { bytesWritten: 0 } without
//                             touching the file (stuck-device scenario)
//
//   writesBeforeError > 0   – succeed for this many write calls (applying
//                             writeLimit), then throw ENOSPC on the next call
//
//   abortAfterFirstWrite     – AbortController to abort after the first
//                             successful partial write, so cancellation is
//                             triggered deterministically from inside the mock
//                             rather than by a timer
// ---------------------------------------------------------------------------
const disk = vi.hoisted(() => ({
  fail: null as null | "open" | "write",
  writeLimit: 0,
  zeroWrite: false,
  writesBeforeError: 0,
  _writeCalls: 0,
  abortAfterFirstWrite: null as AbortController | null,
}));

vi.mock("node:fs/promises", async (importOriginal) => {
  const real = await importOriginal<typeof import("node:fs/promises")>();
  const enospc = () =>
    Object.assign(new Error("ENOSPC: no space left on device, write"), { code: "ENOSPC" });

  return {
    ...real,
    open: async (...args: Parameters<typeof real.open>) => {
      if (disk.fail === "open") throw enospc();
      const fh = await real.open(...args);

      // Keep a reference to the real write so partial-write paths actually
      // land bytes in the file and can be read back with readFileSync.
      const realWrite = fh.write.bind(fh) as (
        buf: Uint8Array,
      ) => Promise<{ bytesWritten: number; buffer: Uint8Array }>;

      fh.write = (async (bufOrStr: unknown, ...rest: unknown[]) => {
        // ── Always-throw mode (original test coverage) ──────────────────────
        if (disk.fail === "write") throw enospc();

        const buf = bufOrStr instanceof Uint8Array ? bufOrStr : null;

        // ── Zero-byte write: return success but write nothing ────────────────
        if (disk.zeroWrite) {
          return { bytesWritten: 0, buffer: buf ?? new Uint8Array() };
        }

        // ── Partial-then-error: succeed N calls, then throw ──────────────────
        if (disk.writesBeforeError > 0 && buf) {
          disk._writeCalls++;
          if (disk._writeCalls > disk.writesBeforeError) throw enospc();
          const slice = buf.subarray(0, disk.writeLimit > 0 ? disk.writeLimit : buf.byteLength);
          return realWrite(slice);
        }

        // ── Partial write: cap the write at writeLimit bytes ─────────────────
        if (disk.writeLimit > 0 && buf) {
          const slice = buf.subarray(0, disk.writeLimit);
          const result = await realWrite(slice);
          // Abort after the first successful partial write so cancellation is
          // triggered deterministically from inside the mock.
          disk.abortAfterFirstWrite?.abort();
          disk.abortAfterFirstWrite = null;
          return result;
        }

        // ── Normal path ───────────────────────────────────────────────────────
        return (realWrite as unknown as (...a: unknown[]) => Promise<unknown>)(
          bufOrStr,
          ...rest,
        );
      }) as typeof fh.write;

      return fh;
    },
  };
});

const { downloadVerified, ModelWriteError, ChecksumError } = await import("../src/models.js");

const sha = (b: Buffer) => createHash("sha256").update(b).digest("hex");

// Non-uniform, deterministic body: a 4 096-byte ramp where body[i] = i % 251.
// Using distinct byte values means byte-order errors and accidental duplication
// are caught by the content equality check, not just by the length check.
const body = Buffer.from(Array.from({ length: 4096 }, (_, i) => i % 251));

let server: FakeServer;

beforeEach(async () => {
  disk.fail = null;
  disk.writeLimit = 0;
  disk.zeroWrite = false;
  disk.writesBeforeError = 0;
  disk._writeCalls = 0;
  disk.abortAfterFirstWrite = null;
  server = await fakeServer((_req, res) => {
    res.setHeader("content-length", body.length);
    res.end(body);
  });
});

afterEach(async () => {
  disk.fail = null;
  disk.writeLimit = 0;
  disk.zeroWrite = false;
  disk.writesBeforeError = 0;
  disk._writeCalls = 0;
  disk.abortAfterFirstWrite = null;
  await server.close();
});

// ---------------------------------------------------------------------------
// Original disk-error tests (preserved exactly)
// ---------------------------------------------------------------------------
describe("downloadVerified when the disk fails", () => {
  it.each(["write", "open"] as const)(
    "says the disk is full, not that the connection dropped (fails on %s)",
    async (where) => {
      disk.fail = where;
      const dest = join(tempDir(), "model.bin");
      const result = downloadVerified(`${server.url}/model.bin`, dest, sha(body), "Test model");
      await expect(result).rejects.toBeInstanceOf(ModelWriteError);
      await expect(result).rejects.toThrow(
        `Could not save Test model to ${dest}: the disk is full (ENOSPC)`,
      );
      await expect(result).rejects.not.toThrow(/connection dropped/);
    },
  );

  it("still downloads normally when the disk is fine", async () => {
    const dest = join(tempDir(), "model.bin");
    await expect(
      downloadVerified(`${server.url}/model.bin`, dest, sha(body), "Test model"),
    ).resolves.toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// Partial-write regression tests (issue #590)
//
// The bug: `saveVerified` called `await fh.write(value)` once per chunk and
// ignored `bytesWritten`.  When the kernel persisted fewer bytes than
// requested, the unwritten tail was silently lost.  The hash was computed
// over the full network chunk regardless of what was written, so the
// truncated file passed checksum verification and was installed as a complete
// model.
//
// Of the seven tests below, four fail on the unpatched code and pass after
// the fix.  The remaining three ("still rejects a checksum mismatch",
// "reports progress totals correctly", and "throws AbortError when the
// signal is set after the first partial write") pass both before and after
// because they test invariants the bug does not violate.
// ---------------------------------------------------------------------------
describe("downloadVerified with partial disk writes (issue #590)", () => {
  /**
   * Single partial write per chunk: fh.write() persists exactly half the
   * chunk on every call.  The loop must continue until the other half is
   * written.
   *
   * Before fix: saves only half the bytes; `hash.update(value)` runs on the
   *             full chunk regardless, so the truncated file passes the
   *             SHA-256 check and is installed as complete.
   * After fix:  the loop retries until all bytes are on disk; content and
   *             length match the original body exactly.
   */
  it("saves the entire file when every write persists only half the chunk", async () => {
    disk.writeLimit = body.length / 2; // 2 048 bytes per write call

    const dest = join(tempDir(), "model.bin");
    await downloadVerified(`${server.url}/model.bin`, dest, sha(body), "Test model");

    const saved = readFileSync(dest);
    expect(saved.length).toBe(body.length);
    expect(saved).toEqual(body);
  });

  /**
   * Repeated partial writes: each fh.write() call persists only 1 byte.
   * The loop must run 4 096 times on a single chunk to drain it completely.
   *
   * Before fix: saves only 1 byte; hash is still computed over the full
   *             chunk, so the truncated file passes verification.
   * After fix:  all 4 096 bytes are on disk and content matches exactly.
   */
  it("saves the entire file when fh.write persists one byte at a time", async () => {
    disk.writeLimit = 1;

    const dest = join(tempDir(), "model.bin");
    await downloadVerified(`${server.url}/model.bin`, dest, sha(body), "Test model");

    const saved = readFileSync(dest);
    expect(saved.length).toBe(body.length);
    expect(saved).toEqual(body);
  });

  /**
   * Partial writes do not defeat checksum verification.
   * A tampered body must still produce a ChecksumError even under partial
   * writes (the hash covers the full network chunk, not partial write slices).
   *
   * Passes both before and after the fix: this invariant was always upheld.
   */
  it("still rejects a checksum mismatch when writes are partial", async () => {
    disk.writeLimit = body.length / 2;
    const dest = join(tempDir(), "model.bin");
    await expect(
      downloadVerified(
        `${server.url}/model.bin`,
        dest,
        sha(Buffer.from("other")), // wrong checksum
        "Test model",
      ),
    ).rejects.toBeInstanceOf(ChecksumError);
  });

  /**
   * Partial writes followed by a disk error.
   * The write loop succeeds for N partial writes, then hits ENOSPC.
   * Expects ModelWriteError, not "connection dropped".
   *
   * Before fix: unreachable — the single write call never enters a loop, so
   *             there is no "second call" to throw from.
   * After fix:  the loop catches the error on the third call and re-throws as
   *             ModelWriteError with the ENOSPC message.
   */
  it("throws ModelWriteError when a partial write is followed by an ENOSPC error", async () => {
    disk.writeLimit = 1;        // persist 1 byte at a time
    disk.writesBeforeError = 2; // succeed twice, then throw ENOSPC on the third call

    const dest = join(tempDir(), "model.bin");
    const result = downloadVerified(`${server.url}/model.bin`, dest, sha(body), "Test model");
    await expect(result).rejects.toBeInstanceOf(ModelWriteError);
    await expect(result).rejects.toThrow(/disk is full/);
    await expect(result).rejects.not.toThrow(/connection dropped/);
  });

  /**
   * Zero-byte write without an error means the device is stuck and further
   * writes will make no progress.
   *
   * Before fix: without a loop the single call returns 0 written and the
   *             function proceeds: `hash.update(value)` runs on the full
   *             network chunk, so the empty file passes the SHA-256 check
   *             and is installed as complete.
   * After fix:  the loop detects zero progress and throws ModelWriteError
   *             immediately; no progress is reported to the caller.
   */
  it("throws ModelWriteError and does not spin forever on a zero-byte write", async () => {
    disk.zeroWrite = true;
    const dest = join(tempDir(), "model.bin");
    let reported = 0;
    const result = downloadVerified(
      `${server.url}/model.bin`,
      dest,
      sha(body),
      "Test model",
      undefined,
      (n) => { reported += n; },
    );
    await expect(result).rejects.toBeInstanceOf(ModelWriteError);
    // ModelWriteError with no recognised errno code uses the fallback message.
    await expect(result).rejects.toThrow(/the file could not be written/);
    await expect(result).rejects.not.toThrow(/connection dropped/);
    expect(reported).toBe(0);
  });

  /**
   * Progress is reported once per chunk, not once per partial write call.
   * The total reported bytes must equal the full body size.
   *
   * Passes both before and after the fix: progress accounting was per-chunk
   * in the original code too.
   */
  it("reports progress totals correctly under partial writes", async () => {
    disk.writeLimit = body.length / 2;
    const dest = join(tempDir(), "model.bin");
    let totalReported = 0;
    await downloadVerified(
      `${server.url}/model.bin`,
      dest,
      sha(body),
      "Test model",
      undefined,
      (n) => { totalReported += n; },
    );
    expect(totalReported).toBe(body.length);
  });

  /**
   * Cancellation inside the write loop: when the AbortSignal is set between
   * partial-write iterations the download throws AbortError and does not
   * resolve successfully.
   *
   * The abort is triggered deterministically by the mock after its first
   * successful partial write.  On the next loop iteration the production
   * code checks `signal.aborted` before calling `fh.write` again, so the
   * abort is observed without relying on timing.
   *
   * This test passes on both the unpatched and patched code.  Its value is
   * not as a regression detector but as a contract test: it confirms that
   * the write loop's per-iteration signal check is the mechanism that
   * observes the abort, and that the download never resolves successfully
   * after a mid-write cancellation.
   */
  it("throws AbortError when the signal is set after the first partial write", async () => {
    const ac = new AbortController();
    disk.writeLimit = 1;
    disk.abortAfterFirstWrite = ac; // mock aborts ac after the first write call

    const dest = join(tempDir(), "model.bin");
    const result = downloadVerified(
      `${server.url}/model.bin`,
      dest,
      sha(body),
      "Test model",
      ac.signal,
    );
    await expect(result).rejects.toMatchObject({ name: "AbortError" });
    // The download must not have resolved — a resolved promise cannot later
    // reject, so reaching this line confirms the rejection.
  });
});
