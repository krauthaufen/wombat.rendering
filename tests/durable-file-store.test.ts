// The durable device's file store (durable/store.ts) in node: with a
// stand-in for its worker that answers only when told to (what the store
// hands over while the worker is behind), and with its own worker run over
// a file system in memory (that every image is kept as it was written).

import { resolveObjectURL } from "node:buffer";
import vm from "node:vm";
import fc from "fast-check";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FileStore, MemoryStore, type Region } from "@aardworx/wombat.rendering/durable";

type Posted = { kind: string; ops?: { kind: string; key: string; length?: number }[]; bytes?: ArrayBuffer; own?: ArrayBuffer[]; id?: number };

/** A worker that keeps what it is sent and answers only when told to. */
class HeldWorker {
  static last: HeldWorker | undefined;
  readonly posted: Posted[] = [];
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  terminated = false;
  /** What it says when it is opened. */
  static answer: "opened" | "refused" | "nothing" = "opened";
  constructor(_url: string) { HeldWorker.last = this; }
  postMessage(message: Posted): void {
    this.posted.push(message);
    // (it can store: said at once, so that the tests start with a worker that takes batches)
    if (message.kind === "open" && HeldWorker.answer !== "nothing") this.onmessage?.({ data: HeldWorker.answer === "opened" ? { kind: "opened" } : { kind: "refused", error: "SecurityError: no file system here" } } as MessageEvent);
  }
  terminate(): void { this.terminated = true; }
  get batches(): Posted[] { return this.posted.filter((m) => m.kind === "batch"); }
  /** Bytes handed over in batches: in the batch's buffer, and the large operations' own. */
  static bytesOf(m: Posted): number { return (m.bytes?.byteLength ?? 0) + (m.own ?? []).reduce((n, b) => n + b.byteLength, 0); }
  get handed(): number { return this.batches.reduce((n, m) => n + HeldWorker.bytesOf(m), 0); }
  /** The worker says it has stored the oldest batch it was sent. */
  stored(): void { this.onmessage?.({ data: { kind: "stored" } } as MessageEvent); }
}

const MiB = 1 << 20;
const task = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

describe("durable file store: what it hands its worker", () => {
  let worker: HeldWorker;
  let store: FileStore;
  beforeEach(() => {
    vi.stubGlobal("Worker", HeldWorker);
    store = new FileStore();
    worker = HeldWorker.last!;
  });
  afterEach(() => { vi.unstubAllGlobals(); });

  it("hands over the bytes written, not the room of the buffer they were gathered in", async () => {
    store.write("a", 100_000, 0, new Uint8Array(100_000).fill(1));
    await task();
    expect(worker.batches.length).toBe(1);
    expect(worker.handed).toBe(100_000);
  });

  it("holds writes while the batch before is not stored, and hands them over once it is", async () => {
    store.write("a", 64, 0, new Uint8Array(64).fill(1));
    await task();
    store.write("b", 64, 0, new Uint8Array(64).fill(2));
    await task();
    expect(worker.batches.length).toBe(1);
    worker.stored();
    await task();
    expect(worker.batches.length).toBe(2);
    expect(worker.batches[1]!.ops!.map((op) => op.key)).toEqual(["b"]);
  });

  it("hands over nothing of a buffer made, written and deleted while the worker is behind", async () => {
    store.write("first", MiB, 0, new Uint8Array(MiB).fill(1));
    await task();
    for (let round = 0; round < 100; round++) {
      store.write(`k${round}`, MiB, 0, new Uint8Array(MiB).fill(round & 255));
      await task();
      store.delete(`k${round}`);
      await task();
    }
    expect(worker.handed).toBe(MiB);
    worker.stored();
    await task();
    // and the worker never hears of them
    expect(worker.batches.flatMap((m) => m.ops!).some((op) => op.key.startsWith("k"))).toBe(false);
  });

  it("holds at most a buffer's size for it, however often it is written while the worker is behind", async () => {
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    // written whole again and again, then in overlapping pieces moving through it
    for (let round = 0; round < 50; round++) { store.write("b", MiB, 0, new Uint8Array(MiB).fill(round)); await task(); }
    for (let round = 0; round < 200; round++) { store.write("b", MiB, round * 4096, new Uint8Array(65536).fill(round)); await task(); }
    expect(worker.handed).toBe(64);
    worker.stored();
    await task();
    expect(worker.batches.length).toBe(2);
    expect(HeldWorker.bytesOf(worker.batches[1]!)).toBeLessThanOrEqual(MiB);
  });

  for (const ask of ["flush", "read", "dispose"] as const) {
    it(`${ask} hands over what is held before it`, async () => {
      store.write("a", 64, 0, new Uint8Array(64).fill(1));
      await task();
      store.write("b", 64, 0, new Uint8Array(64).fill(2));
      await task();
      if (ask === "flush") void store.flush(); else if (ask === "read") void store.read("b"); else store.dispose();
      expect(worker.posted.slice(-2).map((m) => m.kind)).toEqual(["batch", ask]);
      expect(worker.batches.at(-1)!.ops!.map((op) => op.key)).toEqual(["b"]);
    });
  }
});

describe("durable file store: where there is no file system after all", () => {
  afterEach(() => { vi.unstubAllGlobals(); HeldWorker.answer = "opened"; });
  const filled = async (store: FileStore) => {
    store.write("a", 8, 0, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));
    store.write("a", 8, 2, new Uint8Array([9, 9]));
    store.write("gone", 4, 0, new Uint8Array(4));
    store.delete("gone");
    await task();
  };
  const kept = async (store: FileStore) => {
    expect(store.backing).toBe("memory");
    expect(await store.read("a")).toEqual(new Uint8Array([1, 2, 9, 9, 5, 6, 7, 8]));
    expect(await store.read("gone")).toBeUndefined();
    await store.flush();
    store.write("b", 2, 0, new Uint8Array([7, 7]));
    expect(await store.read("b")).toEqual(new Uint8Array([7, 7]));
  };

  it("a worker that is refused the file system: the images are kept in memory, none was handed over", async () => {
    vi.stubGlobal("Worker", HeldWorker);
    HeldWorker.answer = "nothing";
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const store = new FileStore();
    const worker = HeldWorker.last!;
    await filled(store);
    expect(worker.batches.length).toBe(0);
    const read = store.read("a"); // asked before the worker has answered
    worker.onmessage?.({ data: { kind: "refused", error: "SecurityError" } } as MessageEvent);
    expect(await read).toEqual(new Uint8Array([1, 2, 9, 9, 5, 6, 7, 8]));
    await kept(store);
    expect(worker.terminated).toBe(true);
    expect(worker.batches.length).toBe(0);
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
  });

  it("a worker that does not start", async () => {
    vi.stubGlobal("Worker", HeldWorker);
    HeldWorker.answer = "nothing";
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const store = new FileStore();
    await filled(store);
    HeldWorker.last!.onerror?.({ message: "refused to create a worker" } as ErrorEvent);
    await kept(store);
    warn.mockRestore();
  });

  it("a Worker that cannot be made", async () => {
    vi.stubGlobal("Worker", class { constructor() { throw new Error("SecurityError"); } });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const store = new FileStore();
    await filled(store);
    await kept(store);
    warn.mockRestore();
  });
});

// ── the store with its own worker, over a file system in memory ─────────

class MemoryFile { bytes = new Uint8Array(0); }

function accessOf(file: MemoryFile) {
  const access = {
    truncate(size: number) { const next = new Uint8Array(size); next.set(file.bytes.subarray(0, size)); file.bytes = next; },
    getSize() { return file.bytes.byteLength; },
    write(data: Uint8Array, options: { at: number }) {
      if (options.at + data.byteLength > file.bytes.byteLength) access.truncate(options.at + data.byteLength);
      file.bytes.set(data, options.at);
      return data.byteLength;
    },
    read(into: Uint8Array, options: { at: number }) {
      const part = file.bytes.subarray(options.at, options.at + into.byteLength);
      into.set(part);
      return part.byteLength;
    },
    flush() {},
    close() {},
  };
  return access;
}

class MemoryDirectory {
  readonly entries = new Map<string, MemoryDirectory | MemoryFile>();
  private entry<T>(name: string, create: boolean | undefined, make: () => T): T {
    const known = this.entries.get(name);
    if (known !== undefined) return known as T;
    if (create !== true) throw new Error(`NotFoundError: ${name}`);
    const made = make();
    this.entries.set(name, made as MemoryDirectory | MemoryFile);
    return made;
  }
  async getDirectoryHandle(name: string, options?: { create?: boolean }) { return this.entry(name, options?.create, () => new MemoryDirectory()); }
  async getFileHandle(name: string, options?: { create?: boolean }) {
    const file = this.entry(name, options?.create, () => new MemoryFile());
    return { createSyncAccessHandle: async () => accessOf(file) };
  }
  async removeEntry(name: string) { this.entries.delete(name); }
  async *keys() { yield* this.entries.keys(); }
}

/** The store's own worker (its source, read back from the URL it is started with), run here. */
class OwnWorker {
  onmessage: ((event: MessageEvent) => void) | null = null;
  private readonly deliver: Promise<(data: unknown) => void>;
  constructor(url: string) {
    const source = resolveObjectURL(url);
    if (source === undefined) throw new Error(`no worker source at ${url}`);
    const root = new MemoryDirectory();
    this.deliver = source.text().then((text) => {
      const context = vm.createContext({
        navigator: { storage: { getDirectory: async () => root } },
        postMessage: (data: unknown, transfer?: Transferable[]) => {
          const copy = structuredClone(data, { transfer: (transfer ?? []) as Transferable[] });
          setTimeout(() => this.onmessage?.({ data: copy } as MessageEvent), 0);
        },
        console,
      });
      vm.runInContext(text, context);
      const onmessage = (context as { onmessage: (event: { data: unknown }) => void }).onmessage;
      return (data: unknown) => onmessage({ data });
    });
  }
  postMessage(message: unknown, transfer?: Transferable[]): void {
    const copy = structuredClone(message, { transfer: (transfer ?? []) as Transferable[] });
    void this.deliver.then((deliver) => deliver(copy));
  }
  terminate(): void {}
}

// Buffers of four sizes, each now and then written with a second size, and a texture level of 4 × 4 blocks of 4 bytes,
// 2 deep.
// (b4: writes large enough to be handed over in a buffer of their own)
const BUFFERS = [["b0", 16, 8], ["b1", 64, 96], ["b2", 1000, 600], ["b3", 4096, 1024], ["b4", 200_000, 150_000]] as const;
const LEVEL = { levelWidth: 4, levelHeight: 4, blockBytes: 4, layers: 2 };
const LEVEL_SIZE = LEVEL.levelWidth * LEVEL.levelHeight * LEVEL.blockBytes * LEVEL.layers;
const OTHER = { levelWidth: 8, levelHeight: 4, blockBytes: 4, layers: 3 };
const OTHER_SIZE = OTHER.levelWidth * OTHER.levelHeight * OTHER.blockBytes * OTHER.layers;

type Step =
  | { kind: "write"; buffer: number; size: number; offset: number; length: number; seed: number }
  | { kind: "region"; x: number; y: number; z: number; width: number; height: number; depth: number; seed: number }
  | { kind: "copy"; back: boolean; x: number; y: number; z: number; tx: number; ty: number; tz: number; width: number; height: number; depth: number }
  | { kind: "delete"; key: number }
  | { kind: "wait" }
  | { kind: "flush" };

const step: fc.Arbitrary<Step> = fc.oneof(
  { weight: 6, arbitrary: fc.record({ buffer: fc.integer({ min: 0, max: 4 }), other: fc.integer({ min: 0, max: 7 }), a: fc.nat(), b: fc.nat(), seed: fc.nat(255) }).map(({ buffer, other, a, b, seed }) => {
    const size = other === 0 ? BUFFERS[buffer]![2] : BUFFERS[buffer]![1], offset = a % 3 === 0 ? 0 : a % size;
    return { kind: "write" as const, buffer, size, offset, length: 1 + (b % (size - offset)), seed };
  }) },
  { weight: 2, arbitrary: fc.record({ x: fc.nat(3), y: fc.nat(3), z: fc.nat(1), w: fc.nat(), h: fc.nat(), d: fc.nat(), seed: fc.nat(255) }).map(({ x, y, z, w, h, d, seed }) => ({
    kind: "region" as const, x, y, z, width: 1 + (w % (LEVEL.levelWidth - x)), height: 1 + (h % (LEVEL.levelHeight - y)), depth: 1 + (d % (LEVEL.layers - z)), seed,
  })) },
  // a box of t0 into t1 (a level of 8 × 4 blocks, 3 deep), or back
  { weight: 2, arbitrary: fc.record({ back: fc.boolean(), x: fc.nat(3), y: fc.nat(3), z: fc.nat(1), tx: fc.nat(), ty: fc.nat(), tz: fc.nat(), w: fc.nat(), h: fc.nat(), d: fc.nat() }).map(({ back, x, y, z, tx, ty, tz, w, h, d }) => {
    const width = 1 + (w % (LEVEL.levelWidth - x)), height = 1 + (h % (LEVEL.levelHeight - y)), depth = 1 + (d % (LEVEL.layers - z));
    return { kind: "copy" as const, back, x, y, z, width, height, depth, tx: tx % (OTHER.levelWidth - width + 1), ty: ty % (OTHER.levelHeight - height + 1), tz: tz % (OTHER.layers - depth + 1) };
  }) },
  { weight: 2, arbitrary: fc.integer({ min: 0, max: 6 }).map((key) => ({ kind: "delete" as const, key })) },
  { weight: 2, arbitrary: fc.constant({ kind: "wait" as const }) },
  { weight: 1, arbitrary: fc.constant({ kind: "flush" as const }) },
);

const keyOf = (index: number) => (index < BUFFERS.length ? BUFFERS[index]![0] : index === BUFFERS.length ? "t0" : "t1");
const pattern = (length: number, seed: number) => { const data = new Uint8Array(length); for (let i = 0; i < length; i++) data[i] = (seed + i * 7) & 255; return data; };

describe("durable file store: what it keeps", () => {
  beforeEach(() => { vi.stubGlobal("Worker", OwnWorker); });
  afterEach(() => { vi.unstubAllGlobals(); });

  it("keeps every image as a memory store does, whenever the worker answers", async () => {
    await fc.assert(fc.asyncProperty(fc.array(step, { maxLength: 80 }), async (steps) => {
      const file = new FileStore(), memory = new MemoryStore();
      for (const s of steps) {
        if (s.kind === "write") {
          const key = BUFFERS[s.buffer]![0];
          const data = pattern(s.length, s.seed);
          file.write(key, s.size, s.offset, data);
          memory.write(key, s.size, s.offset, data);
          data.fill(0xee); // only valid during the call
        } else if (s.kind === "region") {
          const region: Region = { x: s.x, y: s.y, z: s.z, width: s.width, height: s.height, depth: s.depth, levelWidth: LEVEL.levelWidth, levelHeight: LEVEL.levelHeight, blockBytes: LEVEL.blockBytes };
          const data = pattern(s.width * s.height * s.depth * LEVEL.blockBytes, s.seed);
          file.writeRegion("t0", LEVEL_SIZE, region, data);
          memory.writeRegion("t0", LEVEL_SIZE, region, data);
          data.fill(0xee);
        } else if (s.kind === "copy") {
          const small: Region = { x: s.x, y: s.y, z: s.z, width: s.width, height: s.height, depth: s.depth, levelWidth: LEVEL.levelWidth, levelHeight: LEVEL.levelHeight, blockBytes: LEVEL.blockBytes };
          const large: Region = { x: s.tx, y: s.ty, z: s.tz, width: s.width, height: s.height, depth: s.depth, levelWidth: OTHER.levelWidth, levelHeight: OTHER.levelHeight, blockBytes: OTHER.blockBytes };
          for (const store of [file, memory]) {
            if (s.back) store.copyRegion("t1", OTHER_SIZE, large, "t0", LEVEL_SIZE, small);
            else store.copyRegion("t0", LEVEL_SIZE, small, "t1", OTHER_SIZE, large);
          }
        } else if (s.kind === "delete") {
          file.delete(keyOf(s.key));
          memory.delete(keyOf(s.key));
        } else if (s.kind === "wait") await task();
        else await file.flush();
      }
      await file.flush();
      for (let index = 0; index <= BUFFERS.length + 1; index++) {
        const key = keyOf(index);
        expect(await file.read(key), key).toEqual(await memory.read(key));
      }
      file.dispose();
    }), { numRuns: 100 });
  }, 120000);
});
