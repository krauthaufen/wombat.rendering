// The durable device's file store (durable/store.ts) in node: with a
// stand-in for its worker that answers only when told to (what the store
// hands over while the worker is behind), and with its own worker run over
// a file system in memory (that every image is kept as it was written).

import { resolveObjectURL } from "node:buffer";
import vm from "node:vm";
import fc from "fast-check";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FileStore, MemoryStore, type Region } from "@aardworx/wombat.rendering/durable";

type Posted = { kind: string; ops?: { kind: string; key: string; length?: number }[]; bytes?: ArrayBuffer; id?: number };

/** A worker that keeps what it is sent and answers only when told to. */
class HeldWorker {
  static last: HeldWorker | undefined;
  readonly posted: Posted[] = [];
  onmessage: ((event: MessageEvent) => void) | null = null;
  constructor(_url: string) { HeldWorker.last = this; }
  postMessage(message: Posted): void { this.posted.push(message); }
  terminate(): void {}
  get batches(): Posted[] { return this.posted.filter((m) => m.kind === "batch"); }
  /** Bytes handed over in batches. */
  get handed(): number { return this.batches.reduce((n, m) => n + (m.bytes?.byteLength ?? 0), 0); }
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
    // images go as soon as they can: these tests are about what is handed over while the worker is behind
    store = new FileStore({ youngMs: 0, intervalMs: 0 });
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
    expect(worker.batches[1]!.bytes!.byteLength).toBeLessThanOrEqual(MiB);
  });

  it("takes no new memory to hold an image it holds written again whole", async () => {
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    // the worker is behind from here on: everything below is held
    const before = store.bytesAllocated;
    for (const size of [1024, MiB]) {
      const data = new Uint8Array(size);
      for (let round = 0; round < 1000; round++) { data.fill(round & 255); store.write(`r${size}`, size, 0, data); }
    }
    // one copy's memory for each image, used again for each write after the first
    expect(store.bytesAllocated - before).toBe(1024 + MiB);
  });

  it("keeps for reuse what comes back, within its limit, and nothing once a send finds nothing held", async () => {
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    for (let k = 0; k < 64; k++) store.write(`a${k}`, MiB, 0, new Uint8Array(MiB));
    worker.stored();
    await task();
    // the 64 MiB went as the second batch and gave their memory back, as the first batch gave its 64 bytes
    expect(worker.batches.length).toBe(2);
    expect(store.pooledBytes).toBe(64 * MiB + 64);
    // new images take that memory, and give it back when deleted
    const before = store.bytesAllocated;
    for (let k = 0; k < 64; k++) store.write(`b${k}`, MiB, 0, new Uint8Array(MiB));
    expect(store.bytesAllocated).toBe(before);
    for (let k = 0; k < 64; k++) store.delete(`b${k}`);
    expect(store.heldBytes).toBe(0);
    expect(store.pooledBytes).toBe(64 * MiB + 64);
    // a small batch adds what it gave back, within the limit (256 MiB)
    store.write("small", 1024, 0, new Uint8Array(1024));
    worker.stored();
    await task();
    expect(worker.batches.length).toBe(3);
    expect(store.pooledBytes).toBe(64 * MiB + 64 + 1024);
    // the worker has stored everything and nothing is held: nothing is kept
    worker.stored();
    await task();
    expect(store.pooledBytes).toBe(0);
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

describe("durable file store: young images", () => {
  beforeEach(() => { vi.stubGlobal("Worker", HeldWorker); });
  afterEach(() => { vi.unstubAllGlobals(); });
  const handed = (worker: HeldWorker) => worker.batches.flatMap((m) => m.ops!.map((op) => `${op.kind} ${op.key}`));
  const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

  it("hands an image to the worker only once it has lived youngMs", async () => {
    const store = new FileStore({ youngMs: 50, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("a", 64, 0, new Uint8Array(64).fill(1));
    await task();
    expect(worker.batches.length).toBe(0);
    await wait(120);
    expect(handed(worker)).toEqual(["write a"]);
    store.dispose();
  });

  it("never hands over an image deleted while young", async () => {
    const store = new FileStore({ youngMs: 50, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("a", MiB, 0, new Uint8Array(MiB));
    await task();
    store.delete("a");
    await wait(120);
    store.dispose();
    expect(worker.batches.length).toBe(0);
  });

  it("past its limit, hands over the oldest young images and keeps the rest within it", async () => {
    const store = new FileStore({ youngMs: 60_000, limitBytes: 2 * MiB, reserveBytes: 0 }), worker = HeldWorker.last!;
    for (let k = 0; k < 4; k++) store.write(`k${k}`, MiB, 0, new Uint8Array(MiB).fill(k));
    await task();
    expect(handed(worker)).toEqual(["write k0", "write k1"]);
    expect(store.heldBytes + store.pooledBytes).toBeLessThanOrEqual(2 * MiB);
    store.dispose();
  });

  it("keeps for reuse no more than its limit leaves", async () => {
    const store = new FileStore({ youngMs: 0, limitBytes: 2 * MiB, intervalMs: 0, reserveBytes: 0 }), worker = HeldWorker.last!;
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    for (let k = 0; k < 4; k++) store.write(`k${k}`, MiB, 0, new Uint8Array(MiB));
    worker.stored();
    await task();
    // the 4 MiB went as the second batch; of their memory, only what the limit leaves is kept
    expect(worker.batches.length).toBe(2);
    expect(store.heldBytes + store.pooledBytes).toBeLessThanOrEqual(2 * MiB);
    store.dispose();
  });

  it("keeps the memory of young images deleted between batches for the next copies", async () => {
    const store = new FileStore({ youngMs: 60_000, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("old", 1024, 0, new Uint8Array(1024));
    void store.flush();
    worker.stored();
    await task();
    // "old" was handed over: from here on its writes go with every batch, while young images come and go
    const before = store.bytesAllocated;
    for (let round = 0; round < 100; round++) {
      store.write(`k${round}`, MiB, 0, new Uint8Array(MiB));
      if (round > 0) store.delete(`k${round - 1}`);
      store.write("old", 1024, 0, new Uint8Array(1024));
      await task();
      worker.stored();
    }
    // the memory of two young images, used again round after round, and once the 1 KiB of "old" (the send that found
    // nothing held before the rounds let the pool go)
    expect(store.bytesAllocated - before).toBeLessThanOrEqual(2 * MiB + 1024);
    store.dispose();
  });

  it("leaves no timer behind once no young image is held", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const store = new FileStore({ youngMs: 50, intervalMs: 0 }), worker = HeldWorker.last!;
      store.write("a", 64, 0, new Uint8Array(64));
      store.write("b", 64, 0, new Uint8Array(64));
      await Promise.resolve();
      // both young: one timer, for when the older has lived 50 ms
      expect(vi.getTimerCount()).toBe(1);
      store.delete("a");
      vi.advanceTimersByTime(60);
      expect(handed(worker)).toEqual(["write b"]);
      // the worker has stored it: nothing is held and nothing is young, so nothing waits
      worker.stored();
      vi.advanceTimersByTime(10);
      expect(vi.getTimerCount()).toBe(0);
      store.dispose();
    } finally { vi.useRealTimers(); }
  });

  it("hands over images that come of age close together in one send, not one each", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const store = new FileStore({ youngMs: 50, intervalMs: 250 }), worker = HeldWorker.last!;
      const start = performance.now();
      // ten images, first held 1 ms apart: they come of age 1 ms apart
      for (let k = 0; k < 10; k++) { store.write(`k${k}`, 64, 0, new Uint8Array(64)); vi.advanceTimersByTime(1); }
      await Promise.resolve();
      // the send after these writes found only young images and began an interval: no timer before it is over
      vi.advanceTimersToNextTimer();
      expect(performance.now() - start).toBeGreaterThanOrEqual(260);
      // the worker answers every batch at once, so only the store's own timing paces the sends
      for (let step = 0; step < 60; step++) {
        vi.advanceTimersByTime(10);
        while (worker.batches.length > answered) { answered++; worker.stored(); }
      }
      expect(worker.batches.map((b) => b.ops!.length)).toEqual([10]);
      store.dispose();
    } finally { vi.useRealTimers(); }
  });
  let answered = 0;
  beforeEach(() => { answered = 0; });

  it("sends nothing nobody asked for within intervalMs of the last such send, the worker's answer included", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const store = new FileStore({ youngMs: 60_000, intervalMs: 250 }), worker = HeldWorker.last!;
      store.write("old", 64, 0, new Uint8Array(64));
      void store.flush();
      worker.stored();
      // "old" was handed over (the answer's send found nothing, and started an interval); a young image waits 60 s, and
      // its timer with it
      vi.advanceTimersByTime(260);
      store.write("young", 64, 0, new Uint8Array(64));
      store.write("old", 64, 0, new Uint8Array(64).fill(1));
      await Promise.resolve();
      expect(worker.batches.length).toBe(2);
      // written again and the worker answers at once: this waits for the interval, not for the young image's timer
      store.write("old", 64, 0, new Uint8Array(64).fill(2));
      worker.stored();
      await Promise.resolve();
      expect(worker.batches.length).toBe(2);
      vi.advanceTimersByTime(260);
      expect(worker.batches.map((b) => b.ops!.map((op) => op.key))).toEqual([["old"], ["old"], ["old"]]);
      store.dispose();
    } finally { vi.useRealTimers(); }
  });

  it("reuses the memory batches give back while young images fill the limit", async () => {
    const store = new FileStore({ youngMs: 60_000, limitBytes: 4 * MiB, batchBytes: MiB, intervalMs: 0, reserveBytes: MiB }), worker = HeldWorker.last!;
    let answers = 0;
    // a burst of young images, each pushing the oldest out past the limit, the worker answering at once
    for (let k = 0; k < 64; k++) {
      store.write(`k${k}`, MiB, 0, new Uint8Array(MiB));
      await task();
      while (worker.batches.length > answers) { answers++; worker.stored(); await task(); }
    }
    expect(worker.batches.length).toBeGreaterThanOrEqual(59);
    // the memory of the young images within the limit, and of one more: each batch's comes back for the next copy
    expect(store.bytesAllocated).toBeLessThanOrEqual(6 * MiB);
    store.dispose();
  });

  it("keeps the memory kept for reuse when a copy takes held copies past the limit", async () => {
    // no reserve: only the rule that a copy does not trim is tested
    const store = new FileStore({ youngMs: 60_000, limitBytes: 4 * MiB, intervalMs: 0, reserveBytes: 0 }), worker = HeldWorker.last!;
    store.write("a0", MiB, 0, new Uint8Array(MiB));
    store.write("a1", MiB, 0, new Uint8Array(MiB));
    store.delete("a0");
    store.delete("a1");
    // two copies of 1 MiB kept for reuse; a copy of 4 MiB (new memory) takes held copies to the limit
    store.write("big", 4 * MiB, 0, new Uint8Array(4 * MiB));
    const before = store.bytesAllocated;
    store.write("c0", MiB, 0, new Uint8Array(MiB));
    store.write("c1", MiB, 0, new Uint8Array(MiB));
    expect(store.bytesAllocated).toBe(before);
    store.dispose();
    expect(worker.batches.length).toBe(1);
  });

  it("keeps for reuse no more than its room between sends, what deletes give back included", async () => {
    const store = new FileStore({ youngMs: 60_000, limitBytes: 2 * MiB, intervalMs: 0, reserveBytes: 0 }), worker = HeldWorker.last!;
    for (let k = 0; k < 4; k++) store.write(`a${k}`, MiB, 0, new Uint8Array(MiB));
    for (let k = 0; k < 4; k++) store.delete(`a${k}`);
    // nothing sent yet: what is kept is within what the limit leaves beside the held copies (none)
    expect(store.heldBytes).toBe(0);
    expect(store.pooledBytes).toBeLessThanOrEqual(2 * MiB);
    store.dispose();
    expect(worker.batches.length).toBe(0);
  });

  it("counts an image written again and again once against its limit", async () => {
    const store = new FileStore({ youngMs: 60_000, limitBytes: 2 * MiB, intervalMs: 0 }), worker = HeldWorker.last!;
    for (let round = 0; round < 10; round++) store.write("a", MiB, 0, new Uint8Array(MiB).fill(round));
    store.write("b", 512 * 1024, 0, new Uint8Array(512 * 1024));
    await task();
    // a (1 MiB, held once) and b fit within 2 MiB: both stay young
    expect(worker.batches.length).toBe(0);
    store.dispose();
  });

  it("hands over at most batchBytes in a batch, the rest with the next ones, in the order held", async () => {
    const store = new FileStore({ youngMs: 0, batchBytes: 2 * MiB, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    for (let k = 0; k < 5; k++) store.write(`k${k}`, MiB, 0, new Uint8Array(MiB).fill(k));
    for (let round = 0; round < 3; round++) { worker.stored(); await task(); }
    expect(worker.batches.map((b) => b.ops!.map((op) => op.key))).toEqual([["first"], ["k0", "k1"], ["k2", "k3"], ["k4"]]);
    expect(Math.max(...worker.batches.map((b) => b.bytes!.byteLength))).toBeLessThanOrEqual(2 * MiB);
    store.dispose();
  });

  it("hands over an image larger than batchBytes in a batch of its own", async () => {
    const store = new FileStore({ youngMs: 0, batchBytes: MiB, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    store.write("big", 4 * MiB, 0, new Uint8Array(4 * MiB));
    store.write("small", 64, 0, new Uint8Array(64));
    for (let round = 0; round < 2; round++) { worker.stored(); await task(); }
    expect(worker.batches.map((b) => b.ops!.map((op) => op.key))).toEqual([["first"], ["big"], ["small"]]);
    store.dispose();
  });

  it("flush hands over everything at once, whatever batchBytes", async () => {
    const store = new FileStore({ youngMs: 0, batchBytes: MiB, intervalMs: 0 }), worker = HeldWorker.last!;
    store.write("first", 64, 0, new Uint8Array(64));
    await task();
    for (let k = 0; k < 3; k++) store.write(`k${k}`, MiB, 0, new Uint8Array(MiB));
    void store.flush();
    expect(worker.batches.at(-1)!.ops!.map((op) => op.key)).toEqual(["k0", "k1", "k2"]);
    store.dispose();
  });

  for (const ask of ["flush", "read", "dispose"] as const) {
    it(`${ask} hands over young images too`, async () => {
      const store = new FileStore({ youngMs: 60_000 }), worker = HeldWorker.last!;
      store.write("a", 64, 0, new Uint8Array(64).fill(1));
      await task();
      expect(worker.batches.length).toBe(0);
      if (ask === "flush") void store.flush(); else if (ask === "read") void store.read("a"); else store.dispose();
      expect(handed(worker)).toEqual(["write a"]);
      if (ask !== "dispose") store.dispose();
    });
  }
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
const BUFFERS = [["b0", 16, 8], ["b1", 64, 96], ["b2", 1000, 600], ["b3", 4096, 1024]] as const;
const LEVEL = { levelWidth: 4, levelHeight: 4, blockBytes: 4, layers: 2 };
const LEVEL_SIZE = LEVEL.levelWidth * LEVEL.levelHeight * LEVEL.blockBytes * LEVEL.layers;

type Step =
  | { kind: "write"; buffer: number; size: number; offset: number; length: number; seed: number }
  | { kind: "region"; x: number; y: number; z: number; width: number; height: number; depth: number; seed: number }
  | { kind: "delete"; key: number }
  | { kind: "wait" }
  | { kind: "flush" };

const step: fc.Arbitrary<Step> = fc.oneof(
  { weight: 6, arbitrary: fc.record({ buffer: fc.integer({ min: 0, max: 3 }), other: fc.integer({ min: 0, max: 7 }), a: fc.nat(), b: fc.nat(), seed: fc.nat(255) }).map(({ buffer, other, a, b, seed }) => {
    const size = other === 0 ? BUFFERS[buffer]![2] : BUFFERS[buffer]![1], offset = a % size;
    return { kind: "write" as const, buffer, size, offset, length: 1 + (b % (size - offset)), seed };
  }) },
  { weight: 2, arbitrary: fc.record({ x: fc.nat(3), y: fc.nat(3), z: fc.nat(1), w: fc.nat(), h: fc.nat(), d: fc.nat(), seed: fc.nat(255) }).map(({ x, y, z, w, h, d, seed }) => ({
    kind: "region" as const, x, y, z, width: 1 + (w % (LEVEL.levelWidth - x)), height: 1 + (h % (LEVEL.levelHeight - y)), depth: 1 + (d % (LEVEL.layers - z)), seed,
  })) },
  { weight: 2, arbitrary: fc.integer({ min: 0, max: 4 }).map((key) => ({ kind: "delete" as const, key })) },
  { weight: 2, arbitrary: fc.constant({ kind: "wait" as const }) },
  { weight: 1, arbitrary: fc.constant({ kind: "flush" as const }) },
);

const keyOf = (index: number) => (index < BUFFERS.length ? BUFFERS[index]![0] : "t0");
const pattern = (length: number, seed: number) => { const data = new Uint8Array(length); for (let i = 0; i < length; i++) data[i] = (seed + i * 7) & 255; return data; };

describe("durable file store: what it keeps", () => {
  beforeEach(() => { vi.stubGlobal("Worker", OwnWorker); });
  afterEach(() => { vi.unstubAllGlobals(); });

  it("keeps every image as a memory store does, whenever the worker answers", async () => {
    // images held until they lived 0, 1 or 5 ms (or until asked for), under no limit or one smaller than the larger
    // images, in batches of any size or of at most 2,000 bytes
    await fc.assert(fc.asyncProperty(fc.constantFrom(0, 1, 5, 60_000), fc.constantFrom(Infinity, 3000), fc.constantFrom(Infinity, 2000), fc.constantFrom(0, 2), fc.array(step, { maxLength: 80 }), async (youngMs, limitBytes, batchBytes, intervalMs, steps) => {
      const file = new FileStore({ youngMs, limitBytes, batchBytes, intervalMs }), memory = new MemoryStore();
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
        } else if (s.kind === "delete") {
          file.delete(keyOf(s.key));
          memory.delete(keyOf(s.key));
        } else if (s.kind === "wait") await task();
        else await file.flush();
      }
      await file.flush();
      for (let index = 0; index <= BUFFERS.length; index++) {
        const key = keyOf(index);
        expect(await file.read(key), key).toEqual(await memory.read(key));
      }
      file.dispose();
    }), { numRuns: 100 });
  }, 120000);
});
