// The durable device's file store (durable/store.ts) with a stand-in for
// its worker: what it hands over while the worker has not stored the
// batch before. The worker itself runs in the browser tests.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FileStore } from "@aardworx/wombat.rendering/durable";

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
    expect(worker.batches[1]!.bytes!.byteLength).toBeLessThanOrEqual(MiB);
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
