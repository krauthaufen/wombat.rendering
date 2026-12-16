// How the heap's buffers grow and give room back: double while small, by
// half once large (a doubling of a large buffer overshoots and, with the old
// buffer alive during the copy, peaks at three times what it held), and
// shrink when what is used (and a quarter more) fits half of what is held
// (an agent's camera cleared), never below the size the buffer started with.

import { describe, expect, it } from "vitest";
import { GrowBuffer, GROW_DOUBLING_BYTES, MIN_BUFFER_BYTES, grownCapacity, noteHeapEncode } from "../packages/rendering/src/runtime/heapScene/growBuffer.js";
import { MockGPU } from "./_mockGpu.js";

const g = globalThis as Record<string, unknown>;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
const MB = 1024 * 1024;

describe("heap buffer growth", () => {
  it("doubles up to the doubling size, then grows by half in whole MB", () => {
    expect(grownCapacity(MIN_BUFFER_BYTES, 100 * 1024)).toBe(128 * 1024);
    expect(grownCapacity(8 * MB, 9 * MB)).toBe(16 * MB);
    expect(grownCapacity(GROW_DOUBLING_BYTES, 17 * MB)).toBe(24 * MB);
    expect(grownCapacity(16 * MB, 66 * MB)).toBe(81 * MB); // 16 → 24 → 36 → 54 → 81, not 128
  });

  it("a large buffer grows by half, and shrinks back when most of it is free", () => {
    const gpu = new MockGPU();
    const buf = new GrowBuffer(gpu.device, "t", GPUBufferUsage.STORAGE, 1024, 512 * MB);
    let resized = 0;
    buf.onResize(() => { resized++; });
    buf.setUsed(60 * MB);
    buf.ensureCapacity(60 * MB);
    expect(buf.capacity).toBe(81 * MB);
    // most of it let go of: back to what a growth would reach for the rest and a quarter more
    buf.setUsed(5 * MB);
    expect(buf.shrinkToFit()).toBe(true);
    expect(buf.capacity).toBe(8 * MB);
    expect(resized).toBe(2);
    // and not again while the rest is used
    expect(buf.shrinkToFit()).toBe(false);
  });

  it("does not shrink below the size it started with", () => {
    const gpu = new MockGPU();
    const buf = new GrowBuffer(gpu.device, "t", GPUBufferUsage.STORAGE, 32 * MB, 512 * MB);
    expect(buf.shrinkToFit()).toBe(false);
    expect(buf.capacity).toBe(32 * MB);
  });

  it("a buffer no pass was encoded with since it was made goes at once; one that may be in the frame waits", () => {
    const gpu = new MockGPU();
    const buf = new GrowBuffer(gpu.device, "t", GPUBufferUsage.STORAGE, 1024, 512 * MB);
    const destroyed: GPUBuffer[] = [];
    const track = (b: GPUBuffer) => { const d = b.destroy.bind(b); b.destroy = () => { destroyed.push(b); d(); }; return b; };
    noteHeapEncode(); // a pass was encoded with the first buffer
    const first = track(buf.buffer);
    buf.setUsed(100 * 1024); buf.ensureCapacity(100 * 1024);
    expect(destroyed).not.toContain(first); // it may be in the frame: after it
    const second = track(buf.buffer);
    buf.setUsed(300 * 1024); buf.ensureCapacity(300 * 1024);
    expect(destroyed).toContain(second); // made and replaced with nothing encoded between
  });
});
