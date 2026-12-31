// A durable device (real GPU): a copy from one texture into a kept one is
// done again in the store, not read back from the GPU. An array that grows
// by copying (the atlas) is then read back only where something new was
// written. Where the store cannot stand for the source (it was written by
// the GPU and not read yet, a checkpoint is under way, the log ran over),
// what the copy wrote is read back, and the contents come back the same.

import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { durableOf, keep, requestDurableDevice, FileStore, MemoryStore, type Durable, type DurableOptions } from "../packages/rendering/src/durable/index.js";
import { differing, lose, plainDevice, readTexture } from "./_durable.js";

const W = 64, H = 64;
const USAGE = 0x01 | 0x02 | 0x04 | 0x10; // COPY_SRC | COPY_DST | TEXTURE_BINDING | RENDER_ATTACHMENT

function pattern(w: number, h: number, d: number, seed: number): Uint8Array {
  const data = new Uint8Array(w * h * d * 4);
  for (let i = 0; i < data.length; i++) data[i] = (seed + i * 13 + (i >> 8) * 7) & 255;
  return data;
}

/** A box written by the GPU: a buffer copied into the texture. */
function gpuWrite(device: GPUDevice, texture: GPUTexture, x: number, y: number, z: number, w: number, h: number, d: number, seed: number): void {
  const stride = Math.ceil((w * 4) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * h * d, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
  const into = new Uint8Array(buffer.getMappedRange()), from = pattern(w, h, d, seed);
  for (let row = 0; row < h * d; row++) into.set(from.subarray(row * w * 4, (row + 1) * w * 4), row * stride);
  buffer.unmap();
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToTexture({ buffer, bytesPerRow: stride, rowsPerImage: h }, { texture, origin: [x, y, z] }, [w, h, d]);
  device.queue.submit([encoder.finish()]);
  buffer.destroy();
}

function copy(device: GPUDevice, from: GPUTexture, to: GPUTexture, layers: number): void {
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToTexture({ texture: from }, { texture: to }, [W, H, layers]);
  device.queue.submit([encoder.finish()]);
}

const array = (device: GPUDevice, layers: number): GPUTexture =>
  keep(device.createTexture({ size: [W, H, layers], format: "rgba8unorm", usage: USAGE, label: `array[${layers}]` }));

/** What the steps leave in the texture they return: on a plain device, and on a durable one before and after a loss. */
async function run(steps: (device: GPUDevice, durable: Durable | undefined) => Promise<GPUTexture>, options: DurableOptions = {}): Promise<{ durable: Durable; device: GPUDevice }> {
  const plain = await plainDevice();
  const expected = await readTexture(plain, await steps(plain, undefined));
  expect(expected.some((byte) => byte !== 0)).toBe(true);
  const device = await requestDurableDevice({ store: new MemoryStore(), ...options });
  const durable = durableOf(device)!;
  const texture = await steps(device, durable);
  expect(differing(await readTexture(device, texture), expected), "before a loss").toBe(0);
  await durable.settle();
  await lose(durable, true);
  expect(differing(await readTexture(device, texture), expected), "after a loss").toBe(0);
  await lose(durable, false);
  expect(differing(await readTexture(device, texture), expected), "after a second loss").toBe(0);
  plain.destroy();
  return { durable, device };
}

describe.skipIf(isWebGL2Run)("durable device: copies between textures", () => {
  for (const store of ["memory", "file"] as const) {
    it(`an array grown by copying is read back only where it was written since (${store} store)`, async () => {
      let read = 0;
      const { durable, device } = await run(async (device, durable) => {
        const small = array(device, 2);
        gpuWrite(device, small, 0, 0, 0, W, H, 2, 1);
        await durable?.settle();
        const before = durable?.stats.readBack ?? 0;
        // grown twice, with something written after each growth: in a new layer, and into what was copied
        const medium = array(device, 3);
        copy(device, small, medium, 2);
        small.destroy();
        gpuWrite(device, medium, 8, 8, 2, 8, 8, 1, 2);
        const large = array(device, 4);
        copy(device, medium, large, 3);
        medium.destroy();
        gpuWrite(device, large, 40, 16, 3, 8, 8, 1, 3);
        gpuWrite(device, large, 4, 48, 0, 8, 8, 1, 4);
        await durable?.settle();
        if (durable !== undefined) read = durable.stats.readBack - before;
        return large;
      }, { store: store === "memory" ? new MemoryStore() : new FileStore() });
      // three boxes of 8 × 8 texels (rows of the read are padded to 256 bytes), not arrays of 3 and 4 layers
      expect(read).toBeGreaterThan(0);
      expect(read).toBeLessThanOrEqual(3 * 8 * 256);
      expect(durable.usage().zombies).toBe(0);
      device.destroy();
    }, 30000);
  }

  it("a source the CPU wrote: nothing is read back", async () => {
    let read = -1;
    const { device } = await run(async (device, durable) => {
      const from = device.createTexture({ size: [W, H, 2], format: "rgba8unorm", usage: USAGE });
      device.queue.writeTexture({ texture: from }, pattern(W, H, 2, 5) as BufferSource, { bytesPerRow: W * 4, rowsPerImage: H }, [W, H, 2]);
      const to = array(device, 3);
      copy(device, from, to, 2);
      // written again after the copy: the copy took what was there before
      device.queue.writeTexture({ texture: from, origin: [0, 0, 0] }, pattern(16, 16, 1, 6) as BufferSource, { bytesPerRow: 64, rowsPerImage: 16 }, [16, 16, 1]);
      await durable?.settle();
      if (durable !== undefined) read = durable.stats.readBack;
      return to;
    });
    expect(read).toBe(0);
    device.destroy();
  }, 30000);

  it("a source the GPU wrote and that is gone before it could be read", async () => {
    const { device } = await run(async (device) => {
      const from = array(device, 2);
      gpuWrite(device, from, 0, 0, 0, W, H, 2, 7);
      const to = array(device, 3);
      copy(device, from, to, 2);
      from.destroy();
      gpuWrite(device, to, 0, 0, 2, 16, 16, 1, 8);
      return to;
    });
    device.destroy();
  }, 30000);

  it("a copy made while a checkpoint is reading its source", async () => {
    const { device } = await run(async (device) => {
      const from = array(device, 2);
      gpuWrite(device, from, 0, 0, 0, W, H, 1, 9);   // (a checkpoint starts reading it)
      await Promise.resolve();
      gpuWrite(device, from, 16, 16, 1, 32, 32, 1, 10);
      const to = array(device, 2);
      copy(device, from, to, 2);
      from.destroy();
      return to;
    });
    device.destroy();
  }, 30000);

  it("a copy out of a texture that is not kept is read back", async () => {
    let read = 0;
    const { device } = await run(async (device, durable) => {
      const from = device.createTexture({ size: [W, H, 1], format: "rgba8unorm", usage: USAGE });
      gpuWrite(device, from, 0, 0, 0, W, H, 1, 11);
      const to = array(device, 1);
      copy(device, from, to, 1);
      await durable?.settle();
      if (durable !== undefined) read = durable.stats.readBack;
      return to;
    });
    expect(read).toBe(W * H * 4);
    device.destroy();
  }, 30000);

  it("a copy that leaves a log that ran over is read back", async () => {
    const { device, durable } = await run(async (device, durable) => {
      const from = array(device, 2);
      gpuWrite(device, from, 0, 0, 0, W, H, 2, 12);
      await durable?.settle();
      const to = array(device, 2);
      copy(device, from, to, 2);
      // (more than the log may hold: its oldest entries go)
      const filler = device.createBuffer({ size: 4096, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      for (let i = 0; i < 8; i++) device.queue.writeBuffer(filler, 0, new Uint8Array(4096).fill(i));
      return to;
    }, { logLimitBytes: 8192, checkpoints: false });
    expect(durable.stats.logDropped).toBeGreaterThan(0);
    device.destroy();
  }, 30000);
});
