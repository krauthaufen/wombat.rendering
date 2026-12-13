// A durable device (real GPU): what was drawn before a loss is drawn the
// same after it, with the same handles, and changes made after it show.

// (first: on a browser without WebGPU this defines the GPU… constants the file uses)
import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { buildScene, differing, durableDevice, lose, plainDevice, readBuffer } from "./_durable.js";

const variants = [
  { store: "memory" as const, immediate: true },
  { store: "memory" as const, immediate: false },
  { store: "file" as const, immediate: true },
  { store: "file" as const, immediate: false },
];

describe.skipIf(isWebGL2Run)("durable device: a scene of plain WebGPU objects", () => {
  for (const { store, immediate } of variants) {
    it(`draws the same after a loss (${store} store, loss known ${immediate ? "at once" : "later"})`, async () => {
      const reference = buildScene(await plainDevice());
      const { device, durable } = await durableDevice(store);
      const scene = buildScene(device);

      reference.draw(); scene.draw();
      const before = await scene.read();
      expect(differing(before, await reference.read())).toBe(0);
      expect(before.some((byte, i) => i % 4 !== 3 && byte !== 0)).toBe(true);

      await lose(durable, immediate);
      scene.draw();
      expect(differing(await scene.read(), before)).toBe(0);

      // a change after the loss shows as it does without one
      for (const s of [reference, scene]) { s.setParams([0.5, 1, 0.25, 1], [0.1, -0.2], 0.25, 1); s.setTexel(1, 2, 3, [255, 0, 255, 255]); s.draw([0.1, 0.2, 0.3, 1]); }
      const changed = await scene.read();
      expect(differing(changed, await reference.read())).toBe(0);
      expect(differing(changed, before)).toBeGreaterThan(0);

      // and a second loss
      await lose(durable, immediate);
      scene.draw([0.1, 0.2, 0.3, 1]);
      expect(differing(await scene.read(), changed)).toBe(0);
      expect(durable.stats.restores).toBe(2);
      device.destroy();
      reference.device.destroy();
    }, 30000);
  }

  it("keeps what is created and written while there is no device", async () => {
    const reference = await plainDevice();
    const { device, durable } = await durableDevice();
    const make = (d: GPUDevice): GPUBuffer[] => {
      const a = d.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(a, 8, new Uint32Array([1, 2, 3, 4]));
      const b = d.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
      new Uint8Array(b.getMappedRange(8, 16)).fill(7);
      b.unmap();
      return [a, b];
    };
    const expected = await Promise.all(make(reference).map((buffer) => readBuffer(reference, buffer)));
    durable.simulateLoss(true);
    expect(durable.live).toBe(false);
    const made = make(device);
    await durable.whenLive();
    for (let i = 0; i < made.length; i++) expect(differing(await readBuffer(device, made[i]!), expected[i]!)).toBe(0);
    // and through one more loss
    await lose(durable, true);
    for (let i = 0; i < made.length; i++) expect(differing(await readBuffer(device, made[i]!), expected[i]!)).toBe(0);
    device.destroy();
    reference.destroy();
  }, 30000);
});
