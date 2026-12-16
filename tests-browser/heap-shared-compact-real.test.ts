// Real-GPU test: a shared heap arena COMPACTED while a frame is recorded.
// One encoder records scene A's pass, then scene B lets go of most of what
// it holds and updates, which compacts the arena they share (live data
// moves to the front), then the frame is submitted. A's pass was recorded
// with A's draw headers as they were: the data it points at must still be
// what it draws, in this frame and the next. The arena then holds less
// than half of what it did: the buffer shrank, the old one kept for the
// frame already recorded against it.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { buildHeapScene, createHeapStorage, type HeapDrawSpec } from "@aardworx/wombat.rendering/runtime";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffect } from "../tests/_heapTestEffect.js";

const effect = makeHeapTestEffect();
const trafoId = AVal.constant(Trafo3d.identity) as unknown;
const uniforms = { ModelTrafo: trafoId, ViewProjTrafo: trafoId, LightLocation: new V3d(0, 0, 1) as unknown };
const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
const fbOpts = { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) } };

function tri(x0: number, x1: number, color: V4f, pad = 3): HeapDrawSpec {
  const p = new Float32Array(pad * 3);
  p.set([x0, -0.8, 0, x1, -0.8, 0, (x0 + x1) / 2, 0.8, 0]);
  return {
    effect, inputs: { Positions: AVal.constant(p), Color: color as unknown, ...uniforms },
    indices: AVal.constant(new Uint32Array([0, 1, 2])) as never,
  };
}

describe("heap: a shared arena compacted while a frame is recorded (real GPU)", () => {
  it("the pass recorded before the compaction draws what it drew", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    try {
      const storage = createHeapStorage(device);
      // B first: its large draws lie at the front of the arena, A's after them
      const sceneB = buildHeapScene(device, sig, [], { ...fbOpts, storage });
      const big = Array.from({ length: 8 }, () => sceneB.addDraw(tri(2, 3, new V4f(0, 1, 0, 1), 1 << 16)));
      sceneB.addDraw(tri(0.1, 0.9, new V4f(0, 0, 1, 1)));
      sceneB.update(AdaptiveToken.top);
      const sceneA = buildHeapScene(device, sig, [tri(-0.9, -0.1, new V4f(1, 0, 0, 1))], { ...fbOpts, storage });
      const W = 64, H = 32;
      const color = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const depth = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const frame = (between: () => void) => {
        const enc = device.createCommandEncoder();
        const draw = (scene: typeof sceneA, first: boolean) => {
          scene.update(AdaptiveToken.top);
          scene.encodeComputePrep(enc, AdaptiveToken.top);
          const pass = enc.beginRenderPass({
            colorAttachments: [{ view: color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: first ? "clear" : "load", storeOp: "store" }],
            depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: first ? "clear" : "load", depthStoreOp: "store" },
          });
          scene.encodeIntoPass(pass);
          pass.end();
        };
        draw(sceneA, true);
        between();
        draw(sceneB, false);
        device.queue.submit([enc.finish()]);
      };
      const check = async (what: string) => {
        await device.queue.onSubmittedWorkDone();
        const px = await readTexturePixels(device, color);
        const at = (x: number, y: number) => { const i = (y * W + x) * 4; return [px[i]!, px[i + 1]!, px[i + 2]!]; };
        expect(errors, what).toEqual([]);
        expect(at(16, 20), `${what}: A (left) red`).toEqual([255, 0, 0]);
        expect(at(48, 20), `${what}: B (right) blue`).toEqual([0, 0, 255]);
      };
      frame(() => {});
      await check("before");
      const compactionsBefore = sceneB.stats.compactions + sceneA.stats.compactions;
      const capBefore = storage.arena.attrs.chunk(0).capacity;
      frame(() => { for (const id of big) sceneB.removeDraw(id); });
      await check("the frame B compacts in");
      frame(() => {});
      await check("the frame after");
      // (the compaction did happen, in this frame or between the frames)
      expect(sceneB.stats.compactions + sceneA.stats.compactions).toBeGreaterThan(compactionsBefore);
      // and the room it freed went back to the device (the buffer shrank, mid-frame too)
      expect(storage.arena.attrs.chunk(0).capacity).toBeLessThan(capBefore / 2);
      sceneA.dispose(); sceneB.dispose(); storage.dispose(); color.destroy(); depth.destroy();
    } finally {
      device.destroy();
    }
  }, 60000);

  it("a scene disposed gives its room back at once, and the other still draws", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    try {
      const storage = createHeapStorage(device);
      const sceneA = buildHeapScene(device, sig, [tri(-0.9, -0.1, new V4f(1, 0, 0, 1))], { ...fbOpts, storage });
      sceneA.update(AdaptiveToken.top);
      // another camera's frame: much more than A, after it in the arena
      const sceneB = buildHeapScene(device, sig, Array.from({ length: 8 }, () => tri(2, 3, new V4f(0, 1, 0, 1), 1 << 16)), { ...fbOpts, storage });
      sceneB.update(AdaptiveToken.top);
      const held = storage.arena.attrs.chunk(0).capacity;
      expect(held).toBeGreaterThan(4 * 1024 * 1024);
      sceneB.dispose();
      // (no update of A in between: the room goes back with the dispose)
      expect(storage.arena.attrs.chunk(0).capacity).toBeLessThan(held / 4);
      const W = 64, H = 32;
      const color = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const depth = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const enc = device.createCommandEncoder();
      sceneA.update(AdaptiveToken.top);
      sceneA.encodeComputePrep(enc, AdaptiveToken.top);
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      sceneA.encodeIntoPass(pass);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      const px = await readTexturePixels(device, color);
      expect(errors).toEqual([]);
      const i = (20 * W + 16) * 4;
      expect([px[i], px[i + 1], px[i + 2]]).toEqual([255, 0, 0]);
      sceneA.dispose(); storage.dispose(); color.destroy(); depth.destroy();
    } finally {
      device.destroy();
    }
  }, 60000);
});
