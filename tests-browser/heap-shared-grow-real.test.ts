// Real-GPU test: a shared heap arena that grows WHILE a frame is being
// recorded. One encoder records scene A's pass, then scene B takes on new
// geometry, which grows the arena they share, then records its own pass, and
// the frame is submitted (a render task of two commands, each its own heap
// scene on one `HeapStorage`, does exactly this). Scene A's pass is bound to
// the arena buffer from before the grow: that buffer has to live until the
// frame is submitted, and A must still draw what it drew.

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

/** A triangle at x in [x0, x1], its position array padded to `pad` vertices (arena bytes). */
function tri(x0: number, x1: number, color: V4f, pad = 3): HeapDrawSpec {
  const p = new Float32Array(pad * 3);
  p.set([x0, -0.8, 0, x1, -0.8, 0, (x0 + x1) / 2, 0.8, 0]);
  return {
    effect, inputs: { Positions: AVal.constant(p), Color: color as unknown, ...uniforms },
    indices: AVal.constant(new Uint32Array([0, 1, 2])) as never,
  };
}

describe("heap: a shared arena growing while a frame is recorded (real GPU)", () => {
  it("the earlier pass keeps its buffer until the frame is submitted, and draws", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    try {
      const storage = createHeapStorage(device);
      const sceneA = buildHeapScene(device, sig, [tri(-0.9, -0.1, new V4f(1, 0, 0, 1))], { ...fbOpts, storage });
      const sceneB = buildHeapScene(device, sig, [tri(0.1, 0.9, new V4f(0, 0, 1, 1))], { ...fbOpts, storage });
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
      frame(() => {});
      await device.queue.onSubmittedWorkDone();
      const before = storage.arena.attrs.totalUsedBytes();
      // ~1 MB of new geometry for B: far past the arena's 64 KB start, so it grows mid-frame.
      frame(() => { sceneB.addDraw(tri(0.3, 0.7, new V4f(0, 1, 0, 1), 1 << 16)); });
      await device.queue.onSubmittedWorkDone();
      expect(storage.arena.attrs.totalUsedBytes()).toBeGreaterThan(before + (1 << 19));
      const px = await readTexturePixels(device, color);
      expect(errors).toEqual([]);
      // A's triangle (left) still drawn, red
      const at = (x: number, y: number) => { const i = (y * W + x) * 4; return [px[i]!, px[i + 1]!, px[i + 2]!]; };
      expect(at(16, 20)[0]).toBeGreaterThan(0);
      expect(at(16, 20)[2]).toBe(0);
      sceneA.dispose(); sceneB.dispose(); storage.dispose(); color.destroy(); depth.destroy();
    } finally {
      device.destroy();
    }
  }, 60000);
});
