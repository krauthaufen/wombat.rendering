// Real-GPU test: helper functions that read per-draw uniforms, on the heap
// path (see tests/_heapHelperEffect.ts).
//
// A helper called from the vertex stage used to leave the fragment stage
// without the draw index: pipeline creation failed with "The fragment
// input at location N doesn't have a corresponding vertex output" and
// nothing was drawn.
//
// Two draws share one effect and differ in every uniform:
//   LEFT   quad authored around x = 0, moved to the left half by
//          uOffset * uScale.x = (-1, 0) * 0.5; colour (1, 0, 0) * 0.5
//   RIGHT  moved to the right half by (0.25, 0) * 2; colour (0, 0.25, 0.5) * 2
// so a helper that read the other draw's value (or none) shows.

import { describe, expect, it } from "vitest";
import { AdaptiveToken } from "@aardworx/wombat.adaptive";
import { V4f } from "@aardworx/wombat.base";
import { buildHeapScene, type HeapDrawSpec } from "../packages/rendering/src/runtime/heapScene.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHelperEffect, type HelperWhere } from "../tests/_heapHelperEffect.js";

const v4 = (x: number, y: number, z: number, w: number) => new V4f(x, y, z, w) as unknown;

describe("heap: helper functions that read per-draw uniforms (real GPU)", () => {
  for (const where of ["none", "vertex", "fragment", "both", "nested"] as HelperWhere[]) {
    it(`helper in "${where}": both draws are drawn with their own uniforms`, async () => {
      try { globalThis.localStorage?.clear(); } catch { /* no storage */ }
      const device = await requestRealDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      try {
        const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
        // x in [-0.4, 0.4], the whole height
        const quad = new Float32Array([-0.4, -1, 0, 0.4, -1, 0, -0.4, 1, 0, -0.4, 1, 0, 0.4, -1, 0, 0.4, 1, 0]);
        const idx = new Uint32Array([0, 1, 2, 3, 4, 5]);
        const effect = makeHelperEffect(where);
        const draws: HeapDrawSpec[] = [
          { effect, indices: idx, inputs: { Positions: quad, uOffset: v4(-1, 0, 0, 0), uScale: v4(0.5, 0, 0, 0), uColor: v4(1, 0, 0, 1) } },
          { effect, indices: idx, inputs: { Positions: quad, uOffset: v4(0.25, 0, 0, 0), uScale: v4(2, 0, 0, 0), uColor: v4(0, 0.25, 0.5, 1) } },
        ];
        const scene = buildHeapScene(device, sig, draws, { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) } });
        const W = 32, H = 8;
        const colorTex = device.createTexture({
          size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "rgba8unorm",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const depthTex = device.createTexture({
          size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        scene.update(AdaptiveToken.top);
        const enc = device.createCommandEncoder();
        scene.encodeComputePrep(enc, AdaptiveToken.top);
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
          depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store" },
        });
        scene.encodeIntoPass(pass);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const pixels = await readTexturePixels(device, colorTex);
        const at = (x: number, y: number) => { const o = (y * W + x) * 4; return [pixels[o]!, pixels[o + 1]!, pixels[o + 2]!]; };
        expect(errors).toEqual([]);
        // LEFT: centre x = -0.5 → pixel 8; RIGHT: centre x = 0.5 → pixel 24; nothing in the middle
        const near = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]!) <= 1);
        expect(near(at(8, 4), [128, 0, 0]), `left ${at(8, 4)}`).toBe(true);
        expect(near(at(24, 4), [0, 128, 255]), `right ${at(24, 4)}`).toBe(true);
        expect(at(16, 4)).toEqual([0, 0, 0]);
      } finally {
        device.destroy();
      }
    });
  }
});
