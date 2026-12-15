// Real-GPU test: atlas textures read in the VERTEX stage. Each draw looks
// up its colour in a 4×1 table texture per vertex (`textureLoad` at the
// table's last texel, found by `textureSize`; or texel 3 in a helper
// function) and the fragment stage only passes it on. Left half reads a
// table whose last texel is red, right half one whose last texel is blue.
// Validates the vertex-stage atlas rewrite, the atlas helpers in the VS
// module, and the atlas page bindings' VERTEX visibility (a wrong BGL is a
// validation error, caught below).

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { ITexture, ISampler } from "@aardworx/wombat.rendering/core";
import { buildHeapScene, type HeapDrawSpec, type HeapTextureSet } from "@aardworx/wombat.rendering/runtime";
import { AtlasPool } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffectVertexTable } from "../tests/_heapTestEffect.js";
import { makeVertexTableHelperEffect } from "../tests/_heapVertexTableEffect.js";

const trafoIdentity = AVal.constant(Trafo3d.identity) as unknown;
const v3 = (x: number, y: number, z: number) => new V3d(x, y, z) as unknown;
const v4 = (x: number, y: number, z: number, w: number) => new V4f(x, y, z, w) as unknown;

/** A 4×1 table: grey, then `last` in its last texel. */
function table(last: [number, number, number]): Uint8Array {
  const t = new Uint8Array(4 * 4).fill(128);
  t.set([...last, 255], 12);
  return t;
}

function quadPos(xMin: number, xMax: number): Float32Array {
  return new Float32Array([xMin, -1, 0, xMax, -1, 0, xMin, 1, 0, xMin, 1, 0, xMax, -1, 0, xMax, 1, 0]);
}

describe("heap: atlas textures read in the vertex stage, real GPU", () => {
  for (const helperRight of [false, true]) {
    it(`left entry read red, right ${helperRight ? "helper" : "entry"} read blue`, async () => {
      const device = await requestRealDevice();
      const errors: GPUError[] = [];
      device.onuncapturederror = (e) => errors.push(e.error);
      try {
        const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
        const pool = new AtlasPool(device);
        const sampler = ISampler.fromDescriptor({ magFilter: "nearest", minFilter: "nearest" });
        const acquire = (data: Uint8Array) => pool.acquire(
          "rgba8unorm", AVal.constant(ITexture.fromRaw({ data, width: 4, height: 1, format: "rgba8unorm" })), 4, 1,
          { source: { width: 4, height: 1, host: { kind: "raw", data } } },
        );
        const textures = (acq: ReturnType<typeof acquire>): HeapTextureSet & { kind: "atlas" } => ({
          kind: "atlas", format: "rgba8unorm", pageId: acq.pageId, origin: acq.origin, size: acq.size,
          numMips: acq.numMips, sampler, page: acq.page, poolRef: acq.ref, release: () => pool.release(acq.ref),
        });
        const red = acquire(table([255, 0, 0])), blue = acquire(table([0, 0, 255]));
        const idx = new Uint32Array([0, 1, 2, 3, 4, 5]);
        const entryInputs = (x0: number, x1: number) => ({
          Positions: quadPos(x0, x1), ModelTrafo: trafoIdentity,
          ViewProjTrafo: trafoIdentity, LightLocation: v3(0, 0, 1), Color: v4(1, 1, 1, 1),
        });
        const draws: HeapDrawSpec[] = [
          { effect: makeHeapTestEffectVertexTable("entry"), inputs: entryInputs(-1, 0), indices: idx, textures: textures(red) },
          helperRight
            ? { effect: makeVertexTableHelperEffect(), inputs: { Positions: quadPos(0, 1) }, indices: idx, textures: textures(blue) }
            : { effect: makeHeapTestEffectVertexTable("entry"), inputs: entryInputs(0, 1), indices: idx, textures: textures(blue) },
        ];
        const scene = buildHeapScene(device, sig, draws, {
          fragmentOutputLayout: { locations: new Map([["outColor", 0]]) },
          atlasPool: pool,
        });

        const W = 32, H = 16;
        const colorTex = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        const depthTex = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
        scene.update(AdaptiveToken.top);
        const enc = device.createCommandEncoder();
        scene.encodeComputePrep(enc, AdaptiveToken.top);
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), clearValue: { r: 0, g: 1, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
          depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
        });
        scene.encodeIntoPass(pass);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const pixels = await readTexturePixels(device, colorTex);
        if (errors.length > 0) throw new Error("GPU errors:\n  " + errors.map(e => (e as { message?: string }).message ?? String(e)).join("\n  "));

        const at = (x: number, y: number) => { const i = (y * W + x) * 4; return [pixels[i]!, pixels[i + 1]!, pixels[i + 2]!]; };
        for (const [x, y] of [[4, 8], [12, 4]] as const) expect(at(x, y), `left@${x},${y}`).toEqual([255, 0, 0]);
        for (const [x, y] of [[20, 8], [28, 12]] as const) expect(at(x, y), `right@${x},${y}`).toEqual([0, 0, 255]);

        scene.dispose(); colorTex.destroy(); depthTex.destroy();
      } finally {
        device.destroy();
      }
    }, 30000);
  }
});
