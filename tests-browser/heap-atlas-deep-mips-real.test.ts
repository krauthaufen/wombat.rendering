// The levels of a mipped atlas texture past the seventh, on a real GPU.
// A 512 x 512 image, its left quarter red and the rest blue, has 10
// levels; read at uv (0.9, 0.5) every level down to 2 x 2 is blue there,
// and the last one (1 x 1) is the image's average. A shader that stops
// at level 6 returns blue for level 9 too.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { ITexture } from "@aardworx/wombat.rendering/core";
import { ISampler } from "@aardworx/wombat.rendering/core";
import {
  buildHeapScene, type HeapDrawSpec, type HeapTextureSet,
} from "@aardworx/wombat.rendering/runtime";
import { AtlasPool } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";

import { makeHeapTestEffectLevel } from "../tests/_heapTestEffect.js";

// Real wombat.base values — `ModelTrafo` is a §7 derived passthrough that
// needs an actual `aval<Trafo3d>` (see heap-scene-megacall.test.ts).
const trafoIdentity = AVal.constant(Trafo3d.identity) as unknown;
const v3 = (x: number, y: number, z: number) => new V3d(x, y, z) as unknown;
const v4 = (x: number, y: number, z: number, w: number) => new V4f(x, y, z, w) as unknown;


describe("heap atlas: the deep mip levels", () => {
  it("an explicit level reaches the last one of a 512 texture", async () => {
    const got = new Map<number, number[]>();
    let levels = 0;
    for (const lod of [0, 5, 6, 7, 8, 9]) {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push(e.error.message);
    const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
    const N = 512;
    const data = new Uint8Array(N * N * 4);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = (y * N + x) * 4;
      if (x < N / 4) data[i] = 255; else data[i + 2] = 255;
      data[i + 3] = 255;
    }
    const tex = ITexture.fromRaw({ data, width: N, height: N, format: "rgba8unorm" });
    const pool = new AtlasPool(device);
    const acq = pool.acquire("rgba8unorm", AVal.constant(tex), N, N, { wantsMips: true, source: { width: N, height: N, host: { kind: "raw", data } } })!;
    const sampler = ISampler.fromDescriptor({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
    const textures: HeapTextureSet = { kind: "atlas", format: "rgba8unorm", pageId: acq.pageId, origin: acq.origin, size: acq.size,
      numMips: acq.numMips, sampler, page: acq.page, poolRef: acq.ref, release: () => pool.release(acq.ref) } as never;
    const pos = new Float32Array([-1,-1,0, 1,-1,0, -1,1,0, -1,1,0, 1,-1,0, 1,1,0]);
    const draws: HeapDrawSpec[] = [{
      effect: makeHeapTestEffectLevel(),
      inputs: { Positions: pos, Normals: pos, ModelTrafo: trafoIdentity, Color: v4(0.9, 0.5, lod, 1), ViewProjTrafo: trafoIdentity, LightLocation: v3(0, 0, 1) },
      indices: new Uint32Array([0, 1, 2, 3, 4, 5]), textures,
    }];
    const scene = buildHeapScene(device, sig, draws, { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) }, atlasPool: pool });
    const W = 8, H = 8;
    const colorTex = device.createTexture({ size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const depthTex = device.createTexture({ size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    for (let frame = 0; frame < 3; frame++) {
      scene.update(AdaptiveToken.top);
      const enc = device.createCommandEncoder();
      scene.encodeComputePrep(enc, AdaptiveToken.top);
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: colorTex.createView(), clearValue: { r: 0, g: 1, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      scene.encodeIntoPass(pass);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const px = await readTexturePixels(device, colorTex);
    const i = (4 * W + 4) * 4;
    expect(errors).toEqual([]);
    levels = acq.numMips;
    got.set(lod, [px[i]!, px[i + 1]!, px[i + 2]!]);
    device.destroy();
    }
    expect(levels).toBe(10);
    for (const lod of [0, 5, 6, 7, 8]) expect(got.get(lod), `level ${lod}`).toEqual([0, 0, 255]);
    const last = got.get(9)!;
    expect(Math.abs(last[0]! - 64), `level 9: ${last}`).toBeLessThanOrEqual(2);
    expect(last[1]).toBe(0);
    expect(Math.abs(last[2]! - 191), `level 9: ${last}`).toBeLessThanOrEqual(2);
  }, 60000);
});
