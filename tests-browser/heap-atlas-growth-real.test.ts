// Real-GPU test: atlas pages that GROW while a frame is recorded. Two heap
// scenes share one atlas pool; scene A's pass (a red texture, left half) is
// recorded, then scene B takes on textures that do not fit the small first
// page, so the pages grow (a new array, the old one copied across), then B
// records (a blue texture, right half) and the frame is submitted. A's
// pass is bound to the array from before the growth: it has to live until
// the frame is done, and both halves draw their texture. A frame after it
// draws from the grown array.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { ITexture, ISampler } from "@aardworx/wombat.rendering/core";
import { buildHeapScene, createHeapStorage, type HeapDrawSpec, type HeapTextureSet } from "@aardworx/wombat.rendering/runtime";
import { AtlasPool, setAtlasPageSize } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffectTextured } from "../tests/_heapTestEffect.js";

const trafoId = AVal.constant(Trafo3d.identity) as unknown;
const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
const effect = makeHeapTestEffectTextured();
const sampler = ISampler.fromDescriptor({ magFilter: "nearest", minFilter: "nearest" });

function solid(r: number, g: number, b: number, n = 200): Uint8Array {
  const d = new Uint8Array(n * n * 4);
  for (let i = 0; i < n * n; i++) d.set([r, g, b, 255], i * 4);
  return d;
}

describe("heap atlas pages growing mid-frame (real GPU)", () => {
  it("a pass recorded before the growth and one after both draw their texture", async () => {
    setAtlasPageSize(4096);
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    try {
      const pool = new AtlasPool(device);
      const storage = createHeapStorage(device);
      const set = (data: Uint8Array): HeapTextureSet & { kind: "atlas" } => {
        const acq = pool.acquire("rgba8unorm", AVal.constant(ITexture.fromRaw({ data, width: 200, height: 200, format: "rgba8unorm" })), 200, 200,
          { source: { width: 200, height: 200, host: { kind: "raw", data } } })!;
        return { kind: "atlas", format: "rgba8unorm", pageId: acq.pageId, origin: acq.origin, size: acq.size, numMips: acq.numMips,
          sampler, page: acq.page, poolRef: acq.ref, release: () => pool.release(acq.ref) };
      };
      const quad = (x0: number, x1: number, tex: HeapTextureSet): HeapDrawSpec => ({
        effect,
        inputs: {
          Positions: new Float32Array([x0, -1, 0, x1, -1, 0, x0, 1, 0, x0, 1, 0, x1, -1, 0, x1, 1, 0]),
          Normals: new Float32Array(18),
          ModelTrafo: trafoId, ViewProjTrafo: trafoId, LightLocation: new V3d(0, 0, 1) as unknown,
          Color: new V4f(0.5, 0.5, 1, 1) as unknown,
        },
        indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
        textures: tex,
      });
      const opts = { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) }, atlasPool: pool, storage };
      const sceneA = buildHeapScene(device, sig, [quad(-1, 0, set(solid(255, 0, 0)))], opts);
      const sceneB = buildHeapScene(device, sig, [], opts);
      const sizeBefore = pool.pageSizeNow;
      expect(sizeBefore).toEqual({ width: 256, height: 256 });

      const W = 32, H = 16;
      const color = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const depth = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const frame = (between: () => void) => {
        const enc = device.createCommandEncoder();
        const draw = (scene: typeof sceneA, first: boolean) => {
          scene.update(AdaptiveToken.top);
          scene.encodeComputePrep(enc, AdaptiveToken.top);
          const pass = enc.beginRenderPass({
            colorAttachments: [{ view: color.createView(), clearValue: { r: 0, g: 1, b: 0, a: 1 }, loadOp: first ? "clear" : "load", storeOp: "store" }],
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
      const check = async () => {
        await device.queue.onSubmittedWorkDone();
        const px = await readTexturePixels(device, color);
        const at = (x: number, y: number) => { const i = (y * W + x) * 4; return [px[i]!, px[i + 1]!, px[i + 2]!]; };
        expect(errors).toEqual([]);
        for (const [x, y] of [[4, 8], [12, 4]] as const) { const [r, g, b] = at(x, y); expect(r, `left ${r},${g},${b}`).toBeGreaterThan(100); expect(b).toBe(0); }
        for (const [x, y] of [[20, 8], [28, 12]] as const) { const [r, g, b] = at(x, y); expect(r, `right ${r},${g},${b}`).toBe(0); expect(b).toBe(255); }
      };
      // mid-frame: B's textures grow the pages after A's pass was recorded
      frame(() => {
        for (let i = 0; i < 6; i++) sceneB.addDraw(quad(2, 3, set(solid(0, 255, 0)))); // (off screen)
        sceneB.addDraw(quad(0, 1, set(solid(0, 0, 255))));
      });
      expect(pool.pageSizeNow.width * pool.pageSizeNow.height).toBeGreaterThan(sizeBefore.width * sizeBefore.height);
      expect(pool.pagesFor("rgba8unorm").length).toBe(1);
      await check();
      // and a frame from the grown array
      frame(() => {});
      await check();
      sceneA.dispose(); sceneB.dispose(); storage.dispose(); color.destroy(); depth.destroy();
    } finally {
      device.destroy();
    }
  }, 60000);
});
