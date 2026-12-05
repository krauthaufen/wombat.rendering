// A heap scene on a durable device as an application has it (real GPU):
// what the scene's compute passes wrote is not read back, the scene runs
// them again after a restore. Asserted against the same scene on a plain
// device: the picture is the same after a loss, changes made after it
// show, and the heap's own buffers are not read back frame after frame.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { buildHeapScene, type HeapDrawSpec, type BoundsLike } from "../packages/rendering/src/runtime/heapScene.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { MemoryStore, durableOf, requestDurableDevice } from "../packages/rendering/src/durable/index.js";
import { makeHeapTestEffect, makeHeapTestEffectMvp } from "../tests/_heapTestEffect.js";
import { differing, lose, readTexture } from "./_durable.js";

const W = 96, H = 96, SIDE = 12, COUNT = SIDE * SIDE;

interface Built {
  device: GPUDevice;
  colors: ReturnType<typeof cval<unknown>>[];
  models: ReturnType<typeof cval<unknown>>[];
  view: ReturnType<typeof cval<unknown>>;
  frame(): Promise<Uint8Array>;
  dispose(): void;
}

function build(device: GPUDevice, derived: boolean): Built {
  const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const effect = derived ? makeHeapTestEffectMvp() : makeHeapTestEffect();
  const s = 2 / SIDE, e = 0.8 * s;
  const positions = new Float32Array([0, 0, 0, e, 0, 0, 0, e, 0, 0, e, 0, e, 0, 0, e, e, 0]);
  const box: aval<BoundsLike> = AVal.constant({ min: { x: 0, y: 0, z: 0 }, max: { x: e, y: e, z: 0 } });
  const place = (i: number, dx = 0): unknown => Trafo3d.translation(new V3d(-1 + s * (i % SIDE) + dx, -1 + s * Math.floor(i / SIDE), 0));
  const colors = Array.from({ length: COUNT }, (_, i) => cval(new V4f((i % 7) / 7, (i % 5) / 5, (i % 3) / 3, 1) as unknown));
  const models = Array.from({ length: COUNT }, (_, i) => cval(place(i)));
  const view = cval(Trafo3d.identity as unknown);
  const identity = AVal.constant(Trafo3d.identity) as unknown;
  const draws = colors.map((color, i) => ({
    effect,
    inputs: derived
      ? { Positions: positions, ModelTrafo: models[i], ViewTrafo: view, ProjTrafo: identity, Color: color }
      : { Positions: positions, ModelTrafo: models[i], ViewProjTrafo: view, Color: color, LightLocation: AVal.constant(new V3d(0, 0, 1)) },
    indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
    bounds: box,
  }) as unknown as HeapDrawSpec);
  const scene = buildHeapScene(device, sig, draws, { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) } });
  const color = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depth = device.createTexture({ size: [W, H], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  return {
    device, colors, models, view,
    async frame() {
      scene.update(AdaptiveToken.top);
      const enc = device.createCommandEncoder();
      scene.encodeComputePrep(enc, AdaptiveToken.top);
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      scene.encodeIntoPass(pass);
      pass.end();
      device.queue.submit([enc.finish()]);
      return readTexture(device, color);
    },
    dispose() { scene.dispose(); },
  };
}

describe("durable device: a heap scene, as an application has it", () => {
  for (const derived of [false, true]) for (const immediate of [true, false]) {
    it(`${derived ? "derived uniforms" : "plain uniforms"}, culled, loss known ${immediate ? "at once" : "later"}`, async () => {
      const adapter = (await navigator.gpu.requestAdapter())!;
      const plain = build(await adapter.requestDevice(), derived);
      const device = await requestDurableDevice({ store: new MemoryStore(), checkpointBytesPerSecond: Infinity });
      const durable = durableOf(device)!;
      const errors: string[] = [];
      device.onuncapturederror = (event) => errors.push(event.error.message);
      const scene = build(device, derived);
      const both = async (what: string): Promise<Uint8Array> => {
        const [expected, got] = [await plain.frame(), await scene.frame()];
        expect(differing(got, expected), what).toBe(0);
        return got;
      };
      const change = (n: number): void => {
        for (const s of [plain, scene]) transact(() => {
          for (let k = 0; k < 9; k++) {
            const i = (n * 31 + k * 13) % COUNT;
            s.colors[i]!.value = new V4f(((n + k) % 5) / 5, ((n * 3 + k) % 4) / 4, 1, 1) as unknown;
            // some move out of view and back
            s.models[i]!.value = Trafo3d.translation(new V3d(-1 + (2 / SIDE) * (i % SIDE) + ((n + k) % 3 === 0 ? 5 : 0), -1 + (2 / SIDE) * Math.floor(i / SIDE), 0)) as unknown;
          }
          if (n % 4 === 3) s.view.value = Trafo3d.translation(new V3d(((n % 8) - 4) / 40, 0, 0)) as unknown;
        });
      };

      const first = await both("the first frame");
      expect(first.some((byte, i) => i % 4 !== 3 && byte !== 0)).toBe(true);
      for (let n = 1; n <= 12; n++) {
        change(n);
        const before = await both(`frame ${n}`);
        if (n % 3 !== 0) continue;
        // an idle scene comes back the same
        await lose(durable, immediate);
        expect(differing(await scene.frame(), before), `after the loss at frame ${n}`).toBe(0);
        // and the next change shows as it does without a loss
        change(100 + n);
        await both(`the change after the loss at frame ${n}`);
      }
      // lost with changes pending
      change(50);
      durable.simulateLoss(true);
      change(51);
      await both("changes made while there was no device");

      expect(errors).toEqual([]);
      // the heap's buffers are read after their grow copies, not frame after frame
      await durable.settle();
      const heap = [...durable.readBackBy].filter(([label]) => label.startsWith("heap") || label.startsWith("derivedUniforms"));
      const size = (label: string): number => heap.find(([l]) => l === label)?.[1] ?? 0;
      for (const [label] of heap) expect(size(label), `read back of ${label}: ${JSON.stringify(heap)}`).toBeLessThanOrEqual(8 << 20);
      scene.dispose(); plain.dispose();
      device.destroy(); plain.device.destroy();
    }, 60000);
  }
});
