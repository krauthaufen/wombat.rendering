// Two effects of ONE template that capture different colours are two
// programs: the heap must not draw both with the shader of the first.
// (`Effect.id` hashes the template; the captured value is baked into the
// emitted code.)

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { buildHeapScene, type HeapDrawSpec } from "@aardworx/wombat.rendering/runtime";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffectConstant } from "../tests/_heapTestEffect.js";

const trafoIdentity = AVal.constant(Trafo3d.identity) as unknown;

async function render(late: boolean): Promise<{ left: number[]; right: number[] }> {
  const device = await requestRealDevice();
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  try {
    const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
    const quad = (x0: number, x1: number) => new Float32Array([x0, -1, 0, x1, -1, 0, x0, 1, 0, x0, 1, 0, x1, -1, 0, x1, 1, 0]);
    const spec = (x0: number, x1: number, c: V4f): HeapDrawSpec => ({
      effect: makeHeapTestEffectConstant(c),
      inputs: {
        Positions: quad(x0, x1), Normals: quad(x0, x1),
        ModelTrafo: trafoIdentity, Color: new V4f(1, 1, 1, 1) as unknown,
        ViewProjTrafo: trafoIdentity, LightLocation: new V3d(0, 0, 1) as unknown,
      },
      indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
    });
    const red = spec(-1, 0, new V4f(1, 0, 0, 1)), green = spec(0, 1, new V4f(0, 1, 0, 1));
    const scene = buildHeapScene(device, sig, late ? [red] : [red, green], { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) } });
    if (late) scene.addDraw(green);
    const W = 16, H = 8;
    const colorTex = device.createTexture({ size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const depthTex = device.createTexture({ size: { width: W, height: H, depthOrArrayLayers: 1 }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    scene.update(AdaptiveToken.top);
    const enc = device.createCommandEncoder();
    scene.encodeComputePrep(enc, AdaptiveToken.top);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: colorTex.createView(), clearValue: { r: 0, g: 0, b: 1, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    scene.encodeIntoPass(pass);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const px = await readTexturePixels(device, colorTex);
    expect(errors).toEqual([]);
    const at = (x: number) => { const i = (4 * W + x) * 4; return [px[i]!, px[i + 1]!, px[i + 2]!]; };
    scene.dispose();
    return { left: at(4), right: at(12) };
  } finally {
    device.destroy();
  }
}

describe("heap: effects that differ only in a captured value", () => {
  it("draw their own colours when given together", async () => {
    expect(await render(false)).toEqual({ left: [255, 0, 0], right: [0, 255, 0] });
  }, 30000);
  it("draw their own colours when the second arrives later", async () => {
    expect(await render(true)).toEqual({ left: [255, 0, 0], right: [0, 255, 0] });
  }, 30000);
});
