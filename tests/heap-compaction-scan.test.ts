// A compaction moves the index regions, so the draw tables are uploaded again, and the uploaded records
// hold no first emit: the scan must run after it also when nothing was added or removed since the last frame.
import { describe, expect, it } from "vitest";
import { AdaptiveToken } from "@aardworx/wombat.adaptive";
import { buildHeapScene, type HeapDrawSpec } from "@aardworx/wombat.rendering/runtime";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { MockGPU } from "./_mockGpu.js";
import { makeHeapTestEffect } from "./_heapTestEffect.js";

const identity = (() => { const a = new Float64Array(16); a[0] = a[5] = a[10] = a[15] = 1; return a; })();
const trafo = { forward: { copyTo: (dst: Float32Array, off: number) => { dst.set(identity, off); } } } as unknown;
const effect = makeHeapTestEffect();

function draw(vertices: number): HeapDrawSpec {
  return {
    effect,
    inputs: {
      Positions: new Float32Array(3 * vertices), Normals: new Float32Array(3 * vertices), ModelTrafo: trafo,
      Color: { x: 1, y: 0, z: 0, w: 1 } as unknown, ViewProjTrafo: trafo, LightLocation: { x: 0, y: 0, z: 1 } as unknown,
    },
    indices: Uint32Array.from({ length: vertices }, (_, i) => i),
  };
}

describe("heap compaction", () => {
  it("scans the draw tables it uploads again", () => {
    const gpu = new MockGPU();
    const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
    const scene = buildHeapScene(gpu.device, sig, [], {
      fragmentOutputLayout: { locations: new Map([["outColor", 0]]) }, enableDerivedUniforms: false,
    });
    const frame = () => {
      const [tables, scans] = [gpu.writeBufferCalls.length, gpu.computePasses.length];
      scene.update(AdaptiveToken.top);
      scene.encodeComputePrep(gpu.device.createCommandEncoder(), AdaptiveToken.top);
      return {
        tables: gpu.writeBufferCalls.slice(tables).filter((w) => /drawTable$/.test((w.buffer as unknown as { label?: string }).label ?? "")).length,
        scans: gpu.computePasses.slice(scans).filter((pass) => pass.dispatches.length > 0).length,
      };
    };
    const first = scene.addDraw(draw(9));
    scene.addDraw(draw(3));
    scene.addDraw(draw(6));
    frame();
    scene.removeDraw(first);
    frame();
    expect(frame()).toEqual({ tables: 0, scans: 0 });
    (scene as unknown as { _debug: { forceCompact(): number } })._debug.forceCompact();
    expect(scene.stats.compactions).toBe(1);
    expect(frame()).toEqual({ tables: 1, scans: 1 });
    scene.dispose();
  });
});
