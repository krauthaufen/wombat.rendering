// The heap path keeps a draw's depth clamp: a pipeline state with depth.clamp set makes a render pipeline with
// primitive.unclippedDepth where the device has depth-clip-control (as the prepared path does,
// preparedRenderObject.ts), so geometry beyond the near or far plane is clamped to it instead of cut away. Without the
// feature a pipeline asking for it would fail validation, so it is left out there. A target without a depth attachment
// clips at the near and far planes all the same, so the clamp holds there too, the pipeline still without depthStencil.

import "./_mockGpu.js";
import { describe, expect, it } from "vitest";
import { AVal, cval } from "@aardworx/wombat.adaptive";
import { buildHeapScene, type HeapDrawSpec } from "../packages/rendering/src/runtime/heapScene.js";
import type { PipelineState } from "../packages/rendering/src/core/pipelineState.js";
import { createFramebufferSignature } from "../packages/rendering/src/resources/framebufferSignature.js";
import { MockGPU } from "./_mockGpu.js";
import { makeHeapTestEffect } from "./_heapTestEffect.js";

const IDENTITY44 = (() => { const a = new Float64Array(16); a[0] = 1; a[5] = 1; a[10] = 1; a[15] = 1; return a; })();
const trafoIdentity = { forward: {
  toArray: () => IDENTITY44,
  copyTo: (dst: Float32Array | Float64Array | number[], off = 0): void => {
    if (Array.isArray(dst)) { for (let i = 0; i < 16; i++) dst[off + i] = IDENTITY44[i]!; }
    else dst.set(IDENTITY44, off);
  },
} } as unknown;

const sig = () => createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
const sigWithoutDepth = () => createFramebufferSignature({ colors: { outColor: "rgba8unorm" } });

function spec(clamp: boolean): HeapDrawSpec {
  const pipelineState: PipelineState = {
    rasterizer: { topology: cval<GPUPrimitiveTopology>("triangle-list"), cullMode: cval("none"), frontFace: cval<"ccw" | "cw">("ccw") },
    depth: { write: cval(true), compare: cval<GPUCompareFunction>("less"), clamp: cval(clamp) },
  };
  return {
    effect: makeHeapTestEffect(),
    pipelineState,
    inputs: {
      Positions: AVal.constant(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])),
      Normals: AVal.constant(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])),
      ModelTrafo: AVal.constant(trafoIdentity),
      Color: AVal.constant({ x: 1, y: 0, z: 0, w: 1 } as unknown),
      ViewProjTrafo: AVal.constant(trafoIdentity),
      LightLocation: AVal.constant({ x: 0, y: 0, z: 1 } as unknown),
    },
    indices: AVal.constant(new Uint32Array([0, 1, 2])),
  };
}

/** The render pipeline a heap scene of one draw makes, on a device with `features`, into a target of `signature`. */
function pipelineOf(clamp: boolean, features: string[], signature = sig()): GPURenderPipelineDescriptor {
  const gpu = new MockGPU();
  (gpu.device as unknown as { features: Set<string> }).features = new Set(features);
  const before = gpu.pipelines.length;
  buildHeapScene(gpu.device, signature, [spec(clamp)]);
  expect(gpu.pipelines.length - before).toBe(1);
  return gpu.pipelines[gpu.pipelines.length - 1]!;
}
const primitiveOf = (clamp: boolean, features: string[]): GPUPrimitiveState => pipelineOf(clamp, features).primitive!;

describe("the heap path's depth clamp", () => {
  it("makes the pipeline unclipped where the device has depth-clip-control", () => {
    expect(primitiveOf(true, ["depth-clip-control"]).unclippedDepth).toBe(true);
  });

  it("leaves it out where the device has not the feature", () => {
    expect(primitiveOf(true, []).unclippedDepth).toBeUndefined();
  });

  it("and for a draw that asks for no clamp", () => {
    expect(primitiveOf(false, ["depth-clip-control"]).unclippedDepth).toBeUndefined();
  });

  it("holds into a target without a depth attachment, the pipeline still without depthStencil", () => {
    const pipeline = pipelineOf(true, ["depth-clip-control"], sigWithoutDepth());
    expect(pipeline.primitive!.unclippedDepth).toBe(true);
    expect(pipeline.depthStencil).toBeUndefined();
  });

  it("and there too is left out for a draw that asks for no clamp", () => {
    const pipeline = pipelineOf(false, ["depth-clip-control"], sigWithoutDepth());
    expect(pipeline.primitive!.unclippedDepth).toBeUndefined();
    expect(pipeline.depthStencil).toBeUndefined();
  });
});
