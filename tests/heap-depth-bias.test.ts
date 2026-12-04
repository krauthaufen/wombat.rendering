// The heap path keeps a draw's depth bias: a pipeline state with rasterizer.depthBias makes a render pipeline whose
// depthStencil carries depthBias, depthBiasSlopeScale and depthBiasClamp, as the prepared path does
// (preparedRenderObject.ts). The bias is part of the mode key, so draws that differ only in their bias get a pipeline
// each, and a changed bias moves its draw to a pipeline with the new one. Without it a decal or an overlay meant to win
// against the surface it lies on (a slope-scaled bias) fights that surface's depth instead.

import "./_mockGpu.js";
import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, cval, transact } from "@aardworx/wombat.adaptive";
import { buildHeapScene, type HeapDrawSpec } from "../packages/rendering/src/runtime/heapScene.js";
import type { DepthBiasState, PipelineState } from "../packages/rendering/src/core/pipelineState.js";
import { createFramebufferSignature } from "../packages/rendering/src/resources/framebufferSignature.js";
import { decodeModeKey, encodeModeKey } from "../packages/rendering/src/runtime/pipelineCache/bitfield.js";
import { DEFAULT_DESCRIPTOR } from "../packages/rendering/src/runtime/pipelineCache/descriptor.js";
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

function spec(effect: ReturnType<typeof makeHeapTestEffect>, bias: ReturnType<typeof cval<DepthBiasState | undefined>> | undefined): HeapDrawSpec {
  const pipelineState: PipelineState = {
    rasterizer: {
      topology: cval<GPUPrimitiveTopology>("triangle-list"), cullMode: cval("none"), frontFace: cval<"ccw" | "cw">("ccw"),
      ...(bias !== undefined ? { depthBias: bias } : {}),
    },
    depth: { write: cval(false), compare: cval<GPUCompareFunction>("greater-equal") },
  };
  return {
    effect,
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

const biasOf = (pipeline: GPURenderPipelineDescriptor) => {
  const ds = pipeline.depthStencil!;
  return { constant: ds.depthBias, slopeScale: ds.depthBiasSlopeScale, clamp: ds.depthBiasClamp };
};

describe("the heap path's depth bias", () => {
  it("reaches the draw's pipeline", () => {
    const gpu = new MockGPU();
    const scene = buildHeapScene(gpu.device, sig(), [spec(makeHeapTestEffect(), cval<DepthBiasState | undefined>({ constant: 2, slopeScale: 6, clamp: 0.5 }))]);
    scene.update(AdaptiveToken.top);
    expect(gpu.pipelines.map(biasOf)).toEqual([{ constant: 2, slopeScale: 6, clamp: 0.5 }]);
  });

  it("is left out of a pipeline whose draw asks for none", () => {
    const gpu = new MockGPU();
    const scene = buildHeapScene(gpu.device, sig(), [spec(makeHeapTestEffect(), undefined)]);
    scene.update(AdaptiveToken.top);
    expect(gpu.pipelines.map(biasOf)).toEqual([{ constant: undefined, slopeScale: undefined, clamp: undefined }]);
  });

  it("gives two draws that differ only in their bias a pipeline each, with their own", () => {
    const gpu = new MockGPU();
    const effect = makeHeapTestEffect();
    const scene = buildHeapScene(gpu.device, sig(), [
      spec(effect, cval<DepthBiasState | undefined>({ constant: 0, slopeScale: 6, clamp: 0 })),
      spec(effect, cval<DepthBiasState | undefined>({ constant: 0, slopeScale: -6, clamp: 0 })),
    ]);
    scene.update(AdaptiveToken.top);
    expect(gpu.pipelines.map((p) => biasOf(p).slopeScale).sort()).toEqual([-6, 6]);
  });

  it("follows a changed bias into a pipeline with the new one", () => {
    const gpu = new MockGPU();
    const bias = cval<DepthBiasState | undefined>({ constant: 0, slopeScale: 6, clamp: 0 });
    const scene = buildHeapScene(gpu.device, sig(), [spec(makeHeapTestEffect(), bias)]);
    scene.update(AdaptiveToken.top);
    transact(() => { bias.value = { constant: 0, slopeScale: 12, clamp: 0 }; });
    scene.update(AdaptiveToken.top);
    expect(biasOf(gpu.pipelines[gpu.pipelines.length - 1]!)).toEqual({ constant: 0, slopeScale: 12, clamp: 0 });
  });

  it("round-trips through the mode key, and a zero bias keys as none", () => {
    const depth = { write: false, compare: "greater-equal" as GPUCompareFunction, clamp: false };
    const biased = { ...DEFAULT_DESCRIPTOR, depth: { ...depth, bias: { constant: -3, slopeScale: 1.25, clamp: 0.01 } } };
    expect(decodeModeKey(encodeModeKey(biased)).depth!.bias).toEqual({ constant: -3, slopeScale: 1.25, clamp: Math.fround(0.01) });
    expect(encodeModeKey({ ...DEFAULT_DESCRIPTOR, depth: { ...depth, bias: { constant: 0, slopeScale: 0, clamp: 0 } } }))
      .toBe(encodeModeKey({ ...DEFAULT_DESCRIPTOR, depth }));
  });
});
