// Real-GPU test for DERIVED MODES on the heap path: pipeline state as a
// function of a draw's uniforms, decided on the GPU.
//
// The rule: a model trafo that mirrors (negative determinant) turns the
// winding of its triangles around, so the cull mode is flipped for it:
//
//   const det = determinant(mat3(u.ModelTrafo));
//   return det < 0 ? flip(declared) : declared;
//
// Two quads with the same geometry, the right one mirrored into place.
// With back-face culling declared and no rule the mirrored one is culled;
// with the rule both are drawn, and both stay heap draws.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import {
  IBuffer, ITexture, ISampler, ElementType, PipelineState, RenderTree,
  type BufferView, type DrawCall, type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { AttributeProvider, UniformProvider } from "../packages/rendering/src/core/provider.js";
import { compileHybridScene } from "../packages/rendering/src/runtime/hybridScene.js";
import type { DerivedModeRule } from "../packages/rendering/src/runtime/derivedModes/rule.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffect } from "../tests/_heapTestEffect.js";

const Tf32 = { kind: "Float", width: 32 } as const;
const Ti32 = { kind: "Int", signed: true, width: 32 } as const;
const Tbool = { kind: "Bool" } as const;
const Tmat4 = { kind: "Matrix", element: Tf32, rows: 4, cols: 4 } as const;
const Tmat3 = { kind: "Matrix", element: Tf32, rows: 3, cols: 3 } as const;
/* eslint-disable @typescript-eslint/no-explicit-any */
const ci = (value: number): any => ({ kind: "Const", value: { kind: "Int", signed: true, value }, type: Ti32 });
const u = (name: string, type: unknown): any => ({ kind: "ReadInput", scope: "Uniform", name, type });
const detVar: any = { kind: "Var", var: { name: "det", type: Tf32, mutable: false }, type: Tf32 };
const declared = u("declared", Ti32);
// cull modes: none 0, front 1, back 2
const flipped: any = {
  kind: "Conditional", type: Ti32,
  cond: { kind: "Eq", lhs: declared, rhs: ci(2), type: Tbool },
  ifTrue: ci(1),
  ifFalse: { kind: "Conditional", type: Ti32, cond: { kind: "Eq", lhs: declared, rhs: ci(1), type: Tbool }, ifTrue: ci(2), ifFalse: declared },
};
const body: any = { kind: "Sequential", body: [
  { kind: "Declare", var: { name: "det", type: Tf32, mutable: false }, init: { kind: "Expr", value:
    { kind: "Determinant", type: Tf32, value: { kind: "ConvertMatrix", type: Tmat3, value: u("ModelTrafo", Tmat4) } } } },
  { kind: "ReturnValue", value: {
    kind: "Conditional", type: Ti32,
    cond: { kind: "Lt", lhs: detVar, rhs: { kind: "Const", value: { kind: "Float", value: 0 }, type: Tf32 }, type: Tbool },
    ifTrue: flipped, ifFalse: declared,
  } },
] };
const entry: any = { kind: "Entry", entry: { name: "rule", stage: "compute", inputs: [], outputs: [], arguments: [], returnType: Ti32, body, decorations: [] } };
function cullRule(d: aval<"none" | "front" | "back"> | "none" | "front" | "back"): DerivedModeRule<"cull"> {
  return {
    __derivedModeRule: true, axis: "cull",
    expr: { id: "mirror-flips-cull", template: { types: [], values: [entry] } as any, holes: {} as any, avalHoles: {} as any, dumpIR: () => "" } as any,
    declared: d,
  };
}

const W = 40, H = 8;
// a quad over x in [0.1, 0.9], counter-clockwise seen from +z
const pos = new Float32Array([0.1, -1, 0, 0.9, -1, 0, 0.1, 1, 0, 0.1, 1, 0, 0.9, -1, 0, 0.9, 1, 0]);
const view = (a: Float32Array): BufferView =>
  ({ buffer: AVal.constant(IBuffer.fromHost(a.buffer as ArrayBuffer)), offset: 0, stride: 12, elementType: ElementType.V3f });

function quad(model: aval<Trafo3d>, color: V4f, rule: DerivedModeRule<"cull"> | undefined): RenderObject {
  return {
    effect: makeHeapTestEffect(),
    pipelineState: PipelineState.constant({
      rasterizer: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
      depth: { write: true, compare: "less-equal" },
    }),
    vertexAttributes: AttributeProvider.ofObject({ Positions: view(pos), Normals: view(new Float32Array(18)) }),
    uniforms: UniformProvider.ofObject({
      ModelTrafo: model, ViewProjTrafo: AVal.constant(Trafo3d.identity),
      Color: AVal.constant(color), LightLocation: AVal.constant(new V3d(0, 0, 1)),
    }),
    textures: HashMap.empty<string, aval<ITexture>>(),
    samplers: HashMap.empty<string, aval<ISampler>>(),
    ...(rule !== undefined ? { modeRules: { cull: rule } } : {}),
    drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
  } as RenderObject;
}

async function frame(device: GPUDevice, scene: ReturnType<typeof compileHybridScene>): Promise<{ left: number[]; right: number[] }> {
  const colorTex = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depthTex = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  for (let k = 0; k < 2; k++) {
    scene.update(AdaptiveToken.top);
    const enc = device.createCommandEncoder();
    scene.encodeComputePrep(enc, AdaptiveToken.top);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: colorTex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    scene.encodeIntoPass(pass, AdaptiveToken.top);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
  const px = await readTexturePixels(device, colorTex);
  const at = (x: number) => { const o = (4 * W + x) * 4; return [px[o]!, px[o + 1]!, px[o + 2]!]; };
  colorTex.destroy(); depthTex.destroy();
  return { left: at(10), right: at(30) };
}

const RED = new V4f(1, 0, 0, 1), GREEN = new V4f(0, 1, 0, 1);
const R = [255, 0, 0], G = [0, 255, 0], K = [0, 0, 0];
const sig = () => createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
// the right quad: the same geometry mirrored in x; the left one: moved over
const toLeft = Trafo3d.translation(new V3d(-1, 0, 0));
const mirrored = Trafo3d.scaling(-1, 1, 1).mul(Trafo3d.translation(new V3d(1, 0, 0)));

describe("derived modes on the heap path (real GPU)", () => {
  it("without a rule the mirrored quad is culled", async () => {
    const device = await requestRealDevice();
    try {
      const scene = compileHybridScene(device, sig(), RenderTree.unordered(
        RenderTree.leaf(quad(AVal.constant(toLeft), RED, undefined)),
        RenderTree.leaf(quad(AVal.constant(mirrored), GREEN, undefined)),
      ), {});
      expect(await frame(device, scene)).toEqual({ left: R, right: K });
    } finally { device.destroy(); }
  });

  it("the rule flips the cull mode of the mirrored quad: both are drawn, as heap draws", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
    try {
      const rule = cullRule("back");
      const scene = compileHybridScene(device, sig(), RenderTree.unordered(
        RenderTree.leaf(quad(AVal.constant(toLeft), RED, rule)),
        RenderTree.leaf(quad(AVal.constant(mirrored), GREEN, rule)),
      ), {});
      const got = await frame(device, scene);
      expect({ got, errors, legacy: scene.__legacyCount(), heap: scene.heapTotalDraws() })
        .toEqual({ got: { left: R, right: G }, errors: [], legacy: 0, heap: 2 });
      expect(errors).toEqual([]);
    } finally { device.destroy(); }
  });

  it("follows a model trafo that changes, and the declared mode", async () => {
    const device = await requestRealDevice();
    try {
      const model = cval<Trafo3d>(mirrored);
      const declaredMode = cval<"none" | "front" | "back">("back");
      const rule = cullRule(declaredMode);
      const scene = compileHybridScene(device, sig(), RenderTree.unordered(
        RenderTree.leaf(quad(AVal.constant(toLeft), RED, rule)),
        RenderTree.leaf(quad(model, GREEN, rule)),
      ), {});
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      // not mirrored any more (moved to the right half as it is): still drawn
      transact(() => { model.value = Trafo3d.identity; });
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      // front faces culled: nothing of either is left
      transact(() => { declaredMode.value = "front"; });
      expect(await frame(device, scene)).toEqual({ left: K, right: K });
      // mirrored again: flipped to "back", and it is its back that faces us
      transact(() => { model.value = mirrored; });
      expect(await frame(device, scene)).toEqual({ left: K, right: K });
      // no culling declared: nothing to flip, both drawn
      transact(() => { declaredMode.value = "none"; });
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      // from three slots to two (a slot stays that no record is routed to) and back
      transact(() => { declaredMode.value = "front"; model.value = Trafo3d.identity; });
      expect(await frame(device, scene)).toEqual({ left: K, right: K });
      transact(() => { declaredMode.value = "back"; });
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      transact(() => { model.value = mirrored; });
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      transact(() => { declaredMode.value = "none"; });
      expect(await frame(device, scene)).toEqual({ left: R, right: G });
      expect(scene.__legacyCount(), "no legacy draw").toBe(0);
    } finally { device.destroy(); }
  });
});
