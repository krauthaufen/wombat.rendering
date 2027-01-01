// Real-GPU test: what a draw on the heap path is built from may change after
// it is first drawn, and the picture has to follow. The heap adapter read
// some of it once: the draw call's instance count (lines drawn as one
// instance per segment showed their first segments only), the draw call's
// base vertex, and the sampler's value.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V2f, V3d, V3f, V4f } from "@aardworx/wombat.base";
import { effect, vertex, fragment } from "@aardworx/wombat.shader";
import {
  IBuffer, ITexture, ISampler, ElementType, PipelineState, RenderTree,
  type BufferView, type DrawCall, type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { AttributeProvider, UniformProvider } from "../packages/rendering/src/core/provider.js";
import { compileHybridScene } from "../packages/rendering/src/runtime/hybridScene.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";
import { makeHeapTestEffect, makeHeapTestEffectTextured } from "../tests/_heapTestEffect.js";

const instancedVS = vertex((v: { Position: V2f; Offset: V2f; Tint: V3f }) => ({
  gl_Position: new V4f(v.Position.x + v.Offset.x, v.Position.y, 0.0, 1.0),
  v_color: v.Tint,
}));
const instancedFS = fragment((v: { v_color: V3f }) => ({ outColor: new V4f(v.v_color.x, v.v_color.y, v.v_color.z, 1.0) }));

const W = 40, H = 8, COLUMNS = 4;
const state = PipelineState.constant({
  rasterizer: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" },
  depth: { write: true, compare: "less-equal" },
});

/** Draws `tree` and hands back the red, green and blue of the middle of each of the 4 columns. */
async function harness(device: GPUDevice, tree: RenderTree, heapEnabled?: aval<boolean>) {
  const errors: GPUError[] = [];
  device.onuncapturederror = (e) => errors.push(e.error);
  const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const scene = compileHybridScene(device, sig, tree, heapEnabled !== undefined ? { heapEnabled } : {});
  const colorTex = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depthTex = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const columns = async (): Promise<[number, number, number][]> => {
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
    if (errors.length > 0) throw new Error("GPU errors: " + errors.map((e) => (e as { message?: string }).message).join("; "));
    const px = await readTexturePixels(device, colorTex);
    return Array.from({ length: COLUMNS }, (_, k) => {
      const at = (4 * W + Math.floor((k + 0.5) * W / COLUMNS)) * 4;
      return [px[at]!, px[at + 1]!, px[at + 2]!] as [number, number, number];
    });
  };
  return { columns, path: () => (scene.heapTotalDraws() > 0 ? "heap" : "legacy") };
}
/** Which columns are drawn at all. */
const drawn = (cs: [number, number, number][]): boolean[] => cs.map((c) => c[0] + c[1] + c[2] > 100);

describe("a heap draw follows what changes after it was first drawn (real GPU)", () => {
  for (const first of [0, 1, 2]) {
    it(`instance count: ${first} → 4 → 1 → 3 instances`, async () => {
      const device = await requestRealDevice();
      try {
        // the first column, once per instance, moved a column further each time
        const quad = new Float32Array([-1, -1, -0.5, -1, -1, 1, -1, 1, -0.5, -1, -0.5, 1]);
        const count = cval(first);
        const view = (buffer: aval<IBuffer>, stride: number, elementType: ElementType): BufferView => ({ buffer, offset: 0, stride, elementType });
        const ro = {
          effect: effect(instancedVS, instancedFS),
          pipelineState: state,
          vertexAttributes: AttributeProvider.ofObject({ Position: view(AVal.constant(IBuffer.fromHost(quad.buffer)), 8, ElementType.V2f) }),
          instanceAttributes: AttributeProvider.ofObject({
            Offset: view(count.map((n) => IBuffer.fromHost(new Float32Array(Array.from({ length: n }, (_, i) => [i * 0.5, 0]).flat()).buffer)), 8, ElementType.V2f),
            Tint: view(count.map((n) => IBuffer.fromHost(new Float32Array(Array.from({ length: n }, () => [1, 0, 0]).flat()).buffer)), 12, ElementType.V3f),
          }),
          uniforms: UniformProvider.empty,
          textures: HashMap.empty(),
          samplers: HashMap.empty(),
          drawCall: count.map((instanceCount): DrawCall => ({ kind: "non-indexed", vertexCount: 6, instanceCount, firstVertex: 0, firstInstance: 0 })),
        } as unknown as RenderObject;
        const h = await harness(device, RenderTree.leaf(ro));
        const seen: [number, number][] = [];
        const look = async (n: number) => { seen.push([n, drawn(await h.columns()).filter((d) => d).length]); };
        await look(first);
        for (const n of [4, 1, 3]) { transact(() => { count.value = n; }); await look(n); }
        expect(seen, `path ${h.path()}`).toEqual([[first, first], [4, 4], [1, 1], [3, 3]]);
        expect(h.path()).toBe("heap");
      } finally { device.destroy(); }
    });
  }

  for (const asserted of [false, true]) it(`base vertex${asserted ? " (object asserted heap-eligible)" : ""}: the same indices draw the column the draw call points them at`, async () => {
    const device = await requestRealDevice();
    try {
      // 4 columns of 4 vertices each; the indices name the first column's
      const pos: number[] = [];
      for (let k = 0; k < COLUMNS; k++) { const x0 = -1 + k * 0.5, x1 = x0 + 0.5; pos.push(x0, -1, 0, x1, -1, 0, x0, 1, 0, x1, 1, 0); }
      const positions = new Float32Array(pos);
      const base = cval(0);
      const view = (a: Float32Array): BufferView => ({ buffer: AVal.constant(IBuffer.fromHost(a.buffer)), offset: 0, stride: 12, elementType: ElementType.V3f });
      const ro = {
        effect: makeHeapTestEffect(),
        pipelineState: state,
        vertexAttributes: AttributeProvider.ofObject({ Positions: view(positions), Normals: view(new Float32Array(positions.length)) }),
        uniforms: UniformProvider.ofObject({
          ModelTrafo: AVal.constant(Trafo3d.identity), ViewProjTrafo: AVal.constant(Trafo3d.identity),
          Color: AVal.constant(new V4f(1, 0, 0, 1)), LightLocation: AVal.constant(new V3d(0, 0, 1)),
        }),
        textures: HashMap.empty(),
        samplers: HashMap.empty(),
        indices: { buffer: AVal.constant(IBuffer.fromHost(new Uint32Array([0, 1, 2, 2, 1, 3]).buffer)), offset: 0, stride: 4, elementType: ElementType.U32 },
        drawCall: base.map((k): DrawCall => ({ kind: "indexed", indexCount: 6, instanceCount: 1, firstIndex: 0, baseVertex: 4 * k, firstInstance: 0 })),
        ...(asserted ? { heapAsserted: true } : {}),
      } as unknown as RenderObject;
      const h = await harness(device, RenderTree.leaf(ro));
      const seen: [number, number][] = [];
      const look = async (k: number) => { seen.push([k, drawn(await h.columns()).indexOf(true)]); };
      await look(0);
      for (const k of [2, 3, 1]) { transact(() => { base.value = k; }); await look(k); }
      expect(seen, `path ${h.path()}`).toEqual([[0, 0], [2, 2], [3, 3], [1, 1]]);
      expect(h.path()).toBe("heap");
    } finally { device.destroy(); }
  });

  it("sampler: a texture read between two texels follows the filter", async () => {
    const device = await requestRealDevice();
    try {
      // left half black, right half white; read at u = 0.45: the black texel, or a third of the way to the white one
      const N = 4, data = new Uint8Array(N * N * 4);
      for (let i = 0; i < N * N; i++) { const v = i % N < N / 2 ? 0 : 255; data.set([v, v, v, 255], i * 4); }
      const tex = AVal.constant(ITexture.fromRaw({ data, width: N, height: N, format: "rgba8unorm" }));
      const filter = cval<GPUFilterMode>("nearest");
      const sampler = filter.map((f) => ISampler.fromDescriptor({ magFilter: f, minFilter: f, addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" }));
      const positions = new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, 1, 0]);
      const view = (a: Float32Array): BufferView => ({ buffer: AVal.constant(IBuffer.fromHost(a.buffer)), offset: 0, stride: 12, elementType: ElementType.V3f });
      const ro = {
        effect: makeHeapTestEffectTextured(),
        pipelineState: state,
        vertexAttributes: AttributeProvider.ofObject({ Positions: view(positions), Normals: view(new Float32Array(positions.length)) }),
        uniforms: UniformProvider.ofObject({
          ModelTrafo: AVal.constant(Trafo3d.identity), ViewProjTrafo: AVal.constant(Trafo3d.identity),
          // (the effect reads the texture at Color.xy and multiplies with Color)
          Color: AVal.constant(new V4f(0.45, 0.5, 1, 1)), LightLocation: AVal.constant(new V3d(0, 0, 1)),
        }),
        textures: HashMap.empty<string, aval<ITexture>>().add("checker", tex).add("checker_view", tex),
        samplers: HashMap.empty<string, aval<ISampler>>().add("checker", sampler),
        drawCall: AVal.constant<DrawCall>({ kind: "non-indexed", vertexCount: 6, instanceCount: 1, firstVertex: 0, firstInstance: 0 }),
      } as unknown as RenderObject;
      const heapEnabled = cval(true);
      const h = await harness(device, RenderTree.leaf(ro), heapEnabled);
      const blue = async (): Promise<number> => (await h.columns())[1]![2];
      const seen: [string, boolean][] = [];
      const look = async (f: string) => { const b = await blue(); seen.push([f, b > 30 && b < 200]); };
      await look("nearest");
      for (const f of ["linear", "nearest", "linear"] as const) { transact(() => { filter.value = f; }); await look(f); }
      // (true: a blend of the two texels)
      expect(seen, `path ${h.path()}`).toEqual([["nearest", false], ["linear", true], ["nearest", false], ["linear", true]]);
      expect(h.path()).toBe("heap");
      // changed while the object is off the heap: the draw it comes back with has the new filter
      transact(() => { heapEnabled.value = false; });
      await h.columns();
      expect(h.path()).toBe("legacy");
      transact(() => { filter.value = "nearest"; });
      await h.columns();
      transact(() => { heapEnabled.value = true; });
      seen.length = 0;
      await look("nearest");
      expect(seen, `path ${h.path()}`).toEqual([["nearest", false]]);
      expect(h.path()).toBe("heap");
    } finally { device.destroy(); }
  });
});
