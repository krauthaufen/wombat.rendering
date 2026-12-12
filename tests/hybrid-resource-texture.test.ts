// A texture that is an AdaptiveResource (an offscreen target's colour, say)
// is acquired while a draw of the scene uses it and released when the draw
// or the scene goes: its ref-count is what tells the resource it is in use.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cset, transact, ChangeableHashSetOps as CSet, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3f, V4f } from "@aardworx/wombat.base";
import {
  BufferView, ElementType, ISampler, ITexture, PipelineState, RenderTree, asAttributeProvider, asUniformProvider,
  type DrawCall, type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { AdaptiveResource } from "../packages/rendering/src/core/adaptiveResource.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { compileHybridScene } from "../packages/rendering/src/runtime/hybridScene.js";
import { withTextureFormats } from "../packages/rendering/src/core/textureFormats.js";
import { MockGPU } from "./_mockGpu.js";
import { makeHeapTestEffectThreeTextures } from "./_heapTestEffect.js";

const g = globalThis as Record<string, unknown>;
g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008, INDEX: 0x0010, VERTEX: 0x0020,
  UNIFORM: 0x0040, STORAGE: 0x0080, INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
};
g.GPUShaderStage ??= { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };

class Target extends AdaptiveResource<ITexture> {
  constructor(private readonly texture: GPUTexture) { super(); }
  protected create(): void { /* counted by refCount */ }
  protected destroy(): void { /* counted by refCount */ }
  compute(_t: AdaptiveToken): ITexture { return ITexture.fromGPU(this.texture); }
}

const plain = makeHeapTestEffectThreeTextures();
const sig = () => createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
const sampler = AVal.constant(ISampler.fromDescriptor({ magFilter: "linear", minFilter: "linear" }));

function object(t: aval<ITexture>, effect = plain): RenderObject {
  let textures = HashMap.empty<string, aval<ITexture>>();
  for (const name of ["checker", "detail", "mask"]) textures = textures.add(name, t).add(`${name}_view`, t);
  return {
    effect,
    pipelineState: PipelineState.constant({ rasterizer: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" }, depth: { write: true, compare: "less" } }),
    vertexAttributes: asAttributeProvider(HashMap.empty<string, BufferView>()
      .add("Positions", BufferView.ofArray(new Float32Array(12).fill(1), { elementType: ElementType.V4f }))
      .add("Normals", BufferView.ofArray(new Float32Array(9).fill(0.5), { elementType: ElementType.V3f }))),
    uniforms: asUniformProvider(HashMap.empty<string, aval<unknown>>()
      .add("ModelTrafo", AVal.constant(Trafo3d.identity) as aval<unknown>)
      .add("ViewProjTrafo", AVal.constant(Trafo3d.identity) as aval<unknown>)
      .add("LightLocation", AVal.constant(new V3f(0, 0, 1)) as aval<unknown>)
      .add("Color", AVal.constant(new V4f(1, 1, 1, 1)) as aval<unknown>)),
    textures,
    samplers: HashMap.empty<string, aval<ISampler>>().add("checker", sampler).add("detail", sampler).add("mask", sampler),
    indices: BufferView.ofArray(new Uint32Array([0, 1, 2]), { elementType: ElementType.U32 }),
    drawCall: AVal.constant<DrawCall>({ kind: "indexed", indexCount: 3, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }),
  };
}

describe("hybrid — a texture that is an AdaptiveResource", () => {
  const setup = (effect = plain) => {
    const gpu = new MockGPU();
    const target = new Target(gpu.device.createTexture({ size: [64, 64], format: "rgba8unorm", usage: 0x14 }));
    const ro = RenderTree.leaf(object(target, effect));
    const objects = cset<RenderTree>(new Set([ro]));
    const scene = compileHybridScene(gpu.device, sig(), RenderTree.unorderedFromSet(objects), {});
    return { target, ro, objects, scene };
  };

  it("is acquired while a draw uses it, and released when the draw is removed", () => {
    const { target, ro, objects, scene } = setup();
    scene.update(AdaptiveToken.top);
    expect(target.refCount).toBeGreaterThan(0);
    transact(() => { CSet.remove(objects, ro); });
    scene.update(AdaptiveToken.top);
    expect(target.refCount).toBe(0);
  });

  it("is released when the scene is disposed", () => {
    const { target, scene } = setup();
    scene.update(AdaptiveToken.top);
    expect(target.refCount).toBeGreaterThan(0);
    scene.dispose();
    expect(target.refCount).toBe(0);
  });

  it("is acquired and released the same when the effect declares a format for it", () => {
    const { target, scene } = setup(withTextureFormats(makeHeapTestEffectThreeTextures(), { checker: "rgba8unorm-srgb" }));
    scene.update(AdaptiveToken.top);
    expect(target.refCount).toBe(3);
    scene.dispose();
    expect(target.refCount).toBe(0);
  });
});
