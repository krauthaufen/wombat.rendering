// A mipped atlas texture keeps its whole chain in the shader: the draw header's formatBits carry the pyramid's level
// count as the pool reserved it, and the generated shader reads that count back, so a far lookup on a large image
// reaches its smallest levels. The pool reserves every level (atlasPool.ts acquire, defaultMipCount): 11 for a
// 1024 x 512 image on a shared page, 13 for a 4096 x 2048 one on a page of its own; the shader's lod is clamped to the
// count it reads (atlasSampleLod: maxLod = numMips - 1).

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken } from "@aardworx/wombat.adaptive";
import { ITexture } from "../packages/rendering/src/core/texture.js";
import { ISampler } from "../packages/rendering/src/core/sampler.js";
import { buildHeapScene, type HeapDrawSpec, type HeapTextureSet } from "../packages/rendering/src/runtime/heapScene.js";
import { AtlasPool, defaultMipCount } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { createFramebufferSignature } from "../packages/rendering/src/resources/framebufferSignature.js";
import { MockGPU } from "./_mockGpu.js";
import { makeHeapTestEffectTextured } from "./_heapTestEffect.js";

if (typeof (globalThis as { GPUTextureUsage?: unknown }).GPUTextureUsage === "undefined") {
  (globalThis as Record<string, unknown>).GPUTextureUsage = {
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10,
  };
}
if (typeof (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage === "undefined") {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080,
    INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
  };
}
if (typeof (globalThis as { GPUShaderStage?: unknown }).GPUShaderStage === "undefined") {
  (globalThis as Record<string, unknown>).GPUShaderStage = { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };
}

const IDENTITY44 = (() => { const a = new Float64Array(16); a[0] = 1; a[5] = 1; a[10] = 1; a[15] = 1; return a; })();
const trafoIdentity = { forward: {
  toArray: () => IDENTITY44,
  copyTo: (dst: Float32Array | Float64Array | number[], off = 0): void => {
    if (Array.isArray(dst)) { for (let i = 0; i < 16; i++) dst[off + i] = IDENTITY44[i]!; }
    else dst.set(IDENTITY44, off);
  },
} } as unknown;

const sig = () => createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });

describe("heap atlas: a mipped texture's whole chain reaches the shader", () => {
  it.each([[1024, 512, 11], [4096, 2048, 13]])("a %i x %i image's %i levels: the header carries them and the shader reads them", (width, height, levels) => {
    const gpu = new MockGPU();
    const pool = new AtlasPool(gpu.device);
    const tex = ITexture.fromRaw({ data: new Uint8Array(width * height * 4), width, height, format: "rgba8unorm" });
    const acq = pool.acquire("rgba8unorm", AVal.constant(tex), width, height, { wantsMips: true })!;
    expect(acq.numMips).toBe(defaultMipCount(width, height));
    expect(acq.numMips).toBe(levels);
    const textures: HeapTextureSet & { kind: "atlas" } = {
      kind: "atlas", format: "rgba8unorm", pageId: acq.pageId,
      origin: acq.origin, size: acq.size, numMips: acq.numMips,
      sampler: ISampler.fromDescriptor({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" }),
      page: acq.page, poolRef: acq.ref, release: () => pool.release(acq.ref),
    };
    const spec: HeapDrawSpec = {
      effect: makeHeapTestEffectTextured(),
      inputs: {
        Positions: AVal.constant(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])),
        Normals: AVal.constant(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])),
        ModelTrafo: AVal.constant(trafoIdentity),
        Color: AVal.constant({ x: 1, y: 0, z: 0, w: 1 } as unknown),
        ViewProjTrafo: AVal.constant(trafoIdentity),
        LightLocation: AVal.constant({ x: 0, y: 0, z: 1 } as unknown),
      },
      indices: AVal.constant(new Uint32Array([0, 1, 2])),
      textures,
    };
    const scene = buildHeapScene(gpu.device, sig(), [spec], { atlasPool: pool });
    scene.update(AdaptiveToken.top);

    // The header's formatBits, at the texture-ref offset the bucket's layout gives.
    const writes = gpu.writeBufferCalls.filter((c) => /drawHeap/.test(c.buffer.label ?? ""));
    expect(writes.length).toBeGreaterThan(0);
    const w = writes[writes.length - 1]!;
    const data = w.data as ArrayBuffer | ArrayBufferView;
    const u32 = new Uint32Array(data instanceof ArrayBuffer ? data : data.buffer, (data instanceof ArrayBuffer ? 0 : data.byteOffset) + w.dataOffset, w.size / 4);
    type Field = { kind: string; textureSub?: string; byteOffset: number };
    const buckets = (scene as unknown as { _debug: { bucketsForTest(): readonly { layout: { drawHeaderFields: readonly Field[] } }[] } })._debug.bucketsForTest();
    const field = buckets[0]!.layout.drawHeaderFields.find((f) => f.kind === "texture-ref" && f.textureSub === "formatBits")!;
    const formatBits = u32[field.byteOffset / 4]!;

    // The count as every generated shader that samples the atlas reads it: `let numMips = (formatBits >> S) & M;`.
    const reads = gpu.shaderModules.flatMap((m) => [...String(m.code).matchAll(/let numMips = \(formatBits >> (\d+)u\) & 0x([0-9a-fA-F]+)u;/g)]);
    expect(reads.length).toBeGreaterThan(0);
    for (const [, shift, mask] of reads) {
      expect((formatBits >>> Number(shift)) & parseInt(mask!, 16)).toBe(levels);
    }
  });
});
