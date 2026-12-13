// Compute primitive on real GPU. Builds `ComputeShader`s (single
// compute stage, peer of `Effect`) and dispatches them via the
// imperative `ComputeInputBinding`. Three scenarios:
//
//   1. Storage buffer write: `out[i] = i + something`.
//   2. Same as 1, but `something` arrives via a uniform block.
//   3. Storage texture write: image-fill kernel writing
//      `(x, y, 0, 1)` per texel into an `rgba8unorm` storage texture.

import { describe, expect, it } from "vitest";
import { parseShader, type EntryRequest } from "@aardworx/wombat.shader/frontend";
import { computeShader, type ComputeShader } from "@aardworx/wombat.shader";
import {
  Tu32, type Module, type Type, type ValueDef,
} from "@aardworx/wombat.shader/ir";
import {
  prepareComputeShader,
  type DispatchSize,
} from "@aardworx/wombat.rendering/resources";
import { requestRealDevice } from "./_realGpu.js";

const SIZE = 64;

function buildBufferShader(): ComputeShader {
  const source = `
    declare const out_buffer: number[];

    /** @workgroupSize 8 1 1 */
    export function csMain(b: ComputeBuiltins): void {
      const i = b.globalInvocationId.x as i32;
      out_buffer[i] = ((i + 1000) as u32);
    }
  `;
  const storageBuffer: ValueDef = {
    kind: "StorageBuffer",
    binding: { group: 0, slot: 0 },
    name: "out_buffer",
    layout: {
      kind: "Array",
      element: { kind: "Int", signed: false, width: 32 },
      length: SIZE,
    },
    access: "read",
  };
  const externalTypes = new Map<string, Type>();
  externalTypes.set("out_buffer", storageBuffer.layout);
  const entries: EntryRequest[] = [{ name: "csMain", stage: "compute" }];
  const parsed = parseShader({ source, entries, externalTypes });
  const merged: Module = { ...parsed, values: [storageBuffer, ...parsed.values] };
  return computeShader(merged);
}

function buildBufferShaderWithUniform(): ComputeShader {
  const source = `
    declare const out_buffer: number[];
    declare const offset: u32;

    /** @workgroupSize 8 1 1 */
    export function csMain(b: ComputeBuiltins): void {
      const i = b.globalInvocationId.x as i32;
      out_buffer[i] = ((i as u32) + offset);
    }
  `;
  const storageBuffer: ValueDef = {
    kind: "StorageBuffer",
    binding: { group: 0, slot: 0 },
    name: "out_buffer",
    layout: {
      kind: "Array",
      element: { kind: "Int", signed: false, width: 32 },
      length: SIZE,
    },
    access: "read",
  };
  // UniformDecl carries its own group/slot/buffer; same `buffer`
  // name groups members into one UBO at that binding.
  const uniform: ValueDef = {
    kind: "Uniform",
    uniforms: [
      { name: "offset", type: Tu32, group: 0, slot: 1, buffer: "params" },
    ],
  };
  const externalTypes = new Map<string, Type>();
  externalTypes.set("out_buffer", storageBuffer.layout);
  externalTypes.set("offset", Tu32);
  const entries: EntryRequest[] = [{ name: "csMain", stage: "compute" }];
  const parsed = parseShader({ source, entries, externalTypes });
  const merged: Module = {
    ...parsed,
    values: [storageBuffer, uniform, ...parsed.values],
  };
  return computeShader(merged);
}

const TEX_DIM = 8;

function buildStorageTextureShader(): ComputeShader {
  // Image-fill kernel: every workgroup invocation writes one texel
  // with `(x, y, 0, 1)` (normalised 0..1 in x/y, 0 in b, 1 in a).
  const source = `
    declare const out: StorageTexture2D<"rgba8unorm", "write">;

    /** @workgroupSize 8 8 1 */
    export function csMain(b: ComputeBuiltins): void {
      const x = b.globalInvocationId.x as i32;
      const y = b.globalInvocationId.y as i32;
      const r = (x as f32) / ${TEX_DIM - 1}.0;
      const g = (y as f32) / ${TEX_DIM - 1}.0;
      textureStore(out, new V2i(x, y), new V4f(r, g, 0.0, 1.0));
    }
  `;
  const stex: ValueDef = {
    kind: "Sampler",
    binding: { group: 0, slot: 0 },
    name: "out",
    type: {
      kind: "StorageTexture",
      target: "2d",
      format: "rgba8unorm",
      access: "write",
      arrayed: false,
    },
  };
  const externalTypes = new Map<string, Type>();
  externalTypes.set("out", stex.type);

  const entries: EntryRequest[] = [{ name: "csMain", stage: "compute" }];
  const parsed = parseShader({ source, entries, externalTypes });
  const merged: Module = { ...parsed, values: [stex, ...parsed.values] };
  return computeShader(merged);
}

describe("compute primitive — real GPU", () => {
  it("storage buffer dispatch fills out_buffer with gid+1000", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const prepared = prepareComputeShader(device, buildBufferShader(), { label: "compute-buf" });
      const storage = device.createBuffer({
        size: SIZE * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const binding = prepared.createInputBinding();
      binding.setBuffer("out_buffer", storage);
      const groups: DispatchSize = { x: SIZE / 8, y: 1, z: 1 };
      await prepared.dispatch(binding, groups);

      const data = await readbackU32(device, storage, SIZE);
      expect(errors).toEqual([]);
      for (let i = 0; i < SIZE; i++) expect(data[i]).toBe(i + 1000);

      binding.dispose();
      storage.destroy();
    } finally {
      device.destroy();
    }
  }, 30000);

  it("uniform-block input is routed through setUniform", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const prepared = prepareComputeShader(device, buildBufferShaderWithUniform(), { label: "compute-ubo" });
      const storage = device.createBuffer({
        size: SIZE * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const binding = prepared.createInputBinding();
      binding.setBuffer("out_buffer", storage);
      binding.setUniform("offset", 4242);
      await prepared.dispatch(binding, { x: SIZE / 8, y: 1, z: 1 });

      const data = await readbackU32(device, storage, SIZE);
      expect(errors).toEqual([]);
      for (let i = 0; i < SIZE; i++) expect(data[i]).toBe(i + 4242);

      // Re-dispatch with a different offset; same buffer, no re-binding.
      binding.setUniform("offset", 1);
      await prepared.dispatch(binding, { x: SIZE / 8, y: 1, z: 1 });
      const data2 = await readbackU32(device, storage, SIZE);
      for (let i = 0; i < SIZE; i++) expect(data2[i]).toBe(i + 1);

      binding.dispose();
      storage.destroy();
    } finally {
      device.destroy();
    }
  }, 30000);

  it("storage-texture write emits the expected per-texel pattern", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const prepared = prepareComputeShader(device, buildStorageTextureShader(), { label: "compute-stex" });
      const tex = device.createTexture({
        size: { width: TEX_DIM, height: TEX_DIM, depthOrArrayLayers: 1 },
        format: "rgba8unorm",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        label: "stex.out",
      });
      const binding = prepared.createInputBinding();
      binding.setStorageTexture("out", tex);
      await prepared.dispatch(binding, { x: 1, y: 1, z: 1 });

      const pixels = await readTexture(device, tex);
      expect(errors).toEqual([]);
      for (let y = 0; y < TEX_DIM; y++) {
        for (let x = 0; x < TEX_DIM; x++) {
          const i = (y * TEX_DIM + x) * 4;
          const expR = Math.round((x / (TEX_DIM - 1)) * 255);
          const expG = Math.round((y / (TEX_DIM - 1)) * 255);
          expect(Math.abs(pixels[i + 0]! - expR)).toBeLessThanOrEqual(1);
          expect(Math.abs(pixels[i + 1]! - expG)).toBeLessThanOrEqual(1);
          expect(pixels[i + 2]).toBe(0);
          expect(pixels[i + 3]).toBe(255);
        }
      }

      binding.dispose();
      tex.destroy();
    } finally {
      device.destroy();
    }
  }, 30000);
});

// A shader from source plus its resources: storage buffers (element type, access) and storage textures.
function build(
  source: string,
  buffers: Record<string, Type>,
  textures: Record<string, { format: string; access: "read" | "write" }> = {},
): ComputeShader {
  const values: ValueDef[] = [];
  const externalTypes = new Map<string, Type>();
  let slot = 0;
  for (const [name, element] of Object.entries(buffers)) {
    const layout: Type = { kind: "Array", element, length: "runtime" };
    values.push({ kind: "StorageBuffer", binding: { group: 0, slot: slot++ }, name, layout, access: "read" });
    externalTypes.set(name, layout);
  }
  for (const [name, t] of Object.entries(textures)) {
    const type = { kind: "StorageTexture", target: "2d", format: t.format, access: t.access, arrayed: false } as unknown as Type;
    values.push({ kind: "Sampler", binding: { group: 0, slot: slot++ }, name, type });
    externalTypes.set(name, type);
  }
  const parsed = parseShader({ source, entries: [{ name: "csMain", stage: "compute" }], externalTypes });
  return computeShader({ ...parsed, values: [...values, ...parsed.values] });
}
const Tf32: Type = { kind: "Float", width: 32 };
const Tv4f: Type = { kind: "Vector", element: Tf32, dim: 4 };

describe("compute primitive — what a shader may do", () => {
  it("writes where it decides, vector elements, two dimensions of invocations", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const W = 16, H = 8, N = W * H;
      const prepared = prepareComputeShader(device, build(`
        declare const dst: V4f[];
        /** @workgroupSize 4 4 1 */
        export function csMain(b: ComputeBuiltins): void {
          const x = b.globalInvocationId.x as i32;
          const y = b.globalInvocationId.y as i32;
          const i = y * ${W} + x;
          dst[${N - 1} - i] = new V4f(x as f32, y as f32, (b.localInvocationId.x as f32) + 0.5, b.workgroupId.y as f32);
        }`, { dst: Tv4f }), { label: "scatter" });
      const dst = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const binding = prepared.createInputBinding().setBuffer("dst", dst);
      await prepared.dispatch(binding, { x: W / 4, y: H / 4, z: 1 });
      const out = new Float32Array((await readbackU32(device, dst, N * 4)).buffer);
      expect(errors).toEqual([]);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const o = (N - 1 - (y * W + x)) * 4;
        expect([out[o], out[o + 1], out[o + 2], out[o + 3]]).toEqual([x, y, (x % 4) + 0.5, Math.floor(y / 4)]);
      }
      binding.dispose(); dst.destroy();
    } finally { device.destroy(); }
  }, 30000);

  it("two outputs, an early return, a buffer read and written in one dispatch", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const N = 64;
      const prepared = prepareComputeShader(device, build(`
        declare const a: number[];
        declare const b: number[];
        /** @workgroupSize 8 1 1 */
        export function csMain(g: ComputeBuiltins): void {
          const i = g.globalInvocationId.x as i32;
          const old = a[i];
          a[i] = old * (3 as u32);
          if (i % 2 == 1) { return; }
          b[i] = old + a[${N - 1} - i];
        }`, { a: Tu32, b: Tu32 }), { label: "two-sites" });
      const mk = (init: Uint32Array) => {
        const buf = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buf, 0, init);
        return buf;
      };
      const a0 = Uint32Array.from({ length: N }, (_, i) => i + 1);
      const a = mk(a0), b = mk(new Uint32Array(N).fill(7));
      const binding = prepared.createInputBinding().setBuffer("a", a).setBuffer("b", b);
      await prepared.dispatch(binding, { x: N / 8, y: 1, z: 1 });
      const ra = await readbackU32(device, a, N), rb = await readbackU32(device, b, N);
      expect(errors).toEqual([]);
      for (let i = 0; i < N; i++) {
        expect(ra[i]).toBe(a0[i]! * 3);
        // (a[N-1-i] is read while another invocation writes it: either its old or its new value)
        if (i % 2 === 1) expect(rb[i]).toBe(7);
        else expect([a0[i]! + a0[N - 1 - i]!, a0[i]! + a0[N - 1 - i]! * 3]).toContain(rb[i]);
      }
      binding.dispose(); a.destroy(); b.destroy();
    } finally { device.destroy(); }
  }, 30000);

  it("reads one storage texture and writes another", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const D = 8;
      const prepared = prepareComputeShader(device, build(`
        declare const src: StorageTexture2D<"r32float", "read">;
        declare const dst: StorageTexture2D<"rgba8unorm", "write">;
        /** @workgroupSize 8 8 1 */
        export function csMain(g: ComputeBuiltins): void {
          const x = g.globalInvocationId.x as i32;
          const y = g.globalInvocationId.y as i32;
          const v = textureLoad(src, new V2i(${D - 1} - x, y));
          textureStore(dst, new V2i(x, y), new V4f(v.x, 1.0 - v.x, 0.0, 1.0));
        }`, {}, { src: { format: "r32float", access: "read" }, dst: { format: "rgba8unorm", access: "write" } }), { label: "tex" });
      const src = device.createTexture({ size: [D, D], format: "r32float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST });
      const data = Float32Array.from({ length: D * D }, (_, i) => (i % D) / (D - 1) * ((i / D | 0) % 2 === 0 ? 1 : 0.5));
      device.queue.writeTexture({ texture: src }, data, { bytesPerRow: D * 4 }, [D, D]);
      const dst = device.createTexture({ size: [D, D], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
      const binding = prepared.createInputBinding().setStorageTexture("src", src).setStorageTexture("dst", dst);
      await prepared.dispatch(binding, { x: 1, y: 1, z: 1 });
      const px = await readTexture(device, dst);
      expect(errors).toEqual([]);
      for (let y = 0; y < D; y++) for (let x = 0; x < D; x++) {
        const v = data[y * D + (D - 1 - x)]!;
        const o = (y * D + x) * 4;
        expect(Math.abs(px[o]! - Math.round(v * 255))).toBeLessThanOrEqual(1);
        expect(Math.abs(px[o + 1]! - Math.round((1 - v) * 255))).toBeLessThanOrEqual(1);
        expect(px[o + 3]).toBe(255);
      }
      binding.dispose(); src.destroy(); dst.destroy();
    } finally { device.destroy(); }
  }, 30000);
});

async function readbackU32(device: GPUDevice, storage: GPUBuffer, count: number): Promise<Uint32Array> {
  const bytes = count * 4;
  const readback = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(storage, 0, readback, 0, bytes);
  device.queue.submit([enc.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const data = new Uint32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  readback.destroy();
  return data;
}

async function readTexture(device: GPUDevice, tex: GPUTexture): Promise<Uint8Array> {
  const w = tex.width, h = tex.height;
  const bpr = Math.ceil((w * 4) / 256) * 256;
  const staging = device.createBuffer({
    size: bpr * h,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer(
    { texture: tex },
    { buffer: staging, bytesPerRow: bpr, rowsPerImage: h },
    { width: w, height: h, depthOrArrayLayers: 1 },
  );
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    out.set(padded.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
  }
  return out;
}
