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
  uniforms: Record<string, Type> = {},
): ComputeShader {
  const values: ValueDef[] = [];
  const externalTypes = new Map<string, Type>();
  let slot = 0;
  for (const [name, element] of Object.entries(buffers)) {
    const layout: Type = { kind: "Array", element, length: "runtime" };
    values.push({ kind: "StorageBuffer", binding: { group: 0, slot: slot++ }, name, layout, access: "read" });
    externalTypes.set(name, layout);
    if (element.kind === "Struct") externalTypes.set(element.name, element);
  }
  for (const [name, t] of Object.entries(textures)) {
    const type = { kind: "StorageTexture", target: "2d", format: t.format, access: t.access, arrayed: false } as unknown as Type;
    values.push({ kind: "Sampler", binding: { group: 0, slot: slot++ }, name, type });
    externalTypes.set(name, type);
  }
  const block = slot++;
  const us = Object.entries(uniforms);
  if (us.length > 0) values.push({ kind: "Uniform", uniforms: us.map(([name, type]) => ({ name, type, group: 0, slot: block, buffer: "params" })) });
  for (const [name, type] of us) externalTypes.set(name, type);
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

  it("writes inside loops: bounds from a uniform and constants, nested, a while loop with a given maximum", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const INV = 16, ROW = 8, N = INV * ROW, COUNT = 5;
      const shader = build(`
        declare const rows: number[];
        declare const grid: V4f[];
        declare const tail: number[];
        declare const img: StorageTexture2D<"rgba8unorm", "write">;
        declare const count: u32;
        /** @workgroupSize 8 1 1 */
        export function csMain(g: ComputeBuiltins): void {
          const inv = g.globalInvocationId.x as i32;
          const n = count as i32;
          // a row an invocation, as long as the uniform says; the same element twice: the later write stays
          for (let j = 0; j < n; j++) {
            rows[inv * ${ROW} + j] = ((inv * 100 + j) as u32);
            if (j == 2) { rows[inv * ${ROW} + j] = 7777 as u32; }
          }
          // nested, counting down, a step of two
          for (let y = 1; y >= 0; y--) {
            for (let x = 0; x <= 2; x = x + 2) {
              grid[inv * 4 + y * 2 + x / 2] = new V4f(inv as f32, y as f32, x as f32, 0.5);
              textureStore(img, new V2i(inv, y * 2 + x / 2), new V4f(1.0, y as f32, (x as f32) * 0.5, 1.0));
            }
          }
          // not a counted loop
          let k = inv;
          while (k > 0) { tail[inv * ${ROW} + (k % ${ROW})] = (k as u32); k = k / 2; }
        }`, { rows: Tu32, grid: Tv4f, tail: Tu32 }, { img: { format: "rgba8unorm", access: "write" } }, { count: Tu32 });
      const prepared = prepareComputeShader(device, shader, { label: "loops", maxLoopWrites: 8 });
      const mk = (bytes: number) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const rows = mk(N * 4), grid = mk(INV * 4 * 16), tail = mk(N * 4);
      const img = device.createTexture({ size: [INV, 4, 1], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING });
      const binding = prepared.createInputBinding()
        .setBuffer("rows", rows).setBuffer("grid", grid).setBuffer("tail", tail)
        .setStorageTexture("img", img).setUniform("count", COUNT);
      await prepared.dispatch(binding, { x: INV / 8, y: 1, z: 1 });
      const rr = await readbackU32(device, rows, N), rt = await readbackU32(device, tail, N);
      const rg = new Float32Array((await readbackU32(device, grid, INV * 16)).buffer);
      const px = await readTexture(device, img);
      expect(errors).toEqual([]);
      for (let inv = 0; inv < INV; inv++) {
        for (let j = 0; j < ROW; j++) expect(rr[inv * ROW + j]).toBe(j >= COUNT ? 0 : j === 2 ? 7777 : inv * 100 + j);
        for (let y = 0; y < 2; y++) for (let h = 0; h < 2; h++) {
          const o = (inv * 4 + y * 2 + h) * 4;
          expect([rg[o], rg[o + 1], rg[o + 2], rg[o + 3]]).toEqual([inv, y, h * 2, 0.5]);
          const q = ((y * 2 + h) * INV + inv) * 4;
          expect([px[q], px[q + 1], px[q + 2], px[q + 3]]).toEqual([255, y * 255, h * 255, 255]);
        }
        const want = new Uint32Array(ROW);
        for (let k = inv; k > 0; k = Math.floor(k / 2)) want[k % ROW] = k;
        expect(Array.from(rt.subarray(inv * ROW, inv * ROW + ROW))).toEqual(Array.from(want));
      }
      binding.dispose(); rows.destroy(); grid.destroy(); tail.destroy(); img.destroy();
    } finally { device.destroy(); }
  }, 30000);

  it("writes structs, fields, components and items of an element", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const N = 16;
      const Tv3f: Type = { kind: "Vector", element: Tf32, dim: 3 };
      // WGSL layout: pos 0, id 12, vel 16, tags 28 (4 × u32), size 48
      const Particle: Type = { kind: "Struct", name: "Particle", fields: [
        { name: "pos", type: Tv3f }, { name: "id", type: Tu32 }, { name: "vel", type: Tv3f },
        { name: "tags", type: { kind: "Array", element: Tu32, length: 4 } },
      ] } as Type;
      const prepared = prepareComputeShader(device, build(`
        declare const ps: Particle[];
        declare const fresh: Particle[];
        declare const vs: V4f[];
        /** @workgroupSize 8 1 1 */
        export function csMain(g: ComputeBuiltins): void {
          const i = g.globalInvocationId.x as i32;
          const p = ps[i];
          ps[i].pos = p.pos.add(p.vel);
          ps[i].vel.y = 9.0;
          ps[i].tags[i % 4] = (i as u32) + (100 as u32);
          for (let j = 0; j < 2; j++) { ps[i].tags[(i + 1 + j) % 4] = (j as u32) + (200 as u32); }
          fresh[${N - 1} - i] = p;
          vs[i].zx = new V2f(1.5, 2.5);
          vs[i].w = p.vel.x;
        }`, { ps: Particle, fresh: Particle, vs: Tv4f }), { label: "structs" });
      const mk = (bytes: number, init?: ArrayBuffer) => {
        const b = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        if (init !== undefined) device.queue.writeBuffer(b, 0, init);
        return b;
      };
      const init = new ArrayBuffer(N * 48), f = new Float32Array(init), u = new Uint32Array(init);
      for (let i = 0; i < N; i++) {
        const o = i * 12;
        f[o] = i; f[o + 1] = i + 0.25; f[o + 2] = -i; u[o + 3] = 1000 + i;
        f[o + 4] = 1; f[o + 5] = 2; f[o + 6] = 3; u[o + 7] = 11; u[o + 8] = 12; u[o + 9] = 13; u[o + 10] = 14; u[o + 11] = 0xdead;
      }
      const vinit = new Float32Array(N * 4).fill(-1);
      const ps = mk(N * 48, init), fresh = mk(N * 48), vs = mk(N * 16, vinit.buffer);
      const binding = prepared.createInputBinding().setBuffer("ps", ps).setBuffer("fresh", fresh).setBuffer("vs", vs);
      await prepared.dispatch(binding, { x: N / 8, y: 1, z: 1 });
      const rp = await readbackU32(device, ps, N * 12), rf = await readbackU32(device, fresh, N * 12), rv = new Float32Array((await readbackU32(device, vs, N * 4)).buffer);
      const fp = new Float32Array(rp.buffer);
      expect(errors).toEqual([]);
      for (let i = 0; i < N; i++) {
        const o = i * 12;
        expect([fp[o], fp[o + 1], fp[o + 2]]).toEqual([i + 1, i + 2.25, -i + 3]);
        expect(rp[o + 3]).toBe(1000 + i);
        expect([fp[o + 4], fp[o + 5], fp[o + 6]]).toEqual([1, 9, 3]);
        const tags = [11, 12, 13, 14];
        tags[i % 4] = i + 100; tags[(i + 1) % 4] = 200; tags[(i + 2) % 4] = 201;
        expect(Array.from(rp.subarray(o + 7, o + 11))).toEqual(tags);
        expect(rp[o + 11]).toBe(0xdead);
        // the whole struct, as it was before the dispatch (the padding word is not written)
        const q = (N - 1 - i) * 12;
        expect(Array.from(rf.subarray(q, q + 11))).toEqual(Array.from(u.subarray(o, o + 11)));
        expect(rf[q + 11]).toBe(0);
        expect([rv[i * 4], rv[i * 4 + 1], rv[i * 4 + 2], rv[i * 4 + 3]]).toEqual([2.5, -1, 1.5, 1]);
      }
      binding.dispose(); ps.destroy(); fresh.destroy(); vs.destroy();
    } finally { device.destroy(); }
  }, 30000);

  it("an invocation reads back what it wrote", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const INV = 16, ROW = 8, COUNT = 6;
      const Tv3f: Type = { kind: "Vector", element: Tf32, dim: 3 };
      const Cell: Type = { kind: "Struct", name: "Cell", fields: [{ name: "v", type: Tv3f }, { name: "n", type: Tu32 }] } as Type;
      const prepared = prepareComputeShader(device, build(`
        declare const sums: number[];
        declare const cells: Cell[];
        declare const res: number[];
        declare const count: u32;
        /** @workgroupSize 8 1 1 */
        export function csMain(g: ComputeBuiltins): void {
          const inv = g.globalInvocationId.x as i32;
          const n = count as i32;
          const before = sums[inv * ${ROW}];
          // (the same load again after a write: it is not the value from before)
          sums[inv * ${ROW}] = before + (100 as u32);
          const twice = sums[inv * ${ROW}] + before;
          // a running sum along the row: every step reads what the last one wrote
          for (let j = 1; j < n; j++) {
            sums[inv * ${ROW} + j] = sums[inv * ${ROW} + j - 1] + sums[inv * ${ROW} + j];
          }
          // a field written, then the element read as a whole and in parts
          cells[inv].v.y = 5.0;
          cells[inv].n = cells[inv].n + (1 as u32);
          const c = cells[inv];
          cells[inv].v = new V3f(c.v.y, c.v.x, c.n as f32);
          res[inv * 4] = twice;
          res[inv * 4 + 1] = sums[inv * ${ROW} + n - 1];
          res[inv * 4 + 2] = cells[inv].n;
          res[inv * 4 + 3] = (cells[inv].v.x as u32);
        }`, { sums: Tu32, cells: Cell, res: Tu32 }, {}, { count: Tu32 }), { label: "readback" });
      const mk = (init: ArrayBuffer) => {
        const b = device.createBuffer({ size: init.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, init);
        return b;
      };
      const s0 = Uint32Array.from({ length: INV * ROW }, (_, i) => (i * 7) % 13 + 1);
      const c0 = new ArrayBuffer(INV * 16), cf = new Float32Array(c0), cu = new Uint32Array(c0);
      for (let i = 0; i < INV; i++) { cf[i * 4] = i + 0.5; cf[i * 4 + 1] = -1; cf[i * 4 + 2] = -2; cu[i * 4 + 3] = 40 + i; }
      const sums = mk(s0.buffer), cells = mk(c0), res = mk(new ArrayBuffer(INV * 16));
      const binding = prepared.createInputBinding().setBuffer("sums", sums).setBuffer("cells", cells).setBuffer("res", res).setUniform("count", COUNT);
      await prepared.dispatch(binding, { x: INV / 8, y: 1, z: 1 });
      const rs = await readbackU32(device, sums, INV * ROW), rc = await readbackU32(device, cells, INV * 4), rr = await readbackU32(device, res, INV * 4);
      const rcf = new Float32Array(rc.buffer);
      expect(errors).toEqual([]);
      for (let inv = 0; inv < INV; inv++) {
        const want = Array.from(s0.subarray(inv * ROW, inv * ROW + ROW));
        want[0] = want[0]! + 100;
        for (let j = 1; j < COUNT; j++) want[j] = want[j - 1]! + want[j]!;
        expect(Array.from(rs.subarray(inv * ROW, inv * ROW + ROW))).toEqual(want);
        expect([rcf[inv * 4], rcf[inv * 4 + 1], rcf[inv * 4 + 2], rc[inv * 4 + 3]]).toEqual([5, inv + 0.5, 41 + inv, 41 + inv]);
        expect(Array.from(rr.subarray(inv * 4, inv * 4 + 4))).toEqual([s0[inv * ROW]! * 2 + 100, want[COUNT - 1], 41 + inv, 5]);
      }
      binding.dispose(); sums.destroy(); cells.destroy(); res.destroy();
    } finally { device.destroy(); }
  }, 30000);

  it("matrices in a storage buffer: read, multiplied, written", async () => {
    const device = await requestRealDevice();
    const errors: GPUError[] = [];
    device.onuncapturederror = (e) => errors.push(e.error);
    try {
      const N = 8;
      const Tm33: Type = { kind: "Matrix", element: Tf32, rows: 3, cols: 3 };
      const prepared = prepareComputeShader(device, build(`
        declare const src: M33f[];
        declare const dst: M33f[];
        declare const mv: V4f[];
        /** @workgroupSize 8 1 1 */
        export function csMain(g: ComputeBuiltins): void {
          const i = g.globalInvocationId.x as i32;
          const m = src[i];
          const r = m.mul(new V3f(1.0, 2.0, 3.0));
          mv[i] = new V4f(r.x, r.y, r.z, 1.0);
          dst[i] = m.transpose();
        }`, { src: Tm33, dst: Tm33, mv: Tv4f }), { label: "matrices" });
      const mk = (init: Float32Array) => {
        const b = device.createBuffer({ size: init.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, init);
        return b;
      };
      // a mat3x3 is three vec3 of four words each; in the shader language word 4r + c is element (r, c)
      const m0 = new Float32Array(N * 12);
      for (let i = 0; i < N; i++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) m0[i * 12 + r * 4 + c] = i * 10 + r * 3 + c + 1;
      const src = mk(m0), dst = mk(new Float32Array(N * 12)), mv = mk(new Float32Array(N * 4));
      const binding = prepared.createInputBinding().setBuffer("src", src).setBuffer("dst", dst).setBuffer("mv", mv);
      await prepared.dispatch(binding, { x: N / 8, y: 1, z: 1 });
      const rd = new Float32Array((await readbackU32(device, dst, N * 12)).buffer), rv = new Float32Array((await readbackU32(device, mv, N * 4)).buffer);
      expect(errors).toEqual([]);
      for (let i = 0; i < N; i++) {
        const e = (r: number, c: number) => m0[i * 12 + r * 4 + c]!;
        expect([rv[i * 4], rv[i * 4 + 1], rv[i * 4 + 2], rv[i * 4 + 3]]).toEqual([0, 1, 2].map((r) => e(r, 0) + 2 * e(r, 1) + 3 * e(r, 2)).concat(1));
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) expect(rd[i * 12 + r * 4 + c]).toBe(e(c, r));
      }
      binding.dispose(); src.destroy(); dst.destroy(); mv.destroy();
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
