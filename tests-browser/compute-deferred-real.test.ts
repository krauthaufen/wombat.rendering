// A compute shader that writes inside a function (WebGL2: a deferred
// buffer: log pass + scatter pass), into a buffer it also reads, with one
// and with four words a texel.
import { describe, expect, it } from "vitest";
import { requestRealDevice } from "./_realGpu.js";
import { isGL, ARENA_BUFFER } from "../packages/rendering/src/core/backend.js";

const WGSL = /* wgsl */`
struct P { n: u32 };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read_write> heap: array<f32>;
@group(0) @binding(2) var<storage, read> recs: array<u32>;
fn store(at: u32, v: vec4<f32>) {
  heap[at] = v.x; heap[at + 1u] = v.y; heap[at + 2u] = v.z; heap[at + 3u] = v.w;
}
fn store1(at: u32, v: f32) { heap[at] = v; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.n) { return; }
  let a = recs[gid.x * 2u];
  let o = recs[gid.x * 2u + 1u];
  store(o, vec4<f32>(heap[a], heap[a + 1u], heap[a + 2u], heap[a + 3u]) * 2.0);
  // an own write read back, and a single word of another texel
  store1(o + 5u, heap[o + 3u] + 1.0);
}`;

describe("compute: writes inside functions", () => {
  for (const wide of [false, true]) {
    it(wide ? "four words a texel" : "one word a texel", async () => {
      const device = await requestRealDevice();
      if (wide && !isGL(device)) return;
      const N = 300, WORDS = N * 16 + 16;
      const heap = new Float32Array(WORDS);
      for (let i = 0; i < WORDS; i++) heap[i] = i;
      const recs = new Uint32Array(N * 2);
      // record i reads its own four words at 16 i and writes at 16 i + 8 (an unaligned place for odd i)
      for (let i = 0; i < N; i++) { recs[2 * i] = 16 * i; recs[2 * i + 1] = 16 * i + 8 + (i & 1); }
      const heapBuf = device.createBuffer({
        size: heap.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        ...(wide ? ARENA_BUFFER : {}),
      } as GPUBufferDescriptor);
      device.queue.writeBuffer(heapBuf, 0, heap);
      const recBuf = device.createBuffer({ size: recs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(recBuf, 0, recs);
      const par = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(par, 0, new Uint32Array([N, 0, 0, 0]));
      const layout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ] });
      const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: device.createShaderModule({ code: WGSL }), entryPoint: "main" },
        deferredWrites: wide ? 3 : 5,
      } as GPUComputePipelineDescriptor);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: par } }, { binding: 1, resource: { buffer: heapBuf } }, { binding: 2, resource: { buffer: recBuf } },
      ] }));
      pass.dispatchWorkgroups(Math.ceil(N / 64));
      pass.end();
      const out = device.createBuffer({ size: heap.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(heapBuf, 0, out, 0, heap.byteLength);
      device.queue.submit([enc.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const got = new Float32Array(out.getMappedRange().slice(0));
      out.unmap();
      const want = heap.slice();
      for (let i = 0; i < N; i++) {
        const a = 16 * i, o = 16 * i + 8 + (i & 1);
        for (let k = 0; k < 4; k++) want[o + k] = heap[a + k]! * 2;
        want[o + 5] = want[o + 3]! + 1;
      }
      let bad = 0, first = -1;
      for (let i = 0; i < WORDS; i++) if (got[i] !== want[i]) { bad++; if (first < 0) first = i; }
      expect({ bad, first, got: first >= 0 ? got[first] : 0, want: first >= 0 ? want[first] : 0 }).toEqual({ bad: 0, first: -1, got: 0, want: 0 });
    });
  }
});
