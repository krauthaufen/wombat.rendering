// Pipelines made with `layout: "auto"`, their bind groups made from the pipeline's getBindGroupLayout.
import { describe, expect, it } from "vitest";
import { requestRealDevice } from "./_realGpu.js";

const COMPUTE = /* wgsl */`
struct P { n: u32, k: f32 };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(1) @binding(0) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.n) { return; }
  dst[gid.x] = src[gid.x] * params.k;
}`;

const RENDER = /* wgsl */`
struct U { tint: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
  return textureSampleLevel(tex, smp, vec2<f32>(0.5, 0.5), 0.0) * u.tint;
}`;

describe("layout auto", () => {
  it("a compute pipeline's bind groups from getBindGroupLayout", async () => {
    const device = await requestRealDevice();
    const N = 100;
    const src = new Float32Array(N).map((_, i) => i);
    const srcBuf = device.createBuffer({ size: src.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(srcBuf, 0, src);
    const dstBuf = device.createBuffer({ size: src.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const par = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(par, 0, new Uint32Array([N, new Uint32Array(new Float32Array([3]).buffer)[0]!, 0, 0]));
    const pipeline = device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code: COMPUTE }), entryPoint: "main" },
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: par } }, { binding: 1, resource: { buffer: srcBuf } },
    ] }));
    pass.setBindGroup(1, device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [
      { binding: 0, resource: { buffer: dstBuf } },
    ] }));
    pass.dispatchWorkgroups(Math.ceil(N / 64));
    pass.end();
    const out = device.createBuffer({ size: src.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(dstBuf, 0, out, 0, src.byteLength);
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const got = Array.from(new Float32Array(out.getMappedRange().slice(0)));
    out.unmap();
    expect(got).toEqual(Array.from(src, (v) => v * 3));
  });

  it("a render pipeline's bind group from getBindGroupLayout", async () => {
    const device = await requestRealDevice();
    const tex = device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: tex }, new Uint8Array([255, 128, 0, 255]), { bytesPerRow: 4 }, [1, 1]);
    const par = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(par, 0, new Float32Array([1, 0.5, 1, 1]));
    const module = device.createShaderModule({ code: RENDER });
    const pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
    });
    const target = device.createTexture({ size: [4, 4], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: par } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: device.createSampler() },
    ] }));
    pass.draw(3);
    pass.end();
    const out = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyTextureToBuffer({ texture: target }, { buffer: out, bytesPerRow: 256 }, [4, 4]);
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const px = Array.from(new Uint8Array(out.getMappedRange().slice(0, 4)));
    out.unmap();
    expect(px.map((v) => Math.round(v / 4))).toEqual([64, 16, 0, 64]);
  });
});
