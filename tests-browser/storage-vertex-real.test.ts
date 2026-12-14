// A buffer that is STORAGE and VERTEX (or UNIFORM) too: written by a compute pass, then drawn from.
import { describe, expect, it } from "vitest";
import { requestRealDevice } from "./_realGpu.js";

const FILL = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> tint: array<vec4f>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= 4u) { return; }
  // one point a pixel of a 4 x 1 target, at x + 0.5
  pos[i] = vec2f((f32(i) + 0.5) / 2.0 - 1.0, 0.0);
  if (i == 0u) { tint[0] = vec4f(0.0, 1.0, 0.2, 1.0); }
}`;

const DRAW = /* wgsl */`
@group(0) @binding(0) var<uniform> tint: vec4f;
@vertex fn vs(@location(0) p: vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return tint; }`;

describe("storage buffers drawn from", () => {
  it("as vertices and as uniforms, after a compute pass wrote them", async () => {
    const device = await requestRealDevice();
    const pos = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const tint = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // what the CPU wrote first is replaced by what the GPU writes
    device.queue.writeBuffer(pos, 0, new Float32Array(8).fill(5));
    device.queue.writeBuffer(tint, 0, new Float32Array([1, 0, 0, 1]));
    const fill = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: FILL }), entryPoint: "main" } });
    const mod = device.createShaderModule({ code: DRAW });
    const draw = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: mod, entryPoint: "vs", buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }] },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
      primitive: { topology: "point-list" },
    });
    const target = device.createTexture({ size: [4, 1], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(fill);
    cp.setBindGroup(0, device.createBindGroup({ layout: fill.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: pos } }, { binding: 1, resource: { buffer: tint } }] }));
    cp.dispatchWorkgroups(1);
    cp.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] });
    rp.setPipeline(draw);
    rp.setBindGroup(0, device.createBindGroup({ layout: draw.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: tint } }] }));
    rp.setVertexBuffer(0, pos);
    rp.draw(4);
    rp.end();
    const out = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyTextureToBuffer({ texture: target }, { buffer: out, bytesPerRow: 256 }, [4, 1]);
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const px = Array.from(new Uint8Array(out.getMappedRange().slice(0, 16)));
    out.unmap();
    expect(px).toEqual([0, 255, 51, 255, 0, 255, 51, 255, 0, 255, 51, 255, 0, 255, 51, 255]);
  });
});
