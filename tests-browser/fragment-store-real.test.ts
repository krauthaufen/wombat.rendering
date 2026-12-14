// A fragment stage that stores to storage textures at its own pixel (wombat.dom's fill passes do), also where it
// then discards, and where it stores nothing (the texel keeps its value).
import { describe, expect, it } from "vitest";
import { requestRealDevice } from "./_realGpu.js";

const WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> u: vec4f;
@group(0) @binding(1) var picked: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var ids: texture_storage_2d<r32uint, write>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let px = vec2i(pos.xy);
  // columns 0, 1: store then keep; column 2: store, then discard; column 3: no store, discard
  if (px.x < 3) { textureStore(picked, px, vec4f(f32(px.x), f32(px.y), u.x, 1.0)); }
  textureStore(ids, px, vec4u(u32(px.x * 10 + px.y), 0u, 0u, 0u));
  if (px.x >= 2) { discard; }
  return vec4f(1.0, 0.0, 0.0, 1.0);
}`;

describe("fragment stage stores to storage textures", () => {
  it("at its own pixel, with discards", async () => {
    const device = await requestRealDevice();
    const W = 4, H = 2;
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const picked = device.createTexture({ size: [W, H], format: "rgba32float", usage });
    const ids = device.createTexture({ size: [W, H], format: "r32uint", usage });
    // what was there before: -1 everywhere, ids 99
    device.queue.writeTexture({ texture: picked }, new Float32Array(W * H * 4).fill(-1), { bytesPerRow: W * 16 }, [W, H]);
    device.queue.writeTexture({ texture: ids }, new Uint32Array(W * H).fill(99), { bytesPerRow: W * 4 }, [W, H]);
    const par = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(par, 0, new Float32Array([7, 0, 0, 0]));
    const module = device.createShaderModule({ code: WGSL });
    const pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
    });
    const color = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: color.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: par } }, { binding: 1, resource: picked.createView() }, { binding: 2, resource: ids.createView() },
    ] }));
    pass.draw(3);
    pass.end();
    const read = (tex: GPUTexture, bytes: number) => {
      const buf = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: 256 }, [W, H]);
      return async () => {
        await buf.mapAsync(GPUMapMode.READ);
        const all = new Uint8Array(buf.getMappedRange().slice(0));
        buf.unmap();
        const rows = new Uint8Array(W * bytes * H);
        for (let y = 0; y < H; y++) rows.set(all.subarray(y * 256, y * 256 + W * bytes), y * W * bytes);
        return rows.buffer;
      };
    };
    const rc = read(color, 4), rp = read(picked, 16), ri = read(ids, 4);
    device.queue.submit([enc.finish()]);
    const c = new Uint8Array(await rc()), p = new Float32Array(await rp()), id = new Uint32Array(await ri());
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        expect([x, y, c[4 * i]]).toEqual([x, y, x < 2 ? 255 : 0]);
        expect([x, y, ...p.subarray(4 * i, 4 * i + 4)]).toEqual([x, y, ...(x < 3 ? [x, y, 7, 1] : [-1, -1, -1, -1])]);
        expect([x, y, id[i]]).toEqual([x, y, x * 10 + y]);
      }
    }
  });
});
