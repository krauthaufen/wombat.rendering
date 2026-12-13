// Views of a texture in another shape than the texture: six layers as a
// cube, one layer as a 2D texture, some of the layers as a smaller array,
// a single-layer texture as an array. WebGPU has one storage and any view
// of it; a WebGL2 texture is of one kind, so its device samples such a view
// from a copy of the layers, kept up to date.

import { describe, expect, it } from "vitest";
import { isGL } from "../packages/rendering/src/core/backend.js";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";

type Kind = "cube" | "2d" | "2d-array";

/** Draws W pixels: pixel x shows what the view holds at "place x" (a cube face, a layer, the texture). */
function sampler(device: GPUDevice, kind: Kind): { pipeline: GPURenderPipeline; bind(view: GPUTextureView): GPUBindGroup } {
  const gl = isGL(device);
  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: kind } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "non-filtering" } },
  ] });
  const vs = gl ? `#version 300 es
void main() { gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }
//#wgl stage vertex
` : `@vertex fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}`;
  const glDirs = `vec3 dirs[6] = vec3[6](vec3(1,0,0), vec3(-1,0,0), vec3(0,1,0), vec3(0,-1,0), vec3(0,0,1), vec3(0,0,-1));`;
  const fsGL = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform highp ${kind === "cube" ? "samplerCube" : kind === "2d" ? "sampler2D" : "sampler2DArray"} src;
layout(location = 0) out vec4 o;
void main() {
    int x = int(gl_FragCoord.x);
    ${kind === "cube" ? `${glDirs} o = texture(src, dirs[x]);`
      : kind === "2d" ? `o = texelFetch(src, ivec2(0, 0), 0);`
      : `o = texelFetch(src, ivec3(0, 0, x), 0);`}
}
//#wgl stage fragment
//#wgl tex 0 0 src${kind === "cube" ? " 0 1" : ""}
`;
  const fsW = `@group(0) @binding(0) var src: ${kind === "cube" ? "texture_cube<f32>" : kind === "2d" ? "texture_2d<f32>" : "texture_2d_array<f32>"};
@group(0) @binding(1) var smp: sampler;
@fragment fn main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let x = i32(p.x);
  ${kind === "cube" ? `var dirs = array<vec3<f32>, 6>(vec3<f32>(1.0,0.0,0.0), vec3<f32>(-1.0,0.0,0.0), vec3<f32>(0.0,1.0,0.0), vec3<f32>(0.0,-1.0,0.0), vec3<f32>(0.0,0.0,1.0), vec3<f32>(0.0,0.0,-1.0));
  return textureSampleLevel(src, smp, dirs[x], 0.0);`
    : kind === "2d" ? `return textureLoad(src, vec2<i32>(0, 0), 0);`
    : `return textureLoad(src, vec2<i32>(0, 0), x, 0);`}
}`;
  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module: device.createShaderModule({ code: vs }), entryPoint: "main", buffers: [] },
    fragment: { module: device.createShaderModule({ code: gl ? fsGL : fsW }), entryPoint: "main", targets: [{ format: "rgba8unorm" }] },
    primitive: { topology: "triangle-list", cullMode: "none" },
  });
  const smp = device.createSampler();
  return { pipeline, bind: (view) => device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: view }, { binding: 1, resource: smp }] }) };
}

const colour = (i: number): number[] => [10 + 40 * i, i, 255 - 30 * i, 255];

describe("texture views in another shape than the texture (real GPU)", () => {
  it("layers as a cube, as single 2D textures and as a part of the array; changes show", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
    try {
      const S = 2;
      const tex = device.createTexture({
        size: [S, S, 6], format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      const fill = (layer: number, c: number[]): void => {
        const px = new Uint8Array(S * S * 4);
        for (let i = 0; i < S * S; i++) px.set(c, i * 4);
        device.queue.writeTexture({ texture: tex, origin: [0, 0, layer] }, px, { bytesPerRow: S * 4 }, [S, S, 1]);
      };
      for (let i = 0; i < 6; i++) fill(i, colour(i));

      const out = device.createTexture({ size: [6, 1], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const show = async (kind: Kind, view: GPUTextureView, n: number): Promise<number[][]> => {
        const s = sampler(device, kind);
        const enc = device.createCommandEncoder();
        const p = enc.beginRenderPass({ colorAttachments: [{ view: out.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" }] });
        p.setPipeline(s.pipeline);
        p.setBindGroup(0, s.bind(view));
        p.draw(3);
        p.end();
        device.queue.submit([enc.finish()]);
        const px = await readTexturePixels(device, out);
        return Array.from({ length: n }, (_, x) => Array.from(px.subarray(x * 4, x * 4 + 4)));
      };

      const cube = tex.createView({ dimension: "cube" });
      expect(await show("cube", cube, 6)).toEqual([0, 1, 2, 3, 4, 5].map(colour));
      expect(await show("2d", tex.createView({ dimension: "2d", baseArrayLayer: 4, arrayLayerCount: 1 }), 1)).toEqual([colour(4)]);
      const part = tex.createView({ dimension: "2d-array", baseArrayLayer: 2, arrayLayerCount: 2 });
      expect(await show("2d-array", part, 2)).toEqual([colour(2), colour(3)]);
      expect(await show("2d-array", tex.createView(), 6)).toEqual([0, 1, 2, 3, 4, 5].map(colour));

      // a write to a layer shows through the views made before it
      fill(3, [1, 2, 3, 4]);
      expect((await show("cube", cube, 6))[3]).toEqual([1, 2, 3, 4]);
      expect(await show("2d-array", part, 2)).toEqual([colour(2), [1, 2, 3, 4]]);

      // and so does a pass that renders into one
      const enc = device.createCommandEncoder();
      enc.beginRenderPass({ colorAttachments: [{
        view: tex.createView({ dimension: "2d", baseArrayLayer: 1, arrayLayerCount: 1 }),
        clearValue: { r: 1, g: 0, b: 1, a: 1 }, loadOp: "clear", storeOp: "store",
      }] }).end();
      device.queue.submit([enc.finish()]);
      const after = await show("cube", cube, 6);
      expect(after[1]).toEqual([255, 0, 255, 255]);
      expect(after[0]).toEqual(colour(0));

      // a texture of one layer, as an array
      const one = device.createTexture({ size: [S, S, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      const px = new Uint8Array(S * S * 4);
      for (let i = 0; i < S * S; i++) px.set([9, 8, 7, 6], i * 4);
      device.queue.writeTexture({ texture: one }, px, { bytesPerRow: S * 4 }, [S, S, 1]);
      expect(await show("2d-array", one.createView({ dimension: "2d-array" }), 1)).toEqual([[9, 8, 7, 6]]);
      expect(await show("2d", one.createView(), 1)).toEqual([[9, 8, 7, 6]]);

      expect(errors).toEqual([]);
      tex.destroy(); one.destroy(); out.destroy();
    } finally { device.destroy(); }
  }, 30000);
});
