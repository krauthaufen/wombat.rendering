// A texture with the sRGB twin of its format among its view formats: one
// image, looked at in two encodings. Through the sRGB view what is written
// is linear colour (encoded on the way in, blended in linear light), and
// what is sampled is decoded; through the texture's own format the bytes
// are taken as they are. The canvas's `linear` framebuffer is that.
//
// WebGPU does this with two views of one texture. WebGL2 cannot; its
// device keeps a second storage and takes the image over, byte for byte.

import { describe, expect, it } from "vitest";
import { AList, AdaptiveToken, HashMap } from "@aardworx/wombat.adaptive";
import { V4f } from "@aardworx/wombat.base";
import type { ClearValues, Command } from "@aardworx/wombat.rendering/core";
import { Runtime } from "@aardworx/wombat.rendering/runtime";
import { attachCanvas } from "@aardworx/wombat.rendering/window";
import { isGL } from "../packages/rendering/src/core/backend.js";
import { readTexturePixels, requestRealDevice } from "./_realGpu.js";

const USAGE = () => GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING;

function pass(device: GPUDevice, view: GPUTextureView, clear?: [number, number, number, number], draw?: (p: GPURenderPassEncoder) => void): void {
  const enc = device.createCommandEncoder();
  const p = enc.beginRenderPass({ colorAttachments: [clear !== undefined
    ? { view, clearValue: { r: clear[0], g: clear[1], b: clear[2], a: clear[3] }, loadOp: "clear", storeOp: "store" }
    : { view, loadOp: "load", storeOp: "store" }] });
  draw?.(p);
  p.end();
  device.queue.submit([enc.finish()]);
}

/** A pipeline that draws a texture over the whole target (texel for texel), blended as told. */
function copyPipeline(device: GPUDevice, format: GPUTextureFormat, blend: boolean): { pipeline: GPURenderPipeline; bind(view: GPUTextureView): GPUBindGroup } {
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } }] });
  const gl = isGL(device);
  const vs = gl ? `#version 300 es
void main() { gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }
//#wgl stage vertex
` : `@vertex fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}`;
  const fs = gl ? `#version 300 es
precision highp float;
uniform highp sampler2D src;
layout(location = 0) out vec4 o;
void main() { o = texelFetch(src, ivec2(gl_FragCoord.xy), 0); }
//#wgl stage fragment
//#wgl tex 0 0 src
` : `@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return textureLoad(src, vec2<i32>(p.xy), 0); }`;
  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module: device.createShaderModule({ code: vs }), entryPoint: "main", buffers: [] },
    fragment: {
      module: device.createShaderModule({ code: fs }), entryPoint: "main",
      targets: [{ format, ...(blend ? { blend: {
        color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" } } } : {}) }],
    },
    primitive: { topology: "triangle-list", cullMode: "none" },
  });
  return { pipeline, bind: (view) => device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: view }] }) };
}

/** Colour the GPU ENCODED to sRGB: encoders differ by a step (an Arc B580 makes 123 of 0.2, the formula 124). */
const HARD_LOSS = ["hard", "hard-stored"].includes((import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_DURABLE ?? "");
const expectEncoded = (actual: number[], expected: number[], what?: string): void => {
  for (let i = 0; i < 4; i++) expect(Math.abs(actual[i]! - expected[i]!), `${what ?? ""} channel ${i}: ${actual} vs ${expected}`).toBeLessThanOrEqual(1);
};
const enc = (c: number): number => Math.round(255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));

describe("a texture with an sRGB view (real GPU)", () => {
  for (const format of ["rgba8unorm", "rgba8unorm-srgb"] as const) {
    const twin = format === "rgba8unorm" ? "rgba8unorm-srgb" : "rgba8unorm";
    it(`${format} viewed as ${twin}: every byte value stays what it is through both views`, async () => {
      const device = await requestRealDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
      try {
        const tex = device.createTexture({ size: [256, 2, 1], format, viewFormats: [twin], usage: USAGE() });
        const bytes = new Uint8Array(256 * 2 * 4);
        for (let i = 0; i < 512; i++) { const v = i & 255; bytes.set([v, 255 - v, (v * 7) & 255, i < 256 ? v : 255], i * 4); }
        device.queue.writeTexture({ texture: tex }, bytes, { bytesPerRow: 1024 }, [256, 2, 1]);
        const own = tex.createView(), other = tex.createView({ format: twin });
        // a pass through each view that keeps what is there
        for (const view of [other, own, other, other, own]) {
          pass(device, view);
          expect(Array.from(await readTexturePixels(device, tex)), "after a pass through a view").toEqual(Array.from(bytes));
        }
        expect(errors).toEqual([]);
      } finally { device.destroy(); }
    });
  }

  it("clearing through the sRGB view stores encoded colour, through the other one the bytes", async () => {
    const device = await requestRealDevice();
    try {
      const tex = device.createTexture({ size: [4, 4, 1], format: "rgba8unorm", viewFormats: ["rgba8unorm-srgb"], usage: USAGE() });
      const px = async (): Promise<number[]> => Array.from((await readTexturePixels(device, tex)).subarray(0, 4));
      pass(device, tex.createView({ format: "rgba8unorm-srgb" }), [0.2, 0.05, 0.8, 1]);
      expectEncoded(await px(), [enc(0.2), enc(0.05), enc(0.8), 255]);
      expect([enc(0.2), enc(0.05), enc(0.8)]).toEqual([124, 63, 231]);
      pass(device, tex.createView(), [0.2, 0.05, 0.8, 1]);
      expect(await px()).toEqual([51, 13, 204, 255]);
    } finally { device.destroy(); }
  });

  it("sampling decodes through the sRGB view, and blending through it is in linear light", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
    try {
      const make = (label: string) => device.createTexture({ label, size: [4, 4, 1], format: "rgba8unorm", viewFormats: ["rgba8unorm-srgb"], usage: USAGE() });
      const source = make("source"), target = make("target");
      const fill = (texture: GPUTexture, rgba: number[]): void => {
        const data = new Uint8Array(64);
        for (let i = 0; i < 16; i++) data.set(rgba, i * 4);
        device.queue.writeTexture({ texture }, data, { bytesPerRow: 16 }, [4, 4, 1]);
      };
      const px = async (): Promise<number[]> => Array.from((await readTexturePixels(device, target)).subarray(0, 4));
      const srgb = { format: "rgba8unorm-srgb" as const };
      const plain = copyPipeline(device, "rgba8unorm", false), toSrgb = copyPipeline(device, "rgba8unorm-srgb", false);
      const draw = (c: ReturnType<typeof copyPipeline>, from: GPUTextureView, to: GPUTextureView, clear?: [number, number, number, number]): void =>
        pass(device, to, clear, (p) => { p.setPipeline(c.pipeline); p.setBindGroup(0, c.bind(from)); p.draw(3); });

      fill(source, [124, 63, 231, 255]);
      // bytes in, bytes out
      draw(plain, source.createView(), target.createView(), [0, 0, 0, 0]);
      expect(await px(), "own view to own view").toEqual([124, 63, 231, 255]);
      // decoded on the way in, written as it is: the linear values as bytes
      draw(plain, source.createView(srgb), target.createView(), [0, 0, 0, 0]);
      expect(await px(), "sRGB view to own view").toEqual([51, 13, 204, 255]);
      // decoded and encoded again
      draw(toSrgb, source.createView(srgb), target.createView(srgb), [0, 0, 0, 0]);
      expectEncoded(await px(), [124, 63, 231, 255], "sRGB view to sRGB view");
      // taken as it is, then encoded
      fill(source, [51, 13, 204, 255]);
      draw(toSrgb, source.createView(), target.createView(srgb), [0, 0, 0, 0]);
      expectEncoded(await px(), [enc(51 / 255), enc(13 / 255), enc(204 / 255), 255], "own view to sRGB view");

      // half of white over black: 0.5 in linear light through the sRGB view, the byte 128 through the other
      fill(source, [255, 255, 255, 128]);
      const blendSrgb = copyPipeline(device, "rgba8unorm-srgb", true), blendPlain = copyPipeline(device, "rgba8unorm", true);
      draw(blendSrgb, source.createView(), target.createView(srgb), [0, 0, 0, 1]);
      const linear = (await px())[0]!;
      expect(Math.abs(linear - enc(128 / 255)), `blended in linear light (${linear})`).toBeLessThanOrEqual(1);
      draw(blendPlain, source.createView(), target.createView(), [0, 0, 0, 1]);
      expect((await px())[0]).toBe(128);
      // one target, both in a frame: a linear pass, then one over it that takes the bytes as they are
      draw(blendSrgb, source.createView(), target.createView(srgb), [0, 0, 0, 1]);
      fill(source, [0, 0, 0, 128]);
      draw(blendPlain, source.createView(), target.createView());
      const over = (await px())[0]!;
      expect(Math.abs(over - Math.round(linear * (1 - 128 / 255))), `half of black over the linear result (${over})`).toBeLessThanOrEqual(1);
      expect(errors).toEqual([]);
    } finally { device.destroy(); }
  });

  it("a multisampled texture resolves through either view", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
    try {
      const desc = { size: [4, 4, 1], format: "rgba8unorm" as const, viewFormats: ["rgba8unorm-srgb" as const] };
      const msaa = device.createTexture({ ...desc, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const tex = device.createTexture({ ...desc, usage: USAGE() });
      const resolve = (format: GPUTextureFormat | undefined, clear: [number, number, number, number]): void => {
        const enc = device.createCommandEncoder();
        enc.beginRenderPass({ colorAttachments: [{
          view: msaa.createView(format !== undefined ? { format } : {}), resolveTarget: tex.createView(format !== undefined ? { format } : {}),
          clearValue: { r: clear[0], g: clear[1], b: clear[2], a: clear[3] }, loadOp: "clear", storeOp: "store",
        }] }).end();
        device.queue.submit([enc.finish()]);
      };
      const px = async (): Promise<number[]> => Array.from((await readTexturePixels(device, tex)).subarray(0, 4));
      resolve("rgba8unorm-srgb", [0.2, 0.05, 0.8, 1]);
      expectEncoded(await px(), [124, 63, 231, 255], "through the sRGB views");
      resolve(undefined, [0.2, 0.05, 0.8, 1]);
      expect(await px(), "through the texture's own format").toEqual([51, 13, 204, 255]);
      resolve("rgba8unorm-srgb", [0.2, 0.05, 0.8, 1]);
      expectEncoded(await px(), [124, 63, 231, 255], "and the sRGB views again");
      expect(errors).toEqual([]);
    } finally { device.destroy(); }
  });

  // (the canvas is read in the same task as its frame: in the hard durable modes that frame's device is lost
  // mid-frame and comes back only later, so there is nothing on the canvas to read)
  it.skipIf(HARD_LOSS)("the canvas has a linear framebuffer, and what is cleared there shows encoded", async () => {
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
    const canvas = document.createElement("canvas");
    canvas.width = 8; canvas.height = 8;
    document.body.appendChild(canvas);
    try {
      for (const sampleCount of [1]) {
        const window_ = attachCanvas(device, canvas, { colorAttachmentName: "color", format: "rgba8unorm", sampleCount });
        const runtime = new Runtime({ device });
        const show = (linear: boolean): number[] => {
          window_.markFrame();
          const fb = window_.framebuffer.getValue(AdaptiveToken.top);
          const to = linear ? fb.linear! : fb;
          runtime.compile(to.signature, AList.ofArray<Command>([
            { kind: "Clear", values: { colors: HashMap.empty<string, V4f>().add("color", new V4f(0.2, 0.05, 0.8, 1)) } as ClearValues },
          ])).run(to, AdaptiveToken.top);
          const probe = document.createElement("canvas");
          probe.width = 8; probe.height = 8;
          const c2d = probe.getContext("2d")!;
          c2d.drawImage(canvas, 0, 0);
          return Array.from(c2d.getImageData(4, 4, 1, 1).data);
        };
        expect(window_.framebuffer.getValue(AdaptiveToken.top).linear, "a linear framebuffer").toBeDefined();
        expectEncoded(show(true), [124, 63, 231, 255], `linear, ${sampleCount} samples`);
        expect(show(false), `as it is, ${sampleCount} samples`).toEqual([51, 13, 204, 255]);
        expectEncoded(show(true), [124, 63, 231, 255], `linear again, ${sampleCount} samples`);
        window_.dispose();
      }
      expect(errors).toEqual([]);
    } finally { device.destroy(); canvas.remove(); }
  });
});
