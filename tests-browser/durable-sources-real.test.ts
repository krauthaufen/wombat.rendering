// A durable device (real GPU): every way contents reach a buffer or a
// texture, each compared with the same calls on a plain device, after one
// loss known at once and one found out later.

// (first: on a browser without WebGPU this defines the GPU… constants the file uses)
import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { durableOf, requestDurableDevice, MemoryStore } from "../packages/rendering/src/durable/index.js";
import { differing, plainDevice, random, readBuffer, readTexture } from "./_durable.js";

type Made = { read: () => Promise<Uint8Array[]>; again?: () => void };

/** `make` on a plain and on a durable device; what the durable one reads after losses must be what the plain one reads. */
async function same(make: (device: GPUDevice) => Promise<Made> | Made, options: { settle?: boolean; features?: GPUFeatureName[] } = {}): Promise<void> {
  const adapter = (await navigator.gpu.requestAdapter())!;
  const features = (options.features ?? []).filter((feature) => adapter.features.has(feature));
  if (features.length !== (options.features ?? []).length) { console.log(`skipped: the adapter lacks ${options.features}`); return; }
  const plain = await adapter.requestDevice({ requiredFeatures: features });
  plain.pushErrorScope("validation");
  const expected = await (await make(plain)).read();
  const invalid = await plain.popErrorScope();
  expect(invalid?.message ?? "").toBe("");
  expect(expected.some((bytes) => bytes.some((byte) => byte !== 0))).toBe(true);
  const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, checkpoints: options.settle !== false, deviceDescriptor: { requiredFeatures: features } });
  const durable = durableOf(device)!;
  const made = await make(device);
  const check = async (when: string): Promise<void> => {
    const got = await made.read();
    expect(got.length).toBe(expected.length);
    for (let i = 0; i < got.length; i++) expect(differing(got[i]!, expected[i]!), `${when}, result ${i}`).toBe(0);
  };
  await check("before a loss");
  for (const immediate of [true, false]) {
    if (options.settle !== false) await durable.settle();
    const restores = durable.stats.restores;
    durable.simulateLoss(immediate);
    if (!immediate) await new Promise<void>((resolve) => { const off = durable.onLost(() => { off(); resolve(); }); });
    await durable.whenLive();
    expect(durable.stats.restores).toBe(restores + 1);
    made.again?.();
    await check(immediate ? "after a loss known at once" : "after a loss found out later");
  }
  device.destroy();
  plain.destroy();
}

const B = GPUBufferUsage, T = GPUTextureUsage;

describe.skipIf(isWebGL2Run)("durable device: buffers written by the CPU", () => {
  it("writeBuffer: typed arrays with element offsets, array buffers, overlapping writes", () => same((device) => {
    const buffer = device.createBuffer({ size: 256, usage: B.COPY_SRC | B.COPY_DST });
    const floats = new Float32Array(32).map((_, i) => i * 1.5);
    device.queue.writeBuffer(buffer, 16, floats, 4, 8);                       // elements
    device.queue.writeBuffer(buffer, 128, floats.buffer, 8, 32);              // bytes
    device.queue.writeBuffer(buffer, 24, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));
    device.queue.writeBuffer(buffer, 200, new DataView(floats.buffer, 4, 16));
    const sub = new Uint16Array(floats.buffer, 8, 20);
    device.queue.writeBuffer(buffer, 64, sub, 2);
    const odd = device.createBuffer({ size: 6, usage: B.COPY_SRC | B.COPY_DST });
    device.queue.writeBuffer(odd, 0, new Uint8Array([9, 8, 7, 6]));
    return { read: async () => [await readBuffer(device, buffer), await readBuffer(device, odd, 4)] };
  }));

  it("ranges mapped at creation, and mapped for writing later", () => same(async (device) => {
    const created = device.createBuffer({ size: 64, usage: B.COPY_SRC, mappedAtCreation: true });
    new Uint32Array(created.getMappedRange(0, 16)).set([11, 12, 13, 14]);
    new Uint8Array(created.getMappedRange(40, 8)).fill(0xab);
    created.unmap();
    const written = device.createBuffer({ size: 48, usage: B.MAP_WRITE | B.COPY_SRC });
    await written.mapAsync(GPUMapMode.WRITE, 8, 24);
    new Float32Array(written.getMappedRange(8, 24)).set([1, 2, 3, 4, 5, 6]);
    written.unmap();
    await written.mapAsync(GPUMapMode.WRITE, 0, 8);
    new Uint8Array(written.getMappedRange(0, 8)).fill(0x55);
    written.unmap();
    return { read: async () => [await readBuffer(device, created), await readBuffer(device, written)] };
  }));
});

describe.skipIf(isWebGL2Run)("durable device: textures written by the CPU", () => {
  it("writeTexture: boxes with row padding and offsets, mip levels, array layers", () => same((device) => {
    const next = random(3);
    const texture = device.createTexture({ size: [16, 12, 3], mipLevelCount: 3, format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST });
    for (let level = 0; level < 3; level++) {
      const w = 16 >> level, h = 12 >> level;
      const data = new Uint8Array(w * h * 3 * 4).map(() => Math.floor(next() * 256));
      device.queue.writeTexture({ texture, mipLevel: level }, data, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 3]);
    }
    // a box inside layer 1 and 2, rows padded to 32 bytes, images padded to 6 rows, data from byte 12 on
    const box = new Uint8Array(12 + 2 * 6 * 32).map(() => Math.floor(next() * 256));
    device.queue.writeTexture({ texture, origin: [3, 2, 1] }, box, { offset: 12, bytesPerRow: 32, rowsPerImage: 6 }, [5, 4, 2]);
    device.queue.writeTexture({ texture, mipLevel: 1, origin: { x: 1, y: 1, z: 2 } }, new Uint32Array([0xff00ff00, 0x12345678]), {}, { width: 2, height: 1 });
    return { read: async () => [await readTexture(device, texture, 0), await readTexture(device, texture, 1), await readTexture(device, texture, 2)] };
  }));

  it("other formats: one, two, eight and sixteen bytes a texel, and a 3D texture", () => same((device) => {
    const next = random(5);
    const formats: [GPUTextureFormat, number][] = [["r8unorm", 1], ["rg8unorm", 2], ["rgba16float", 8], ["rgba32float", 16], ["r32uint", 4], ["rg16uint", 4]];
    const textures = formats.map(([format, bytes]) => {
      const texture = device.createTexture({ size: [7, 5], format, usage: T.COPY_SRC | T.COPY_DST });
      const row = Math.ceil((7 * bytes) / 4) * 4 + 8;
      const data = new Uint8Array(row * 5).map(() => Math.floor(next() * 256));
      // floats: keep the bytes finite and plain
      if (format.endsWith("float")) data.fill(0x3c);
      device.queue.writeTexture({ texture }, data, { bytesPerRow: row }, [7, 5]);
      return { texture, bytes };
    });
    const volume = device.createTexture({ size: [4, 4, 4], dimension: "3d", mipLevelCount: 2, format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST });
    device.queue.writeTexture({ texture: volume }, new Uint8Array(4 * 4 * 4 * 4).map(() => Math.floor(next() * 256)), { bytesPerRow: 16, rowsPerImage: 4 }, [4, 4, 4]);
    device.queue.writeTexture({ texture: volume, mipLevel: 1, origin: [1, 0, 1] }, new Uint8Array([1, 2, 3, 4]), {}, [1, 1, 1]);
    return { read: async () => [
      ...await Promise.all(textures.map(({ texture, bytes }) => readTexture(device, texture, 0, bytes))),
      await readTexture(device, volume, 0),
      await readVolumeLevel(device, volume, 1),
    ] };
  }));

  it("compressed blocks", () => same((device) => {
    const next = random(9);
    const texture = device.createTexture({ size: [12, 8], mipLevelCount: 2, format: "bc1-rgba-unorm", usage: T.COPY_SRC | T.COPY_DST | T.TEXTURE_BINDING });
    device.queue.writeTexture({ texture }, new Uint8Array(3 * 2 * 8).map(() => Math.floor(next() * 256)), { bytesPerRow: 24 }, [12, 8]);
    device.queue.writeTexture({ texture, origin: [4, 4] }, new Uint8Array(8).map(() => Math.floor(next() * 256)), { bytesPerRow: 8 }, [4, 4]);
    device.queue.writeTexture({ texture, mipLevel: 1 }, new Uint8Array(2 * 1 * 8).map(() => Math.floor(next() * 256)), { bytesPerRow: 16 }, [8, 4]);
    return { read: async () => [await readBlocks(device, texture, 0, 3, 2), await readBlocks(device, texture, 1, 2, 1)] };
  }, { features: ["texture-compression-bc"] }));

  it("depth and stencil values", () => same((device) => {
    const depth = device.createTexture({ size: [4, 4], format: "depth16unorm", usage: T.COPY_SRC | T.COPY_DST });
    device.queue.writeTexture({ texture: depth }, new Uint16Array(16).map((_, i) => i * 4000), { bytesPerRow: 8 }, [4, 4]);
    const stencil = device.createTexture({ size: [4, 4], format: "stencil8", usage: T.COPY_SRC | T.COPY_DST });
    device.queue.writeTexture({ texture: stencil }, new Uint8Array(16).map((_, i) => i * 15), { bytesPerRow: 4 }, [4, 4]);
    const both = device.createTexture({ size: [4, 4], format: "depth24plus-stencil8", usage: T.COPY_SRC | T.COPY_DST });
    device.queue.writeTexture({ texture: both, aspect: "stencil-only" }, new Uint8Array(16).map((_, i) => 255 - i * 3), { bytesPerRow: 4 }, [4, 4]);
    return { read: async () => [await readTexture(device, depth, 0, 2), await readTexture(device, stencil, 0, 1), await readAspect(device, both, "stencil-only", 1)] };
  }));
});

async function readVolumeLevel(device: GPUDevice, texture: GPUTexture, level: number): Promise<Uint8Array> {
  const edge = Math.max(1, texture.width >> level);
  const staging = device.createBuffer({ size: 256 * edge * edge, usage: B.COPY_DST | B.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, mipLevel: level }, { buffer: staging, bytesPerRow: 256, rowsPerImage: edge }, [edge, edge, edge]);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const out = new Uint8Array(edge * edge * edge * 4);
  for (let row = 0; row < edge * edge; row++) out.set(padded.subarray(row * 256, row * 256 + edge * 4), row * edge * 4);
  staging.destroy();
  return out;
}
async function readBlocks(device: GPUDevice, texture: GPUTexture, level: number, wb: number, hb: number): Promise<Uint8Array> {
  const staging = device.createBuffer({ size: 256 * hb, usage: B.COPY_DST | B.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, mipLevel: level }, { buffer: staging, bytesPerRow: 256, rowsPerImage: hb }, [wb * 4, hb * 4]);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const out = new Uint8Array(wb * hb * 8);
  for (let row = 0; row < hb; row++) out.set(padded.subarray(row * 256, row * 256 + wb * 8), row * wb * 8);
  staging.destroy();
  return out;
}
async function readAspect(device: GPUDevice, texture: GPUTexture, aspect: GPUTextureAspect, bytes: number): Promise<Uint8Array> {
  const w = texture.width, h = texture.height;
  const staging = device.createBuffer({ size: 256 * h, usage: B.COPY_DST | B.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, aspect }, { buffer: staging, bytesPerRow: 256, rowsPerImage: h }, [w, h]);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const out = new Uint8Array(w * h * bytes);
  for (let row = 0; row < h; row++) out.set(padded.subarray(row * 256, row * 256 + w * bytes), row * w * bytes);
  staging.destroy();
  return out;
}

async function picture(seed: number, w: number, h: number): Promise<ImageData> {
  const next = random(seed);
  const data = new ImageData(w, h);
  for (let i = 0; i < data.data.length; i++) data.data[i] = i % 4 === 3 ? 255 - Math.floor(next() * 100) : Math.floor(next() * 256);
  return data;
}

describe.skipIf(isWebGL2Run)("durable device: textures copied from images", () => {
  it("an image bitmap, as it is, flipped and premultiplied", () => same(async (device) => {
    const bitmap = await createImageBitmap(await picture(11, 16, 16), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const usage = T.COPY_SRC | T.COPY_DST | T.RENDER_ATTACHMENT | T.TEXTURE_BINDING;
    const plain = device.createTexture({ size: [16, 16], format: "rgba8unorm", usage });
    device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: plain }, [16, 16]);
    const flipped = device.createTexture({ size: [16, 16], format: "rgba8unorm", usage });
    device.queue.copyExternalImageToTexture({ source: bitmap, flipY: true }, { texture: flipped, premultipliedAlpha: true }, [16, 16]);
    const part = device.createTexture({ size: [32, 32], mipLevelCount: 2, format: "rgba8unorm-srgb", usage });
    device.queue.copyExternalImageToTexture({ source: bitmap, origin: [4, 4] }, { texture: part, mipLevel: 1, origin: [2, 3] }, [8, 8]);
    return { read: async () => [await readTexture(device, plain), await readTexture(device, flipped), await readTexture(device, part, 1)] };
  }));

  it("an image bitmap, lost before it could be read back", () => same(async (device) => {
    const bitmap = await createImageBitmap(await picture(12, 8, 8), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const texture = device.createTexture({ size: [8, 8], format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST | T.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [8, 8]);
    device.queue.writeTexture({ texture, origin: [1, 1] }, new Uint8Array([1, 2, 3, 4]), {}, [1, 1]);
    return { read: async () => [await readTexture(device, texture)] };
  }, { settle: false }));

  it("a canvas that is drawn over afterwards", () => same(async (device) => {
    const canvas = new OffscreenCanvas(8, 8);
    const context = canvas.getContext("2d")!;
    context.fillStyle = "#c04080"; context.fillRect(0, 0, 8, 8);
    context.fillStyle = "#20ff10"; context.fillRect(2, 2, 3, 4);
    const texture = device.createTexture({ size: [8, 8], format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST | T.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: canvas }, { texture }, [8, 8]);
    const durable = durableOf(device);
    if (durable !== undefined) await durable.settle();
    context.fillStyle = "#000000"; context.fillRect(0, 0, 8, 8);
    return { read: async () => [await readTexture(device, texture)] };
  }));
});

const FULLSCREEN = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}`;

describe.skipIf(isWebGL2Run)("durable device: contents the GPU wrote", () => {
  it("a texture rendered once and read later", () => same((device) => {
    const module = device.createShaderModule({ code: FULLSCREEN + `@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { return vec4f(p.x / 32.0, p.y / 32.0, 0.25, 1.0); }` });
    const pipeline = device.createRenderPipeline({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba8unorm" }] } });
    const texture = device.createTexture({ size: [32, 32], mipLevelCount: 2, format: "rgba8unorm", usage: T.RENDER_ATTACHMENT | T.COPY_SRC | T.TEXTURE_BINDING });
    const encoder = device.createCommandEncoder();
    for (let level = 0; level < 2; level++) {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: texture.createView({ baseMipLevel: level, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }] });
      pass.setPipeline(pipeline);
      pass.draw(3);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    return { read: async () => [await readTexture(device, texture, 0), await readTexture(device, texture, 1)] };
  }));

  it("copies between buffers and textures, and a cleared range", () => same((device) => {
    const next = random(21);
    const source = device.createBuffer({ size: 2048, usage: B.COPY_SRC | B.COPY_DST });
    device.queue.writeBuffer(source, 0, new Uint8Array(2048).map(() => Math.floor(next() * 256)));
    const copied = device.createBuffer({ size: 128, usage: B.COPY_SRC | B.COPY_DST });
    const texture = device.createTexture({ size: [8, 8], format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST });
    const second = device.createTexture({ size: [8, 8], mipLevelCount: 2, format: "rgba8unorm", usage: T.COPY_SRC | T.COPY_DST });
    const back = device.createBuffer({ size: 1024, usage: B.COPY_SRC | B.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 32, copied, 16, 64);
    encoder.clearBuffer(copied, 24, 8);
    encoder.copyBufferToTexture({ buffer: source, bytesPerRow: 256 }, { texture }, [8, 8]);
    encoder.copyTextureToTexture({ texture, origin: [2, 2] }, { texture: second, mipLevel: 1, origin: [0, 1] }, [4, 3]);
    encoder.copyTextureToBuffer({ texture: second, mipLevel: 1 }, { buffer: back, bytesPerRow: 256 }, [4, 4]);
    device.queue.submit([encoder.finish()]);
    return { read: async () => [await readBuffer(device, copied), await readTexture(device, texture), await readTexture(device, second, 1), await readBuffer(device, back)] };
  }));

  for (const auto of [false, true]) {
    it(`a compute shader's writes to a buffer and a storage texture (${auto ? "layout from the shader" : "explicit layout"})`, () => same((device) => {
      const module = device.createShaderModule({ code: /* wgsl */ `
        @group(0) @binding(0) var<storage, read> input: array<u32>;
        @group(0) @binding(1) var<storage, read_write> output: array<u32>;
        @group(0) @binding(2) var image: texture_storage_2d<rgba8unorm, write>;
        @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
          output[id.x] = input[id.x] * 3u + id.x;
          textureStore(image, vec2u(id.x % 4u, id.x / 4u), vec4f(f32(id.x) / 16.0, 0.5, 1.0 - f32(id.x) / 16.0, 1.0));
        }` });
      const layout = auto ? undefined : device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { format: "rgba8unorm", access: "write-only" } },
      ] });
      const pipeline = device.createComputePipeline({ layout: layout === undefined ? "auto" : device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module } });
      const input = device.createBuffer({ size: 64, usage: B.STORAGE | B.COPY_DST });
      device.queue.writeBuffer(input, 0, new Uint32Array(16).map((_, i) => i * i + 1));
      const output = device.createBuffer({ size: 64, usage: B.STORAGE | B.COPY_SRC });
      const image = device.createTexture({ size: [4, 4], format: "rgba8unorm", usage: T.STORAGE_BINDING | T.COPY_SRC });
      const group = device.createBindGroup({ layout: layout ?? pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }, { binding: 2, resource: image.createView() },
      ] });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(2);
      pass.end();
      device.queue.submit([encoder.finish()]);
      return { read: async () => [await readBuffer(device, output), await readTexture(device, image)] };
    }));
  }

  it("a texture rendered and lost before it could be read back is rendered again", () => same((device) => {
    const module = device.createShaderModule({ code: FULLSCREEN + `@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { return vec4f(p.y / 16.0, 0.75, p.x / 16.0, 1.0); }` });
    const pipeline = device.createRenderPipeline({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba8unorm" }] } });
    const texture = device.createTexture({ size: [16, 16], format: "rgba8unorm", usage: T.RENDER_ATTACHMENT | T.COPY_SRC });
    const render = (): void => {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: texture.createView(), loadOp: "clear", storeOp: "store" }] });
      pass.setPipeline(pipeline);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
    };
    render();
    // rendered right before each loss, so nothing is stored yet
    return { read: async () => { const pixels = await readTexture(device, texture); render(); return [pixels]; } };
  }, { settle: false }));
});

describe.skipIf(isWebGL2Run)("durable device: other objects", () => {
  it("a render bundle, multisampling with a resolve target, a pipeline made asynchronously", () => same(async (device) => {
    const module = device.createShaderModule({ code: /* wgsl */ `
      @group(0) @binding(0) var<uniform> colour: vec4f;
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        return vec4f(vec2f(f32(i32(i) - 1), f32(i32(i & 1u) * 2 - 1)) * 0.8, 0.0, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4f { return colour; }` });
    const pipeline = await device.createRenderPipelineAsync({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba8unorm" }] }, multisample: { count: 4 } });
    const colour = device.createBuffer({ size: 16, usage: B.UNIFORM | B.COPY_DST });
    device.queue.writeBuffer(colour, 0, new Float32Array([0.25, 0.5, 1, 1]));
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: colour } }] });
    const bundleEncoder = device.createRenderBundleEncoder({ colorFormats: ["rgba8unorm"], sampleCount: 4 });
    bundleEncoder.setPipeline(pipeline);
    bundleEncoder.setBindGroup(0, group);
    bundleEncoder.draw(3);
    const bundle = bundleEncoder.finish();
    const samples = device.createTexture({ size: [32, 32], sampleCount: 4, format: "rgba8unorm", usage: T.RENDER_ATTACHMENT });
    const resolved = device.createTexture({ size: [32, 32], format: "rgba8unorm", usage: T.RENDER_ATTACHMENT | T.COPY_SRC });
    const draw = (): void => {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: samples.createView(), resolveTarget: resolved.createView(), clearValue: [0, 0.1, 0, 1], loadOp: "clear", storeOp: "discard" }] });
      pass.executeBundles([bundle]);
      pass.end();
      device.queue.submit([encoder.finish()]);
    };
    draw();
    return { read: async () => [await readTexture(device, resolved)], again: draw };
  }));

  it("a canvas configured with the device", () => same((device) => {
    const canvas = new OffscreenCanvas(16, 16);
    const context = canvas.getContext("webgpu")!;
    context.configure({ device, format: "rgba8unorm", usage: T.RENDER_ATTACHMENT | T.COPY_SRC, alphaMode: "opaque" });
    const module = device.createShaderModule({ code: FULLSCREEN + `@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { return vec4f(p.x / 16.0, 0.5, p.y / 16.0, 1.0); }` });
    const pipeline = device.createRenderPipeline({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba8unorm" }] } });
    return { read: async () => {
      const frame = context.getCurrentTexture();
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: frame.createView(), loadOp: "clear", storeOp: "store" }] });
      pass.setPipeline(pipeline);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
      return [await readTexture(device, frame)];
    } };
  }));

  it("destroyed resources stay destroyed, and the device's own destroy is final", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const buffer = device.createBuffer({ size: 16, usage: B.COPY_SRC | B.COPY_DST });
    device.queue.writeBuffer(buffer, 0, new Uint32Array([1, 2, 3, 4]));
    buffer.destroy();
    durable.simulateLoss(true);
    await durable.whenLive();
    device.pushErrorScope("validation");
    const encoder = device.createCommandEncoder();
    const other = device.createBuffer({ size: 16, usage: B.COPY_DST });
    encoder.copyBufferToBuffer(buffer, 0, other, 0, 16);
    device.queue.submit([encoder.finish()]);
    expect(await device.popErrorScope()).not.toBeNull();
    let lost: GPUDeviceLostInfo | undefined;
    void device.lost.then((info) => { lost = info; });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(lost).toBeUndefined();   // a loss that is recovered from is none
    device.destroy();
    expect((await device.lost).reason).toBe("destroyed");
  });

  it("says which GPU-written contents it could not bring back", async () => {
    // no checkpoint reads anything back, and the log holds one entry: the copy leaves it unread
    const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, checkpoints: false, logLimitBytes: 1 });
    const durable = durableOf(device)!;
    const source = device.createBuffer({ size: 16, usage: B.COPY_SRC | B.COPY_DST });
    device.queue.writeBuffer(source, 0, new Uint32Array([1, 2, 3, 4]));
    const copied = device.createBuffer({ size: 16, usage: B.COPY_SRC | B.COPY_DST });
    const copy = (): void => {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(source, 0, copied, 0, 16);
      device.queue.submit([encoder.finish()]);
    };
    copy();
    device.queue.submit([device.createCommandEncoder().finish()]);
    expect(durable.stats.logDropped).toBe(1);
    const reported: object[][] = [];
    durable.onRestored((info) => reported.push([...info.lost]));
    durable.simulateLoss(true);
    await durable.whenLive();
    expect(reported).toEqual([[copied]]);
    // read back by a checkpoint, it is there and not reported
    copy();
    await durable.settle();
    durable.simulateLoss(true);
    await durable.whenLive();
    expect(reported[1]).toEqual([]);
    expect(differing(await readBuffer(device, copied), new Uint8Array(new Uint32Array([1, 2, 3, 4]).buffer))).toBe(0);
    device.destroy();
  });
});
