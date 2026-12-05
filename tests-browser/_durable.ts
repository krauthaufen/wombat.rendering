// Helpers for the durable-device tests (real GPU): a small scene drawn
// with plain WebGPU calls, and reading back what it drew.

import { durableOf, requestDurableDevice, MemoryStore, FileStore, type ContentStore, type Durable } from "../packages/rendering/src/durable/index.js";

export async function plainDevice(): Promise<GPUDevice> {
  const adapter = await navigator.gpu.requestAdapter();
  if (adapter === null) throw new Error("no adapter");
  return adapter.requestDevice();
}

export async function durableDevice(store: "memory" | "file" = "memory", checkpointBytesPerSecond = Infinity): Promise<{ device: GPUDevice; durable: Durable; store: ContentStore }> {
  const contents: ContentStore = store === "memory" ? new MemoryStore() : new FileStore();
  const device = await requestDurableDevice({ store: contents, checkpointBytesPerSecond });
  return { device, durable: durableOf(device)!, store: contents };
}

/** Lose the device and wait for the next one. */
export async function lose(durable: Durable, immediate: boolean): Promise<void> {
  const restores = durable.stats.restores;
  durable.simulateLoss(immediate);
  if (!immediate) await new Promise<void>((resolve) => { const off = durable.onLost(() => { off(); resolve(); }); });
  await durable.whenLive();
  if (durable.stats.restores !== restores + 1) throw new Error(`expected one restore, got ${durable.stats.restores - restores}`);
}

/** The bytes of a level of a texture (COPY_SRC), rows tightly packed. */
export async function readTexture(device: GPUDevice, texture: GPUTexture, level = 0, bytesPerPixel = 4): Promise<Uint8Array> {
  const w = Math.max(1, texture.width >> level), h = Math.max(1, texture.height >> level), d = texture.depthOrArrayLayers;
  const stride = Math.ceil((w * bytesPerPixel) / 256) * 256;
  const staging = device.createBuffer({ size: stride * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, mipLevel: level }, { buffer: staging, bytesPerRow: stride, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const out = new Uint8Array(w * h * d * bytesPerPixel);
  for (let row = 0; row < h * d; row++) out.set(padded.subarray(row * stride, row * stride + w * bytesPerPixel), row * w * bytesPerPixel);
  staging.unmap();
  staging.destroy();
  return out;
}

export async function readBuffer(device: GPUDevice, buffer: GPUBuffer, size = buffer.size): Promise<Uint8Array> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint8Array(staging.getMappedRange()).slice();
  staging.unmap();
  staging.destroy();
  return out;
}

export function differing(a: Uint8Array, b: Uint8Array): number {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

/** A deterministic stream of numbers in [0, 1). */
export function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export const SIZE = 64;

const SHADER = /* wgsl */ `
struct Params { tint: vec4f, offset: vec2f, scale: f32, layer: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> table: array<vec4f>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) instance: u32 };
@vertex fn vs(@location(0) p: vec2f, @location(1) uv: vec2f, @builtin(instance_index) i: u32) -> V {
  var out: V;
  let shift = table[i].xy;
  out.pos = vec4f(p * params.scale + params.offset + shift, 0.0, 1.0);
  out.uv = uv;
  out.instance = i;
  return out;
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  return textureSampleLevel(tex, smp, v.uv, params.layer) * params.tint + vec4f(table[v.instance].zw, 0.0, 0.0);
}`;

/** A scene of plain WebGPU objects: a textured, instanced quad drawn into an offscreen target. */
export interface Scene {
  readonly device: GPUDevice;
  readonly target: GPUTexture;
  readonly params: GPUBuffer;
  readonly vertices: GPUBuffer;
  readonly indices: GPUBuffer;
  readonly table: GPUBuffer;
  readonly texture: GPUTexture;
  readonly pipeline: GPURenderPipeline;
  group: GPUBindGroup;
  setParams(tint: [number, number, number, number], offset: [number, number], scale: number, level: number): void;
  setTexel(level: number, x: number, y: number, rgba: [number, number, number, number]): void;
  draw(clear?: [number, number, number, number]): void;
  read(): Promise<Uint8Array>;
}

export function buildScene(device: GPUDevice): Scene {
  const target = device.createTexture({ size: [SIZE, SIZE], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // vertices through a range mapped at creation
  const vertices = device.createBuffer({ size: 4 * 16, usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
  new Float32Array(vertices.getMappedRange()).set([-1, -1, 0, 1, 1, -1, 1, 1, 1, 1, 1, 0, -1, 1, 0, 0]);
  vertices.unmap();
  const indices = device.createBuffer({ size: 12, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(indices, 0, new Uint16Array([0, 1, 2, 0, 2, 3]));
  const table = device.createBuffer({ size: 4 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(table, 0, new Float32Array([-0.4, -0.4, 0, 0, 0.4, -0.4, 0.1, 0, -0.4, 0.4, 0, 0.1, 0.4, 0.4, 0.1, 0.1]));
  const texture = device.createTexture({ size: [8, 8], mipLevelCount: 3, format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const next = random(7);
  for (let level = 0; level < 3; level++) {
    const edge = 8 >> level;
    const texels = new Uint8Array(edge * edge * 4);
    for (let i = 0; i < texels.length; i++) texels[i] = Math.floor(next() * 256);
    device.queue.writeTexture({ texture, mipLevel: level }, texels, { bytesPerRow: edge * 4 }, [edge, edge]);
  }
  const module = device.createShaderModule({ code: SHADER });
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: {} },
    { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
  ] });
  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: "vs", buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }, { shaderLocation: 1, offset: 8, format: "float32x2" }] }] },
    fragment: { module, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
  });
  const sampler = device.createSampler({ magFilter: "nearest", minFilter: "nearest", mipmapFilter: "nearest" });
  const scene: Scene = {
    device, target, params, vertices, indices, table, texture, pipeline,
    group: device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: params } }, { binding: 1, resource: sampler },
      { binding: 2, resource: texture.createView() }, { binding: 3, resource: { buffer: table } },
    ] }),
    setParams(tint, offset, scale, level) { device.queue.writeBuffer(params, 0, new Float32Array([...tint, ...offset, scale, level])); },
    setTexel(level, x, y, rgba) { device.queue.writeTexture({ texture, mipLevel: level, origin: [x, y] }, new Uint8Array(rgba), {}, [1, 1]); },
    draw(clear = [0, 0, 0, 1]) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), clearValue: clear, loadOp: "clear", storeOp: "store" }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, scene.group);
      pass.setVertexBuffer(0, vertices);
      pass.setIndexBuffer(indices, "uint16");
      pass.drawIndexed(6, 4);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    read() { return readTexture(device, target); },
  };
  scene.setParams([1, 1, 1, 1], [0, 0], 0.3, 0);
  return scene;
}
