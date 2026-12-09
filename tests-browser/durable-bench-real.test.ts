// What a durable device costs (real GPU). Not an assertion of numbers: run
// with VITE_BENCH=1 and read the table it prints.
//
//   VITE_BENCH=1 WOMBAT_CDP_URL=… npx vitest run --config vitest.browser.cdp.config.ts tests-browser/durable-bench-real.test.ts

import { describe, it } from "vitest";
import { AVal, AdaptiveToken, cval, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import { buildHeapScene, type HeapDrawSpec } from "@aardworx/wombat.rendering/runtime";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { FileStore, MemoryStore, durableOf, requestDurableDevice, type Durable } from "../packages/rendering/src/durable/index.js";
import { makeHeapTestEffect } from "../tests/_heapTestEffect.js";

const BENCH = (import.meta as { env?: Record<string, string | undefined> }).env?.VITE_BENCH === "1";
type Kind = "plain" | "durable-memory" | "durable-file";

async function deviceOf(kind: Kind): Promise<{ device: GPUDevice; durable: Durable | undefined; store: MemoryStore | FileStore | undefined }> {
  if (kind === "plain") { const adapter = (await navigator.gpu.requestAdapter())!; return { device: await adapter.requestDevice(), durable: undefined, store: undefined }; }
  const store = kind === "durable-memory" ? new MemoryStore() : new FileStore();
  const device = await requestDurableDevice({ store });
  return { device, durable: durableOf(device), store };
}

const median = (values: number[]): number => { const s = [...values].sort((a, b) => a - b); return s[s.length >> 1]!; };
const p99 = (values: number[]): number => { const s = [...values].sort((a, b) => a - b); return s[Math.floor(s.length * 0.99)]!; };

/** A heap scene of `count` quads; each frame changes `changing` of their colours. */
async function heapFrames(kind: Kind, count: number, changing: number, frames: number): Promise<Record<string, number | string>> {
  const { device, durable } = await deviceOf(kind);
  const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const effect = makeHeapTestEffect();
  const side = Math.ceil(Math.sqrt(count)), s = 1 / side;
  const colors = Array.from({ length: count }, (_, i) => cval(new V4f((i % 7) / 7, (i % 5) / 5, (i % 3) / 3, 1) as unknown));
  const viewProj = AVal.constant(Trafo3d.identity) as unknown, light = AVal.constant(new V3d(0, 0, 1)) as unknown;
  const idx = new Uint32Array([0, 1, 2, 3, 4, 5]);
  const draws: HeapDrawSpec[] = colors.map((color, i) => {
    const x = -1 + 2 * s * (i % side), y = -1 + 2 * s * Math.floor(i / side), e = 1.8 * s;
    return {
      effect,
      inputs: { Positions: new Float32Array([x, y, 0, x + e, y, 0, x, y + e, 0, x, y + e, 0, x + e, y, 0, x + e, y + e, 0]), ModelTrafo: AVal.constant(Trafo3d.identity) as unknown, ViewProjTrafo: viewProj, Color: color, LightLocation: light },
      indices: idx,
    } as HeapDrawSpec;
  });
  const built = performance.now();
  const scene = buildHeapScene(device, sig, draws, { fragmentOutputLayout: { locations: new Map([["outColor", 0]]) } });
  const W = 512, H = 512;
  const color = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depth = device.createTexture({ size: [W, H], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const cpu: number[] = [], whole: number[] = [];
  const frame = async (n: number): Promise<void> => {
    const t0 = performance.now();
    transact(() => { for (let k = 0; k < changing; k++) colors[(n * 131 + k * 17) % count]!.value = new V4f(((n + k) % 11) / 11, 0.5, 0.25, 1) as unknown; });
    scene.update(AdaptiveToken.top);
    const enc = device.createCommandEncoder();
    scene.encodeComputePrep(enc, AdaptiveToken.top);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: color.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    scene.encodeIntoPass(pass);
    pass.end();
    device.queue.submit([enc.finish()]);
    cpu.push(performance.now() - t0);
    await device.queue.onSubmittedWorkDone();
    whole.push(performance.now() - t0);
  };
  await frame(0);
  const first = performance.now() - built;
  cpu.length = 0; whole.length = 0;
  // what building the scene had read back (grow copies) is not what frames cost
  if (durable !== undefined) await durable.settle();
  const readBefore = durable?.stats.readBack ?? 0, byBefore = new Map(durable?.readBackBy), checkpointsBefore = durable?.stats.checkpoints ?? 0;
  const began = performance.now();
  for (let n = 1; n <= frames; n++) await frame(n);
  const seconds = (performance.now() - began) / 1000;
  const row: Record<string, number | string> = {
    kind, draws: count, changing,
    "build+first ms": +first.toFixed(1),
    "cpu ms (median)": +median(cpu).toFixed(3), "cpu ms (p99)": +p99(cpu).toFixed(3),
    "frame ms (median)": +median(whole).toFixed(3),
  };
  if (durable !== undefined) {
    row["checkpoints/s"] = +((durable.stats.checkpoints - checkpointsBefore) / seconds).toFixed(1);
    row["read back MB/s"] = +((durable.stats.readBack - readBefore) / seconds / 1e6).toFixed(2);
    row["log entries"] = durable.usage().logEntries;
    row["read back by"] = [...durable.readBackBy].map(([label, bytes]) => [label, bytes - (byBefore.get(label) ?? 0)] as [string, number]).filter(([, bytes]) => bytes > 0).sort((x, y) => y[1] - x[1]).slice(0, 8).map(([label, bytes]) => `${label}=${(bytes / seconds / 1e6).toFixed(2)}`).join(" ");
    const t = performance.now();
    durable.simulateLoss(true);
    await durable.whenLive();
    row["restore ms"] = +(performance.now() - t).toFixed(1);
    await frame(frames + 1);
  }
  device.destroy();
  return row;
}

/** Plain calls: many draws recorded in one pass, and large writes. */
async function calls(kind: Kind): Promise<Record<string, number | string>> {
  const { device, durable } = await deviceOf(kind);
  const module = device.createShaderModule({ code: `@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i) * 0.1, 0.0, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }` });
  const pipeline = device.createRenderPipeline({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba8unorm" }] } });
  const target = device.createTexture({ size: [64, 64], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const view = target.createView();
  const N = 20000, rounds = 30;
  const passes: number[] = [];
  for (let round = 0; round < rounds; round++) {
    const t = performance.now();
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(pipeline);
    for (let i = 0; i < N; i++) pass.draw(3, 1, 0, i);
    pass.end();
    device.queue.submit([enc.finish()]);
    passes.push(performance.now() - t);
    await device.queue.onSubmittedWorkDone();
  }
  const buffer = device.createBuffer({ size: 4 << 20, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const data = new Uint8Array(4 << 20).fill(7);
  const writes: number[] = [];
  for (let round = 0; round < rounds; round++) {
    const t = performance.now();
    device.queue.writeBuffer(buffer, 0, data);
    writes.push(performance.now() - t);
    await device.queue.onSubmittedWorkDone();
  }
  const texture = device.createTexture({ size: [1024, 1024], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const texWrites: number[] = [];
  for (let round = 0; round < rounds; round++) {
    const t = performance.now();
    device.queue.writeTexture({ texture }, data, { bytesPerRow: 4096 }, [1024, 1024]);
    texWrites.push(performance.now() - t);
    await device.queue.onSubmittedWorkDone();
  }
  if (durable !== undefined) await durable.settle();
  device.destroy();
  return {
    kind,
    "20k draws: ns a call": +((median(passes) / N) * 1e6).toFixed(0),
    "writeBuffer 4 MB ms": +median(writes).toFixed(3),
    "writeTexture 4 MB ms": +median(texWrites).toFixed(3),
  };
}


/** Streaming: each frame makes `perFrame` buffers of `size` bytes, writes them, and destroys those made `life` frames ago. */
async function stream(kind: Kind, how: "write" | "mapped", size: number, perFrame: number, life: number, frames: number): Promise<Record<string, number | string>> {
  const { device, durable, store } = await deviceOf(kind);
  const data = new Uint8Array(size).fill(3);
  const alive: GPUBuffer[][] = [];
  const cpu: number[] = [];
  const began = performance.now();
  for (let n = 0; n < frames; n++) {
    const t0 = performance.now();
    const made: GPUBuffer[] = [];
    for (let i = 0; i < perFrame; i++) {
      if (how === "write") {
        const b = device.createBuffer({ size, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, data);
        made.push(b);
      } else {
        const b = device.createBuffer({ size, usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
        new Uint8Array(b.getMappedRange()).set(data);
        b.unmap();
        made.push(b);
      }
    }
    alive.push(made);
    if (alive.length > life) for (const b of alive.shift()!) b.destroy();
    cpu.push(performance.now() - t0);
    await new Promise<void>((resolve) => setTimeout(resolve, Math.max(0, 16 - (performance.now() - t0))));
  }
  const seconds = (performance.now() - began) / 1000;
  const total = cpu.reduce((a, b) => a + b, 0);
  const row: Record<string, number | string> = {
    kind, how, "KiB": size >> 10, perFrame, life,
    "MiB/s": +((size * perFrame * frames) / seconds / (1 << 20)).toFixed(0),
    "cpu ms (median)": +median(cpu).toFixed(3), "cpu ms (p99)": +p99(cpu).toFixed(3),
    "cpu ms per s": +(total / seconds).toFixed(1),
    "ns per byte": +((total * 1e6) / (size * perFrame * frames)).toFixed(3),
  };
  if (store instanceof FileStore) row["stored MiB"] = +(store.bytesWritten / (1 << 20)).toFixed(0);
  if (durable !== undefined) await durable.settle();
  device.destroy();
  return row;
}

describe.skipIf(!BENCH)("durable device: cost", () => {
  it("prints what it costs", async () => {
    const kinds: Kind[] = ["plain", "durable-memory", "durable-file"];
    const rows: Record<string, number | string>[] = [];
    const only = (import.meta as { env?: Record<string, string | undefined> }).env?.VITE_BENCH_ONLY;
    if (only === undefined || only === "stream") {
      for (const how of ["write", "mapped"] as const) for (const [size, perFrame, life] of [[512 << 10, 12, 120], [64 << 10, 96, 120], [512 << 10, 12, 4]] as const)
        for (const kind of kinds) rows.push(await stream(kind, how, size, perFrame, life, 240));
    }
    if (only === "stream") { for (const row of rows) console.log("BENCH " + JSON.stringify(row)); return; }
    for (const kind of kinds) rows.push(await calls(kind));
    for (const [count, changing] of [[2000, 20], [20000, 200], [20000, 20000]] as const) for (const kind of kinds) rows.push(await heapFrames(kind, count, changing, 300));
    for (const row of rows) console.log("BENCH " + JSON.stringify(row));
  }, 600000);
});
