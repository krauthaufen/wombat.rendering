// The durable device over the WebGL2 backend: a lost WebGL context is a
// lost device. What the suite's other durable tests check on WebGPU with
// WGSL is checked here for what is WebGL2's own: storage buffers that are
// textures, kernels that render into them, the canvas, and a device that
// lives on a canvas of the page and gets that canvas's context back.

import { describe, expect, it } from "vitest";
import { requestDurableDevice, durableOf, MemoryStore } from "../packages/rendering/src/durable/index.js";
import { isGL } from "../packages/rendering/src/core/backend.js";
import "../packages/rendering/src/webgl2/index.js";

async function read(device: GPUDevice, src: GPUBuffer, n: number): Promise<number[]> {
  const copy = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, copy, 0, n * 4);
  device.queue.submit([enc.finish()]);
  await copy.mapAsync(GPUMapMode.READ);
  const out = Array.from(new Uint32Array(copy.getMappedRange().slice(0)));
  copy.unmap(); copy.destroy();
  return out;
}

const TIMES_TEN = /* wgsl */`
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) { outp[gid.x] = inp[gid.x] * 10u; }`;
/** A compute kernel (on this device: drawn as points). */
function timesTen(device: GPUDevice): { run(enc: GPUCommandEncoder, output: GPUBuffer, n: number, input: GPUBuffer): void } {
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
  ] });
  const pipeline = device.createComputePipeline({
    label: "times-ten", layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: device.createShaderModule({ code: TIMES_TEN }), entryPoint: "main" },
  });
  return {
    run(enc, output, n, input) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }] }));
      pass.dispatchWorkgroups(Math.ceil(n / 8));
      pass.end();
    },
  };
}
const ONE_TO_EIGHT = [1, 2, 3, 4, 5, 6, 7, 8], TENS = ONE_TO_EIGHT.map((v) => v * 10);

async function lose(device: GPUDevice, immediate: boolean): Promise<void> {
  const durable = durableOf(device)!;
  durable.simulateLoss(immediate);
  if (!immediate) await new Promise<void>((resolve) => { const off = durable.onLost(() => { off(); resolve(); }); });
  await durable.whenLive();
}

describe("durable device on WebGL2", () => {
  it("is a WebGL2 device to the code that asks", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore(), webgl2: true });
    try {
      expect(isGL(device)).toBe(true);
      expect((device as unknown as { storageWidthLog2: number }).storageWidthLog2).toBe(12);
    } finally { device.destroy(); }
  });

  for (const checkpoints of [true, false]) {
    it(`a storage buffer and what a kernel wrote come back (${checkpoints ? "read back and stored" : "from doing the work again"})`, async () => {
      const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, checkpoints, webgl2: true });
      const durable = durableOf(device)!;
      try {
        const input = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(input, 0, new Uint32Array(ONE_TO_EIGHT));
        const output = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const kernel = timesTen(device);
        const enc = device.createCommandEncoder();
        kernel.run(enc, output, 8, input);
        device.queue.submit([enc.finish()]);
        expect(await read(device, output, 8)).toEqual(TENS);
        if (checkpoints) await durable.settle();
        for (const immediate of [true, false]) {
          await lose(device, immediate);
          expect(await read(device, input, 8), "what the CPU wrote").toEqual(ONE_TO_EIGHT);
          expect(await read(device, output, 8), "what the kernel wrote").toEqual(TENS);
        }
        // the kernel itself (its pipeline, on the next context) runs again
        device.queue.writeBuffer(input, 0, new Uint32Array([9]));
        const again = device.createCommandEncoder();
        kernel.run(again, output, 8, input);
        device.queue.submit([again.finish()]);
        expect((await read(device, output, 8))[0]).toBe(90);
        expect(durable.stats.losses).toBe(2);
        expect(durable.stats.restores).toBe(2);
        if (!checkpoints) expect(durable.stats.resubmitted).toBeGreaterThan(0);
      } finally { device.destroy(); }
    });
  }

  it("a kernel encoded while there is no context runs on the next one", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, webgl2: true });
    const durable = durableOf(device)!;
    try {
      const input = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const output = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const kernel = timesTen(device);
      durable.simulateLoss(true);
      expect(durable.live).toBe(false);
      device.queue.writeBuffer(input, 0, new Uint32Array(ONE_TO_EIGHT));
      const enc = device.createCommandEncoder();
      kernel.run(enc, output, 8, input);
      device.queue.submit([enc.finish()]);
      await durable.whenLive();
      expect(await read(device, output, 8)).toEqual(TENS);
    } finally { device.destroy(); }
  });

  it("a device on a canvas of the page gets that canvas's context back", async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 8; canvas.height = 8;
    document.body.appendChild(canvas);
    const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, webgl2: { canvas } });
    const durable = durableOf(device)!;
    try {
      const context = (device as unknown as { canvasContext(c: HTMLCanvasElement): GPUCanvasContext }).canvasContext(canvas);
      context.configure({ device, format: "rgba8unorm" });
      const frame = async (r: number, g: number): Promise<number[]> => {
        const target = context.getCurrentTexture();
        const enc = device.createCommandEncoder();
        enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), clearValue: { r, g, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }] }).end();
        device.queue.submit([enc.finish()]);
        // what is on the canvas, as the page sees it (now: the browser takes the drawing away when it has shown it)
        const probe = document.createElement("canvas");
        probe.width = 8; probe.height = 8;
        const c2d = probe.getContext("2d")!;
        c2d.drawImage(canvas, 0, 0);
        await device.queue.onSubmittedWorkDone();
        return Array.from(c2d.getImageData(4, 4, 1, 1).data);
      };
      expect(await frame(1, 0)).toEqual([255, 0, 0, 255]);
      const gl = canvas.getContext("webgl2")!;
      await lose(device, true);
      expect(canvas.getContext("webgl2"), "the same context object").toBe(gl);
      expect(gl.isContextLost()).toBe(false);
      expect(await frame(0, 1)).toEqual([0, 255, 0, 255]);
      await lose(device, false);
      expect(await frame(1, 1)).toEqual([255, 255, 0, 255]);
      expect(durable.stats.restores).toBe(2);
    } finally { device.destroy(); canvas.remove(); }
  });
});
