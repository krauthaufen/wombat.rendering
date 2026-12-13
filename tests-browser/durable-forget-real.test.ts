// A durable device keeps nothing of a resource declared with `forget` (its owner writes it again after a restore)
// or `supply` (filled after a loss from what its owner gives). The buffers wombat.rendering uploads from host data
// are supplied (real GPU).

// (first: on a browser without WebGPU this defines the GPU… constants the file uses)
import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { IBuffer } from "@aardworx/wombat.rendering/core";
import { prepareAdaptiveBuffer, prepareUniformBuffer } from "@aardworx/wombat.rendering/resources";
import { MemoryStore, durableOf, forget, requestDurableDevice, supply, type ContentStore, type Region } from "../packages/rendering/src/durable/index.js";
import { differing, lose, readBuffer } from "./_durable.js";

/** A store that counts the bytes it is handed. */
class CountingStore implements ContentStore {
  private readonly inner = new MemoryStore();
  written = 0;
  write(key: string, size: number, offset: number, data: Uint8Array): void { this.written += data.byteLength; this.inner.write(key, size, offset, data); }
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void { this.written += data.byteLength; this.inner.writeRegion(key, size, region, data); }
  read(key: string): Promise<Uint8Array | undefined> { return this.inner.read(key); }
  delete(key: string): void { this.inner.delete(key); }
  flush(): Promise<void> { return this.inner.flush(); }
  dispose(): void { this.inner.dispose(); }
}

async function counted(): Promise<{ device: GPUDevice; durable: NonNullable<ReturnType<typeof durableOf>>; store: CountingStore }> {
  const store = new CountingStore();
  const device = await requestDurableDevice({ store });
  return { device, durable: durableOf(device)!, store };
}

const pattern = (length: number, seed: number): Uint8Array => { const data = new Uint8Array(length); for (let i = 0; i < length; i++) data[i] = (seed + i * 13) & 255; return data; };
const USAGE = GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

describe.skipIf(isWebGL2Run)("durable device: forget", () => {
  it("keeps nothing of a forgotten buffer: after a loss it is empty until it is written again", async () => {
    const { device, durable, store } = await counted();
    const data = pattern(4096, 1);
    const plain = device.createBuffer({ size: 4096, usage: USAGE });
    const forgotten = forget(device.createBuffer({ size: 4096, usage: USAGE }));
    device.queue.writeBuffer(plain, 0, data);
    expect(store.written).toBe(4096);
    device.queue.writeBuffer(forgotten, 0, data);
    const mapped = forget(device.createBuffer({ size: 4096, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC, mappedAtCreation: true }));
    new Uint8Array(mapped.getMappedRange()).set(data);
    mapped.unmap();
    expect(store.written).toBe(4096);
    expect(differing(await readBuffer(device, forgotten), data)).toBe(0);
    expect(differing(await readBuffer(device, mapped), data)).toBe(0);

    await lose(durable, true);
    expect(differing(await readBuffer(device, plain), data)).toBe(0);
    expect(differing(await readBuffer(device, forgotten), new Uint8Array(4096))).toBe(0);
    expect(differing(await readBuffer(device, mapped), new Uint8Array(4096))).toBe(0);
    device.queue.writeBuffer(forgotten, 0, data);
    expect(differing(await readBuffer(device, forgotten), data)).toBe(0);
    expect(store.written).toBe(4096);
    device.destroy();
  });

  it("a supplied buffer is not handed to the store and is filled from its owner before work is done again", async () => {
    const { device, durable, store } = await counted();
    let contents: Uint8Array | undefined = pattern(4096, 5);
    const buffer = supply(device.createBuffer({ size: 4096, usage: USAGE }), () => contents);
    device.queue.writeBuffer(buffer, 0, contents);
    expect(store.written).toBe(0);
    // a copy out of it, asked for while there is no device, is done on the next one: from the supplied contents
    const target = device.createBuffer({ size: 4096, usage: USAGE });
    durable.simulateLoss(true);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, target, 0, 4096);
    device.queue.submit([encoder.finish()]);
    await durable.whenLive();
    expect(differing(await readBuffer(device, target), contents)).toBe(0);
    expect(differing(await readBuffer(device, buffer), contents)).toBe(0);
    // shorter contents fill the start; none leave it empty
    contents = pattern(1024, 6);
    await lose(durable, true);
    const short = await readBuffer(device, buffer);
    expect(differing(short.subarray(0, 1024), contents)).toBe(0);
    expect(differing(short.subarray(1024), new Uint8Array(3072))).toBe(0);
    contents = undefined;
    await lose(durable, true);
    expect(differing(await readBuffer(device, buffer), new Uint8Array(4096))).toBe(0);
    expect(store.written).toBe(0);
    device.destroy();
  });

  it("does nothing on a device that is not durable", async () => {
    const adapter = (await navigator.gpu.requestAdapter())!;
    const device = await adapter.requestDevice();
    const buffer = supply(forget(device.createBuffer({ size: 16, usage: USAGE })), () => undefined);
    device.queue.writeBuffer(buffer, 0, pattern(16, 2));
    expect(differing(await readBuffer(device, buffer), pattern(16, 2))).toBe(0);
    device.destroy();
  });
});

describe.skipIf(isWebGL2Run)("durable device: buffers uploaded from host data", () => {
  it("a host buffer is not handed to the store, and is uploaded again after each loss", async () => {
    const { device, durable, store } = await counted();
    const data = pattern(64 << 10, 3);
    const source = cval(IBuffer.fromHost(data));
    const resource = prepareAdaptiveBuffer(device, source, { usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC });
    resource.acquire();
    const buffer = resource.getValue(AdaptiveToken.top);
    expect(differing(await readBuffer(device, buffer), data)).toBe(0);
    expect(store.written).toBe(0);

    for (const immediate of [true, false]) {
      await lose(durable, immediate);
      const again = resource.getValue(AdaptiveToken.top);
      expect(again).toBe(buffer);
      expect(differing(await readBuffer(device, again), data)).toBe(0);
    }
    // and it follows its source as before
    const next = pattern(64 << 10, 9);
    transact(() => { source.value = IBuffer.fromHost(next); });
    expect(differing(await readBuffer(device, resource.getValue(AdaptiveToken.top)), next)).toBe(0);
    expect(store.written).toBe(0);
    resource.release();
    device.destroy();
  });

  it("a uniform buffer is not handed to the store, and is packed and uploaded again after a loss", async () => {
    const { device, durable, store } = await counted();
    const layout = { name: "U", group: 0, slot: 0, size: 16, fields: [{ name: "Tint", offset: 0, size: 16, type: { kind: "Vector", element: { kind: "Float", width: 32 }, dim: 4 } }] };
    const tint = AVal.constant([0.25, 0.5, 0.75, 1] as unknown);
    const resource = prepareUniformBuffer(device, layout as never, HashMap.empty<string, never>().add("Tint", tint as never) as never);
    resource.acquire();
    const buffer = resource.getValue(AdaptiveToken.top);
    const before = await readBuffer(device, buffer);
    expect(Array.from(new Float32Array(before.buffer))).toEqual([0.25, 0.5, 0.75, 1]);
    expect(store.written).toBe(0);
    await lose(durable, true);
    expect(differing(await readBuffer(device, resource.getValue(AdaptiveToken.top)), before)).toBe(0);
    resource.release();
    device.destroy();
  });
});
