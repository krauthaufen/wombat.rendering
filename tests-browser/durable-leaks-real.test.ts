// A durable device (real GPU): it lets go of what is destroyed or dropped,
// and a file store of a page that is gone is cleared away.

// (first: on a browser without WebGPU this defines the GPU… constants the file uses)
import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { FileStore, MemoryStore, durableOf, keep, requestDurableDevice } from "../packages/rendering/src/durable/index.js";
import { buildScene, differing, lose, readBuffer } from "./_durable.js";

const B = GPUBufferUsage, T = GPUTextureUsage;

/** Buffers and textures made, written, used by the GPU and (if asked) destroyed. */
function churn(device: GPUDevice, round: number, destroy: boolean): void {
  const a = device.createBuffer({ size: 256, usage: B.COPY_SRC | B.COPY_DST });
  device.queue.writeBuffer(a, 0, new Uint32Array(64).fill(round));
  const b = device.createBuffer({ size: 256, usage: B.COPY_SRC | B.COPY_DST });
  const mapped = device.createBuffer({ size: 64, usage: B.VERTEX, mappedAtCreation: true });
  new Uint8Array(mapped.getMappedRange()).fill(round & 255);
  mapped.unmap();
  const texture = device.createTexture({ size: [16, 16], mipLevelCount: 2, format: "rgba8unorm", usage: T.COPY_DST | T.TEXTURE_BINDING });
  device.queue.writeTexture({ texture }, new Uint8Array(16 * 16 * 4).fill(round & 255), { bytesPerRow: 64 }, [16, 16]);
  const target = device.createTexture({ size: [16, 16], format: "rgba8unorm", usage: T.RENDER_ATTACHMENT | T.COPY_SRC });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(a, 0, b, 0, 256);
  encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), clearValue: [1, 0, 0, 1], loadOp: "clear", storeOp: "store" }] }).end();
  device.queue.submit([encoder.finish()]);
  if (destroy) for (const resource of [a, b, mapped, texture, target]) resource.destroy();
}

async function collected(done: () => boolean): Promise<boolean> {
  const gc = (globalThis as { gc?: () => void }).gc;
  for (let i = 0; i < 100 && !done(); i++) {
    if (gc !== undefined) gc();
    else { const junk: unknown[] = []; for (let j = 0; j < 200; j++) junk.push(new Uint8Array(1 << 20)); }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  return done();
}

describe.skipIf(isWebGL2Run)("durable device: what it holds on to", () => {
  for (const kind of ["memory", "file"] as const) {
    it(`holds nothing of destroyed resources (${kind} store)`, async () => {
      const store = kind === "memory" ? new MemoryStore() : new FileStore();
      const device = await requestDurableDevice({ store, keepAll: true });
      const durable = durableOf(device)!;
      const scene = buildScene(device);
      scene.draw();
      const before = await scene.read();
      await durable.settle();
      const base = durable.usage(), images = store.count;

      for (let round = 0; round < 200; round++) {
        churn(device, round, true);
        if (round % 50 === 25) await lose(durable, round % 100 === 25);
      }
      await durable.settle();
      expect(durable.usage()).toEqual(base);
      expect(durable.usage()).toMatchObject({ logEntries: 0, logBytes: 0, zombies: 0, unread: 0, reload: 0 });
      expect(store.count).toBe(images);

      // and the scene is as it was
      scene.draw();
      expect(differing(await scene.read(), before)).toBe(0);
      device.destroy();
    }, 60000);
  }

  it("the log stays within its limit when nothing is ever read back", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, checkpoints: false, logLimitBytes: 64 * 1024 });
    const durable = durableOf(device)!;
    const kept = device.createBuffer({ size: 4096, usage: B.COPY_SRC | B.COPY_DST });
    const target = device.createBuffer({ size: 4096, usage: B.COPY_SRC | B.COPY_DST });
    let last = new Uint8Array(0);
    for (let round = 0; round < 500; round++) {
      last = new Uint8Array(4096).fill(round & 255);
      device.queue.writeBuffer(kept, 0, last);
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(kept, 0, target, 0, 4096);
      device.queue.submit([encoder.finish()]);
      expect(durable.usage().logBytes).toBeLessThanOrEqual(64 * 1024 + 4096 + 512);
    }
    expect(durable.stats.logDropped).toBeGreaterThan(0);
    // what was written by the CPU is there after a loss, whatever left the log
    await lose(durable, true);
    expect(differing(await readBuffer(device, kept), last)).toBe(0);
    device.destroy();
  }, 60000);

  it("lets go of resources that are dropped without being destroyed", async () => {
    const store = new MemoryStore();
    const device = await requestDurableDevice({ store, keepAll: true });
    const durable = durableOf(device)!;
    await durable.settle();
    const base = durable.usage().resources, images = store.count;
    for (let round = 0; round < 50; round++) churn(device, round, false);
    await durable.settle();
    expect(durable.usage().resources).toBeGreaterThan(base);
    const gone = await collected(() => durable.usage().resources === base);
    expect(gone, `resources still registered: ${durable.usage().resources - base}`).toBe(true);
    expect(store.count).toBe(images);
    device.destroy();
  }, 60000);
});

describe.skipIf(isWebGL2Run)("durable device: render targets", () => {
  it("what is drawn is not read back: after a loss it is empty, named, and drawn again the same", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const scene = buildScene(device);
    for (let frame = 0; frame < 20; frame++) { scene.setParams([1, 1, 1, 1], [frame / 40, 0], 0.3, 0); scene.draw(); }
    const drawn = await scene.read();
    await durable.settle();
    expect(durable.stats.readBack).toBe(0);
    expect(durable.usage().logEntries).toBe(0);

    const lost: object[][] = [];
    durable.onRestored((info) => lost.push([...info.lost]));
    await lose(durable, true);
    expect(lost[0]).toEqual([scene.target]);
    expect((await scene.read()).every((byte) => byte === 0)).toBe(true);
    scene.draw();
    expect(differing(await scene.read(), drawn)).toBe(0);
    expect(durable.stats.readBack).toBe(0);
    device.destroy();
  }, 30000);

  it("one declared with keep is read after every draw and comes back by itself", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const scene = buildScene(device);
    expect(keep(scene.target)).toBe(scene.target);
    for (let frame = 0; frame < 5; frame++) {
      scene.setParams([1, 1, 1, 1], [frame / 40, 0], 0.3, 0);
      scene.draw();
      await durable.settle();
      expect(durable.stats.readBack).toBe((frame + 1) * 64 * 64 * 4);
    }
    const drawn = await scene.read();
    const lost: object[][] = [];
    durable.onRestored((info) => lost.push([...info.lost]));
    for (const immediate of [true, false]) {
      await lose(durable, immediate);
      expect(differing(await scene.read(), drawn)).toBe(0);
    }
    expect(lost).toEqual([[], []]);
    expect(durable.stats.readBack).toBe(5 * 64 * 64 * 4);
    device.destroy();
  }, 30000);

  it("keep does nothing on a device that is not durable", async () => {
    const plain = await (await navigator.gpu.requestAdapter())!.requestDevice();
    const buffer = plain.createBuffer({ size: 16, usage: B.COPY_DST });
    expect(keep(buffer)).toBe(buffer);
    plain.destroy();
  });
});

describe.skipIf(isWebGL2Run)("durable device: copies into a texture", () => {
  it("only the box a copy wrote is read back, and the whole texture comes back", async () => {
    const adapter = (await navigator.gpu.requestAdapter())!;
    const plain = await adapter.requestDevice();
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const make = (d: GPUDevice): GPUTexture => {
      const texture = d.createTexture({ size: [256, 256, 4], format: "rgba8unorm", usage: T.COPY_DST | T.COPY_SRC | T.TEXTURE_BINDING | T.RENDER_ATTACHMENT });
      const all = new Uint8Array(256 * 256 * 4 * 4);
      for (let i = 0; i < all.length; i++) all[i] = (i * 7) & 255;
      d.queue.writeTexture({ texture }, all, { bytesPerRow: 1024, rowsPerImage: 256 }, [256, 256, 4]);
      return texture;
    };
    const copy = (d: GPUDevice, texture: GPUTexture, x: number, y: number, layer: number, w: number, h: number, value: number): void => {
      const source = d.createBuffer({ size: 256 * h, usage: B.COPY_SRC | B.COPY_DST });
      d.queue.writeBuffer(source, 0, new Uint8Array(256 * h).fill(value));
      const encoder = d.createCommandEncoder();
      encoder.copyBufferToTexture({ buffer: source, bytesPerRow: 256, rowsPerImage: h }, { texture, origin: [x, y, layer] }, [w, h, 1]);
      d.queue.submit([encoder.finish()]);
    };
    const [expected, texture] = [make(plain), keep(make(device))];
    await durable.settle();
    const before = durable.stats.readBack;
    for (const [d, t] of [[plain, expected], [device, texture]] as const) {
      copy(d, t, 10, 20, 1, 32, 16, 200);
      copy(d, t, 40, 30, 1, 8, 8, 90);
      copy(d, t, 100, 100, 3, 16, 16, 33);
    }
    await durable.settle();
    // the union of the boxes over layers 1..3 (x 10..116, y 20..116), not the 1 MiB of the texture
    expect(durable.stats.readBack - before).toBeLessThanOrEqual(512 * 96 * 3);   // rows are read padded to 256 bytes
    expect(durable.stats.readBack - before).toBeGreaterThan(0);
    await lose(durable, true);
    const { readTexture } = await import("./_durable.js");
    expect(differing(await readTexture(device, texture), await readTexture(plain, expected))).toBe(0);
    device.destroy(); plain.destroy();
  }, 30000);
});

describe.skipIf(isWebGL2Run)("file store: when its page is gone", () => {
  const folders = async (): Promise<string[]> => {
    const root = await navigator.storage.getDirectory();
    const parent = await root.getDirectoryHandle("wombat-durable", { create: true });
    const names: string[] = [];
    for await (const name of (parent as unknown as { keys(): AsyncIterable<string> }).keys()) names.push(name);
    return names;
  };

  it("a folder no live page holds is removed by the next store; one in use is kept", async () => {
    const root = await navigator.storage.getDirectory();
    const parent = await root.getDirectoryHandle("wombat-durable", { create: true });
    const dead = await parent.getDirectoryHandle("dead-session", { create: true });
    const file = await (await dead.getFileHandle("b1", { create: true })).createWritable();
    await file.write(new Uint8Array(1024));
    await file.close();

    const first = new FileStore();
    first.write("k", 4, 0, new Uint8Array([1, 2, 3, 4]));
    await first.flush();
    expect(await folders()).not.toContain("dead-session");

    const second = new FileStore();
    await second.flush();
    const mine = [first, second].map((store) => (store as unknown as { session: string }).session);
    for (const name of mine) expect(await folders()).toContain(name);
    expect([...(await first.read("k"))!]).toEqual([1, 2, 3, 4]);

    // a store that is disposed of takes its folder with it
    first.dispose(); second.dispose();
    const left = async (): Promise<boolean> => { const names = await folders(); return mine.some((name) => names.includes(name)); };
    for (let i = 0; i < 100 && await left(); i++) await new Promise((resolve) => setTimeout(resolve, 20));
    expect(await left()).toBe(false);
  }, 30000);
});
