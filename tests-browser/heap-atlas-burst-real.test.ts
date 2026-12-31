// Real-GPU test: many textures taken on in ONE upload batch (a frame). The
// pages they need are known when the batch is flushed, so the array grows
// once, to its final layer count; a growth per page made arrays of 2, 3 and
// 4 layers that lived side by side. The mip kernel's scratch buffers and
// staging textures are gone when the flush returns, not after the frame.
// And every texture's pixels are where its placement says.

import { describe, expect, it } from "vitest";
import { AVal } from "@aardworx/wombat.adaptive";
import { ITexture } from "@aardworx/wombat.rendering/core";
import { AtlasPool, setAtlasPageSize, ATLAS_UPLOAD_PART_BYTES } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { requestRealDevice } from "./_realGpu.js";
import { readTexture } from "./_durable.js";

function solid(r: number, g: number, b: number, n: number): Uint8Array {
  const d = new Uint8Array(n * n * 4);
  for (let i = 0; i < n * n; i++) d.set([r, g, b, 255], i * 4);
  return d;
}

describe("heap atlas: a burst of textures in one batch (real GPU)", () => {
  it("grows the array once and releases the scratch with the flush", async () => {
    setAtlasPageSize(512);
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    // every texture and buffer made from here on, and whether it is still alive
    const made: { label: string; alive: boolean }[] = [];
    const watch = <T extends { destroy(): void; label: string }>(x: T): T => {
      const entry = { label: x.label, alive: true };
      made.push(entry);
      const destroy = x.destroy.bind(x);
      x.destroy = () => { entry.alive = false; destroy(); };
      return x;
    };
    const createTexture = device.createTexture.bind(device), createBuffer = device.createBuffer.bind(device);
    device.createTexture = (d) => watch(createTexture(d));
    device.createBuffer = (d) => watch(createBuffer(d));
    try {
      const pool = new AtlasPool(device);
      const N = 60, S = 100;
      const colour = (i: number): [number, number, number] => [(i * 37) % 256, (i * 91 + 13) % 256, 255 - i];
      const run = (batched: boolean) => {
        if (batched) pool.beginUploadBatch();
        const acqs = [];
        for (let i = 0; i < N; i++) {
          const data = solid(...colour(i), S);
          acqs.push(pool.acquire("rgba8unorm", AVal.constant(ITexture.fromRaw({ data, width: S, height: S, format: "rgba8unorm" })), S, S,
            { source: { width: S, height: S, host: { kind: "raw", data } } })!);
        }
        if (batched) pool.flushUploadBatch();
        return acqs;
      };
      const acqs = run(true);
      const pages = pool.pagesFor("rgba8unorm").length;
      expect(pages).toBeGreaterThanOrEqual(3);
      expect(pool.pageSizeNow).toEqual({ width: 512, height: 512 });

      // arrays of the full page size: the one page there was before a second was needed, and the final one
      const arrays = made.filter((m) => /^atlas\/rgba8unorm\[\d+\]$/.test(m.label)).map((m) => m.label);
      expect(arrays.filter((l) => l !== "atlas/rgba8unorm[1]")).toEqual([`atlas/rgba8unorm[${pages}]`]);
      // the kernel's scratch is released with the flush
      const scratch = made.filter((m) => m.label.startsWith("atlas/mipGutter/") || m.label.startsWith("atlas/staging"));
      expect(scratch.length).toBeGreaterThan(0);
      expect(scratch.filter((m) => m.alive).map((m) => m.label)).toEqual([]);

      await device.queue.onSubmittedWorkDone();
      const texture = pool.textureFor("rgba8unorm")!;
      expect(texture.depthOrArrayLayers).toBe(pages);
      const px = await readTexture(device, texture);
      const W = texture.width, H = texture.height;
      for (let i = 0; i < N; i++) {
        const a = acqs[i]!;
        const x = Math.round(a.origin.x + a.size.x / 2), y = Math.round(a.origin.y + a.size.y / 2);
        const at = ((a.pageId * H + y) * W + x) * 4;
        expect([px[at], px[at + 1], px[at + 2]], `texture ${i} on page ${a.pageId}`).toEqual(colour(i));
      }
      expect(errors).toEqual([]);
      pool.dispose();
    } finally {
      device.destroy();
    }
  }, 60000);

  it("holds no more scratch than one part of the uploads at a time", async () => {
    setAtlasPageSize(2048);
    const device = await requestRealDevice();
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
    let live = 0, peak = 0, total = 0;
    // (WebGPU: a scratch buffer for each upload. WebGL2: two scratch textures and one with the source.)
    const count = <T extends { destroy(): void; label: string }>(x: T, bytes: number): T => {
      if (!x.label.startsWith("atlas/mipGutter/scratch") && !x.label.startsWith("atlas/mipGutter/source")) return x;
      live += bytes; total += bytes; peak = Math.max(peak, live);
      const destroy = x.destroy.bind(x);
      x.destroy = () => { live -= bytes; destroy(); };
      return x;
    };
    const createBuffer = device.createBuffer.bind(device), createTexture = device.createTexture.bind(device);
    device.createBuffer = (d) => { const b = createBuffer(d); return count(b, b.size); };
    device.createTexture = (d) => { const t = createTexture(d); return count(t, t.width * t.height * t.depthOrArrayLayers * 4); };
    try {
      const pool = new AtlasPool(device);
      const N = 80, S = 508; // (a scratch buffer of 512 × 512 texels, 1 MB, for each)
      pool.beginUploadBatch();
      const acqs = [];
      for (let i = 0; i < N; i++) {
        const data = solid(i, 255 - i, 7, S);
        acqs.push(pool.acquire("rgba8unorm", AVal.constant(ITexture.fromRaw({ data, width: S, height: S, format: "rgba8unorm" })), S, S,
          { source: { width: S, height: S, host: { kind: "raw", data } } })!);
      }
      pool.flushUploadBatch();
      expect(total).toBeGreaterThan(2 * ATLAS_UPLOAD_PART_BYTES);
      expect(peak).toBeLessThanOrEqual(ATLAS_UPLOAD_PART_BYTES + 4 * 1024 * 1024);
      expect(live).toBe(0);
      await device.queue.onSubmittedWorkDone();
      const texture = pool.textureFor("rgba8unorm")!;
      const px = await readTexture(device, texture);
      for (let i = 0; i < N; i++) {
        const a = acqs[i]!;
        const at = ((a.pageId * texture.height + Math.round(a.origin.y + a.size.y / 2)) * texture.width + Math.round(a.origin.x + a.size.x / 2)) * 4;
        expect([px[at], px[at + 1], px[at + 2]], `texture ${i}`).toEqual([i, 255 - i, 7]);
      }
      expect(errors).toEqual([]);
      pool.dispose();
    } finally {
      device.destroy();
    }
  }, 60000);
});
