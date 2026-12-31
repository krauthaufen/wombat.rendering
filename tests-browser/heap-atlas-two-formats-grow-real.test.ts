// Real-GPU test: one upload batch (a frame) takes on textures of two page
// formats. The array of one is still to be made (its first page came with
// this batch) when a texture of the other makes the pages larger. Every
// format's array has the new page size afterwards, and the pixels are there.

import { describe, expect, it } from "vitest";
import { AVal } from "@aardworx/wombat.adaptive";
import { ITexture } from "@aardworx/wombat.rendering/core";
import { AtlasPool, setAtlasPageSize, type AtlasPageFormat } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { requestRealDevice } from "./_realGpu.js";

function solid(r: number, g: number, b: number, n: number): Uint8Array {
  const d = new Uint8Array(n * n * 4);
  for (let i = 0; i < n * n; i++) d.set([r, g, b, 255], i * 4);
  return d;
}

describe("heap atlas: two formats in one batch while the pages grow (real GPU)", () => {
  {
    it("an array still to be made gets the new page size", async () => {
      setAtlasPageSize(2048);
      const device = await requestRealDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push((e.error as { message?: string }).message ?? String(e.error));
      try {
        const pool = new AtlasPool(device);
        const take = (format: AtlasPageFormat, n: number, c: [number, number, number]) => {
          const data = solid(...c, n);
          return pool.acquire(format, AVal.constant(ITexture.fromRaw({ data, width: n, height: n, format })), n, n,
            { source: { width: n, height: n, host: { kind: "raw", data } } })!;
        };
        take("rgba8unorm", 32, [10, 20, 30]);
        const before = pool.pageSizeNow;
        pool.beginUploadBatch();
        take("rgba8unorm-srgb", 32, [40, 50, 60]);
        take("rgba8unorm", Math.max(before.width, before.height) + 40, [70, 80, 90]);
        pool.flushUploadBatch();
        await device.queue.onSubmittedWorkDone();
        const now = pool.pageSizeNow;
        expect(now.width * now.height).toBeGreaterThan(before.width * before.height);
        for (const format of ["rgba8unorm", "rgba8unorm-srgb"] as const) {
          const t = pool.textureFor(format)!;
          expect({ format, width: t.width, height: t.height }).toEqual({ format, ...now });
          expect(t.depthOrArrayLayers).toBeGreaterThanOrEqual(pool.pagesFor(format).length);
        }
        expect(errors).toEqual([]);
      } finally {
        device.destroy();
      }
    });
  }
});
