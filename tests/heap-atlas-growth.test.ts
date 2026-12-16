// AtlasPool pages start as large as their first texture needs and grow, a
// side at a time, to the configured page size before a second page (layer)
// is added. Four small colour tables (the point cloud's) took a whole
// 4096² page (64 MB) before; now they take a strip of a few hundred KB.
// A growth copies what is on the pages and leaves every placement where
// it is, and tells whoever binds the arrays (onPageAdded).

import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AVal } from "@aardworx/wombat.adaptive";
import { ITexture } from "../packages/rendering/src/core/texture.js";
import { AtlasPool, ATLAS_MIN_PAGE, setAtlasPageSize } from "../packages/rendering/src/runtime/textureAtlas/atlasPool.js";
import { MockGPU } from "./_mockGpu.js";

if (typeof (globalThis as { GPUTextureUsage?: unknown }).GPUTextureUsage === "undefined") {
  (globalThis as Record<string, unknown>).GPUTextureUsage = {
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10,
  };
}

function table(w: number, h: number) {
  const tex = ITexture.fromRaw({ data: new Uint8Array(w * h * 4), width: w, height: h, format: "rgba8unorm" });
  if (tex.kind !== "host") throw new Error("expected host texture");
  return { av: AVal.constant(tex), host: tex.source, w, h };
}
function acquire(pool: AtlasPool, t: ReturnType<typeof table>) {
  const acq = pool.acquire("rgba8unorm", t.av, t.w, t.h, { source: { width: t.w, height: t.h, host: t.host } });
  if (acq === null) throw new Error("not placed");
  return acq;
}

describe("AtlasPool pages grow before they are added", () => {
  beforeEach(() => setAtlasPageSize(4096));
  afterEach(() => setAtlasPageSize(4096));

  it("the first page is as large as the first texture needs", () => {
    const pool = new AtlasPool(new MockGPU().device);
    acquire(pool, table(1024, 9));
    // 1028 × 13 with gutters: 2048 wide, the minimum high
    expect(pool.pageSizeNow).toEqual({ width: 2048, height: ATLAS_MIN_PAGE });
    expect(pool.textureFor("rgba8unorm")!.width).toBe(2048);
    expect(pool.textureFor("rgba8unorm")!.height).toBe(ATLAS_MIN_PAGE);
  });

  it("the point cloud's four tables share one small page", () => {
    const pool = new AtlasPool(new MockGPU().device);
    for (const [w, h] of [[1024, 9], [1024, 1], [256, 3], [256, 1]] as const) acquire(pool, table(w, h));
    expect(pool.pagesFor("rgba8unorm").length).toBe(1);
    const { width, height } = pool.pageSizeNow;
    expect(width * height * 4).toBeLessThanOrEqual(2 * 1024 * 1024);
  });

  it("grows a side at a time, keeps every placement, and tells the binders", () => {
    const pool = new AtlasPool(new MockGPU().device);
    let added = 0;
    pool.onPageAdded("rgba8unorm", () => { added++; });
    const ts = Array.from({ length: 7 }, () => table(200, 200));
    const at = new Map<unknown, string>();
    acquire(pool, ts[0]!);
    expect(pool.pageSizeNow).toEqual({ width: 256, height: 256 });
    for (const t of ts) {
      const a = acquire(pool, t);
      at.set(t.av, `${a.pageId}:${a.origin.x},${a.origin.y}`);
      // every earlier placement is where it was
      for (const [av, where] of at) {
        const e = pool.entry(av as never)!;
        expect(`${e.pageId}:${e.origin.x},${e.origin.y}`).toBe(where);
      }
    }
    // seven 204² rects: 512 × 1024 after two growths; still one page, the array as large
    expect(pool.pagesFor("rgba8unorm").length).toBe(1);
    expect(pool.pageSizeNow).toEqual({ width: 512, height: 1024 });
    expect(pool.textureFor("rgba8unorm")!.width).toBe(512);
    expect(pool.textureFor("rgba8unorm")!.height).toBe(1024);
    expect(added).toBeGreaterThanOrEqual(3); // the first page and two growths
  });

  it("adds a second page only once the first has the configured size", () => {
    setAtlasPageSize(1024);
    const pool = new AtlasPool(new MockGPU().device);
    for (let i = 0; i < 4; i++) acquire(pool, table(500, 500));
    expect(pool.pagesFor("rgba8unorm").length).toBe(1);
    expect(pool.pageSizeNow).toEqual({ width: 1024, height: 1024 });
    const fifth = acquire(pool, table(500, 500));
    expect(fifth.pageId).toBe(1);
    expect(pool.pagesFor("rgba8unorm").length).toBe(2);
    expect(pool.pageSizeNow).toEqual({ width: 1024, height: 1024 });
  });
});
