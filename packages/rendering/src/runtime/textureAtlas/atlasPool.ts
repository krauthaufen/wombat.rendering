// AtlasPool — aval-keyed refcounted sub-rect allocator over shared
// 4096×4096 atlas pages.
//
// Mirrors the UniformPool / IndexPool pattern in heapScene: identity
// keyed on the source `aval<ITexture>`; multiple ROs referencing the
// same texture share one sub-rect; refcount drives free-on-release.
//
// Storage shape: per format, N independent 2D `GPUTexture` "pages",
// each its own 4096² image. The shader binds N consecutive single-
// texture BGL slots per format (linear/srgb) and switches on
// `pageRef` (0..N-1). Adding a new page = allocate a fresh
// GPUTexture and slot it into the next bind-group entry — no GPU-
// side `copyTextureToTexture` of the array, unlike a `texture_2d_array`
// design.
//
// `binding_array<texture_2d<f32>, N>` would be simpler in the shader
// but requires Chrome's experimental `bindless-textures` feature;
// WebGPU 1.0's `GPUBindGroupEntry.resource` doesn't accept arrays of
// views. The N-consecutive-bindings approach is core WebGPU 1.0.
//
// MVP scope (per docs/heap-textures-plan.md):
//   - Tier S/M: source ≤ 1024×1024.
//   - Two formats: rgba8unorm, rgba8unorm-srgb.
//   - No eviction. New pages are allocated lazily up to
//     ATLAS_MAX_PAGES_PER_FORMAT; allocations past that throw.
//
// Mipped textures use the classic Iliffe / id Tech 1.5×1 layout: the
// packer reserves a `1.5W × H` rect, mip 0 occupies the left W×H block
// and mips 1..N stack vertically in the right W/2-wide column. CPU
// mip generation (canvas-2d) for v1; compute-shader path is future.

import { V2f, V2i } from "@aardworx/wombat.base";
import { type aval, HashTable } from "@aardworx/wombat.adaptive";
import type { ITexture, HostTextureSource } from "../../core/texture.js";
import { TexturePacking } from "./packer.js";
import { reportDeviceError } from "../deviceErrors.js";
import {
  buildMipsAndGutterOnGpu, buildMipsAndGutterFromTexture, type MipSlot,
  beginMipGutterBatch, submitMipGutterBatch, type MipGutterBatch,
} from "./atlasMipGutterKernel.js";
// On a durable device what the GPU copies and computes into the pages is kept (../../durable).
import { keep } from "../../durable/index.js";
import { retire, heapEncodesNow } from "../heapScene/growBuffer.js";

export const ATLAS_PAGE_SIZE = 4096; // legacy default (see atlasPageSize)
/** The smallest side of a first page: the pages start as large as their
 *  first texture needs and grow to the configured page size (AtlasPool). */
export const ATLAS_MIN_PAGE = 256;
/** Scratch memory (buffers and staging textures of the mip kernel) one submit of a frame's uploads may hold. */
export const ATLAS_UPLOAD_PART_BYTES = 32 * 1024 * 1024;
const pow2 = (n: number): number => { let p = 1; while (p < n) p <<= 1; return p; };
/** Tier S/M source-side dimension cap. */
export const ATLAS_MAX_DIM = 1024;
/**
 * Maximum number of independent pages allowed per format. The shader's
 * `switch pageRef` runs an N-way ladder; the BGL declares N consecutive
 * texture slots per format. Allocations beyond this throw.
 */
// Pages are LAYERS of one `texture_2d_array` per format: the shader
// indexes `pageRef` at runtime, so the count is no longer pinned to a
// binding ladder. Layers grow on demand (new array texture + GPU-side
// layer copy + bind-group rebuild via onPageAdded); this cap only
// bounds the growth so a runaway streaming scene can't eat unbounded
// VRAM (16 × 4096² × rgba8 ≈ 1 GB per format family, lazily reached).
// Configurable via RuntimeOptions.atlasMaxPages.
export const ATLAS_MAX_PAGES_PER_FORMAT = 16;

/** Runtime-configurable layer cap (RuntimeOptions.atlasMaxPages).
 *  Routed through globalThis like the page size — bundlers can
 *  duplicate this module across entry points. */
export function atlasMaxPagesNow(): number {
  return ((globalThis as { __wombatAtlasMaxPages?: number }).__wombatAtlasMaxPages ?? ATLAS_MAX_PAGES_PER_FORMAT);
}
export function setAtlasMaxPages(n: number): void {
  (globalThis as { __wombatAtlasMaxPages?: number }).__wombatAtlasMaxPages = n;
}

/** Page edge in texels. Default suits small-memory devices; desktops
 *  pass RuntimeOptions.atlasPageSize = 8192 (must be set BEFORE any
 *  page allocation or shader generation). */
// NB: routed through globalThis, NOT a module `let` — bundlers can
// duplicate this module across the package's entry points, and a
// module-local value set via one copy is invisible to the other
// (observed: shader-gen kept emitting 4096 while pages were 8192).
export function atlasPageSizeNow(): number {
  return ((globalThis as { __wombatAtlasPageSize?: number }).__wombatAtlasPageSize ?? 4096);
}
export function setAtlasPageSize(n: number): void {
  (globalThis as { __wombatAtlasPageSize?: number }).__wombatAtlasPageSize = n;
}

/** Layers one growth of a format's array adds (RuntimeOptions.atlasGrowthLayers).
 *  Growing copies the whole array into a new one, so the old and the new
 *  array are resident together for a moment: one layer at a time keeps that
 *  peak lowest (a layer is pageSize² × 4 B: 64 MB at 4096²). */
export function atlasGrowthLayersNow(): number {
  return Math.max(1, (globalThis as { __wombatAtlasGrowthLayers?: number }).__wombatAtlasGrowthLayers ?? 1);
}
export function setAtlasGrowthLayers(n: number): void {
  (globalThis as { __wombatAtlasGrowthLayers?: number }).__wombatAtlasGrowthLayers = n;
}

/** Atlas page edge and page cap for a device's limits, where the caller set
 *  none: the page edge 4096 (the largest a 1024² tier-S texture with its mips
 *  and gutters needs no more than; 2048 where the device's largest 2D texture
 *  is smaller), the page cap the default 16, at most the device's array layers.
 *  WebGPU does not tell how much memory there is: growth is one layer at a
 *  time and an allocation the device refuses caps the atlas where it is
 *  (`AtlasPool`, out of memory). */
export function atlasLimitsFor(limits: { readonly maxTextureDimension2D?: number; readonly maxTextureArrayLayers?: number } | undefined): { pageSize: number; maxPages: number } {
  const dim = limits?.maxTextureDimension2D ?? 8192;
  const layers = limits?.maxTextureArrayLayers ?? 256;
  return { pageSize: dim >= 4096 ? 4096 : 2048, maxPages: Math.max(1, Math.min(ATLAS_MAX_PAGES_PER_FORMAT, layers)) };
}

export type AtlasPageFormat = "rgba8unorm" | "rgba8unorm-srgb";

export const ATLAS_PAGE_FORMATS: readonly AtlasPageFormat[] = ["rgba8unorm", "rgba8unorm-srgb"];

/** Format index used in the drawHeader: 0 = linear, 1 = srgb. */
export const atlasFormatIndex = (f: AtlasPageFormat): number =>
  f === "rgba8unorm-srgb" ? 1 : 0;

export interface AtlasPage {
  readonly format: AtlasPageFormat;
  /**
   * The format family's shared `texture_2d_array` — this page is layer
   * `pageId` of it. NOT stable across growth: adding pages past the
   * current layer count reallocates the array (existing layers are
   * GPU-copied across and `onPageAdded` fires so bind groups rebuild).
   * Always read through this getter, never cache the GPUTexture.
   */
  readonly texture: GPUTexture;
  /** Immutable packer state — `tryAdd`/`remove` produce new instances. */
  packing: TexturePacking<number>;
  /**
   * Layer index in the format's array texture (0..N-1). Same value
   * flows into the drawHeader `pageRef` field; the shader indexes the
   * array with it at runtime.
   */
  readonly pageId: number;
  /**
   * Set on a *solo page*: a texture too large for the shared pages, given a
   * one-layer array of its own sized to it (docs/heap-large-textures.md).
   * `pageId` is then 0 (its only layer); heap buckets bind the page in place
   * of the format's array and key on this id.
   */
  readonly soloId?: number;
}

/** The largest texture side a solo page is made for (WebGPU's guaranteed
 *  `maxTextureDimension2D`, less the gutters and the mip column). */
export const SOLO_MAX_DIM = 8192;

/** The reserved rect of one entry: mip 0 plus its 2-px gutters, and with
 *  mips the Iliffe column beside it. */
export function reservedSize(width: number, height: number, numMips: number): { w: number; h: number } {
  const w = numMips > 1 ? (width + 4) + Math.max(1, width >> 1) + 4 : width + 4;
  let h = height + 4;
  if (numMips > 1) {
    let stackedH = 0;
    for (let k = 1; k < numMips; k++) stackedH += Math.max(1, height >> k) + 4;
    h = Math.max(h, stackedH);
  }
  return { w, h };
}

export interface AtlasAcquisition {
  /** Page slot index within the format's binding sequence (0..N-1). */
  readonly pageId: number;
  /** Top-left of mip 0's interior in the atlas, in atlas pixels. */
  readonly origin: V2f;
  /** Size of mip 0's interior in the atlas, in atlas pixels. */
  readonly size: V2f;
  /** Number of mip levels stored for this acquisition (1 = no pyramid). */
  readonly numMips: number;
  /** Stable refcount handle: pass back to `release`. */
  readonly ref: number;
  /** The page's GPUTexture (so the caller can pin it in the bind group). */
  readonly page: AtlasPage;
}

interface AtlasEntry {
  /**
   * Avals pointing to this entry. With §5b value-equality dedup,
   * multiple distinct constant avals can alias the same sub-rect —
   * `aliases` carries every one of them so final release can clear
   * all entriesByAval bindings. Length == 1 in the non-deduped case.
   */
  aliases: aval<ITexture>[];
  /**
   * How many of `refcount` each alias holds (the refs taken with that
   * aval: `acquire`, `incRef`, `pinEntry`, less its `release`s). When a
   * changing alias moves to another texture (`repack`) exactly its
   * share leaves this entry and goes to the new one.
   */
  aliasRefs: Map<aval<ITexture>, number>;
  /**
   * The host source this sub-rect was uploaded from (HostTextureSource
   * for kind:"host"): every aval whose value has that source shares the
   * entry, constant or not. Undefined when the entry has no host source
   * (GPU-backed).
   */
  readonly valueKey: GPUTexture | HostTextureSource | undefined;
  readonly format: AtlasPageFormat;
  readonly pageId: number;
  /** Reserved rect in the atlas (covers the full 1.5W×H pyramid for mipped). */
  readonly subRect: { x: number; y: number; w: number; h: number };
  /** Mip-0 size in atlas pixels (== logical source W×H). */
  readonly mip0: { w: number; h: number };
  readonly numMips: number;
  refcount: number;
  /** Stable handle returned to callers. */
  readonly ref: number;
  /** The entry's own page when it is a solo page (destroyed with it). */
  solo?: AtlasPage;
}

/** Source descriptor accepted by `acquire` (small enough not to need a full ITexture). */
export interface AtlasSource {
  readonly width: number;
  readonly height: number;
  /**
   * The host source for upload. The pool calls
   * `device.queue.copyExternalImageToTexture` (external) or
   * `writeTexture` (raw) into the page region the first time the
   * sub-rect is allocated. For mipped uploads the pool downscales
   * via canvas-2d and uploads each level into the pyramid sub-region.
   */
  readonly host?: HostTextureSource;
  /**
   * A GPU-resident source: the pool copies it into the page region via
   * `copyTextureToTexture` (instead of the host `copyExternalImageToTexture`
   * / `writeTexture` path). Used for adapter-packed textures — e.g. the
   * cube face-grid `heapAdapter` builds on the GPU. Mutually exclusive with
   * `host`; mip generation is not applied (caller supplies mip 0 only).
   */
  readonly gpuTexture?: GPUTexture;
}

export interface AtlasAcquireOptions {
  readonly source?: AtlasSource;
  /** When true, reserve a 1.5W×H rect and store an embedded mip pyramid. */
  readonly wantsMips?: boolean;
  /**
   * Number of mip levels to store. Defaults to
   * `floor(log2(max(w,h))) + 1` (full chain to 1×1).
   */
  readonly numMips?: number;
  /**
   * The texture must lie on the SHARED pages: a draw that samples several
   * textures cannot use a page of its own for one of them (that page is
   * bound in place of the whole array). If it is too large for the pages
   * as they are, the pages are given a longer edge (see `growEdge`); until
   * the device has confirmed that, `acquire` returns null.
   */
  readonly shared?: boolean;
}

/** Adds `d` to the refs `av` holds on `e` (see `AtlasEntry.aliasRefs`). */
function bumpAlias(e: { aliasRefs: Map<aval<ITexture>, number> }, av: aval<ITexture>, d: number): void {
  const n = (e.aliasRefs.get(av) ?? 0) + d;
  if (n > 0) e.aliasRefs.set(av, n); else e.aliasRefs.delete(av);
}

/**
 * Default mip count for a `w×h` source: full chain down to 1×1.
 */
export const defaultMipCount = (w: number, h: number): number =>
  Math.floor(Math.log2(Math.max(w, h))) + 1;

/**
 * Mip-k pixel size given mip-0 size `(w,h)`. Halves each level and
 * floors at 1×1.
 */
export const mipPixelSize = (w: number, h: number, k: number): { w: number; h: number } => ({
  w: Math.max(1, w >> k),
  h: Math.max(1, h >> k),
});

/**
 * Mip-k interior offset from mip-0 interior, both inside the embedded
 * Iliffe pyramid. Mip 0 is at (0,0). Mips 1..N stack vertically in
 * the column at x = W + 4 (mip-0 width + 2 px right gutter of mip-0
 * + 2 px left gutter of the mip column). Each mip k>=1 sits below
 * mip k-1 with 4 px of vertical gutter between them (2 px bottom of
 * mip k-1 + 2 px top of mip k):
 *   y_k = sum_{j=1..k-1} (max(1, H >> j) + 4).
 * Caller writes at `(uploadOrigin + mipOffsetInPyramid(w, h, k))`
 * where uploadOrigin is mip-0's interior pixel position.
 */
export const mipOffsetInPyramid = (
  w: number,
  h: number,
  k: number,
): { x: number; y: number } => {
  if (k === 0) return { x: 0, y: 0 };
  let y = 0;
  for (let j = 1; j < k; j++) y += Math.max(1, h >> j) + 4;
  return { x: w + 4, y };
};

/**
 * Pull `(format, width, height, mipLevelCount, host?)` out of an
 * ITexture for atlas eligibility. Mirrors `heapAdapter.describeTexture`
 * — kept local so `repack` can validate without importing the adapter.
 * Returns `null` for sources we can't measure.
 */
function describeAtlasTexture(t: ITexture): {
  format: GPUTextureFormat; width: number; height: number;
  mipLevelCount: number; host?: HostTextureSource;
} | null {
  if (t.kind === "gpu") {
    const tex = t.texture;
    return {
      format: tex.format, width: tex.width, height: tex.height,
      mipLevelCount: tex.mipLevelCount,
    };
  }
  // URL-deferred textures are resolved at the Sg layer, never atlas-routed.
  if (t.kind === "url") return null;
  // Cube maps are packed to a standalone 2D grid by heapAdapter, never atlased.
  if (t.kind === "cube") return null;
  const src = t.source;
  if (src.kind === "raw") {
    return {
      format: src.format, width: src.width, height: src.height,
      mipLevelCount: src.mipLevelCount ?? 1, host: src,
    };
  }
  const ext = src.source as unknown;
  // Prefer the creation-time snapshot (survives ImageBitmap.close()).
  let w = src.width ?? 0, h = src.height ?? 0;
  if (w <= 0 || h <= 0) {
    if (typeof HTMLVideoElement !== "undefined" && ext instanceof HTMLVideoElement) {
      w = ext.videoWidth; h = ext.videoHeight;
    } else if (typeof ImageData !== "undefined" && ext instanceof ImageData) {
      w = ext.width; h = ext.height;
    } else {
      const any = ext as { width?: number; height?: number };
      w = any.width ?? 0; h = any.height ?? 0;
    }
  }
  if (w <= 0 || h <= 0) return null;
  return {
    format: src.format ?? "rgba8unorm",
    width: w, height: h,
    mipLevelCount: src.generateMips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1,
    host: src,
  };
}

/**
 * Aval-identity keyed pool over the per-format page sets. Multiple
 * acquisitions of the same `aval<ITexture>` share one sub-rect; the
 * refcount drives release.
 */
export class AtlasPool {
  private readonly pagesByFormat = new Map<AtlasPageFormat, AtlasPage[]>();
  private readonly pageAddedListeners = new Map<AtlasPageFormat, Set<(pageId: number) => void>>();
  /** Per-format shared array texture (pages = layers). */
  private readonly storesByFormat = new Map<AtlasPageFormat, { texture: GPUTexture; layers: number }>();
  /**
   * Per format, the array textures of growths not yet confirmed by the
   * device, oldest first, after the last confirmed one (`ok`). A growth's
   * allocation may fail for lack of memory, which WebGPU reports only
   * later (`popErrorScope`): until then the array it copied from stays
   * alive, so a failure can go back to it.
   */
  private readonly growthsByFormat = new Map<AtlasPageFormat, { texture: GPUTexture; layers: number; state: "pending" | "ok" | "failed"; firstRef: number }[]>();
  /** Per format, the layer count the device could not grow past (out of memory). */
  private readonly oomCapByFormat = new Map<AtlasPageFormat, number>();
  /**
   * Size of this pool's pages, in texels (0 before the first page). The
   * first page is only as large as what it first takes (each side the next
   * power of two, at least ATLAS_MIN_PAGE): four small colour tables need a
   * strip of a few hundred KB, not a 4096² page of 64 MB. The pages GROW, a
   * side at a time, while what comes next does not fit (`growPages`), up to
   * the configured page size; only then is a second page (layer) added.
   * Beyond it a texture that has to share the pages grows them further
   * (`growEdge`). What is on a page stays where it is: placements are in
   * atlas pixels and the shader divides by the bound array's size.
   */
  private pageW = 0;
  private pageH = 0;
  /** `heapEncodesNow()` when the arrays were last replaced by a growth of the pages (see `retire`). */
  private storesBornAt = -1;
  /** The largest edge the device was willing to give (after a refusal). */
  private edgeCap = Infinity;
  private edgeGrowing = false;
  get pageEdgeNow(): number { return Math.max(this.pageW, this.pageH) || atlasPageSizeNow(); }
  /** The pages' size now, in texels (0 × 0 before the first page). */
  get pageSizeNow(): { width: number; height: number } { return { width: this.pageW, height: this.pageH }; }
  private readonly layersLostListeners = new Map<AtlasPageFormat, Set<(firstLostPage: number) => void>>();
  /**
   * Keyed by `aval<ITexture>` under the aval equality protocol: a
   * `HashTable` (not a JS `Map`) so two distinct `AVal.constant(tex)`
   * built at different call sites — including ones wrapping
   * structurally-equal `ITexture` values, e.g. `ITexture.fromUrl("X")`
   * twice (which are in fact the *same* interned object) — collapse to
   * one entry. Reactive (non-constant) avals key by reference, which is
   * correct since their value can change. This subsumes the old `§5b`
   * value-key side-table entirely.
   */
  private readonly entriesByAval = new HashTable<aval<ITexture>, AtlasEntry>();
  private readonly entriesByRef = new Map<number, AtlasEntry>();
  /**
   * §5b value-equality dedup map. Constant avals (`isConstant ===
   * true`) wrapping the same inner GPUTexture (kind:"gpu") or
   * HostTextureSource (kind:"host") collapse to one sub-rect.
   * Reactive avals fall through to identity-only since their
   * content can change.
   *
   * NOTE: now mostly vestigial — `entriesByAval` being a content-keyed
   * `HashTable` already collapses constant-aval siblings. Kept for the
   * (rare) case where two constant avals wrap *different* `ITexture`
   * wrapper objects that nevertheless reference the same inner GPU
   * resource AND don't compare equal under the ITexture protocol
   * (shouldn't happen with the factory functions, but a hand-built
   * `{kind:"gpu", texture}` literal wouldn't carry the protocol).
   */
  private readonly entriesByValueKey = new Map<GPUTexture | HostTextureSource, AtlasEntry>();
  /**
   * LRU of refcount-0 entries. Insertion order = age (oldest first).
   * Released entries land here instead of being freed immediately —
   * this lets a re-`acquire` of the same `aval<ITexture>` (or value-
   * keyed sibling) resurrect the sub-rect in O(1) with no GPU upload.
   * Entries leave the LRU when (a) `acquire` resurrects them, or
   * (b) a fresh acquire can't fit in any existing page and we need
   * to evict oldest-first to make room.
   *
   * Why we don't free on refcount → 0: a cset-driven workload (e.g.
   * the heap-demo-sg toggle) cycles the same texture's atlas slot
   * through 0-refs → fresh-acquire many times per second. The
   * eager-free path repeatedly upload-and-pack the same image; the
   * profiler showed `copyExternalImageToTexture` firing during every
   * toggle. With the LRU it fires only on first acquire.
   */
  private readonly lru = new Map<number, AtlasEntry>();
  /** Formats we've already reported as full (once per format, not per frame). */
  private readonly fullWarned = new Set<AtlasPageFormat>();
  /** One-shot closed-upload-source report (see `upload`). */
  private closedSourceWarned = false;
  /** True while every page of `format` is packed with live (referenced) entries. */
  isFull(format: AtlasPageFormat): boolean {
    const pages = this.pagesByFormat.get(format);
    if (pages === undefined || pages.length < this.capFor(format)) return false;
    for (const e of this.lru.values()) if (e.format === format && e.solo === undefined) return false; // something is evictable
    return true;
  }
  private nextRef = 1;

  private innerKeyOf(t: ITexture): GPUTexture | HostTextureSource {
    if (t.kind === "gpu") return t.texture;
    if (t.kind === "host") return t.source;
    throw new Error(`AtlasPool: unsupported ITexture.kind "${t.kind}" (url textures must be resolved by the Sg layer first)`);
  }

  constructor(private readonly device: GPUDevice) {
    for (const f of ATLAS_PAGE_FORMATS) {
      this.pagesByFormat.set(f, []);
      this.pageAddedListeners.set(f, new Set());
      this.layersLostListeners.set(f, new Set());
    }
  }

  /** The most pages `format` may have: the configured cap, the device's
   *  array layers, and where growth ran out of memory. */
  capFor(format: AtlasPageFormat): number {
    const layers = (this.device as { limits?: { maxTextureArrayLayers?: number } }).limits?.maxTextureArrayLayers ?? Infinity;
    return Math.min(atlasMaxPagesNow(), layers, this.oomCapByFormat.get(format) ?? Infinity);
  }

  /** True while the pool holds `ref` (a placement lost with its layer does not). */
  isLive(ref: number): boolean {
    return this.entriesByRef.has(ref);
  }

  /**
   * Subscribe to lost layers: a growth of `format`'s array that the device
   * refused (out of memory) is undone, the pages from `firstLostPage` on are
   * gone and so are their placements (`isLive` false); `onPageAdded` fires
   * too (the bind groups take the restored array). The holder of a lost
   * placement acquires a new one: until then its draws sample nothing
   * (the shader returns vec4(0) for a layer past the array).
   */
  onLayersLost(format: AtlasPageFormat, cb: (firstLostPage: number) => void): { dispose(): void } {
    const set = this.layersLostListeners.get(format)!;
    set.add(cb);
    return { dispose: () => { set.delete(cb); } };
  }

  /** The GPU device this pool renders on. Exposed so adapter-side
   *  resource preparation that needs a device (e.g. packing a cube
   *  ITexture into a standalone face-grid texture) can reach it without
   *  a separate device thread. */
  get gpuDevice(): GPUDevice { return this.device; }

  /** All currently allocated pages for a given format. */
  pagesFor(format: AtlasPageFormat): readonly AtlasPage[] {
    return this.pagesByFormat.get(format) ?? [];
  }

  /**
   * Subscribe to page-allocation events. Fires after a fresh
   * `AtlasPage` is appended to the format's page list (its `pageId`
   * is the slot the bind group should now wire up).
   */
  onPageAdded(format: AtlasPageFormat, cb: (pageId: number) => void): { dispose(): void } {
    const set = this.pageAddedListeners.get(format)!;
    set.add(cb);
    return { dispose: () => { set.delete(cb); } };
  }

  /** True for pages we can drive via the compute mip+gutter kernel.
   *  The kernel is buffer-based: it allocates a scratch storage
   *  buffer matching the sub-rect's bounding box, runs all mip
   *  downscale + gutter fill in compute passes over the buffer, then
   *  one `copyBufferToTexture` uploads the whole region to the page.
   *  No texture storage bindings are needed and no device features
   *  are required — works in core WebGPU 1.0. The only constraint is
   *  that JS-side pixel extraction succeeds, which falls back to the
   *  CPU path on headless platforms without canvas.
   *
   *  Disabled in node mock-GPU mode (which lacks queue.onSubmittedWorkDone). */
  private canUseGpuKernel(_page: AtlasPage): boolean {
    return typeof (this.device.queue as { onSubmittedWorkDone?: () => Promise<void> }).onSubmittedWorkDone === "function";
  }

  /**
   * Ensure the format's array texture has at least `layers` layers.
   * Growth allocates a fresh array (`atlasGrowthLayersNow()` more layers,
   * capped at `capFor(format)`), copies every existing layer across in one
   * `copyTextureToTexture` and binds the new array from then on; callers
   * fire `onPageAdded`, which rebuilds bind groups — so the stale-texture
   * window never reaches a render pass.
   *
   * Out of memory: the device may refuse the new array, and says so only
   * asynchronously. The allocation runs in an out-of-memory error scope and
   * the old array stays alive until the device confirms it; a refusal
   * restores the old array (`rollBack`), caps the format there and reports
   * the error, and the scene keeps rendering: new textures take the full
   * atlas's path (heapAdapter: an ordinary texture binding), those placed
   * on the lost layers are placed again (`onLayersLost`). Before, the invalid
   * array went into the heap's bind group and invalidated every draw of it.
   */
  private ensureLayers(format: AtlasPageFormat, layers: number): void {
    const cap = this.capFor(format);
    if (layers > cap) {
      throw new Error(`AtlasPool: layer request ${layers} exceeds the atlas cap ${cap}`);
    }
    const store = this.storesByFormat.get(format);
    if (store !== undefined && store.layers >= layers) return;
    // While a batch is open the array grows once, when the batch's writes are done (`drain`): pages added one
    // after the other in a frame would each make an array one layer larger and copy the one before.
    if (this.deferring) { this.wantLayers.set(format, Math.max(layers, this.wantLayers.get(format) ?? 0)); return; }
    this.growLayers(format, layers);
  }

  /** The array of `format` with at least `layers` layers, now. */
  private growLayers(format: AtlasPageFormat, layers: number): { texture: GPUTexture; layers: number } {
    const cap = this.capFor(format);
    const store = this.storesByFormat.get(format);
    if (store !== undefined && store.layers >= layers) return store;
    const next = Math.min(Math.max(layers, (store?.layers ?? 0) + atlasGrowthLayersNow()), cap);
    // The compute mip+gutter kernel works for *all* page formats: it
    // builds the pyramid + gutters in a scratch storage *buffer* and
    // finishes with `copyBufferToTexture` into the layer, so pages
    // never need STORAGE_BINDING — srgb included.
    const scoped = typeof (this.device as { pushErrorScope?: unknown }).pushErrorScope === "function";
    if (scoped) this.device.pushErrorScope("out-of-memory");
    const texture = keep(this.device.createTexture({
      label: `atlas/${format}[${next}]`,
      size: { width: this.pageW, height: this.pageH, depthOrArrayLayers: next },
      // (WebGL2: a texture is an array or it is not, also with one layer; the pages are sampled as an array)
      textureBindingViewDimension: "2d-array",
      format,
      mipLevelCount: 1,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.RENDER_ATTACHMENT,
    }));
    const scope = scoped ? this.device.popErrorScope() : undefined;
    if (store !== undefined && store.layers > 0) {
      // An OPEN upload batch may hold copies targeting the old texture —
      // submit it first, or those uploads land in the abandoned array.
      this.submitBatch();
      const enc = this.device.createCommandEncoder({ label: `atlas/${format}/grow` });
      enc.copyTextureToTexture(
        { texture: store.texture },
        { texture },
        { width: this.pageW, height: this.pageH, depthOrArrayLayers: store.layers },
      );
      this.device.queue.submit([enc.finish()]);
    }
    const fresh = { texture, layers: next };
    this.storesByFormat.set(format, fresh);
    if (scope === undefined) {
      // no error scopes (mock devices): the old array goes at once
      // (submitted work completes before destruction takes effect)
      store?.texture.destroy();
      return fresh;
    }
    let chain = this.growthsByFormat.get(format);
    if (chain === undefined) {
      // the array before this growth, confirmed: what a failure goes back to
      chain = store !== undefined ? [{ texture: store.texture, layers: store.layers, state: "ok", firstRef: 0 }] : [];
      this.growthsByFormat.set(format, chain);
    }
    // placements from here on are uploaded into the new array only (while a batch is open: those whose
    // writes are still held)
    const growth: { texture: GPUTexture; layers: number; state: "pending" | "ok" | "failed"; firstRef: number } = { texture, layers: next, state: "pending", firstRef: this.deferring ? this.heldFirstRef : this.nextRef };
    chain.push(growth);
    void scope.then(
      (error) => this.settleGrowth(format, growth, error),
      (error) => this.settleGrowth(format, growth, error instanceof Error ? error : new Error(String(error))),
    );
    return fresh;
  }

  /** A growth's allocation, confirmed (error null) or refused. */
  private settleGrowth(format: AtlasPageFormat, growth: { texture: GPUTexture; layers: number; state: "pending" | "ok" | "failed"; firstRef: number }, error: { message: string } | null): void {
    const chain = this.growthsByFormat.get(format);
    if (chain === undefined || !chain.includes(growth)) return;
    growth.state = error === null ? "ok" : "failed";
    const i = chain.findIndex((g) => g.state === "failed");
    if (i >= 0) {
      // every growth from the failed one on copied from it: all are lost
      this.rollBack(format, chain[i - 1], chain.slice(i), chain[i]!.layers, chain[i]!.firstRef, error?.message ?? chain[i]!.texture.label);
      return;
    }
    // an array whose successor is confirmed is no longer needed
    while (chain.length > 1 && chain[0]!.state === "ok" && chain[1]!.state === "ok") chain.shift()!.texture.destroy();
    if (chain.length === 1 && chain[0]!.state === "ok") this.growthsByFormat.delete(format);
  }

  /** Undoes the growths from a refused one on: back to `keep` (or no array).
   *  Lost: the pages past it, and every placement made since the refused
   *  growth (`firstLostRef` on; uploaded into the refused array only). */
  private rollBack(
    format: AtlasPageFormat,
    keep: { texture: GPUTexture; layers: number } | undefined,
    lost: readonly { texture: GPUTexture }[],
    refusedLayers: number,
    firstLostRef: number,
    message: string,
  ): void {
    const layers = keep?.layers ?? 0;
    if (keep !== undefined) this.storesByFormat.set(format, { texture: keep.texture, layers });
    else this.storesByFormat.delete(format);
    for (const g of lost) g.texture.destroy();
    this.growthsByFormat.delete(format);
    this.oomCapByFormat.set(format, layers);
    // the pages past the kept layers and every placement on them are gone
    const pages = this.pagesByFormat.get(format)!;
    const lostPages = pages.length - Math.min(pages.length, layers);
    pages.length = Math.min(pages.length, layers);
    let lostEntries = 0;
    for (const e of [...this.entriesByRef.values()]) {
      if (e.format !== format || (e.pageId < layers && e.ref < firstLostRef)) continue;
      const page = pages[e.pageId];
      if (page !== undefined) page.packing = page.packing.remove(e.ref);
      this.entriesByRef.delete(e.ref);
      for (const a of e.aliases) this.entriesByAval.delete(a);
      if (e.valueKey !== undefined) this.entriesByValueKey.delete(e.valueKey);
      this.lru.delete(e.ref);
      lostEntries++;
    }
    reportDeviceError(this.device, {
      kind: "out-of-memory",
      recovered: true,
      message:
        `texture atlas ${format}: the device could not allocate ${refusedLayers} layers of ${this.pageW}×${this.pageH} (${message.split("\n")[0]}); ` +
        `kept ${layers} layer(s), ${lostPages} page(s) and ${lostEntries} placement(s) lost and placed again where they fit; ` +
        `textures that do not fit take an ordinary binding.`,
    });
    for (const cb of this.pageAddedListeners.get(format)!) cb(Math.max(0, layers - 1));
    for (const cb of this.layersLostListeners.get(format)!) cb(layers);
  }

  private allocatePage(format: AtlasPageFormat, pageId: number): AtlasPage {
    const pool = this;
    this.ensureLayers(format, pageId + 1);
    return {
      format,
      // getter: growth reallocates the array; pages must never cache it
      get texture(): GPUTexture {
        const store = pool.storesByFormat.get(format);
        // (its layer is still to come, see `ensureLayers`: whoever needs the array now gets it now)
        if (store === undefined || store.layers <= pageId) { pool.wantLayers.delete(format); return pool.growLayers(format, pageId + 1).texture; }
        return store.texture;
      },
      packing: TexturePacking.empty<number>(new V2i(this.pageW, this.pageH), false),
      pageId,
    };
  }

  /**
   * Grow the pages, while smaller than the configured page size, until a
   * `size` rect fits one of `pages` (or a first page of its format). A side
   * at a time doubles: the side the rect does not fit first, else the
   * shorter one. Every format's array is copied into one of the new size
   * at once (`swapEdge`), and whoever binds them binds anew. False when the
   * pages are at the configured size already (then a page is added).
   */
  private growPages(pages: readonly AtlasPage[], size: V2i): boolean {
    const target = atlasPageSizeNow();
    let w = this.pageW, h = this.pageH;
    if (w >= target && h >= target) return false;
    const fits = (w: number, h: number): boolean =>
      pages.length === 0
        ? TexturePacking.empty<number>(new V2i(w, h), false).tryAdd(this.nextRef, size) !== null
        : pages.some((p) => p.packing.grown(new V2i(w, h)).tryAdd(this.nextRef, size) !== null);
    // (a first page of this format, at the size there is, takes it)
    if (fits(w, h)) return false;
    for (;;) {
      if (size.x > w && w < target) w *= 2;
      else if (size.y > h && h < target) h *= 2;
      else if (h <= w && h < target) h *= 2;
      else if (w < target) w *= 2;
      else if (h < target) h *= 2;
      else break;
      if (fits(w, h)) break;
    }
    if (w === this.pageW && h === this.pageH) return false;
    if (this.storesByFormat.size === 0) {
      // no array yet (none asked for, or its first is still to come with the open batch): only the sizes change
      this.pageW = w; this.pageH = h;
      for (const list of this.pagesByFormat.values()) for (const page of list) page.packing = page.packing.grown(new V2i(w, h));
      return true;
    }
    this.swapEdge(w, h, this.allocateEdge(w, h));
    return true;
  }

  /**
   * Give every page a longer edge, so that a `need`-texel rect fits one.
   * True when the pages are that large NOW. On a real device the larger
   * arrays are first allocated inside an out-of-memory scope and only
   * swapped in once the device has confirmed them: this returns false
   * then, and true on a later call. (The caller's object waits on the
   * ordinary texture path meanwhile and is asked again.) A refusal caps
   * the edge for good.
   */
  private growEdge(need: number): boolean {
    const limit = (this.device as { limits?: { maxTextureDimension2D?: number } }).limits?.maxTextureDimension2D ?? SOLO_MAX_DIM;
    let edge = Math.max(this.pageW, this.pageH, atlasPageSizeNow());
    while (edge < need) edge *= 2;
    if (edge > Math.min(SOLO_MAX_DIM, limit, this.edgeCap)) return false;
    const scoped = typeof (this.device as { pushErrorScope?: unknown }).pushErrorScope === "function";
    if (!scoped) {
      // (mock devices: nothing to wait for)
      this.swapEdge(edge, edge, this.allocateEdge(edge, edge));
      return true;
    }
    if (!this.edgeGrowing) {
      this.edgeGrowing = true;
      void this.prepareEdge(edge).finally(() => { this.edgeGrowing = false; });
    }
    return false;
  }

  /** New arrays with `w`×`h`-texel layers, one per format that has pages (as many layers as it has now). */
  private allocateEdge(w: number, h: number): Map<AtlasPageFormat, { texture: GPUTexture; layers: number }> {
    // (an array still waiting to be made or to grow with the open batch comes first: it is listed here or keeps the old size)
    this.drain();
    const out = new Map<AtlasPageFormat, { texture: GPUTexture; layers: number }>();
    for (const [format, store] of this.storesByFormat) {
      out.set(format, {
        layers: store.layers,
        texture: keep(this.device.createTexture({
          label: `atlas/${format}[${store.layers}]@${w}x${h}`,
          size: { width: w, height: h, depthOrArrayLayers: store.layers },
      // (WebGL2: a texture is an array or it is not, also with one layer; the pages are sampled as an array)
      textureBindingViewDimension: "2d-array",
          format,
          mipLevelCount: 1,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
        })),
      });
    }
    return out;
  }

  private async prepareEdge(edge: number): Promise<void> {
    for (let attempt = 0; attempt < 8; attempt++) {
      // (a layer growth still waiting for the device's word: let it settle first)
      const unsettled = [...this.growthsByFormat.values()].some((chain) => chain.some((g) => g.state !== "ok"));
      if (unsettled) { await this.device.queue.onSubmittedWorkDone(); continue; }
      this.device.pushErrorScope("out-of-memory");
      const fresh = this.allocateEdge(edge, edge);
      const error = await this.device.popErrorScope();
      const destroy = (): void => { for (const f of fresh.values()) f.texture.destroy(); };
      if (error !== null) {
        destroy();
        this.edgeCap = Math.max(this.pageW, this.pageH);
        console.warn(`texture atlas: the device could not allocate pages of ${edge}² (${error.message}); large textures stay on the ordinary texture path.`);
        return;
      }
      // (pages were added while the device was thinking: allocate again, with as many layers as there are now)
      const stale = [...this.storesByFormat].some(([format, store]) => fresh.get(format)?.layers !== store.layers) || fresh.size !== this.storesByFormat.size;
      if (stale) { destroy(); continue; }
      this.swapEdge(edge, edge, fresh);
      return;
    }
  }

  /** Put the larger arrays in the old ones' place: their layers copied across, every page's free area extended. */
  private swapEdge(w: number, h: number, fresh: Map<AtlasPageFormat, { texture: GPUTexture; layers: number }>): void {
    // (writes held for the old arrays and an open upload batch's copies into them go first)
    this.drain();
    this.submitBatch();
    const old: GPUTexture[] = [];
    const enc = this.device.createCommandEncoder({ label: "atlas/grow-edge" });
    for (const [format, next] of fresh) {
      const store = this.storesByFormat.get(format);
      if (store === undefined) { next.texture.destroy(); continue; }
      enc.copyTextureToTexture({ texture: store.texture }, { texture: next.texture },
        { width: this.pageW, height: this.pageH, depthOrArrayLayers: store.layers });
      old.push(store.texture);
      this.storesByFormat.set(format, next);
      this.growthsByFormat.delete(format);
      for (const page of this.pagesByFormat.get(format) ?? []) page.packing = page.packing.grown(new V2i(w, h));
    }
    this.device.queue.submit([enc.finish()]);
    this.pageW = w;
    this.pageH = h;
    // (the arrays may be bound by a pass already recorded into the frame being built: they go after it)
    for (const t of old) retire(this.device, t, this.storesBornAt);
    this.storesBornAt = heapEncodesNow();
    // the arrays are other objects now: whoever binds them binds anew
    for (const [format, listeners] of this.pageAddedListeners) { if (fresh.has(format)) for (const cb of listeners) cb(0); }
  }

  /** The format family's current array texture (undefined before the
   *  first page). Bind-group building reads this — pages are layers. */
  textureFor(format: AtlasPageFormat): GPUTexture | undefined {
    return this.storesByFormat.get(format)?.texture;
  }

  /**
   * Tier-S eligibility: dimension threshold + supported format. If
   * this returns null, the caller should route the texture down the
   * Tier L (standalone) path.
   */
  static eligibleFormat(format: GPUTextureFormat): AtlasPageFormat | null {
    if (format === "rgba8unorm") return "rgba8unorm";
    if (format === "rgba8unorm-srgb") return "rgba8unorm-srgb";
    return null;
  }

  static eligibleSize(width: number, height: number): boolean {
    return width > 0 && height > 0 && width <= ATLAS_MAX_DIM && height <= ATLAS_MAX_DIM;
  }

  /** Too large for the shared pages, but a solo page can hold it (with
   *  mips: its column beside mip 0 must fit too). */
  static soloSize(width: number, height: number, wantsMips = false): boolean {
    if (width <= 0 || height <= 0 || AtlasPool.eligibleSize(width, height)) return false;
    const r = reservedSize(width, height, wantsMips ? defaultMipCount(width, height) : 1);
    return r.w <= SOLO_MAX_DIM && r.h <= SOLO_MAX_DIM;
  }

  private nextSoloId = 1;
  private readonly soloLostListeners = new Set<() => void>();
  /** Solo pages the device refused (out of memory): their draws are placed
   *  again later, as for lost atlas layers. */
  onSoloLost(cb: () => void): { dispose(): void } {
    this.soloLostListeners.add(cb);
    return { dispose: () => { this.soloLostListeners.delete(cb); } };
  }

  /** A page of its own for one large texture: a one-layer array sized to
   *  its reserved rect, filled like an atlas entry. Null when the device
   *  limit is exceeded. */
  private acquireSolo(
    format: AtlasPageFormat, sourceAval: aval<ITexture>, width: number, height: number,
    numMips: number, source: AtlasSource | undefined, valueKey: HostTextureSource | undefined,
  ): AtlasAcquisition | null {
    const r = reservedSize(width, height, numMips);
    const max = (this.device as { limits?: { maxTextureDimension2D?: number } }).limits?.maxTextureDimension2D ?? SOLO_MAX_DIM;
    if (r.w > max || r.h > max) return null;
    const scoped = typeof (this.device as { pushErrorScope?: unknown }).pushErrorScope === "function";
    if (scoped) this.device.pushErrorScope("out-of-memory");
    const texture = keep(this.device.createTexture({
      label: `atlas/solo/${format}/${width}x${height}`,
      size: { width: r.w, height: r.h, depthOrArrayLayers: 1 },
      // (WebGL2: a texture is an array or it is not, also with one layer; the pages are sampled as an array)
      textureBindingViewDimension: "2d-array",
      format,
      mipLevelCount: 1,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
    }));
    const scope = scoped ? this.device.popErrorScope() : undefined;
    const page: AtlasPage = {
      format, texture, pageId: 0, soloId: this.nextSoloId++,
      packing: TexturePacking.empty<number>(new V2i(r.w, r.h), false),
    };
    const placed = page.packing.tryAdd(this.nextRef, new V2i(r.w, r.h));
    if (placed === null) { texture.destroy(); return null; }
    page.packing = placed;
    const acq = this.finalize(sourceAval, format, 0, page, source, width, height, numMips, valueKey, page);
    if (scope !== undefined) {
      void scope.then((error) => {
        if (error === null) return;
        console.warn(`texture atlas: the device could not allocate a ${r.w}×${r.h} page for a large texture (${error.message.split("\n")[0]}); its draws are placed again later`);
        const e = this.entriesByRef.get(acq.ref);
        if (e !== undefined) this.dropSolo(e);
        for (const cb of this.soloLostListeners) cb();
      });
    }
    return acq;
  }

  /** Free a solo entry and its page. */
  private dropSolo(e: AtlasEntry): void {
    this.entriesByRef.delete(e.ref);
    for (const a of e.aliases) this.entriesByAval.delete(a);
    if (e.valueKey !== undefined && this.entriesByValueKey.get(e.valueKey) === e) this.entriesByValueKey.delete(e.valueKey);
    this.lru.delete(e.ref);
    e.solo?.texture.destroy();
  }

  /** Free every solo page no draw has held for a whole frame (no LRU for
   *  them: they are big). The heap calls this once per update. */
  freeIdleSolo(): number {
    let n = 0;
    // idle across two calls (a frame): a page released while its draw's
    // spec is built and taken again when the draw is added stays
    for (const [, e] of this.lru) {
      if (e.solo === undefined) continue;
      if (this.soloIdle.has(e.ref)) { this.soloIdle.delete(e.ref); this.dropSolo(e); n++; }
      else this.soloIdle.add(e.ref);
    }
    for (const ref of this.soloIdle) if (!this.lru.has(ref)) this.soloIdle.delete(ref);
    return n;
  }
  private readonly soloIdle = new Set<number>();

  /**
   * Acquire (or share) a sub-rect. The returned `AtlasAcquisition`
   * gives the page slot index plus the mip-0 `origin`/`size` (in
   * normalized atlas coords) and `numMips`. If the texture is already
   * known (same aval), refcount bumps and we return the existing
   * placement.
   */
  acquire(
    format: AtlasPageFormat,
    sourceAval: aval<ITexture>,
    width: number,
    height: number,
    opts: AtlasAcquireOptions = {},
    // Returns null when the atlas is FULL (every page packed with live
    // entries). Callers must handle it — see the note at the throw site.
  ): AtlasAcquisition | null {
    const existing = this.entriesByAval.get(sourceAval);
    if (existing !== undefined) {
      const wasIdle = existing.refcount === 0;
      existing.refcount++;
      bumpAlias(existing, sourceAval, 1);
      if (wasIdle) this.lru.delete(existing.ref);
      return this.makeResult(existing);
    }

    // Sharing by source: every aval whose value has the same host source
    // (the same ImageBitmap / raw pixels object) shares ONE sub-rect —
    // changing avals too. (Until 0.25.15 only constant avals did, so N
    // draws that each read "their" texture from a cell of their own took
    // N sub-rects of the same image and filled the atlas.) A changing
    // aval leaves the shared entry again when its value changes: see
    // `repack`. We need the source to key on; without `opts.source.host`
    // (GPU-backed textures) the entry is the aval's own.
    const valueKey: HostTextureSource | undefined = opts.source?.host;
    if (valueKey !== undefined) {
      const shared = this.entriesByValueKey.get(valueKey);
      if (shared !== undefined) {
        const wasIdle = shared.refcount === 0;
        shared.refcount++;
        shared.aliases.push(sourceAval);
        bumpAlias(shared, sourceAval, 1);
        this.entriesByAval.set(sourceAval, shared);
        if (wasIdle) this.lru.delete(shared.ref);
        return this.makeResult(shared);
      }
    }

    const wantsMips = opts.wantsMips === true;
    const numMips = wantsMips
      ? Math.max(1, Math.min(opts.numMips ?? defaultMipCount(width, height),
                             defaultMipCount(width, height)))
      : 1;

    // Too large for the shared pages: a page of its own, unless it has to
    // share (then the pages grow to hold it, below).
    if (!AtlasPool.eligibleSize(width, height) && opts.shared !== true) {
      return this.acquireSolo(format, sourceAval, width, height, numMips, opts.source, valueKey);
    }

    // Every sub-rect (and every mip slot in mipped pyramids) carries a
    // 2-px gutter on each side. Inner ring = clamp-replicate edge
    // texel, outer ring = wrap (opposite-edge texel). Required so the
    // shader's hardware-bilinear at the sub-rect edge doesn't bleed
    // into a neighboring sub-rect and so the repeat-mode `shift ±1`
    // can land on the opposite-edge data.
    //
    // Non-mipped layout: (W+4) × (H+4); mip-0 interior at (+2, +2).
    // Mipped Iliffe layout: mip-0 owns (W+4) × (H+4); mips 1..N stack
    // vertically in the next column starting at x = W + 4, each with
    // its own 4-px gutter padding on each axis. Pyramid bounding rect
    // is `(W + 4 + maxMipW + 4) × max(H+4, sumMipH+gaps)` — sized
    // generously to ensure non-overlap.
    const reservedW = wantsMips
      ? (width + 4) + Math.max(1, width >> 1) + 4
      : width + 4;
    let reservedH = height + 4;
    if (wantsMips) {
      let stackedH = 0;
      for (let k = 1; k < numMips; k++) {
        stackedH += Math.max(1, height >> k) + 4;
      }
      reservedH = Math.max(reservedH, stackedH);
    }
    const size = new V2i(reservedW, reservedH);
    if (Math.max(reservedW, reservedH) > Math.max(this.pageW, this.pageH, atlasPageSizeNow()) && !this.growEdge(Math.max(reservedW, reservedH))) return null;

    const pages = this.pagesByFormat.get(format)!;
    // The first page of the pool: as large as this rect needs.
    if (this.pageW === 0) {
      const target = atlasPageSizeNow();
      this.pageW = Math.min(Math.max(ATLAS_MIN_PAGE, pow2(reservedW)), Math.max(target, pow2(reservedW)));
      this.pageH = Math.min(Math.max(ATLAS_MIN_PAGE, pow2(reservedH)), Math.max(target, pow2(reservedH)));
    }

    const tryFitInExisting = (): AtlasAcquisition | null => {
      for (let i = 0; i < pages.length; i++) {
        const page = pages[i]!;
        const next = page.packing.tryAdd(this.nextRef, size);
        if (next !== null) {
          page.packing = next;
          return this.finalize(sourceAval, format, i, page, opts.source, width, height, numMips, valueKey);
        }
      }
      return null;
    };

    // Try fitting into existing pages first.
    {
      const fit = tryFitInExisting();
      if (fit !== null) return fit;
    }

    // Pages below the configured size grow before anything is evicted or a
    // page is added.
    if (this.growPages(pages, size)) {
      const fit = tryFitInExisting();
      if (fit !== null) return fit;
    }

    // Page-fit failed. Try evicting LRU entries (oldest first) on this
    // format's pages until either the new size fits or the LRU is
    // empty. Each evicted entry frees its packer slot; we retry the
    // packer after every eviction since the freed slot may bridge two
    // existing gaps. Only entries with `format` matching the request
    // can help — wrong-format entries live on different pages.
    for (const [ref, entry] of this.lru) {
      // (a solo page frees no room on the shared pages)
      if (entry.format !== format || entry.solo !== undefined) continue;
      this.actuallyFree(entry);
      void ref;
      const fit = tryFitInExisting();
      if (fit !== null) return fit;
    }

    // Allocate a fresh page (array layer) if we haven't hit the cap.
    if (pages.length >= this.capFor(format)) {
      // The atlas is genuinely full: every page is packed with entries that are
      // still referenced, so there is nothing to evict. That is resource
      // pressure, NOT a program error — and throwing turned it into a fatal
      // one: the exception escapes into the render loop's frame callback, which
      // then dies (permanently, before `runFrame` learned to retry; and even
      // with retries the condition repeats every frame until the loop gives up).
      // A viewer that streams an unbounded world will hit this, and the right
      // answer is to skip the texture for now, not to stop rendering.
      //
      // The caller decides what "skip" means (see heapScene: the draw is held
      // back until space frees). We report it once per format so the condition
      // is visible without spamming a frame-rate-long log.
      if (!this.fullWarned.has(format)) {
        this.fullWarned.add(format);
        console.warn(
          `atlas: FULL for ${format} — ${pages.length} pages × ${this.pageW}×${this.pageH} all in use ` +
          `(${this.entriesByRef.size} live entries, ${this.lru.size} evictable). ` +
          `New textures are deferred until space frees.`,
        );
      }
      return null;
    }
    const pageId = pages.length;
    const page = this.allocatePage(format, pageId);
    const placed = page.packing.tryAdd(this.nextRef, size);
    if (placed === null) {
      throw new Error(
        `AtlasPool: ${reservedW}×${reservedH} doesn't fit a fresh ${this.pageW}×${this.pageH} page`,
      );
    }
    page.packing = placed;
    pages.push(page);
    // (while a batch is open the array is not there yet: they hear of it when it is, see `drain`)
    if (this.deferring) this.heldAdded.set(format, pageId);
    else for (const cb of this.pageAddedListeners.get(format)!) cb(pageId);
    return this.finalize(sourceAval, format, pageId, page, opts.source, width, height, numMips, valueKey);
  }

  /**
   * Look up the existing acquisition for a source aval, or `undefined`
   * if the aval is not currently held in the pool. Mirrors
   * `UniformPool.entry` — used by the heap path's reactivity loop to
   * detect "this aval has live refs and just marked".
   */
  entry(sourceAval: aval<ITexture>): AtlasAcquisition | undefined {
    const e = this.entriesByAval.get(sourceAval);
    return e === undefined ? undefined : this.makeResult(e);
  }

  /**
   * Re-pack an aval's atlas placement against a new ITexture value.
   * Mirrors `UniformPool.repack(av, newValue)` — used when an atlas-
   * routed `aval<ITexture>` source swaps. Frees the old sub-rect (and
   * the page slot in the packer) and acquires a fresh one for the new
   * texture; the returned `AtlasAcquisition` carries the (potentially
   * different) `pageId`/`origin`/`size`/`numMips`/`ref`. Refcount is
   * preserved across the swap so multi-RO sharing keeps working.
   *
   * Throws if the new texture isn't Tier-S eligible (different format
   * outside rgba8unorm/srgb, or larger than the cap). Callers should
   * rely on the heap eligibility classifier, but this is a safety net.
   */
  repack(
    sourceAval: aval<ITexture>,
    newTexture: ITexture,
    opts: AtlasAcquireOptions = {},
    // null when the atlas is full — caller keeps its existing sub-rect.
  ): AtlasAcquisition | null {
    const old = this.entriesByAval.get(sourceAval);
    if (old === undefined) {
      // its placement was lost with its layer (out of memory): place it afresh
      const d = describeAtlasTexture(newTexture);
      const f = d === null ? null : AtlasPool.eligibleFormat(d.format);
      if (d === null || f === null || !(AtlasPool.eligibleSize(d.width, d.height) || AtlasPool.soloSize(d.width, d.height))) {
        throw new Error("AtlasPool.repack: source aval has no live entry");
      }
      return this.acquire(f, sourceAval, d.width, d.height, {
        ...opts,
        ...(opts.source === undefined && d.host !== undefined ? { source: { width: d.width, height: d.height, host: d.host } } : {}),
      });
    }
    // Resolve the new texture's eligibility + dimensions.
    const desc = describeAtlasTexture(newTexture);
    if (desc === null) {
      throw new Error("AtlasPool.repack: new ITexture has no measurable dimensions");
    }
    const fmt = AtlasPool.eligibleFormat(desc.format);
    if (fmt === null) {
      throw new Error(
        `AtlasPool.repack: new texture format ${desc.format} is not Tier-S eligible`,
      );
    }
    if (!(AtlasPool.eligibleSize(desc.width, desc.height) || AtlasPool.soloSize(desc.width, desc.height, opts.wantsMips === true))) {
      throw new Error(
        `AtlasPool.repack: new texture ${desc.width}×${desc.height} exceeds Tier-S cap`,
      );
    }

    const acqOpts: AtlasAcquireOptions = {
      ...opts,
      ...(opts.source === undefined && desc.host !== undefined
        ? { source: { width: desc.width, height: desc.height, host: desc.host } }
        : {}),
    };
    const newKey = acqOpts.source?.host;
    // The refs this aval holds on its entry: they move with it.
    const share = old.aliasRefs.get(sourceAval)
      ?? (old.aliases.length === 1 ? old.refcount : 0);

    if (old.aliases.length > 1) {
      // The entry is SHARED with other avals: it stays as it is for them.
      // Only this aval leaves, taking its share of the refcount along.
      // An aval that ticked but still has the source the entry was
      // uploaded from stays where it is (a value recomputed to the same
      // image; nothing is uploaded again). Pixels changed in place are
      // not seen through a shared entry: hand over a new source object.
      if (newKey !== undefined && newKey === old.valueKey) return this.makeResult(old);
      this.entriesByAval.delete(sourceAval);
      const acq = this.acquire(fmt, sourceAval, desc.width, desc.height, acqOpts);
      if (acq === null) {                  // atlas full: nothing changed
        this.entriesByAval.set(sourceAval, old);
        return null;
      }
      // `acquire` bound the aval to its new entry and counted one ref.
      const target = this.entriesByRef.get(acq.ref)!;
      target.refcount += share - 1;
      bumpAlias(target, sourceAval, share - 1);
      if (target.refcount === 0) { this.lru.delete(target.ref); this.lru.set(target.ref, target); }
      // leave the old entry
      old.aliases.splice(old.aliases.indexOf(sourceAval), 1);
      old.aliasRefs.delete(sourceAval);
      old.refcount -= share;
      if (old.refcount <= 0) { old.refcount = 0; this.lru.delete(old.ref); this.lru.set(old.ref, old); }
      return this.makeResult(target);
    }

    // The aval's own entry.
    // 1. Free the old rect from its page's packer + drop the maps.
    const oldPages = this.pagesByFormat.get(old.format)!;
    const oldPage = old.solo === undefined ? oldPages[old.pageId] : undefined;
    if (oldPage !== undefined) {
      oldPage.packing = oldPage.packing.remove(old.ref);
    }
    // a solo page goes with its entry (the new texture gets a page of its own)
    old.solo?.texture.destroy();
    this.entriesByRef.delete(old.ref);
    this.entriesByAval.delete(sourceAval);
    if (old.valueKey !== undefined) this.entriesByValueKey.delete(old.valueKey);
    this.lru.delete(old.ref);

    // 2. Acquire a placement for the new texture: a sub-rect another
    //    aval already holds for the same source, or a fresh one.
    const acq = this.acquire(fmt, sourceAval, desc.width, desc.height, acqOpts);
    if (acq === null) return null;

    // 3. The aval's refs move to the new entry (acquire counted one).
    const newEntry = this.entriesByRef.get(acq.ref);
    if (newEntry !== undefined) {
      newEntry.refcount += share - 1;
      bumpAlias(newEntry, sourceAval, share - 1);
      if (newEntry.refcount === 0) { this.lru.delete(newEntry.ref); this.lru.set(newEntry.ref, newEntry); }
    }
    return acq;
  }

  /**
   * Decrement the refcount. On zero we *don't* eagerly free — the entry
   * moves to the LRU instead, so a re-acquire of the same aval (or a
   * value-keyed sibling) can resurrect it without re-uploading the
   * texture. Eviction (actual `actuallyFree`) happens lazily when a
   * fresh acquire can't fit and we need to reclaim packer space.
   */
  release(ref: number, sourceAval?: aval<ITexture>): void {
    const e = this.entriesByRef.get(ref);
    if (e === undefined) return;
    e.refcount--;
    if (sourceAval !== undefined) bumpAlias(e, sourceAval, -1);
    if (e.refcount > 0) return;
    // Hold the entry idle in the LRU. Move-to-end (Map insertion-order
    // semantics): delete + set re-positions a key that was already
    // present, but the refcount-0 path shouldn't see one here — guard
    // anyway in case of double-release.
    this.lru.delete(e.ref);
    this.lru.set(e.ref, e);
  }

  /**
   * Bump refcount on an entry that's already live (used by the heap
   * path when a cached HeapDrawSpec is re-introduced: the spec already
   * carries `poolRef` from the original acquire, but every add/remove
   * cycle fires the release closure once — without a matching incRef
   * the refcount underflows and the entry gets actuallyFree'd while
   * live drawHeaders still reference it).
   *
   * Returns `true` if the bump was applied; `false` if the entry has
   * been evicted in the meantime (caller must fall back to re-acquire).
   */
  incRef(ref: number, sourceAval?: aval<ITexture>): boolean {
    const e = this.entriesByRef.get(ref);
    if (e === undefined) return false;
    if (e.refcount === 0) this.lru.delete(e.ref);
    e.refcount++;
    if (sourceAval !== undefined) bumpAlias(e, sourceAval, 1);
    return true;
  }

  /**
   * Drop an LRU entry for real: remove its packer slot, drop the entry
   * from every lookup map. Caller must guarantee `refcount === 0`.
   */
  private actuallyFree(e: AtlasEntry): void {
    if (e.solo !== undefined) { this.dropSolo(e); return; }
    const pages = this.pagesByFormat.get(e.format)!;
    const page = pages[e.pageId];
    if (page !== undefined) {
      page.packing = page.packing.remove(e.ref);
    }
    this.entriesByRef.delete(e.ref);
    for (const a of e.aliases) this.entriesByAval.delete(a);
    if (e.valueKey !== undefined) this.entriesByValueKey.delete(e.valueKey);
    this.lru.delete(e.ref);
  }

  /**
   * Free every refcount-0 entry held by the LRU. Used by tests that
   * want to assert packer-empty after a release, and by callers that
   * want to release atlas memory pressure on demand. Returns the
   * number of entries freed. Outside of tests, eviction normally
   * happens lazily on packer pressure during a subsequent `acquire`.
   */
  evictIdle(): number {
    let n = 0;
    for (const [, entry] of this.lru) {
      this.actuallyFree(entry);
      n++;
    }
    return n;
  }

  /** Zero-fill an entry's full reserved rect (mip-0 + gutters + mip
   *  column). Used when an upload source is dead: black is the only
   *  acceptable content — the packer may hand back a region still
   *  holding another texture's texels. */
  private zeroFillReserved(page: AtlasPage, bx: number, by: number, w: number, h: number, numMips: number): void {
    const reservedW = numMips > 1 ? (w + 4) + Math.max(1, w >> 1) + 4 : w + 4;
    let reservedH = h + 4;
    if (numMips > 1) {
      let stackedH = 0;
      for (let k = 1; k < numMips; k++) stackedH += Math.max(1, h >> k) + 4;
      reservedH = Math.max(reservedH, stackedH);
    }
    const zeros = new Uint8Array(reservedW * reservedH * 4);
    this.writeRgba8Padded(page.texture, bx, by, zeros, reservedW, reservedH, page.pageId);
  }

  /**
   * PIN an entry by its source aval: bump the refcount so eviction can
   * never claim it while the owning BUILD is retained app-side. This is
   * how memory-lean callers (bitmaps closed after ingest) guarantee a
   * re-show never needs an upload source: the entry simply never leaves
   * the atlas until `unpinEntry`. Returns false if no live entry exists
   * (caller should keep its upload source in that case).
   */
  pinEntry(sourceAval: aval<ITexture>): boolean {
    const e = this.entriesByAval.get(sourceAval);
    if (e === undefined) return false;
    if (e.refcount === 0) this.lru.delete(e.ref);
    e.refcount++;
    bumpAlias(e, sourceAval, 1);
    return true;
  }

  /** Release a `pinEntry` ref. No-op if the entry is already gone. */
  unpinEntry(sourceAval: aval<ITexture>): void {
    const e = this.entriesByAval.get(sourceAval);
    if (e === undefined) return;
    this.release(e.ref, sourceAval);
  }

  /** Destroy the per-format array textures. The pool becomes unusable. */
  dispose(): void {
    for (const [, store] of this.storesByFormat) store.texture.destroy();
    this.storesByFormat.clear();
    this.pagesByFormat.clear();
    this.pageAddedListeners.clear();
    this.entriesByAval.clear();
    this.entriesByRef.clear();
    this.entriesByValueKey.clear();
    this.lru.clear();
    this.held = [];
    this.wantLayers.clear();
    this.heldAdded.clear();
  }

  // ── shared-encoder upload batching ─────────────────────────────────
  // While a batch is open, per-tile kernel work encodes into ONE encoder
  // and `flushUploadBatch` submits once — per-tile submits were measured
  // as multi-frame stalls when several tiles land per frame (mobile GPUs,
  // large photogrammetry textures). Callers that never open a batch keep
  // the old immediate-submit behavior.
  //
  // While a batch is open nothing is written to the pages at once: the
  // writes are held, in order, and done when the batch is flushed
  // (`drain`). By then it is known how many pages the frame added, so each
  // format's array grows ONCE, and the writes are submitted in parts of
  // `ATLAS_UPLOAD_PART_BYTES` of scratch memory, each part's scratch
  // released with its submit. (240 images of 256² in one frame held 186 MB
  // of scratch buffers and staging textures until the frame's end, beside
  // arrays of 1, 2, 3 and 4 layers.)
  private uploadBatch: MipGutterBatch | null = null;
  /** True while a batch is open: writes to the pages are held. */
  private deferring = false;
  private held: (() => void)[] = [];
  /** Per format, the layers its array has to have for the writes held. */
  private readonly wantLayers = new Map<AtlasPageFormat, number>();
  /** Per format, a page added whose listeners have not heard of it yet. */
  private readonly heldAdded = new Map<AtlasPageFormat, number>();
  /** The first placement whose write may still be held. */
  private heldFirstRef = 0;
  /** Trash of the open batch counted so far, and its bytes. */
  private batchCounted = { buffers: 0, textures: 0, bytes: 0 };

  /** Open (or keep) a shared upload batch. Pair with `flushUploadBatch`. */
  beginUploadBatch(): void {
    if (this.uploadBatch === null) this.uploadBatch = beginMipGutterBatch(this.device);
    if (!this.deferring) { this.deferring = true; this.heldFirstRef = this.nextRef; }
  }

  /** Do the writes held and submit the batch. */
  flushUploadBatch(): void {
    this.drain();
    this.deferring = false;
    if (this.uploadBatch !== null) {
      submitMipGutterBatch(this.device, this.uploadBatch);
      this.uploadBatch = null;
      this.batchCounted = { buffers: 0, textures: 0, bytes: 0 };
    }
  }

  /** Submit what the open batch has encoded; the batch stays open. */
  private submitBatch(): void {
    if (this.uploadBatch === null) return;
    submitMipGutterBatch(this.device, this.uploadBatch);
    this.uploadBatch = beginMipGutterBatch(this.device);
    this.batchCounted = { buffers: 0, textures: 0, bytes: 0 };
  }

  /** Bytes of scratch buffers and textures the open batch holds until its submit. */
  private batchBytes(): number {
    const batch = this.uploadBatch, c = this.batchCounted;
    if (batch === null) return 0;
    for (; c.buffers < batch.trash.length; c.buffers++) c.bytes += batch.trash[c.buffers]!.size;
    for (; c.textures < batch.trashTextures.length; c.textures++) {
      const t = batch.trashTextures[c.textures]!;
      c.bytes += t.width * t.height * t.depthOrArrayLayers * 4;
    }
    return c.bytes;
  }

  /** The arrays grown to what the held writes need, the writes done, the listeners told. */
  private drain(): void {
    if (this.wantLayers.size > 0) {
      const want = [...this.wantLayers];
      this.wantLayers.clear();
      for (const [format, layers] of want) this.growLayers(format, layers);
    }
    if (this.held.length > 0) {
      const held = this.held;
      this.held = [];
      for (const write of held) {
        write();
        if (this.batchBytes() > ATLAS_UPLOAD_PART_BYTES) this.submitBatch();
      }
    }
    this.heldFirstRef = this.nextRef;
    if (this.heldAdded.size > 0) {
      const added = [...this.heldAdded];
      this.heldAdded.clear();
      for (const [format, pageId] of added) for (const cb of this.pageAddedListeners.get(format) ?? []) cb(pageId);
    }
  }

  /** Write to a page: now, or with the batch that is open. `entry` is whose pixels they are. */
  private write(entry: AtlasEntry, run: () => void): void {
    if (!this.deferring) { run(); return; }
    // (an entry freed meanwhile has no pixels to show, and its solo page is gone)
    this.held.push(() => { if (this.entriesByRef.get(entry.ref) === entry) run(); });
  }

  private finalize(
    aval: aval<ITexture>,
    format: AtlasPageFormat,
    pageId: number,
    page: AtlasPage,
    source: AtlasSource | undefined,
    mip0W: number,
    mip0H: number,
    numMips: number,
    valueKey: GPUTexture | HostTextureSource | undefined,
    solo?: AtlasPage,
  ): AtlasAcquisition {
    const ref = this.nextRef++;
    const placed = page.packing.used.get(ref);
    if (placed === undefined) {
      throw new Error("AtlasPool: invariant — placed sub-rect missing from packer");
    }
    const x = placed.min.x;
    const y = placed.min.y;
    const w = placed.max.x - placed.min.x + 1;
    const h = placed.max.y - placed.min.y + 1;
    const entry: AtlasEntry = {
      aliases: [aval],
      aliasRefs: new Map([[aval, 1]]),
      valueKey,
      format,
      pageId,
      subRect: { x, y, w, h },
      mip0: { w: mip0W, h: mip0H },
      numMips,
      refcount: 1,
      ref,
      ...(solo !== undefined ? { solo } : {}),
    };
    this.entriesByAval.set(aval, entry);
    this.entriesByRef.set(ref, entry);
    if (valueKey !== undefined) this.entriesByValueKey.set(valueKey, entry);
    if (source !== undefined && source.host !== undefined) {
      // Upload places mip-0 at the interior (+2, +2) position. The
      // surrounding 2-px gutter (inner clamp ring + outer wrap ring)
      // should be filled here, but Dawn's WebGPU implementation
      // currently rejects same-texture copyTextureToTexture even
      // when the source and destination regions don't overlap
      // (validation says "overlapping layer ranges" — overly strict
      // vs §22.5.5). Until the planned compute mip+gutter kernel
      // lands, gutter cells stay uninitialized → edge bilinear
      // samples bleed at exact uv=0 / uv=1. For most atlas content
      // (low-frequency icon edges) this is visually invisible.
      const host = source.host;
      this.write(entry, () => { this.upload(page, x + 2, y + 2, host, mip0W, mip0H, numMips); });
    } else if (source !== undefined && source.gpuTexture !== undefined) {
      // GPU-resident source (adapter-packed, e.g. the cube face-grid):
      // copy mip-0 into the interior (+2, +2). No mip pyramid.
      const gpuTexture = source.gpuTexture;
      this.write(entry, () => {
        const enc = this.device.createCommandEncoder({ label: "atlas/gpuUpload" });
        enc.copyTextureToTexture(
          { texture: gpuTexture, origin: { x: 0, y: 0 } },
          { texture: page.texture, origin: { x: x + 2, y: y + 2 } },
          { width: mip0W, height: mip0H, depthOrArrayLayers: 1 },
        );
        this.device.queue.submit([enc.finish()]);
      });
    }
    return this.makeResult(entry);
  }

  private upload(
    page: AtlasPage,
    x: number,
    y: number,
    host: HostTextureSource,
    w: number,
    h: number,
    numMips: number,
  ): boolean {
    // An ImageData is pixels in memory: taken as such. Only some browsers
    // accept one as the source of a GPU image copy (Chrome does; Safari and
    // Firefox throw), and none can draw one onto a canvas, which is what
    // the fallback below would try. Either failure used to escape into the
    // frame callback and stop the picture for good.
    if (host.kind === "external" && typeof ImageData !== "undefined" && host.source instanceof ImageData) {
      host = { kind: "raw", data: host.source.data, width: host.source.width, height: host.source.height, format: host.format ?? "rgba8unorm" };
    }
    // CLOSED-SOURCE GUARD. Memory-lean callers close ImageBitmaps once
    // the pixels are in the atlas; if this entry was later evicted and
    // re-acquired, the upload source is gone (a closed ImageBitmap
    // reports width 0). Uploading would THROW out of the walker's
    // ingest and poison the whole delta batch. Instead: ZERO-FILL the
    // rect (the packer may hand back a region still holding another
    // texture's texels — showing those is unacceptable) and report
    // failure; `finalize` notifies onUploadSourceLost so the app can
    // repair asynchronously (re-decode from its own cache +
    // `repairUpload`).
    if (host.kind === "external") {
      const src = host.source as { width?: number; height?: number };
      if ((src.width ?? 0) === 0 || (src.height ?? 0) === 0) {
        if (!this.closedSourceWarned) {
          this.closedSourceWarned = true;
          console.warn("atlas: upload source closed/detached (width 0) — rect zero-filled, awaiting repairUpload");
        }
        this.zeroFillReserved(page, x - 2, y - 2, w, h, numMips);
        return false;
      }
    }
// GPU mip+gutter kernel path (the normal, real-device path).
    //
    // Builds the full Iliffe pyramid for the sub-rect — every mip,
    // each surrounded by the proper 2-px gutter ring (inner ring =
    // clamp-replicate of the nearest edge texel, outer ring = wrap of
    // the opposite edge) — entirely on the GPU, in a scratch storage
    // buffer, then a single `copyBufferToTexture` lands the real
    // texture (interior + gutter, all mips) in the atlas page. No
    // canvas-2d, no per-mip CPU buffer build. (`copyTextureToTexture`
    // can't be used for the gutter — WebGPU forbids same-(sub)resource
    // texture copies, §22.5.5 — which is why this goes through a
    // buffer.)
    //
    // Mip-0 source:
    //  · `external` host (ImageBitmap / <img> / <canvas> / …):
    //    `copyExternalImageToTexture` decodes it into a transient
    //    staging texture (decode happens GPU/compositor-side, off the
    //    main thread) and an `interiorFromTexture` compute pass copies
    //    that into the buffer — no `getImageData` round-trip (that
    //    canvas-2d path was ~8% of cold-boot CPU in the heap-demo-sg
    //    profile). The staging texture is freed once the work submits.
    //  · `raw` host: the pixels are already in memory; `extractPixels`
    //    is a free slice — write them straight into the buffer.
    if (this.canUseGpuKernel(page)) {
      // Bounding rect the sub-rect occupies: caller passed (x, y) as
      // the mip-0 interior position (sub-rect origin + 2/+2). Reserved
      // size matches the packer's allocation.
      const boundsX = x - 2;
      const boundsY = y - 2;
      const reservedW = numMips > 1
        ? (w + 4) + Math.max(1, w >> 1) + 4
        : w + 4;
      let reservedH = h + 4;
      if (numMips > 1) {
        let stackedH = 0;
        for (let k = 1; k < numMips; k++) stackedH += Math.max(1, h >> k) + 4;
        reservedH = Math.max(reservedH, stackedH);
      }
      // Mip slot offsets, in bounding-rect-relative pixel coords.
      // mip-0 interior is at (+2, +2) inside the bounds.
      const slots: MipSlot[] = [];
      for (let k = 0; k < numMips; k++) {
        const off = mipOffsetInPyramid(w, h, k);
        slots.push({
          origin: { x: 2 + off.x, y: 2 + off.y },
          size:   { w: Math.max(1, w >> k), h: Math.max(1, h >> k) },
        });
      }
      if (host.kind === "external") {
        try {
          const staging = this.device.createTexture({
            label: `atlas/staging(${w}x${h})`,
            size: { width: w, height: h, depthOrArrayLayers: 1 },
            format: "rgba8unorm",
            // copyExternalImageToTexture requires COPY_DST | RENDER_ATTACHMENT
            // on the destination; TEXTURE_BINDING for the kernel's read.
            usage:
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.COPY_DST |
              GPUTextureUsage.RENDER_ATTACHMENT,
          });
          this.device.queue.copyExternalImageToTexture(
            { source: host.source as GPUImageCopyExternalImageSource },
            { texture: staging },
            { width: w, height: h, depthOrArrayLayers: 1 },
          );
          buildMipsAndGutterFromTexture(
            this.device, page.texture,
            boundsX, boundsY, reservedW, reservedH,
            staging, w, h, slots,
            this.uploadBatch ?? undefined,
            page.pageId,
          );
          if (this.uploadBatch !== null) this.uploadBatch.trashTextures.push(staging);
          else staging.destroy(); // (submitted by the kernel: done before the destruction takes effect)
          return true;
        } catch {
          // Source not in a copyable state (e.g. a not-ready video) —
          // fall through to the CPU path below.
        }
      } else {
        const px = this.extractPixels(host, w, h);
        if (px !== null) {
          buildMipsAndGutterOnGpu(
            this.device, page.texture,
            boundsX, boundsY, reservedW, reservedH,
            px, w, h, slots,
            this.uploadBatch ?? undefined,
            page.pageId,
          );
          return true;
        }
        // `raw` extraction shouldn't fail; if it somehow does, fall
        // through to the CPU path.
      }
    }
    // Fallback: node mock-GPU device (no compute kernel) or the kernel
    // path above threw. CPU gutter-extended upload — same visible
    // result. Mip 0 lands at (x, y) — already the interior position
    // (caller offset by +2/+2 for the gutter ring). Falls back to
    // plain uploadLevel if pixel extraction fails (headless w/o canvas).
    if (!this.uploadLevelWithGutter(page, x, y, host, w, h)) {
      this.uploadLevel(page, x, y, host, w, h);
    }
    if (numMips <= 1) return true;

    // Mip k≥1: downscale via canvas-2d, upload at the pyramid offset.
    const src = this.toDrawable(host, w, h);
    if (src === null) {
      // Headless / unsupported source — skip mip generation; level 0
      // is still in place. Callers that need mips should provide a
      // host source the pool can render-2d.
      return true;
    }
    for (let k = 1; k < numMips; k++) {
      const off = mipOffsetInPyramid(w, h, k);
      const mw = Math.max(1, w >> k);
      const mh = Math.max(1, h >> k);
      const mip = this.makeMipCanvas(src, mw, mh);
      if (mip === null) continue;
      const mx = x + off.x;
      const my = y + off.y;
      // Render the downsampled mip into a canvas, extract pixels,
      // build gutter-extended buffer, writeTexture once.
      const mipCanvas = this.makeCanvas(mw, mh);
      if (mipCanvas === null) {
        this.device.queue.copyExternalImageToTexture(
          { source: mip as GPUImageCopyExternalImageSource },
          { texture: page.texture, origin: { x: mx, y: my, z: page.pageId } },
          { width: mw, height: mh, depthOrArrayLayers: 1 },
        );
        continue;
      }
      const ctx = mipCanvas.getContext("2d") as
        | CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
      if (ctx === null) continue;
      ctx.drawImage(mip as CanvasImageSource, 0, 0, mw, mh);
      const mipPx = new Uint8Array(ctx.getImageData(0, 0, mw, mh).data.buffer);
      const ext = AtlasPool.buildExtendedWithGutter(mipPx, mw, mh);
      this.writeRgba8Padded(page.texture, mx - 2, my - 2, ext, mw + 4, mh + 4, page.pageId);
    }
    return true;
  }

  /**
   * Build a (w+4)×(h+4) extended pixel buffer from `src` (w×h, RGBA8)
   * with the 2-px gutter pre-filled:
   *   - Inner ring (1 px) = clamp-replicate (edge texel).
   *   - Outer ring (1 px) = wrap (opposite-edge texel).
   * The shader needs both: clamp-replicate absorbs FP-edge bleed for
   * any wrap mode; the outer wrap ring is sampled by the repeat
   * seam-shift ±1 path. By pre-baking these CPU-side we get a single
   * writeTexture call per slot — much faster than per-cell GPU
   * copies, and dodges Dawn's overly-strict same-texture copy
   * validation.
   *
   * Layout matches the shader expectations and `placeWithGutter` in
   * the conformance test. Corner cells are populated by independent
   * per-axis interpretation (e.g. outer-X × outer-Y = diagonal wrap;
   * inner-X × outer-Y = clamp-X × wrap-Y).
   */
  private static buildExtendedWithGutter(
    src: Uint8Array, w: number, h: number,
  ): Uint8Array {
    const ew = w + 4;
    const eh = h + 4;
    const out = new Uint8Array(ew * eh * 4);
    // pickSrcCoord: dx ∈ [-2..w+1] → (srcX, mode) per axis.
    const srcX = (dx: number): number => {
      if (dx === -2) return w - 1;            // outer wrap left  = opposite edge
      if (dx === -1) return 0;                // inner clamp left  = nearest edge
      if (dx === w) return w - 1;             // inner clamp right
      if (dx === w + 1) return 0;             // outer wrap right
      return dx;                              // interior
    };
    const srcY = (dy: number): number => {
      if (dy === -2) return h - 1;
      if (dy === -1) return 0;
      if (dy === h) return h - 1;
      if (dy === h + 1) return 0;
      return dy;
    };
    for (let dy = -2; dy < h + 2; dy++) {
      const sy = srcY(dy);
      const ey = dy + 2;
      for (let dx = -2; dx < w + 2; dx++) {
        const sx = srcX(dx);
        const ex = dx + 2;
        const si = (sy * w + sx) * 4;
        const oi = (ey * ew + ex) * 4;
        out[oi + 0] = src[si + 0]!;
        out[oi + 1] = src[si + 1]!;
        out[oi + 2] = src[si + 2]!;
        out[oi + 3] = src[si + 3]!;
      }
    }
    return out;
  }

  /**
   * Extract raw RGBA8 pixels from `host` at logical size (w, h).
   * Falls back to a canvas draw + getImageData for external sources;
   * raw sources are copied straight. Returns null when the runtime
   * can't synthesise pixels (headless without canvas, etc.).
   */
  private extractPixels(host: HostTextureSource, w: number, h: number): Uint8Array | null {
    if (host.kind !== "external") {
      const ab = host.data instanceof ArrayBuffer
        ? new Uint8Array(host.data)
        : new Uint8Array(host.data.buffer, host.data.byteOffset, host.data.byteLength);
      return ab.slice(0, w * h * 4);
    }
    const c = this.makeCanvas(w, h);
    if (c === null) return null;
    const ctx = c.getContext("2d") as
      | CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
    if (ctx === null) return null;
    ctx.drawImage(host.source as CanvasImageSource, 0, 0, w, h);
    return new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer);
  }

  /**
   * Upload a mip level INCLUDING its 2-px gutter ring. Writes a
   * single (w+4)×(h+4) block to (x-2, y-2) — caller passes the
   * interior position (x, y), this routine offsets by -2/-2 to
   * cover the gutter. Returns false if pixel extraction failed (very
   * rare; only on platforms without canvas support).
   */
  private uploadLevelWithGutter(
    page: AtlasPage, x: number, y: number,
    host: HostTextureSource, w: number, h: number,
  ): boolean {
    const px = this.extractPixels(host, w, h);
    if (px === null) return false;
    const ext = AtlasPool.buildExtendedWithGutter(px, w, h);
    this.writeRgba8Padded(page.texture, x - 2, y - 2, ext, w + 4, h + 4, page.pageId);
    return true;
  }

  private uploadLevel(
    page: AtlasPage,
    x: number,
    y: number,
    host: HostTextureSource,
    w: number,
    h: number,
  ): void {
    if (host.kind === "external") {
      this.device.queue.copyExternalImageToTexture(
        { source: host.source as GPUImageCopyExternalImageSource },
        { texture: page.texture, origin: { x, y, z: page.pageId } },
        { width: w, height: h, depthOrArrayLayers: 1 },
      );
      return;
    }
    const data = host.data instanceof ArrayBuffer
      ? new Uint8Array(host.data)
      : new Uint8Array(host.data.buffer, host.data.byteOffset, host.data.byteLength);
    this.writeRgba8Padded(page.texture, x, y, data, w, h, page.pageId);
  }

  /**
   * Upload `src` (RGBA8, w×h) to `texture` at (x, y) via `writeTexture`.
   * `writeTexture` requires `bytesPerRow` to be a multiple of 256 when
   * the source has more than one row, so non-256-aligned widths need
   * a padded buffer.
   */
  private writeRgba8Padded(
    texture: GPUTexture, x: number, y: number,
    src: Uint8Array, w: number, h: number,
    layer = 0,
  ): void {
    const srcStride = w * 4;
    if (h === 1 || srcStride % 256 === 0) {
      // Single row or already aligned — pass straight through.
      this.device.queue.writeTexture(
        { texture, origin: { x, y, z: layer } },
        src as unknown as GPUAllowSharedBufferSource,
        { bytesPerRow: srcStride, rowsPerImage: h },
        { width: w, height: h, depthOrArrayLayers: 1 },
      );
      return;
    }
    const dstStride = Math.ceil(srcStride / 256) * 256;
    const padded = new Uint8Array(dstStride * h);
    for (let row = 0; row < h; row++) {
      padded.set(src.subarray(row * srcStride, (row + 1) * srcStride), row * dstStride);
    }
    this.device.queue.writeTexture(
      { texture, origin: { x, y, z: layer } },
      padded as unknown as GPUAllowSharedBufferSource,
      { bytesPerRow: dstStride, rowsPerImage: h },
      { width: w, height: h, depthOrArrayLayers: 1 },
    );
  }

  /**
   * Produce a `CanvasImageSource` we can feed to `drawImage` for
   * downscaling. Returns null when the runtime can't synthesise one
   * (no DOM / OffscreenCanvas / ImageBitmap support).
   */
  private toDrawable(
    host: HostTextureSource,
    w: number,
    h: number,
  ): CanvasImageSource | null {
    if (host.kind === "external") {
      const s = host.source as unknown;
      if (typeof ImageData !== "undefined" && s instanceof ImageData) {
        return this.imageDataToCanvas(s);
      }
      return s as CanvasImageSource;
    }
    if (typeof ImageData === "undefined") return null;
    const bytes = host.data instanceof ArrayBuffer
      ? new Uint8Array(host.data)
      : new Uint8Array(host.data.buffer, host.data.byteOffset, host.data.byteLength);
    const out = new Uint8ClampedArray(bytes.length);
    out.set(bytes);
    const img = new ImageData(out, w, h);
    return this.imageDataToCanvas(img);
  }

  private imageDataToCanvas(img: ImageData): CanvasImageSource | null {
    const c = this.makeCanvas(img.width, img.height);
    if (c === null) return null;
    const ctx = c.getContext("2d");
    if (ctx === null) return null;
    (ctx as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D).putImageData(img, 0, 0);
    return c as unknown as CanvasImageSource;
  }

  private makeMipCanvas(
    src: CanvasImageSource,
    w: number,
    h: number,
  ): CanvasImageSource | null {
    const c = this.makeCanvas(w, h);
    if (c === null) return null;
    const ctx = c.getContext("2d") as
      | CanvasRenderingContext2D
      | OffscreenCanvasRenderingContext2D
      | null;
    if (ctx === null) return null;
    ctx.imageSmoothingEnabled = true;
    (ctx as CanvasRenderingContext2D).imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, w, h);
    return c as unknown as CanvasImageSource;
  }

  private makeCanvas(w: number, h: number): HTMLCanvasElement | OffscreenCanvas | null {
    if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
    if (typeof document !== "undefined") {
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      return c;
    }
    return null;
  }

  private makeResult(e: AtlasEntry): AtlasAcquisition {
    const page = e.solo ?? this.pagesByFormat.get(e.format)![e.pageId]!;
    // Mip-0 interior sits at +2/+2 inside the reserved rect (skipping
    // the 2-px gutter ring on the top and left).
    return {
      pageId: e.pageId,
      origin: new V2f(e.subRect.x + 2, e.subRect.y + 2),
      size: new V2f(e.mip0.w, e.mip0.h),
      numMips: e.numMips,
      ref: e.ref,
      page,
    };
  }
}
