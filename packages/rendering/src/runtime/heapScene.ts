// heapScene — multi-group heap-everything render path.
//
// Public-API extraction of the experimental heap-demo (commits in
// the `experimental/heap-arch` branch document the design). One
// shared GPURenderPipeline + GPUBindGroup per pipeline-state group,
// per-draw uniforms in a storage buffer, vertex pulling from packed
// position / normal slabs, indexed draws via a shared index buffer
// and `firstInstance` routing into the heap.
//
// Per-frame uploads:
//   - Globals (one UBO per group): viewProj + lightLocation. ~80 B.
//     Independent of draw count.
//   - DrawHeader (one storage buffer per group): only slots whose
//     `aval<Trafo3d>` or `aval<V4f>` were marked since last frame
//     are re-uploaded — 160 B per dirty slot.
//
// Geometry is uploaded ONCE at construction (positions + normals +
// indices, packed across all draws in a group).
//
// The user supplies a fragment-shader body per group key. The vertex
// stage is provided by this module and reads from a fixed layout:
//
//   @group(0) @binding(0) var<uniform>             globals:   Globals;
//   @group(0) @binding(1) var<storage, read>       draws:     array<DrawHeader>;
//   @group(0) @binding(2) var<storage, read>       positions: array<f32>;
//   @group(0) @binding(3) var<storage, read>       normals:   array<f32>;
//
//   struct VsOut {
//     @builtin(position) clipPos:  vec4<f32>,
//     @location(0)       worldPos: vec3<f32>,
//     @location(1)       normal:   vec3<f32>,
//     @location(2)       color:    vec4<f32>,
//     @location(3)       lightLoc: vec3<f32>,
//   };
//
// User WGSL must declare `@fragment fn fs(in: VsOut) -> @location(0) vec4<f32>`.
//
// Per-group texture sets. WebGPU 1.0 has no bindless, so texture-set
// is a wedge in the group key: groups with different texture sets
// can't share a bind group. Pass a `textures: { texture, sampler }`
// per groupKey via `BuildHeapSceneOptions.texturesByGroupKey`. The
// package adds the texture (binding 4) + sampler (binding 5) to that
// group's bind-group layout; the user's FS WGSL declares them.

import { durableOf } from "../durable/index.js";
import { Trafo3d, V3d, V4f, M44d, type V2f } from "@aardworx/wombat.base";
import type { HostTextureSource, ITexture } from "../core/texture.js";
import type { ISampler } from "../core/sampler.js";
import { AVal, AdaptiveObject, AdaptiveToken, HashTable, markOutdated, transact } from "@aardworx/wombat.adaptive";
import type { aval, aset, IAdaptiveObject, IDisposable, IHashSetReader } from "@aardworx/wombat.adaptive";
import type { Effect, CompileOptions } from "@aardworx/wombat.shader";
import { effectHoleKey } from "@aardworx/wombat.shader";
import type { PipelineState } from "../core/pipelineState.js";
import type { BufferView } from "../core/bufferView.js";
import type { IBuffer, HostBufferSource } from "../core/buffer.js";
import { isUniformColumnCell, type UniformColumnData } from "../core/uniformColumn.js";
import { INLINE_HEADER_UNIFORMS,
  buildBucketLayout, compileHeapEffect, type DrawHeaderField,
  type BucketLayout, type FragmentOutputLayout,
  type HeapEffectSchema,
} from "./heapEffect.js";
import { compileHeapEffectIR, withStorageWidth } from "./heapEffectIR.js";
import { isGL, storageWidthLog2Of } from "../core/backend.js";
import { createGatherScan, gatherScanSizes, type GatherScan } from "./heapScene/scanGatherKernel.js";
import { HEAP_PREFIX_BINDING } from "./heapIrBuilders.js";
import {
  buildShaderFamily, compileShaderFamily,
  type ShaderFamilySchema,
} from "./heapShaderFamily.js";
import {
  ATLAS_PAGE_FORMATS, atlasFormatIndex,
  type AtlasPage, type AtlasPageFormat, type AtlasPool,
} from "./textureAtlas/atlasPool.js";
import {
  ATLAS_LINEAR_BINDING_BASE,
  ATLAS_SRGB_BINDING_BASE, ATLAS_SAMPLER_BINDING,
} from "./heapEffect.js";
import {
  DerivedUniformsScene,
  registerRoDerivations, deregisterRoDerivations,
  isDerivedRule, STANDARD_DERIVED_RULES, STANDARD_TRAFO_LEAVES, inputsOf,
  type RoRegistration, type DerivedRule,
} from "./derivedUniforms/index.js";
import { packerForWgslType, PACKER_MAT4, type WgslPacker } from "./heapScene/packers.js";
import {
  HEAP_SCAN_WGSL, HEAP_CULL_WGSL, HEAP_CULL_WG_SIZE, SCAN_TILE_SIZE, SCAN_WG_SIZE, SCAN_MAX_RECORDS,
  TILE_K, RECORD_U32, RECORD_BYTES,
} from "./heapScene/scanKernel.js";
import {
  GrowBuffer, MIN_BUFFER_BYTES, POW2, ALIGN16, noteHeapEncode, heapFrameOpen,
} from "./heapScene/growBuffer.js";
import {
  UniformPool, IndexPool, DrawHeap,
  buildArenaState, arenaBytes, writeAttribute,
  asAval, isBufferView, asFloat32,
  ALLOC_HEADER_BYTES, ALLOC_HEADER_PAD_TO,
  ENC_V3F_TIGHT, ENC_OCT32, ENC_C4B, SEM_POSITIONS, SEM_NORMALS,
  COMPACTION_WASTE_FLOOR_BYTES,
  type ArenaState,
  type PoolPlacement,
  type PoolPack,
} from "./heapScene/pools.js";
import { encodeModeKey, type PipelineStateDescriptor } from "./pipelineCache/index.js";
import { snapshotDescriptor, ModeKeyTracker } from "./derivedModes/modeKeyCpu.js";
import { stripKindOfSpec, stripSpecToList, type StripKind } from "./heapScene/stripToList.js";
import { GpuPartitionScene } from "./derivedModes/partitionDispatcher.js";
import {
  emitPartitionKernel,
  emitPartitionGatherKernel,
  substituteReadInputInStmt,
  collectUniformReadsInStmt,
  rewriteOutputsToSlotIndices,
} from "./derivedModes/kernelCodegen.js";
import { type DerivedModeRule, type ModeAxis } from "./derivedModes/rule.js";
import type { CullMode, FrontFace, Topology } from "./pipelineCache/index.js";
import { addMarkingCallback } from "@aardworx/wombat.adaptive";
import {
  analyseOutputSet, evaluateStructural, evaluateStructuralSet,
  stableStringify,
  type Expr, type Stmt,
} from "@aardworx/wombat.shader/ir";

const NOOP = (): void => {};

// ─── Shared pool packers ──────────────────────────────────────────────
// Static functions where possible: a fresh closure per pool entry was
// measurable ballast at heap scale (3 closures/leaf). Only the
// broadcast prefix variant needs a capture (the copy limit differs
// from the source buffer's size).
type PoolPackFn = (val: unknown, dst: Float32Array, off: number) => void;
const packPackedAttr: PoolPackFn = (val, dst, off) => {
  const src = (val as HeapPackedAttribute).data;
  new Uint32Array(dst.buffer, dst.byteOffset + off * 4, src.length).set(src);
};
const packF32Verbatim: PoolPackFn = (val, dst, off) => {
  dst.set(val as Float32Array, off);
};
export const packHostU32Bits: PoolPackFn = (val, dst, off) => {
  const ibuf = val as IBuffer;
  if (ibuf.kind !== "host") {
    throw new Error("heapScene: packed BufferView aval flipped to native GPUBuffer");
  }
  // reinterpret the u32 payload as f32 bits for the arena write
  dst.set(asFloat32(ibuf.data), off);
};
const packHostF32: PoolPack = (val, dst, off) => {
  const ibuf = val as IBuffer;
  if (ibuf.kind !== "host") {
    throw new Error("heapScene: BufferView aval flipped to native GPUBuffer; not supported in heap path");
  }
  dst.set(asFloat32(ibuf.data), off);
};
// Tightly packed: the arena stores the caller's bytes, so they upload as they are.
packHostF32.bytes = (val) => {
  const data = (val as IBuffer & { kind: "host" }).data;
  return data instanceof ArrayBuffer
    ? new Uint8Array(data)
    : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
};
/** A bounding box as the heap takes it: anything with `min` / `max` points. */
export interface BoundsLike {
  readonly min: { readonly x: number; readonly y: number; readonly z: number };
  readonly max: { readonly x: number; readonly y: number; readonly z: number };
}
const BOUNDS_BYTES = 24;
const packBounds: PoolPackFn = (val, dst, off) => {
  const b = val as BoundsLike;
  dst[off] = b.min.x; dst[off + 1] = b.min.y; dst[off + 2] = b.min.z;
  dst[off + 3] = b.max.x; dst[off + 4] = b.max.y; dst[off + 5] = b.max.z;
};
/**
 * Which transforms a bounding box goes through for a layout: the first
 * of these the effect reads in full, applied left to right.
 */
const CULL_TRANSFORMS: readonly (readonly string[])[] = [
  ["ModelViewProjTrafo"],
  ["ModelTrafo", "ViewProjTrafo"],
  ["ModelViewTrafo", "ProjTrafo"],
  ["ModelTrafo", "ViewTrafo", "ProjTrafo"],
];
function cullFieldsOf(layout: BucketLayout): { bounds: number; mats: number[] } | undefined {
  const word = (name: string): number | undefined => {
    const f = layout.drawHeaderFields.find(x => x.name === name);
    if (f === undefined) return undefined;
    if (f.kind === "uniform-ref" && (f.uniformWgslType !== "mat4x4<f32>" || layout.perInstanceUniforms.has(name))) return undefined;
    return f.byteOffset / 4;
  };
  const bounds = word("__bounds");
  if (bounds === undefined) return undefined;
  for (const names of CULL_TRANSFORMS) {
    const mats = names.map(word);
    if (mats.every(m => m !== undefined)) return { bounds, mats: mats as number[] };
  }
  return undefined;
}
/** A heap-managed storage buffer: the host bytes, verbatim. */
const packStorageBytes: PoolPack = (val, dst, off) => {
  const src = packStorageBytes.bytes!(val);
  new Uint8Array(dst.buffer, dst.byteOffset + off * 4, src.byteLength).set(src);
};
packStorageBytes.bytes = (val) => {
  const ibuf = val as IBuffer;
  if (ibuf.kind !== "host") {
    throw new Error("heapScene: a heap-managed storage buffer flipped to a native GPUBuffer; not supported in heap path");
  }
  const data = ibuf.data;
  return data instanceof ArrayBuffer
    ? new Uint8Array(data)
    : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
};
/** Placement of a heap-managed storage buffer (whole words; the header's length/stride are informational). */
function storagePlacement(val: unknown): PoolPlacement {
  const bytes = packStorageBytes.bytes!(val).byteLength;
  const dataBytes = Math.ceil(bytes / 4) * 4;
  return { dataBytes, typeId: 0, length: dataBytes / 4, pack: packStorageBytes };
}
/** A uniform column (core/uniformColumn.ts): the caller's array, verbatim. */
const packColumnBytes: PoolPack = (val, dst, off) => {
  const src = packColumnBytes.bytes!(val);
  new Uint8Array(dst.buffer, dst.byteOffset + off * 4, src.byteLength).set(src);
};
packColumnBytes.bytes = (val) => {
  const d = val as UniformColumnData;
  return new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
};
function columnPlacement(val: unknown): PoolPlacement {
  const dataBytes = (val as UniformColumnData).byteLength;
  return { dataBytes, typeId: 0, length: dataBytes / 4, pack: packColumnBytes };
}
/** Broadcast prefix copy — the only variant that genuinely captures. */
function packHostPrefix(limitFloats: number): PoolPackFn {
  return (val, dst, off) => {
    const ibuf = val as IBuffer;
    if (ibuf.kind !== "host") {
      throw new Error("heapScene: BufferView aval flipped to native GPUBuffer; not supported in heap path");
    }
    const src = asFloat32(ibuf.data);
    dst.set(src.subarray(0, limitFloats), off);
  };
}

// GrowBuffer + ALIGN16 + MIN_BUFFER_BYTES + POW2 live in ./heapScene/growBuffer.
// Packers (WGSL-type → JS-value → arena bytes) live in ./heapScene/packers.

// ---------------------------------------------------------------------------
// Shared WGSL prelude (struct + bindings + VS)
// ---------------------------------------------------------------------------

// Common decls — struct + bindings + helpers. Always concatenated
// into every group's shader, before its custom VS+FS bodies.
//
// One arena GPUBuffer is bound through multiple typed views. Today
// only `array<DrawHeader>` and `array<f32>` are wired; later we add
// `array<u32>`, `array<vec2<f32>>`, `array<vec4<f32>>`, etc. (skip
// `vec3` — its storage stride is 16, doesn't match tight packing).
//
// `attrRef` style: each attribute reference in DrawHeader is a byte
// offset into the arena pointing at the allocation's header. The
// header is `(u32 typeId, u32 length)`; data follows 16 bytes after
// the ref. Today every attribute is V3F_TIGHT-encoded so the shader
// reads 3 consecutive f32s from the f32 view; once we add more
// encodings, `loadVec3Attr` grows a branch on `typeId & 0xFFFFu`.
// (Per-bucket WGSL preludes are now generated by `buildBucketLayout`
// in heapEffect.ts; this module just glues the bucket layout, the
// shared arena, and the per-bucket DrawHeap together.)

// ---------------------------------------------------------------------------
// Geometry packing
// ---------------------------------------------------------------------------

/**
 * Geometry triple. Tightly-packed Float32 positions / normals (3
 * floats per vertex) plus Uint32 indices.
 */
/** drawTable `firstIndex` sentinel marking a non-indexed record: the megacall
 *  prelude then uses the local vertex index directly (no indexStorage lookup).
 *  Must match the literal in heapEffect.ts's `megacallSearchPrelude`. */
export const HEAP_NONINDEXED = 0xffffffff;

/**
 * Packed attribute source — stored in the arena at 4 B/element (one u32)
 * instead of the 12 B tight-f32 expansion, decoded by the VS's
 * typeId-selected arm. Use for memory-bound scenes (phones): both the
 * host-side aval payload AND the GPU arena shrink 3×.
 *
 * - `oct32(...)` — unit vectors (normals): 2×unorm16 octahedral, for
 *   `vec3<f32>` fields. Matches build_vienna.py's `oct_pack`.
 * - `c4b(...)` — RGBA8-unorm colors, for `vec4<f32>` fields
 *   (`unpack4x8unorm` in the shader; alpha rides along).
 */
export interface HeapPackedAttribute {
  readonly kind: "heap-packed";
  readonly enc: "oct32" | "c4b";
  readonly data: Uint32Array;
}
export function oct32(data: Int32Array | Uint32Array): HeapPackedAttribute {
  const u = data instanceof Uint32Array ? data : new Uint32Array(data.buffer, data.byteOffset, data.length);
  return { kind: "heap-packed", enc: "oct32", data: u };
}
export function c4b(data: Uint8Array | Uint32Array): HeapPackedAttribute {
  if (data instanceof Uint8Array) {
    if (data.byteLength % 4 !== 0 || data.byteOffset % 4 !== 0) {
      throw new Error("heapScene.c4b: RGBA8 data must be 4-byte sized and aligned");
    }
    return { kind: "heap-packed", enc: "c4b", data: new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4) };
  }
  return { kind: "heap-packed", enc: "c4b", data };
}
export function isHeapPackedAttribute(v: unknown): v is HeapPackedAttribute {
  return typeof v === "object" && v !== null
    && (v as { kind?: unknown }).kind === "heap-packed"
    && (v as { data?: unknown }).data instanceof Uint32Array;
}

export interface HeapGeometry {
  readonly positions: Float32Array;
  readonly normals:   Float32Array;
  readonly indices:   Uint32Array;
}



// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

/**
 * One pipeline-state bucket. Holds the pipeline + a list of global
 * draw-slot indices to emit with it. The bind group it draws against
 * is referenced by `bindGroup` (typically the shared no-textures one
 * or one of the per-texture-set ones).
 */
/**
 * Per-slot state inside a bucket. Today every bucket has exactly ONE
 * slot — `bucket.slots.length === 1`. Multi-pipeline buckets (the
 * derived-modes work, see docs/derived-modes.md) grow this to one
 * slot per distinct pipeline state used by the bucket's ROs. Each
 * slot owns its own drawTable + scan buffers + indirect + pipeline.
 */
interface BucketSlot {
  /** The render pipeline this slot draws with. Replaced when a rule
   *  output changes for this slot (typically via the pipeline cache). */
  pipeline: GPURenderPipeline;
  /** modeKey this slot covers — the bitfield-encoded descriptor. */
  modeKey: bigint;
  /** Snapshotted full descriptor the slot was created with. Used by
   *  CPU→GPU promotion to synthesise per-distinct-descriptor combos
   *  for pre-existing CPU-routed ROs. */
  cpuDescriptor?: PipelineStateDescriptor;
  /** Render bind group (drawTable + firstDrawInTile are per-slot). */
  bindGroup?: GPUBindGroup;

  // ─── drawTable / megacall state ────────────────────────────────────
  drawTableBuf?: GrowBuffer;
  drawTableShadow?: Uint32Array;
  drawTableDirtyMin: number;
  drawTableDirtyMax: number;
  /** Number of live records routed to this slot (= drawTable length).
   *  GPU owns firstEmit / total. */
  recordCount: number;
  /** localSlot → recordIdx (or -1). */
  slotToRecord: number[];
  /** recordIdx → localSlot. */
  recordToSlot: number[];

  // ─── Per-slot scan / indirect buffers ──────────────────────────────
  blockSumsBuf?: GrowBuffer;
  blockOffsetsBuf?: GrowBuffer;
  firstDrawInTileBuf?: GrowBuffer;
  /** WebGL2 only: the scan's result (total, then every record's first emit). See heapScene/scanGatherKernel.ts. */
  prefixBuf?: GrowBuffer;
  /** CPU sum of indexCounts across live records — drives firstDrawInTileBuf sizing only. */
  totalEmitEstimate: number;
  indirectBuf?: GPUBuffer;
  paramsBuf?: GPUBuffer;
  scanBindGroup?: GPUBindGroup;
  /** numRecords used to size the current render bindGroup; rebuild when it changes. */
  renderBoundRecordCount?: number;
  scanDirty: boolean;
  // ─── Frustum culling (only once the bucket has a draw with bounds) ──
  /** One u32 per record, written by the culling pass each frame. */
  visibleBuf?: GPUBuffer;
  /** Records `visibleBuf` has room for. */
  visibleCap?: number;
  cullParamsBuf?: GPUBuffer;
}

/**
 * One distinct derived-mode rule registered on a GPU-routed bucket,
 * keyed by axis. Multiple ROs in the same bucket may carry different
 * rules across different axes; each axis maintains its own
 * `axisRuleId` namespace. A bucket-unique `comboId` (a chosen
 * tuple of (axis → axisRuleId, or "no rule") per RO) is baked into
 * master-pool records and selects the right composer fn in the
 * partition kernel.
 */
interface AxisRuleEntry {
  readonly axis: ModeAxis;
  readonly axisRuleId: number;
  readonly contentHash: string;
  readonly rule: DerivedModeRule<ModeAxis>;
  readonly body: Stmt;
  /** Last declared u32 we re-specialised against — drives the
   *  dispatch-time "needs re-specialise?" check. */
  lastDeclaredU32: number | undefined;
}

/**
 * One combination of rules carried by ROs in a GPU-routed bucket.
 * A combo specifies at most one rule per axis (axes absent from the
 * map fall back to baseDescriptor at a compile-time-constant per-
 * axis index). Master records store `comboId` — the partition
 * kernel emits one `combo_<id>` fn per combo composing per-axis
 * indices into a global slot index via mixed-radix encoding.
 */
interface ComboEntry {
  readonly comboId: number;
  readonly comboKey: string;
  /** axis → axisRuleId for axes this combo has a rule on. */
  readonly axisRules: ReadonlyMap<ModeAxis, number>;
  /** axis → explicit fixed value for axes the combo has no rule on
   *  but wants to override baseDescriptor's value (e.g. pre-existing
   *  CPU-routed ROs whose pipelineState differs from baseDescriptor
   *  on a non-ruled axis). Axes absent from both maps fall back to
   *  baseDescriptor at codegen time. */
  readonly axisFixedValues: ReadonlyMap<ModeAxis, unknown>;
}

interface Bucket {
  readonly label: string;
  readonly textures: HeapTextureSet | undefined;
  readonly layout: BucketLayout;
  /** §3: which arena chunk this bucket's ROs live in. The bucket's
   *  bind groups reference `arena.attrs.chunk(chunkIdx).buffer` and
   *  `arena.indices.chunk(chunkIdx).buffer`. Two ROs sharing an
   *  effect that landed in different chunks live in DIFFERENT
   *  buckets — encode emits a draw per (effect, chunkIdx). */
  readonly chunkIdx: number;
  /**
   * One entry per distinct pipeline state. Phase 5a: always length 1
   * (per-RO pipeline-state still keyed at the bucket level).
   * Later phases of the derived-modes work let `slots.length > 1`.
   */
  readonly slots: BucketSlot[];
  /** Repointed by `rebuildBindGroups` whenever any backing GrowBuffer reallocates. */
  bindGroup: GPUBindGroup;
  /** Scene-shared user storage buffers (layout.storageBindings), set on the
   *  first addDraw that supplies them. */
  storageBuffers: ReadonlyMap<string, aval<IBuffer>> | undefined;
  /** Set when a storage aval marks (e.g. the OIT head buffer reallocating on
   *  resize) — update() rebuilds this bucket's slot bind groups. */
  storageDirty: boolean;
  /** Disposers for the storage avals' marking subscriptions. */
  storageSubs: (() => void)[];

  // Per-bucket buffers
  readonly drawHeap: DrawHeap;
  /** Float32 staging mirror of the drawHeap, sized to its current capacity. */
  drawHeaderStaging: Float32Array;
  /**
   * Dirty byte range in `drawHeaderStaging` since the last flush.
   * `packBucketHeader` updates these; `flushHeaders` issues a single
   * `device.queue.writeBuffer` covering the whole range and clears.
   * Replaces N small writeBuffer calls (one per addDraw / per dirty
   * slot) with one per frame, per bucket.
   */
  headerDirtyMin: number;
  headerDirtyMax: number;

  // Per-local-slot state (sparse; index = local slot in this bucket).
  readonly localPosRefs:  (number | undefined)[];
  readonly localNorRefs:  (number | undefined)[];
  readonly localEntries:  ({ indexCount: number; firstIndex: number; instanceCount: number } | undefined)[];
  /** localSlot → global drawId, for cleanup paths. */
  readonly localToDrawId: (number | undefined)[];
  /**
   * Per-draw uniform avals owned by this slot — used by removeDraw
   * to release pool entries. Order doesn't matter; the pool is
   * keyed by aval identity.
   */
  readonly localPerDrawAvals: (aval<unknown>[] | undefined)[];
  /** drawHeader field index per pooled aval — PARALLEL to
   *  `localPerDrawAvals[slot]`. Lets the sized-repack drain rewrite
   *  exactly the fields whose aval's allocation moved (matching by
   *  aval identity, never by numeric offset — a released offset can
   *  be re-issued to a different aval within the same drain). */
  readonly localPerDrawAvalFieldIdx: (readonly number[] | undefined)[];
  /** Field indices (into `layout.drawHeaderFields`) whose drawHeader
   *  cells hold RAW arena refs (§7 output slots, no pool entry). */
  readonly localPerDrawRawFieldIdx: (readonly number[] | undefined)[];
  /** The distinct field-index lists of this bucket's draws: draws of one
   *  shape fill the same fields, so `localPerDrawAvalFieldIdx` /
   *  `localPerDrawRawFieldIdx` point at a shared (never written) list
   *  instead of holding a copy per draw. */
  readonly fieldIdxLists: (readonly number[])[];
  /**
   * Per-draw uniform refs for this slot, indexed by the bucket
   * layout's drawHeaderFields ORDER (−1 = field not populated by
   * this slot's effect). A flat Int32Array instead of a
   * Map<string, number> — at heap scale (hundreds of thousands of
   * draws) the per-draw Map was one of the largest JS-memory items.
   * Stable during the slot's lifetime; used to re-pack the
   * DrawHeader after the drawHeap GrowBuffer reallocates.
   */
  readonly localPerDrawRefs: (Int32Array | undefined)[];
  /**
   * Per slot, per field: bytes ADDED to the field's ref when the header
   * is written. A uniform taken from a uniform column references the
   * column's (shared) allocation plus the offset of its own value, so
   * the ordinary uniform load reads that value. `localPerDrawRefs`
   * keeps the allocation's ref, which is what moves on compaction and
   * resize. `undefined` for a draw without column-backed uniforms.
   */
  readonly localRefDeltas: (Int32Array | undefined)[];
  /** drawHeaderFields name → array index (built once per bucket). */
  readonly fieldIdx: Map<string, number>;
  /** fieldIdx.get("Positions") / ("Normals"), −1 when absent. */
  readonly posFieldIdx: number;
  readonly norFieldIdx: number;
  /**
   * Per-local-slot layoutId for the §6 family-merge selector. Stable
   * during the slot's lifetime; written into the drawHeader's
   * `__layoutId` field by `packBucketHeader`.
   */
  readonly localLayoutIds: (number | undefined)[];
  /** Per local slot: whether the draw counts as active (its avals' uses
   *  are counted in `activeUses`); undefined before the first decision. */
  readonly localActive: (boolean | undefined)[];
  /** Per local slot: the draw's §7 derivation records, if it has any. */
  readonly localDerived: (RoRegistration | undefined)[];

  /**
   * Live local slots. A Set rather than an array so addDraw/removeDraw
   * are both O(1): a 500-element bulk-remove on a 1000-element bucket
   * would otherwise burn 250K shifts in the linear-array splice path.
   * The render loop iterates this once per frame; iteration order
   * isn't load-bearing (slot→record indirection happens via
   * `slotToRecord` / `recordToSlot`).
   */
  readonly drawSlots: Set<number>;
  /** Local slots whose DrawHeader needs re-pack + writeBuffer next frame. */
  readonly dirty: Set<number>;

  // ─── Atlas-binding state (atlas-variant buckets only) ─────────────
  /**
   * True when this bucket holds at least one atlas-variant RO.
   * Drives BGL/bind-group shape (atlas buckets bind N consecutive
   * `texture_2d<f32>` slots per format from the AtlasPool's per-
   * format page list, plus the shared atlas sampler).
   */
  isAtlasBucket: boolean;
  /**
   * The solo page every draw of this bucket samples (a texture too large for
   * the shared pages, docs/heap-large-textures.md): bound in place of its
   * format's array. Part of the bucket key.
   */
  soloPage?: AtlasPage;
  /** Per-local-slot atlas release callbacks. Drains on removeDraw. */
  readonly localAtlasReleases: ((() => void) | undefined)[];
  /**
   * Per-local-slot atlas HeapTextureSet for re-packing on drawHeap
   * GrowBuffer reallocation. Standalone-only buckets keep this empty.
   */
  readonly localAtlasTextures: (HeapBoundTexture[] | undefined)[];
  /**
   * Per-local-slot index into `atlasAvalRefs[sourceAval]` — lets
   * removeDraw do swap-pop without an O(N) findIndex scan. `undefined`
   * for slots without an atlas source aval.
   */
  readonly localAtlasArrIdx: ((number | undefined)[] | undefined)[];

  // ─── Phase 5c.3 GPU-routed bucket state ─────────────────────────
  /**
   * True when this bucket's first RO carried a GPU-flavoured mode
   * rule (e.g. `gpuFlipCullByDeterminant`). The partition kernel
   * decides per-record routing each frame; CPU never reslots.
   */
  gpuRouted: boolean;
  /**
   * Frustum culling: the drawHeader words (u32 offsets) of the bounds
   * ref and of the matrices a box goes through, in order. `undefined`
   * when the effect reads no transform the heap recognises — its draws
   * are then never culled.
   */
  cull: { readonly bounds: number; readonly mats: readonly number[] } | undefined;
  /** Live draws that supplied a bounding box. Culling runs while > 0. */
  cullCount: number;
  /**
   * Per-bucket partition dispatcher. Owns the master record buffer
   * + per-slot atomic counters + params. Slot draw buffers are
   * externally owned (point at `bucket.slots[i].drawTableBuf.buffer`).
   */
  partitionScene: GpuPartitionScene | undefined;
  /**
   * drawId → master record index (for swap-pop on removeDraw).
   */
  drawIdToRecord: Map<number, number> | undefined;
  /**
   * master record index → drawId (for fixup when swap-pop moves the
   * tail record into the freed slot).
   */
  recordToDrawId: number[] | undefined;
  /**
   * Per-axis distinct rules registered on this bucket, keyed by
   * content hash (axis + expr.id + declared identity). `axisRuleId`
   * is unique within an axis. ROs carry an arbitrary subset of axis
   * rules; combos (below) dedupe distinct subsets across ROs.
   */
  rulesByAxis: Map<ModeAxis, Map<string, AxisRuleEntry>> | undefined;
  /** Per-axis ordered list of registered rule hashes; index =
   *  `axisRuleId` for that axis. */
  axisRuleOrder: Map<ModeAxis, string[]> | undefined;
  /** Bucket-wide ordered list of arena uniform names read by any
   *  rule body. Each entry maps to a `ref<i>: u32` field in the
   *  master-record uniform tail; appendRecord packs them per RO. */
  uniformOrder: string[] | undefined;
  uniformIdx: Map<string, number> | undefined;
  /** Distinct combos appearing on ROs in this bucket. */
  combosByKey: Map<string, ComboEntry> | undefined;
  /** `comboId` → comboKey. Index = comboId. */
  comboOrder: string[] | undefined;
  /** drawId → comboId. Master records carry the comboId; this is
   *  the CPU-side mirror used when an RO is removed. */
  drawIdToComboId: Map<number, number> | undefined;
  /** Seed PipelineStateDescriptor (the descriptor of the first GPU-
   *  routed RO). Used as the base for slot descriptors. */
  baseDescriptor: PipelineStateDescriptor | undefined;
  /**
   * Has the partition kernel's inputs (records or rule deps)
   * changed since last dispatch? Set true on addRO / removeDraw /
   * any tracker-leaf mark. Reset after dispatch.
   */
  partitionDirty: boolean;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Draws handed over as changes, without a set in between: every call
 * gives what was added (`count > 0`) and removed since the last one,
 * each spec at most once. `getChanges` must evaluate under `token`, so
 * that a later change marks the scene.
 */
export interface HeapDrawFeed {
  getChanges(token: AdaptiveToken): { iter(f: (op: { value: HeapDrawSpec; count: number }) => void): void };
}

export interface HeapDrawSpec {
  /**
   * The shader. Two draws with the same effect (matched by `effect.id`)
   * share a pipeline + bucket.
   */
  readonly effect: Effect;
  /**
   * Set by a producer that knows several specs to be the same apart from
   * their uniforms: specs carrying the same `shape` object have the same
   * effect, pipeline state, indices (and slice), vertex / instance count,
   * texture source and sampler, storage arrays, bounds and attribute
   * inputs (the same objects), and none of them has instance attributes,
   * a changing geometry, mode rules or bucket-level storage buffers. The
   * scene then adds all but the first by a plan made for the shape
   * (bucket, slot, and the pool entries of the shared inputs). Omitted:
   * every draw is resolved in full.
   */
  readonly shape?: object;
  /**
   * Optional picking id (u32 < 2^24), written INLINE into the
   * drawHeader's `PickId` field (see `INLINE_HEADER_UNIFORMS`) — no
   * pool entry, no per-draw aval.
   */
  readonly pickId?: number;
  /** What this draw is, for messages (`RenderObject.debugName`). */
  readonly debugName?: string;
  /**
   * Per-name inputs covering both vertex attributes (e.g. `Positions`,
   * `Normals`) and uniforms (e.g. `ModelTrafo`, `Color`, `ViewProjTrafo`)
   * — whatever the effect's schema declares. The runtime walks the
   * schema and pulls each by name.
   *
   * Sharing happens via aval identity: the same `cval` passed to
   * many draws → one arena allocation + one upload per change.
   * Same applies to attributes: instanced draws sharing a `Float32Array`
   * for `Positions` share one arena allocation. Wrap raw values in
   * `AVal.constant(...)` if you don't need to update them.
   */
  readonly inputs: { readonly [name: string]: aval<unknown> | unknown };
  /**
   * Per-RO instance attributes — one BufferView per name, indexed by
   * `instance_index` (= iidx in the megacall path) at shader time.
   * Routed through the same arena-pool as `inputs` (aval-keyed
   * sharing across draws). Triggers the heap path's per-RO
   * instancing fast path: one record / one drawIndirect for an RO
   * with `instanceCount=N`, total emit = `indexCount * N`.
   *
   * Must NOT alias names in `inputs` — instance attributes are
   * disjoint from per-vertex attributes and from uniforms.
   */
  readonly instanceAttributes?: { readonly [name: string]: aval<unknown> | unknown };
  /**
   * Per-RO instance count for the instancing path. Defaults to 1.
   * Reads through the arena's drawTable record so the GPU prefix-sum
   * computes `indexCount * instanceCount` per record.
   */
  readonly instanceCount?: aval<number> | number;
  /**
   * Optional visibility gate. When ticks to `false`, this RO emits
   * 0 vertices that frame — its drawTable record gets effective
   * `indexCount = 0`, the scan kernel's prefix sum skips past it,
   * and no fragment shader invocations fire. Pool allocations,
   * arena uploads, and bucket membership all stay intact, so the
   * `true → false → true` round-trip is a pair of small drawTable
   * writes plus a scan-pass re-issue — no `addDraw`/`removeDraw`
   * churn. Designed for `<Sg Active={cval}>` driven by LOD walkers
   * that flip many tiles per camera move.
   */
  readonly active?: aval<boolean>;
  /**
   * Index buffer for this draw. Indices live in their own `INDEX`-
   * usage `GPUBuffer` (WebGPU forces this), separate from the arena.
   * Omit for a NON-INDEXED draw — then `vertexCount` is required and the
   * megacall uses the local vertex index directly (no index-buffer lookup,
   * no index-pool allocation). See the megacall prelude's `vid` select.
   */
  readonly indices?: aval<Uint32Array> | Uint32Array;
  /** Vertex count for a non-indexed draw (when `indices` is omitted). */
  readonly vertexCount?: number;
  /**
   * Optional index slice into a (possibly shared) index buffer. The heap
   * still allocates/uploads the WHOLE `indices` buffer once per aval (so N
   * draws sharing it cost one allocation), but this draw emits only
   * `[firstIndex, firstIndex+indexCount)`. Folds into the record's
   * indexStart (`alloc.firstIndex + firstIndex`) and indexCount. Omit for a
   * whole-buffer draw (defaults: firstIndex 0, indexCount = buffer length).
   * (baseVertex is handled upstream by baking it into the index values.)
   */
  readonly firstIndex?: number;
  readonly indexCount?: number;
  /**
   * The draw's count and first index as they change (a mesh whose data
   * changes: wombat.dom's heap-safe draw call). Overrides `vertexCount`
   * (non-indexed) or `indexCount` / `firstIndex` (indexed) with its current
   * value; a change adds the draw again under its id, so the record follows
   * the data (it kept its first count: an empty mesh was never drawn).
   */
  readonly geometry?: aval<{ readonly count: number; readonly firstIndex: number }>;
  /**
   * Optional texture set. When present, adds a `texture_2d<f32>` at
   * binding 4 and a sampler at binding 5; the FS must declare them.
   * Buckets with different `textures` (by reference) cannot share a
   * bind group, so a distinct texture set wedges into the bucket key
   * alongside the effect id.
   */
  readonly textures?: HeapTextureSet;
  /**
   * Several atlas textures, one per texture binding of the effect (by the
   * binding's name in the effect's schema). When present, `textures` is
   * the first of them.
   */
  readonly textureSets?: readonly HeapBoundTexture[];
  /**
   * Scene-shared storage buffers for effects that declare
   * `var<storage>` bindings (e.g. the OIT node pool injected by the
   * transparency task). Bound ONCE at bucket level — every RO in a
   * bucket must supply the SAME avals (they are scene-level by
   * construction). Buffers must be GPU-backed IBuffers.
   */
  readonly storageBuffers?: ReadonlyMap<string, aval<IBuffer>>;
  /**
   * Heap-managed storage buffers: host-backed data for the effect's
   * read-only `var<storage>` arrays (a baked bone table, a lookup table).
   * Unlike `storageBuffers` these are per draw and live IN the arena —
   * allocated once per distinct aval, like an attribute — and the
   * shader's `Name[i]` reads are rewritten into arena loads, in the
   * vertex and the fragment stage. Every draw of an effect must supply
   * the same NAMES (the set is fixed when the effect is first seen).
   */
  readonly storageArrays?: ReadonlyMap<string, aval<IBuffer>>;
  /**
   * The draw's bounding box in the space of its `Positions` (before the
   * model transform), see `RenderObject.bounds`. A draw with a box is
   * left out of a frame in which the box, taken through the draw's own
   * ModelTrafo / ViewProjTrafo (or ModelViewProjTrafo), is outside the
   * view frustum. Without one the draw is always drawn.
   */
  readonly bounds?: aval<BoundsLike>;
  /**
   * Optional pipeline state (rasterizer / depth / blend). Two specs
   * sharing the SAME `PipelineState` object share a bucket; distinct
   * objects get distinct buckets even if structurally equal — same
   * identity convention as `effect`, `indices`, `textures`. The
   * underlying avals are forced at addDraw time and baked into the
   * pipeline; later marks on those avals are ignored. To change
   * pipeline state, swap the `PipelineState` object (which forces
   * a fresh bucket).
   *
   * Omitted ⇒ defaults: triangle-list / cull back / ccw / depth-less
   * with depth write enabled. Matches the demo's existing visuals.
   *
   * STRIP topologies (`triangle-strip`, `line-strip`) are drawn as the
   * list of the same primitives: a bucket is one draw over all its
   * records, which would join the strips of different draws. The list
   * is built once per index source / vertex count when the draw is
   * added (see `heapScene/stripToList.ts`); an index `0xFFFFFFFF` is a
   * primitive restart. A topology aval that later changes between a
   * strip and a list re-adds the draw. Not covered: a strip chosen by
   * a `modeRules.topology` rule (the rule decides per draw on the GPU).
   */
  readonly pipelineState?: PipelineState;
  /**
   * Per-RO derived pipeline-mode rules: per-axis closures
   * `(u, declared) => modeValue` that compute the effective mode
   * value as a function of this RO's uniforms (see
   * `derivedMode(...)` in `runtime/derivedModes/rule.ts`).
   *
   * A rule overrides the corresponding `pipelineState.rasterizer.*`
   * (or `pipelineState.depth.*`) aval value at descriptor-snapshot
   * time. The rule's closure runs CPU-side with a proxy that
   * resolves `u.<Name>` against this spec's `inputs[<Name>]`. The
   * heap renderer auto-discovers the closure's input dependencies on
   * first run and subscribes the per-RO ModeKeyTracker to each of
   * them — so a rule that reads `u.ModelTrafo` reactively rebuckets
   * when ModelTrafo marks.
   *
   * Common use cases:
   *   - cull: flip-by-determinant-sign for mirrored geometry
   *   - blend: pick a preset based on a boolean uniform
   *   - depthCompare: lighter passes for transparent overlays
   *
   * v1 evaluates rules CPU-side. v2 (deferred) lowers them to a GPU
   * compute kernel for the bulk-animated-input case. See
   * `docs/derived-modes.md`.
   */
  readonly modeRules?: {
    readonly cull?:           import("./derivedModes/rule.js").DerivedModeRule<"cull">;
    readonly frontFace?:      import("./derivedModes/rule.js").DerivedModeRule<"frontFace">;
    readonly topology?:       import("./derivedModes/rule.js").DerivedModeRule<"topology">;
    readonly depthCompare?:   import("./derivedModes/rule.js").DerivedModeRule<"depthCompare">;
    readonly depthWrite?:     import("./derivedModes/rule.js").DerivedModeRule<"depthWrite">;
    readonly alphaToCoverage?: import("./derivedModes/rule.js").DerivedModeRule<"alphaToCoverage">;
  };
  /**
   * GPU transform propagation: this RO's `Model` ancestor trafo chain (root→
   * leaf, constant runs folded) as `aval<Trafo3d>` links. When present, the §7
   * compute pass composes a per-RO Model constituent from these on the GPU
   * (instead of the RO supplying a single composed `ModelTrafo` aval), and the
   * standard recipes / custom rules derive ModelView / inverses / NormalMatrix
   * from it. Eliminates the CPU fan-out of a shared root trafo over many ROs.
   * See docs/gpu-transform-propagation.md.
   */
  readonly modelChain?: readonly aval<Trafo3d>[];
}

export interface HeapSceneStats {
  readonly groups: number;
  /** Total pipeline slots across all buckets — one per realized
   *  (effect, textureSet, modeKey) combination. Phase 5c.2 brings
   *  this divergence: groups counts (effect, textureSet) only,
   *  slotCount counts the per-bucket modeKey splits. */
  readonly slotCount: number;
  totalDraws: number;
  drawBytes: number;
  geometryBytes: number;
  /** Cumulative count of waste-triggered arena compactions performed
   *  (one per chunk per `update` that compacted). Stays 0 when the
   *  arena never ratchets past the waste floor. */
  compactions: number;
  /** §7 derived-uniforms per-frame breakdown (last frame). */
  derivedPullMs:   number;
  derivedUploadMs: number;
  derivedEncodeMs: number;
  derivedRecords:  number;
  /** Pool avals set aside unread (all their draws inactive), now. */
  deferredAvals:   number;
  /** Set-aside avals re-queued by a draw turning active, in total. */
  requeuedAvals:   number;
}

export interface HeapScene {
  /**
   * Convenience: open a command encoder + render pass against
   * `framebuffer`, run `update` + `encodeIntoPass`, end pass, submit.
   * For hybrid composition (heap + legacy in one pass), use
   * `update` + `encodeIntoPass` directly against a caller-managed
   * `GPURenderPassEncoder` instead.
   */
  frame(framebuffer: import("../core/index.js").IFramebuffer, token: AdaptiveToken): void;
  /**
   * Pull pending aset deltas, drain pool / per-bucket dirty, and
   * upload everything CPU-side that the next `encodeIntoPass` will
   * read on the GPU. Idempotent within a frame; safe to call twice.
   */
  update(token: AdaptiveToken): void;
  /**
   * Encode all live bucket draws into an existing render pass. Caller
   * owns `beginRenderPass` / `end` / `submit`. This is the building
   * block for hybrid: a caller can interleave (in batches, never per-
   * draw) heap encoding with legacy encoding into the same pass.
   *
   * Must be preceded by `update(token)` in the same frame; otherwise
   * GPU state may lag behind CPU-side aval marks.
   */
  encodeIntoPass(passEnc: GPURenderPassEncoder): void;
  /**
   * Encode any compute work the next `encodeIntoPass` depends on.
   * For megacall buckets: dispatches the GPU prefix-sum scan that
   * computes per-record `firstEmit` and writes the indirect-draw
   * args. Must be called BEFORE `beginRenderPass` since compute can't
   * run inside a render pass. No-op when the scene has no megacall
   * buckets or none are dirty.
   */
  encodeComputePrep(enc: GPUCommandEncoder, token: AdaptiveToken): void;
  /**
   * Add a draw at runtime. Returns a stable slot handle that can be
   * passed to `removeDraw` later. Allocators auto-grow as needed.
   */
  addDraw(spec: HeapDrawSpec): number;
  /** Remove a draw previously returned by `addDraw` (or the initial-array index). */
  removeDraw(slot: number): void;
  readonly stats: HeapSceneStats;
  dispose(): void;
}

/**
 * Per-group texture set. Bindless isn't standard WebGPU, so a group
 * with sampled textures gets a distinct bind-group layout and is
 * keyed separately from groups with no textures or different sets.
 *
 * Discriminated union, in preparation for the texture-atlas
 * integration (see `docs/heap-textures-plan.md`):
 *   - `standalone` — Tier L; one `GPUTexture` per source. Today's path.
 *   - `atlas`      — Tier S/M; the texture lives as a sub-rect of an
 *                    `AtlasPool` page, identified by `(format, pageId)`
 *                    plus mip-0 `(origin, size)` in normalized atlas
 *                    coords and `numMips` (1 = no embedded pyramid;
 *                    >1 = 1.5×1 Iliffe pyramid stored in the page).
 *                    NOT YET WIRED through the heap path; the BGL/
 *                    bind-group/drawHeader work lands in a follow-up PR.
 */
/**
 * One atlas texture of a draw and the texture binding of the effect it
 * feeds. A draw has one of these per texture its effect samples: every
 * texture is an atlas lookup with a placement of its own in the draw
 * header (page, origin, size, mips, sampler state).
 * `binding: undefined` is the single-texture form: that one texture feeds
 * every texture binding of the effect.
 */
export interface HeapBoundTexture {
  readonly binding: string | undefined;
  set: HeapTextureSet & { kind: "atlas" };
}

export type HeapTextureSet =
  | {
      readonly kind: "standalone";
      readonly texture: ITexture;
      readonly textureView?: GPUTextureView;
      readonly sampler: ISampler;
    }
  | {
      readonly kind: "atlas";
      readonly format: GPUTextureFormat;
      readonly pageId: number;
      /** Top-left of mip-0 in the atlas, normalized [0,1]. */
      readonly origin: V2f;
      /** Size of mip-0 in the atlas, normalized [0,1]. */
      readonly size: V2f;
      /** Mip-level count stored at this acquisition (1 = no pyramid). */
      readonly numMips: number;
      readonly sampler: ISampler;
      /**
       * Strong reference to the atlas page hosting this acquisition, so
       * the heap path can resolve `pageId` to a `GPUTexture` for the
       * bind-group binding_array. Filled by the adapter from
       * `AtlasPool.acquire(...).page`.
       */
      readonly page: AtlasPage;
      /**
       * Refcount handle from `AtlasPool.acquire(...).ref`. removeDraw
       * threads this back to `pool.release(ref)`.
       */
      readonly poolRef: number;
      /**
       * Pool-level release callback. The heap path doesn't keep a
       * reference to AtlasPool itself; instead the adapter wires this
       * closure so removeDraw can drop the refcount without a global
       * pool handle.
       */
      readonly release: () => void;
      /**
       * The original `aval<ITexture>` source. When present, heapScene
       * subscribes to it; an aval mark routes through the per-frame
       * `update` loop into `AtlasPool.repack(av, newValue)`, with the
       * resulting drawHeader fields rewritten in place. Absent ⇒ static
       * texture path (no reactivity, current behaviour).
       *
       * The pool-level `repack` callback rewires this RO's atlas slot
       * to the new placement; heapScene reads it from `bucket.localAtlasReleases`'
       * sibling slot (`localAtlasRepacks`) to avoid a global pool handle.
       */
      readonly sourceAval?: aval<ITexture>;
      /**
       * Bound `(newTex) → AtlasAcquisition` closure backed by the
       * pool's `repack`. Adapter-supplied so heapScene can swap the
       * placement for `sourceAval` without holding a direct pool
       * reference.
       */
      readonly repack?: (newTex: ITexture) => import("./textureAtlas/atlasPool.js").AtlasAcquisition | null;
      /**
       * Host source captured at adapter time, used by the heap-side
       * re-acquire path when the pool entry was evicted while this spec
       * sat idle (heap remove → re-add). Without it, `AtlasPool.acquire`
       * allocates a fresh sub-rect with no `source` and skips `upload()`,
       * leaving the drawHeader pointing at uninitialized atlas pixels.
       */
      readonly host?: HostTextureSource;
      /**
       * GPU-resident source captured at adapter time (adapter-packed
       * textures, e.g. the cube face-grid). Mirrors `host` for the
       * re-acquire path: when the pool entry is evicted while this spec
       * sits idle, the re-acquire re-uploads from this retained GPUTexture
       * via `copyTextureToTexture`. The grid is memoised (retained by the
       * cube `ITexture` aval), so it stays alive as long as the entry can
       * be re-acquired. Mutually exclusive with `host`.
       */
      readonly gpuTexture?: GPUTexture;
    };

/**
 * Build a heap-backed scene renderer from a flat list of draws.
 *
 * Bucketing is automatic: draws with the same effect (matched by
 * `effect.id` for DSL effects, by reference for raw-WGSL pairs) and
 * the same texture set (by reference) share a pipeline + bind group.
 * Per-RO avals are subscribed so dirty marks propagate to per-slot
 * `writeBuffer`s on the next `frame()`.
 */
export interface BuildHeapSceneOptions {
  /**
   * Maps each fragment-output name an effect emits to its framebuffer
   * attachment location. Outputs not in the map get DCE'd by the
   * `linkFragmentOutputs` pass — and any uniforms that only fed those
   * outputs disappear from the schema too.
   *
   * Example: `{ locations: new Map([["outColor", 0]]) }` for a single-
   * color framebuffer with effects that write to `outColor`.
   *
   * Omitted ⇒ no pruning; every output the effect declares survives.
   */
  readonly fragmentOutputLayout?: FragmentOutputLayout;
  /**
   * Atlas pool that owns the per-format independent page textures.
   * heapScene reads `pool.pagesFor(format)` to wire each page's
   * `GPUTexture` into the matching slot of the bucket's BGL ladder
   * and subscribes to `pool.onPageAdded` so bind groups rebuild when
   * a fresh page joins. Required when any RO produces an atlas-
   * variant `HeapTextureSet`.
   */
  readonly atlasPool?: AtlasPool;
  /**
   * §6 family-merge opt-in — when true, build ONE family covering all
   * effects in the scene, with a single bucket per pipelineState.
   * Default false: each effect lands in its own bucket / shader /
   * pipeline (the simpler baseline). Empirically the per-effect path
   * is at-or-better than merged on tested workloads (10K–30K small
   * ROs across 8 effects); merge stays available as opt-in until the
   * trace-based auto-trigger lands as v2.
   */
  readonly enableFamilyMerge?: boolean;
  /**
   * §7 derived-uniforms opt-in. When true, the renderer recognises the
   * 10 standard derived names (ModelView, ViewProj, ModelViewProj,
   * NormalMatrix, the 3 *TrafoInv fields, and the 3 product inverses)
   * as compute-produced and writes them into each RO's drawHeader via
   * a df32 compute pre-pass — not via the uniform provider. ROs MUST
   * supply ModelTrafo / ViewTrafo / ProjTrafo as `aval<Trafo3d>` for
   * any derived field they consume.
   *
   * Default false: each derived name continues to be served by the
   * effect's `spec.inputs[name]` like any other uniform.
   */
  readonly enableDerivedUniforms?: boolean;
  /**
   * §3 — per-arena-chunk size cap in bytes. When omitted, falls
   * back to `min(device.limits.maxStorageBufferBindingSize,
   * DEFAULT_MAX_BUFFER_BYTES = 256 MB)` so chunks grow as far as
   * the hardware allows. Demos / tests can pass a small value
   * (e.g. 4 MB) to exercise multi-chunk routing without realistic
   * workload pressure. Each chunk lives in its own GPUBuffer;
   * buckets bind exactly one chunk and emit one draw call per
   * (effect, chunkIdx). Shared-aval avals that land in different
   * chunks duplicate their pool entries (accepted trade-off).
   */
  readonly maxChunkBytes?: number;
  /**
   * Waste-triggered attribute-arena compaction. When enabled (default),
   * `update()` relocates live arena allocations to the front of each chunk
   * once fragmentation waste crosses `compactionWasteFloorBytes` and at least
   * half the extent is wasted — preventing the high-water ratchet that
   * exact-size freelist reuse can't fix under a drifting allocation-size
   * distribution. Pass `false` to disable.
   */
  readonly enableCompaction?: boolean;
  /** Add draws that share a `shape` by the shape's plan (default true; false resolves every draw in full). */
  readonly enableDrawPlans?: boolean;
  /**
   * Override the fragmentation-waste floor (bytes) below which compaction is
   * skipped. Default `COMPACTION_WASTE_FLOOR_BYTES` (4 MiB). Tests pass a
   * small value to exercise the path without realistic memory pressure.
   */
  readonly compactionWasteFloorBytes?: number;
  /**
   * Pre-size the arena chunks (bytes). When the caller can estimate the
   * scene's total arena footprint up front (e.g. from an asset manifest),
   * passing it here allocates each chunk at its final size immediately —
   * eliminating the pow2-grow copies during ingest, whose old+new-buffer
   * transient is what OOM-kills memory-tight targets (phones). Clamped to
   * the per-chunk cap; harmless to overshoot.
   */
  readonly initialArenaBytes?: number;
  /**
   * Release constant attribute payloads after staging (aardvark's
   * "StageOnce"). When a `HeapDrawSpec` attribute is supplied as a PLAIN
   * value (raw typed array / packed marker — not a real aval), the heap
   * wraps it in a constant holder; a constant is provably never re-read
   * after its arena write (repack fires only on `inputChanged`, which
   * constants never raise; compaction and growth move bytes GPU-side).
   * With this flag the holder drops its payload right after staging, so
   * the GPU arena becomes the ONLY copy of constant geometry — halving a
   * static scene's memory. Real avals (cvals etc.) are never touched:
   * changeable data stays alive by definition. Default false.
   */
  readonly releaseConstantAttributes?: boolean;
  /**
   * Share a `HeapStorage` (arena + dedup pools) across multiple heap scenes.
   * When omitted, the scene creates a private store it owns and disposes.
   * When supplied (via `createHeapStorage`), two or more scenes — e.g. the
   * same geometry rendered by a shadow pass and a color pass with different
   * effects — share one deduped/refcounted store, so common geometry and
   * uniforms are stored ONCE. The caller owns the store's lifetime.
   */
  readonly storage?: HeapStorage;
}

/**
 * The data-placement layer behind a heap scene: the chunked arena (uniform /
 * attribute data + the index buffer) plus the aval-keyed dedup pools. Owns
 * the GPU buffers; one or more `buildHeapScene` calls draw against it. Create
 * with `createHeapStorage` and pass via `BuildHeapSceneOptions.storage` to
 * share geometry/uniforms across heaps (shadow + color pass, picking, …).
 */
/** A heap scene's hook into a shared store. When a compaction relocates arena
 *  regions, the store calls every registered consumer's `applyRemap` so each
 *  scene re-seats its OWN refs (drawHeader cells, derived records, partition
 *  master, index `_indexStart`). `remap` maps OLD→NEW byte header offset. */
export interface HeapStorageConsumer {
  applyRemap(chunkIdx: number, remap: ReadonlyMap<number, number>): void;
}

export interface HeapStorage {
  readonly arena: ArenaState;
  readonly pool: UniformPool;
  readonly indexPool: IndexPool;
  /** Register a scene as a consumer (so compaction re-seats its refs). */
  register(consumer: HeapStorageConsumer): IDisposable;
  /**
   * Waste-triggered compaction of the shared arena. Relocates live regions,
   * re-seats the storage-level dedup pools, and notifies every registered
   * consumer to re-seat its scene-level refs. Returns the number of chunks
   * compacted. Must run with pending writes flushable (it flushes first).
   */
  compact(device: GPUDevice, wasteFloorBytes: number, force: boolean): number;
  /** Destroy the arena's GPU buffers. Only call once no scene references it. */
  dispose(): void;
}

export interface HeapStorageOptions {
  /** Per-arena-chunk size cap in bytes. See `BuildHeapSceneOptions.maxChunkBytes`. */
  readonly maxChunkBytes?: number;
  /** Pre-size chunks (bytes) — see `BuildHeapSceneOptions.initialArenaBytes`. */
  readonly initialArenaBytes?: number;
}

/** Create a standalone `HeapStorage`. Pass it to `buildHeapScene` via
 *  `opts.storage` to share one arena across multiple heaps. */
export function createHeapStorage(device: GPUDevice, opts: HeapStorageOptions = {}): HeapStorage {
  void device;
  // Initial capacities are hints; the buffers pow2-grow on demand.
  const arena = buildArenaState(
    device, Math.max(64 * 1024, opts.initialArenaBytes ?? 0), 16 * 1024, "heapStorage",
    GPUBufferUsage.STORAGE, opts.maxChunkBytes,
  );
  const pool = new UniformPool();
  const indexPool = new IndexPool();
  const consumers = new Set<HeapStorageConsumer>();
  let deferred = false;
  let disposed = false;
  const storage: HeapStorage = {
    arena, pool, indexPool,
    register(c: HeapStorageConsumer): IDisposable {
      consumers.add(c);
      return { dispose: () => { consumers.delete(c); } };
    },
    compact(dev: GPUDevice, floor: number, force: boolean): number {
      // (a compaction deferred past the store's end has nothing left to move)
      if (disposed) return 0;
      // Not while a frame is being recorded: a compaction moves data and
      // re-seats every scene's draw headers, but a scene whose pass is
      // recorded already uploads its re-seated headers only at its next
      // update. Its pass would read the old offsets, where an allocation
      // later in the same frame may write something else. It runs in the
      // next task instead, before any scene's next update (which flushes
      // what it re-seated) and draw.
      if (!force && heapFrameOpen()) {
        if (!deferred) {
          deferred = true;
          setTimeout(() => { deferred = false; storage.compact(dev, floor, false); }, 0);
        }
        return 0;
      }
      arena.attrs.flush(dev); // GPU buffer current for the copy
      const remaps = arena.attrs.compact(dev, floor, force);
      for (const { chunkIdx, remap } of remaps) {
        // Storage-level dedup pools first (uniform refs); then each scene
        // re-seats its drawHeaders / derive / partition / index `_indexStart`
        // (the index re-seat reads `indexPool.baseFor` at the OLD ref, so the
        // index pool is remapped LAST, after all consumers).
        pool.remapRefs(chunkIdx, remap);
        for (const c of consumers) c.applyRemap(chunkIdx, remap);
        indexPool.remapRefs(chunkIdx, remap);
      }
      return remaps.length;
    },
    dispose(): void { disposed = true; arena.attrs.destroy(); },
  };
  return storage;
}

export function buildHeapScene(
  device: GPUDevice,
  sig: import("../core/framebufferSignature.js").FramebufferSignature,
  initialDraws: readonly HeapDrawSpec[] | aset<HeapDrawSpec> | HeapDrawFeed,
  opts: BuildHeapSceneOptions = {},
): HeapScene {
  const atlasPool = opts.atlasPool;
  // Debug/app handle: memory-lean streaming callers pin atlas entries
  // per retained build (pinEntry/unpinEntry) — reachable without
  // plumbing through every layer.
  if (atlasPool !== undefined) {
    (globalThis as Record<string, unknown>).__wombatAtlasPool = atlasPool;
  }
  const colorAttachmentName = sig.colorNames[0];
  if (colorAttachmentName === undefined) {
    throw new Error("buildHeapScene: framebuffer signature has no color attachment");
  }
  const colorFormat = sig.colors.tryFind(colorAttachmentName)!;
  // All color targets, ordered by the signature's `colorNames`. Each
  // entry's format flows into the pipeline's `fragment.targets[i].format`.
  // The fragmentOutputLayout's `locations` map tells the WGSL emit which
  // output @location maps to which color attachment; this array is the
  // matching pipeline-side ordering.
  const colorTargets: { format: GPUTextureFormat }[] = [];
  for (const name of sig.colorNames) {
    const fmt = sig.colors.tryFind(name);
    if (fmt === undefined) {
      throw new Error(`buildHeapScene: signature missing format for color '${name}'`);
    }
    colorTargets.push({ format: fmt });
  }
  const depthFormat = sig.depthStencil?.format;

  // ─── Storage (arena + dedup pools) — private or shared ───────────
  // The chunked arena (uniform/attribute data + index buffer) and the
  // aval-keyed dedup pools live in a `HeapStorage`. Default: a private
  // store this scene owns. `opts.storage`: a shared store (the same
  // geometry/uniforms rendered by multiple heaps — e.g. shadow + color
  // pass — are deduped once). The local `arena`/`pool`/`indexPool`
  // bindings below keep every downstream reference unchanged.
  const ownsStorage = opts.storage === undefined;
  const storage = opts.storage ?? createHeapStorage(device, {
    ...(opts.maxChunkBytes !== undefined ? { maxChunkBytes: opts.maxChunkBytes } : {}),
    ...(opts.initialArenaBytes !== undefined ? { initialArenaBytes: opts.initialArenaBytes } : {}),
  });
  const arena = storage.arena;
  const pool = storage.pool;
  const indexPool = storage.indexPool;
  // This scene's listeners on the arena. A shared arena outlives the
  // scene, so dispose ends them; left behind, they keep the scene alive
  // and rebuild its destroyed buckets on every growth.
  const arenaSubs: IDisposable[] = [];

  // ─── Per-draw global bookkeeping (sparse, indexed by drawId) ──────
  const drawIdToBucket:    (Bucket | undefined)[] = [];
  const drawIdToLocalSlot: (number | undefined)[] = [];
  /** Per-draw slot index within its bucket. Phase 5c.2: each bucket
   *  holds multiple BucketSlots (one per realized modeKey); this map
   *  tells each removeDraw / record write which slot to touch. */
  const drawIdToSlotIdx:   (number | undefined)[] = [];
  /** Per-draw index aval — for `indexPool.release` on removeDraw. */
  const drawIdToIndexAval: (aval<Uint32Array> | undefined)[] = [];
  /**
   * Original spec retained per drawId so we can re-add the RO into a
   * new bucket when its PipelineState modeKey changes (reactive
   * cullmode flip, etc.). Cheap to retain — specs are mostly aval
   * references.
   */
  const drawIdToSpec:        (HeapDrawSpec | undefined)[] = [];
  /** The strip kind a draw was added as (it is in its bucket as the
   *  list of that strip); undefined for list/point draws. */
  const drawIdToStripKind:   (StripKind | undefined)[] = [];
  /** Per-draw ModeKeyTracker — recomputes the modeKey on demand. Does
   *  NOT install per-instance marking callbacks; subscriptions are
   *  scene-level (deduped by aval identity below). */
  const drawIdToModeTracker: (ModeKeyTracker | undefined)[] = [];
  /** drawIds whose PS marked since last update; drained by `update`. */
  const dirtyModeKeyDrawIds = new Set<number>();
  /**
   * Scene-level mode-aval subscription dedupe. One IDisposable per
   * unique leaf aval, plus a Set of dependent drawIds. When the aval
   * marks, all drawIds in the set become dirty in O(1) per RO instead
   * of installing N separate addMarkingCallbacks. The big win for the
   * shared-cullCval case (20k ROs subscribing to one cval → 1 callback
   * instead of 20k).
   */
  const modeAvalToDrawIds  = new Map<aval<unknown>, Set<number>>();
  const modeAvalCallbacks  = new Map<aval<unknown>, IDisposable>();

  // ─── HeapDrawSpec.active subscription ────────────────────────────────
  // Per-drawId state for the "skip without re-allocating" path. When a
  // tile (or any RO) flips visibility many times per second (e.g. an
  // LOD walker culling/uncrossing the frustum), pool churn would be
  // prohibitive. Instead we keep the RO in the bucket and flip its
  // drawTable record's `indexCount` field between the original count
  // (visible) and 0 (hidden). The scan kernel's prefix sum naturally
  // skips a record with 0 emit count, so this costs one drawTable
  // write + a re-scan dispatch — no arena/freelist activity.
  const drawIdToActiveAval = new Map<number, aval<boolean>>();
  const drawIdToOrigIndexCount = new Map<number, number>();
  const drawIdToActiveCallback = new Map<number, IDisposable>();
  const activeAvalToDrawIds = new Map<aval<boolean>, Set<number>>();
  const activeDirty = new Set<number>();

  function subscribeActive(av: aval<boolean>, drawId: number): void {
    if (av.isConstant) return; // fixed visibility — nothing will ever tick
    let set = activeAvalToDrawIds.get(av);
    if (set === undefined) {
      set = new Set<number>();
      activeAvalToDrawIds.set(av, set);
    }
    set.add(drawId);
    const cb = addMarkingCallback(av, () => { activeDirty.add(drawId); });
    drawIdToActiveCallback.set(drawId, cb);
  }

  function unsubscribeActive(drawId: number): void {
    const av = drawIdToActiveAval.get(drawId);
    if (av === undefined) return;
    const cb = drawIdToActiveCallback.get(drawId);
    cb?.dispose();
    drawIdToActiveCallback.delete(drawId);
    const set = activeAvalToDrawIds.get(av);
    if (set !== undefined) {
      set.delete(drawId);
      if (set.size === 0) activeAvalToDrawIds.delete(av);
    }
    drawIdToActiveAval.delete(drawId);
    drawIdToOrigIndexCount.delete(drawId);
    activeDirty.delete(drawId);
  }

  // ─── Inactive draws do not pull ───────────────────────────────────
  // A pool aval is repacked (read) only while some draw using it is
  // active. A marked aval whose draws are all inactive is set aside in
  // `deferredAlloc` instead of read: unread it stays outdated and marks
  // nothing more, so a hidden subtree's values cost nothing while they
  // change. The first draw using it that turns active re-queues it into
  // `allocDirty`, drained in the same update before anything is drawn.
  // `activeUses` counts, per pool aval, the uses by active draws (a draw
  // without an `active` gate is always active).
  const activeUses = new Map<aval<unknown>, number>();
  const deferredAlloc = new Set<aval<unknown>>();

  function countActiveUses(drawId: number, delta: 1 | -1): void {
    const bucket = drawIdToBucket[drawId];
    const localSlot = drawIdToLocalSlot[drawId];
    if (bucket === undefined || localSlot === undefined) return;
    const avals = bucket.localPerDrawAvals[localSlot];
    if (avals === undefined) return;
    for (const av of avals) {
      const n = (activeUses.get(av) ?? 0) + delta;
      if (n > 0) activeUses.set(av, n); else activeUses.delete(av);
      if (delta > 0 && n === 1 && deferredAlloc.delete(av)) { allocDirty.add(av); stats.requeuedAvals++; }
    }
  }

  /** A draw's activity changed (or it was added): its avals' uses follow. */
  function setDrawActive(drawId: number, active: boolean): void {
    const bucket = drawIdToBucket[drawId];
    const localSlot = drawIdToLocalSlot[drawId];
    if (bucket === undefined || localSlot === undefined) return;
    const was = bucket.localActive[localSlot];
    if (was === active) return;
    bucket.localActive[localSlot] = active;
    if (active) countActiveUses(drawId, 1);
    else if (was === true) countActiveUses(drawId, -1);
  }

  /** Update the drawTable record's effective indexCount in place
   *  (GPU-routed: masterShadow + partition re-dispatch; legacy:
   *  drawTableShadow + scan re-dispatch). Common helper used by the
   *  active-aval drain in `update()`. */
  function setEffectiveIndexCount(drawId: number, newIndexCount: number): void {
    const bucket = drawIdToBucket[drawId];
    if (bucket === undefined) return;
    if (bucket.gpuRouted) {
      const partition = bucket.partitionScene!;
      const recIdx = bucket.drawIdToRecord!.get(drawId);
      if (recIdx === undefined) return;
      const ru32 = partition.recordU32;
      const oldIndexCount = partition.masterShadow[recIdx * ru32 + 3]!;
      const instanceCount = partition.masterShadow[recIdx * ru32 + 4]!;
      partition.masterShadow[recIdx * ru32 + 3] = newIndexCount >>> 0;
      const delta = (newIndexCount - oldIndexCount) * instanceCount;
      bucket.partitionDirty = true;
      for (const s of bucket.slots) {
        s.totalEmitEstimate = Math.max(0, s.totalEmitEstimate + delta);
        s.scanDirty = true;
      }
    } else {
      const slotIdx = drawIdToSlotIdx[drawId];
      const slot = slotIdx !== undefined ? bucket.slots[slotIdx] : bucket.slots[0];
      if (slot === undefined) return;
      const localSlot = drawIdToLocalSlot[drawId];
      if (localSlot === undefined) return;
      const recIdx = slot.slotToRecord[localSlot];
      if (recIdx === undefined || recIdx < 0) return;
      const shadow = slot.drawTableShadow!;
      const oldIndexCount = shadow[recIdx * RECORD_U32 + 3]!;
      const instanceCount = shadow[recIdx * RECORD_U32 + 4]!;
      shadow[recIdx * RECORD_U32 + 3] = newIndexCount >>> 0;
      const byteOff = recIdx * RECORD_BYTES + 3 * 4;
      if (byteOff < slot.drawTableDirtyMin) slot.drawTableDirtyMin = byteOff;
      if (byteOff + 4 > slot.drawTableDirtyMax) slot.drawTableDirtyMax = byteOff + 4;
      const delta = (newIndexCount - oldIndexCount) * instanceCount;
      slot.totalEmitEstimate = Math.max(0, slot.totalEmitEstimate + delta);
      slot.scanDirty = true;
    }
  }

  // ─── HeapDrawSpec.instanceCount as an aval ────────────────────────
  // The geometry-morphing / collection-count path (epoch switches,
  // point add/remove): a count tick is ONE drawTable write (record
  // word 4) + emit re-estimate + re-scan — no add/remove churn, no
  // arena activity. Instance ATTRIBUTE payloads ride the sized-repack
  // path independently; per-instance UNIFORM arrays (packed per
  // count) are rejected with an adaptive count at addDraw.
  const drawIdToCountAval = new Map<number, aval<number>>();
  const drawIdToCountCallback = new Map<number, IDisposable>();
  const countDirty = new Set<number>();

  function subscribeCount(av: aval<number>, drawId: number): void {
    if (av.isConstant) return; // fixed count — nothing will ever tick
    drawIdToCountAval.set(drawId, av);
    drawIdToCountCallback.set(
      drawId,
      addMarkingCallback(av, () => { countDirty.add(drawId); }),
    );
  }

  function unsubscribeCount(drawId: number): void {
    const cb = drawIdToCountCallback.get(drawId);
    if (cb === undefined) return;
    cb.dispose();
    drawIdToCountCallback.delete(drawId);
    drawIdToCountAval.delete(drawId);
    countDirty.delete(drawId);
  }

  // ─── HeapDrawSpec.geometry: a count that changes ──────────────────
  const drawIdToGeometryCallback = new Map<number, IDisposable>();
  const drawIdToColumnIndexCallbacks = new Map<number, IDisposable[]>();
  const geometryDirty = new Set<number>();
  function subscribeGeometry(av: aval<unknown>, drawId: number): void {
    if (av.isConstant || drawIdToGeometryCallback.has(drawId)) return;
    drawIdToGeometryCallback.set(drawId, addMarkingCallback(av, () => { geometryDirty.add(drawId); }));
  }
  function unsubscribeGeometry(drawId: number): void {
    const cb = drawIdToGeometryCallback.get(drawId);
    if (cb !== undefined) {
      cb.dispose();
      drawIdToGeometryCallback.delete(drawId);
    }
    const rows = drawIdToColumnIndexCallbacks.get(drawId);
    if (rows !== undefined) {
      for (const r of rows) r.dispose();
      drawIdToColumnIndexCallbacks.delete(drawId);
    }
  }
  /** A draw whose uniform-column row is an aval: when it changes the draw
   *  is added again under its id (like a changed count), so its header
   *  points at the new row. */
  function subscribeColumnIndex(av: aval<number>, drawId: number): void {
    if (av.isConstant) return;
    let list = drawIdToColumnIndexCallbacks.get(drawId);
    if (list === undefined) { list = []; drawIdToColumnIndexCallbacks.set(drawId, list); }
    list.push(addMarkingCallback(av, () => { geometryDirty.add(drawId); }));
  }

  /** Update the drawTable record's instanceCount in place — the
   *  word-4 sibling of `setEffectiveIndexCount`. */
  function setEffectiveInstanceCount(drawId: number, newCount: number): void {
    const bucket = drawIdToBucket[drawId];
    if (bucket === undefined) return;
    if (bucket.gpuRouted) {
      const partition = bucket.partitionScene!;
      const recIdx = bucket.drawIdToRecord!.get(drawId);
      if (recIdx === undefined) return;
      const ru32 = partition.recordU32;
      const indexCount = partition.masterShadow[recIdx * ru32 + 3]!;
      const oldCount = partition.masterShadow[recIdx * ru32 + 4]!;
      partition.masterShadow[recIdx * ru32 + 4] = newCount >>> 0;
      const delta = indexCount * (newCount - oldCount);
      bucket.partitionDirty = true;
      for (const sl of bucket.slots) {
        sl.totalEmitEstimate = Math.max(0, sl.totalEmitEstimate + delta);
        sl.scanDirty = true;
      }
    } else {
      const slotIdx = drawIdToSlotIdx[drawId];
      const slot = slotIdx !== undefined ? bucket.slots[slotIdx] : bucket.slots[0];
      if (slot === undefined) return;
      const localSlot = drawIdToLocalSlot[drawId];
      if (localSlot === undefined) return;
      const recIdx = slot.slotToRecord[localSlot];
      if (recIdx === undefined || recIdx < 0) return;
      const shadow = slot.drawTableShadow!;
      const indexCount = shadow[recIdx * RECORD_U32 + 3]!;
      const oldCount = shadow[recIdx * RECORD_U32 + 4]!;
      shadow[recIdx * RECORD_U32 + 4] = newCount >>> 0;
      const byteOff = recIdx * RECORD_BYTES + 4 * 4;
      if (byteOff < slot.drawTableDirtyMin) slot.drawTableDirtyMin = byteOff;
      if (byteOff + 4 > slot.drawTableDirtyMax) slot.drawTableDirtyMax = byteOff + 4;
      const delta = indexCount * (newCount - oldCount);
      slot.totalEmitEstimate = Math.max(0, slot.totalEmitEstimate + delta);
      slot.scanDirty = true;
    }
    const localSlot = drawIdToLocalSlot[drawId];
    if (localSlot !== undefined) {
      const e = bucket.localEntries[localSlot];
      if (e !== undefined) e.instanceCount = newCount;
    }
  }

  function subscribeModeLeaf(av: aval<unknown>, drawId: number): void {
    // A CONSTANT leaf can never mark — subscribing would allocate a
    // MultiCallbackObject + callback Map + disposable + a draw-id Set
    // PER AVAL for nothing. At collection scale the per-row uniform
    // wrappers are overwhelmingly constants; this guard was worth
    // ~4-5 KB per row-pass (measured, WBOIT 2k).
    if (av.isConstant) return;
    let set = modeAvalToDrawIds.get(av);
    if (set === undefined) {
      set = new Set<number>();
      modeAvalToDrawIds.set(av, set);
      modeAvalCallbacks.set(av, addMarkingCallback(av, () => {
        for (const id of set!) dirtyModeKeyDrawIds.add(id);
      }));
    }
    set.add(drawId);
  }

  function unsubscribeModeLeaf(av: aval<unknown>, drawId: number): void {
    const set = modeAvalToDrawIds.get(av);
    if (set === undefined) return;
    set.delete(drawId);
    if (set.size === 0) {
      modeAvalToDrawIds.delete(av);
      const cb = modeAvalCallbacks.get(av);
      if (cb !== undefined) { cb.dispose(); modeAvalCallbacks.delete(av); }
    }
  }
  let nextDrawId = 0;

  /**
   * Unwrap an aval to its inner value, or pass through a plain value.
   * Boundary helper at scene-build time — no adaptive context to read
   * through, so a plain force is the right call.
   */
  function readPlain<T>(v: aval<T> | T): T {
    if (typeof v === "object" && v !== null && typeof (v as { force?: unknown }).force === "function") {
      return (v as aval<T>).force(/* allow-force */);
    }
    return v as T;
  }

  /**
   * Pick a pool placement (dataBytes/typeId/length/pack) for a
   * schema-driven DrawHeader field given the JS value. Drives both
   * fixed-size uniform reads (mat4, vec4, …) and variable-size
   * attribute arrays — the latter measured from the value itself.
   */
  function poolPlacementFor(
    f: { kind: DrawHeaderField["kind"]; uniformWgslType?: string | undefined; attributeWgslType?: string | undefined },
    value: unknown,
  ): { dataBytes: number; typeId: number; length: number; pack: (val: unknown, dst: Float32Array, off: number) => void } {
    if (f.kind === "uniform-ref") {
      const p = packerForWgslType(f.uniformWgslType ?? "");
      return { dataBytes: p.dataBytes, typeId: p.typeId, length: 1, pack: p.pack };
    }
    // Packed attribute encodings (oct32 unit vectors / C4b colors): one
    // u32 per element, decoded by the VS's typeId-selected arm. 3× smaller
    // in the arena AND host-side (the caller keeps the packed source).
    if (isHeapPackedAttribute(value)) {
      const pa = value;
      const wantType = pa.enc === "oct32" ? "vec3<f32>" : "vec4<f32>";
      if (f.attributeWgslType !== wantType) {
        throw new Error(
          `heapScene: ${pa.enc} attribute supplied for '${f.attributeWgslType}' field — ` +
          `oct32 requires vec3<f32>, c4b requires vec4<f32>`,
        );
      }
      return {
        dataBytes: pa.data.byteLength,
        typeId: pa.enc === "oct32" ? ENC_OCT32 : ENC_C4B,
        length: pa.data.length,
        pack: packPackedAttr,
      };
    }
    // attribute-ref: variable-size array; we copy verbatim into the
    // arena. The current encoding is V3F_TIGHT (3 f32s per element).
    const arr = value as Float32Array;
    const eltBytes =
      f.attributeWgslType === "vec3<f32>" ? 12 :
      f.attributeWgslType === "vec4<f32>" ? 12 /* v3 stored, v4 assembled in shader */ :
      f.attributeWgslType === "vec2<f32>" ? 8  :
      4;
    const length = arr.byteLength / eltBytes;
    return {
      dataBytes: arr.byteLength,
      typeId: ENC_V3F_TIGHT,
      length,
      pack: packF32Verbatim,
    };
  }

  /**
   * Pool placement for a `BufferView`-backed attribute. The pool key
   * is the BufferView's `aval<IBuffer>` (so `buffer`-identity drives
   * sharing). The packer reads the `IBuffer`'s host data — native
   * GPUBuffer-backed views are rejected (they belong on the legacy
   * fallback path; see `isHeapEligible`).
   *
   * Validates: `stride === elementType.byteSize` (tight) and
   * `offset === 0`. Both can be relaxed once the gather path
   * supports strided/sub-range copies.
   */
  function bufferViewPlacement(
    f: { attributeWgslType?: string },
    bv: BufferView,
  ): { dataBytes: number; typeId: number; length: number; pack: (val: unknown, dst: Float32Array, off: number) => void } {
    const srcEltBytes = bv.elementType.byteSize;
    const offset = bv.offset ?? 0;
    if (offset !== 0) {
      throw new Error(`heapScene: BufferView offset ${offset} > 0 not yet supported`);
    }

    // Packed encodings by ELEMENT TYPE (the BufferView analogue of the
    // oct32()/c4b() HeapDrawSpec markers): one u32 per element in the
    // arena, decoded by the VS typeId arm. Dedup stays aval-keyed like
    // any other BufferView attribute.
    const etName = bv.elementType.name;
    if (etName === "oct32" || etName === "c4b") {
      const want = etName === "oct32" ? "vec3<f32>" : "vec4<f32>";
      if (f.attributeWgslType !== want) {
        throw new Error(
          `heapScene: ${etName} BufferView requires a ${want} schema attribute (got ${f.attributeWgslType ?? "?"})`,
        );
      }
      const strideP = bv.stride ?? 4;
      const isBroadcastP = bv.singleValue !== undefined || strideP === 0;
      if (!isBroadcastP && strideP !== 4) {
        throw new Error(`heapScene: ${etName} BufferView stride ${strideP} not tight (4) and not a broadcast`);
      }
      const ibP = bv.buffer.force(/* allow-force */);
      if (ibP.kind !== "host") {
        throw new Error(`heapScene: ${etName} BufferView wraps a native GPUBuffer; not supported in heap path`);
      }
      const lengthP = isBroadcastP ? 1 : ibP.sizeBytes / 4;
      const dataBytesP = 4 * lengthP;
      return {
        dataBytes: dataBytesP,
        typeId: etName === "oct32" ? ENC_OCT32 : ENC_C4B,
        length: lengthP,
        // Tight case: the copy limit equals the source payload, so the
        // static packer (which derives it from the buffer) is exact.
        pack: isBroadcastP ? packHostPrefix(dataBytesP / 4) : packHostU32Bits,
      };
    }

    // In-arena element bytes: the storage layout the shader will read
    // from. vec4 is always 16 (read via `heapV4f[idx]`), vec3 is 12
    // (read as 3 f32s), vec2 is 8, scalar is 4. V3f source for a vec4
    // schema is expanded to V4f at upload with .w = 1.0 (Positions
    // convention) — the shader reads heapV4f[idx] either way.
    const outEltBytes =
      f.attributeWgslType === "vec3<f32>" ? 12 :
      f.attributeWgslType === "vec4<f32>" ? 16 :
      f.attributeWgslType === "vec2<f32>" ? 8  :
      4;
    const allowedSrc: number[] =
      f.attributeWgslType === "vec4<f32>"
        ? [12, 16]   // V3f-with-w=1 expansion OR genuine V4f source
        : [outEltBytes];
    if (!allowedSrc.includes(srcEltBytes)) {
      throw new Error(
        `heapScene: BufferView elementType byteSize ${srcEltBytes} doesn't match ` +
        `schema attribute ${f.attributeWgslType ?? "?"} (expected ${allowedSrc.join(" or ")})`,
      );
    }

    // Stride convention:
    //   stride == srcEltBytes (tight per-vertex)     → length = byteLength / srcEltBytes
    //   stride == 0 OR singleValue !== undefined     → broadcast, length = 1
    //   anything else (interleaved)                  → unsupported
    // The shader uses cyclic addressing (`vid % length`), so a
    // length-1 broadcast just maps every vertex to element 0.
    const stride = bv.stride ?? srcEltBytes;
    const isBroadcast = bv.singleValue !== undefined || stride === 0;
    if (!isBroadcast && stride !== srcEltBytes) {
      throw new Error(
        `heapScene: BufferView stride ${stride} not tight (${srcEltBytes}) and not a broadcast`,
      );
    }

    const ib = bv.buffer.force(/* allow-force */);
    if (ib.kind !== "host") {
      throw new Error(
        `heapScene: BufferView wraps a native GPUBuffer (kind=${ib.kind}); ` +
        `route this RO via the legacy path (see isHeapEligible).`,
      );
    }
    // Store source-as-is; the alloc header's stride field tells the VS
    // how many floats per element. No host-side expansion — the VS
    // decode for vec4 uses `select` to fill `.w = 1.0` when the source
    // is V3-tight.
    const length = isBroadcast ? 1 : ib.sizeBytes / srcEltBytes;
    const dataBytes = srcEltBytes * length;
    void outEltBytes; // (not used: storage matches source exactly)
    return {
      dataBytes,
      typeId: ENC_V3F_TIGHT,
      length,
      pack: isBroadcast ? packHostPrefix(dataBytes / 4) : packHostF32,
    };
  }

  /**
   * Pool placement for a per-instance uniform: the value is an array
   * (length = `instanceCount`) of WGSL-typed elements packed tightly.
   * The shader reads element `iidx` via `instanceLoadExpr`.
   */
  function perInstancePlacementFor(
    f: { uniformWgslType?: string },
    value: unknown,
    instanceCount: number,
  ): { dataBytes: number; typeId: number; length: number; pack: (val: unknown, dst: Float32Array, off: number) => void } {
    const elt = packerForWgslType(f.uniformWgslType ?? "");
    const dataBytes = elt.dataBytes * instanceCount;
    const stride = elt.dataBytes / 4;
    return {
      dataBytes,
      typeId: 0,
      length: instanceCount,
      pack: (val, dst, off) => {
        const arr = val as readonly unknown[];
        if (arr.length < instanceCount) {
          throw new Error(
            `heapScene: per-instance value has length ${arr.length} < instanceCount ${instanceCount}`,
          );
        }
        for (let i = 0; i < instanceCount; i++) elt.pack(arr[i], dst, off + i * stride);
      },
    };
  }

  // (`pool` / `indexPool` are owned by `storage`, bound above.)

  // ─── Adaptive routing: aval marks → repack the pool entry ─────────
  // With pool-managed per-draw uniforms, value changes don't touch
  // any DrawHeader (refs stay constant) — only the arena allocation's
  // data needs re-uploading. inputChanged(o) routes to allocDirty
  // when `o` is a known pool aval; the frame loop drains it.
  const allocDirty = new Set<aval<unknown>>();

  // Atlas texture-aval reactivity. When a `cval<ITexture>` driving an
  // atlas-routed RO swaps its inner ITexture, the heap path needs to
  // (a) release the old sub-rect, (b) acquire a new one, and
  // (c) rewrite the drawHeader fields of every RO referencing the aval.
  // Mirrors `allocDirty` shape but for atlas placements rather than
  // arena uniforms. Each aval can be referenced by multiple ROs (across
  // buckets) — `atlasAvalRefs` tracks all (bucket, localSlot) pairs so
  // one swap rewrites N drawHeaders in one drain.
  const atlasAvalDirty = new Set<aval<ITexture>>();
  interface AtlasAvalRef {
    readonly bucket: Bucket;
    readonly localSlot: number;
    readonly repack: (newTex: ITexture) => import("./textureAtlas/atlasPool.js").AtlasAcquisition | null;
    readonly sampler: ISampler;
    /** Which of the slot's textures this is (index into `localAtlasTextures[localSlot]`). */
    readonly k: number;
  }
  // Content-keyed (`HashTable`, not a JS `Map`) so distinct
  // `AVal.constant(tex)` wrappers sharing the same texture collapse to
  // one `(bucket, slot)` ref-list — matching `AtlasPool.entriesByAval`,
  // which is now content-keyed too. Reactive avals key by reference.
  const atlasAvalRefs = new HashTable<aval<ITexture>, AtlasAvalRef[]>();
  /**
   * Per-draw bucket dirty (rare in steady state — only fires when
   * something forces a header rewrite, e.g. a drawHeap GrowBuffer
   * resize remarks every live local slot). Value-only changes go
   * through `allocDirty` instead.
   */
  // (Bucket.dirty is on each bucket; this comment is a placeholder.)

  class HeapSceneObj extends AdaptiveObject {
    override inputChanged(_t: unknown, o: IAdaptiveObject): void {
      // Pool avals are stored as `aval<unknown>`; the IAdaptiveObject
      // identity matches.
      if (pool.hasAny(o as unknown as aval<unknown>)) {
        allocDirty.add(o as unknown as aval<unknown>);
        return;
      }
      // §7 derived-uniforms constituent (Trafo3d aval). Routed BEFORE
      // the atlas check because trafo avals never overlap with texture
      // avals — early-return is just to avoid the second Map lookup.
      if (derivedScene !== undefined && derivedScene.routeInputChanged(o)) {
        return;
      }
      const av = o as unknown as aval<ITexture>;
      if (atlasAvalRefs.has(av)) {
        atlasAvalDirty.add(av);
      }
    }
  }
  const sceneObj = new HeapSceneObj();

  // ─── §7 derived-uniforms (opt-in) ─────────────────────────────────
  // Constructed lazily after sceneObj so the SubscribeFn can reference
  // both. `derivedScene` is undefined when the option is off; nothing
  // else in this file should run when it is. On by default — pass
  // `enableDerivedUniforms: false` to opt out.
  const enableCompaction = opts.enableCompaction !== false;
  const enableDrawPlans = opts.enableDrawPlans !== false;
  const releaseConstantAttributes = opts.releaseConstantAttributes === true;
  const compactionWasteFloor = opts.compactionWasteFloorBytes ?? COMPACTION_WASTE_FLOOR_BYTES;
  /** WebGL2: the device draws compute passes; kernels that need atomics or workgroup memory have a gather form. */
  const gl = isGL(device);
  const enableDerivedUniforms = opts.enableDerivedUniforms !== false;
  const derivedScene: DerivedUniformsScene | undefined = enableDerivedUniforms
    ? new DerivedUniformsScene(device, {
        // Larger initial capacity reduces grow-during-first-frame churn.
        initialConstituentSlots: 4096,
      })
    : undefined;
  // §3: register each arena chunk's main-heap buffer with the
  // derived-uniforms scene; refresh the binding when chunks open or
  // a chunk's GrowBuffer reallocates.
  if (derivedScene !== undefined) {
    const wireChunk = (idx: number): void => {
      derivedScene.setMainHeapForChunk(idx, () => arena.attrs.chunk(idx).buffer);
    };
    for (let i = 0; i < arena.attrs.chunkCount; i++) wireChunk(i);
    arenaSubs.push(arena.attrs.onChunkAdded(wireChunk));
  }
  /** Per-RO §7 registration handles, keyed by global drawId.
   *  Drained on removeDraw to release slots + records. */

  // (Phase 5c.2: the per-RO routing decision is CPU-driven via
  // tracker.recompute(). The previous GpuDerivedModesScene dispatch +
  // mapAsync readback path is gone — its output was never consumed
  // after the rebucket-via-spec-patch approach was removed. If a
  // future rule's inputs only exist GPU-side, a partition-kernel-
  // driven scatter would put routing on the GPU; see Phase 5c.3.)

  /** The derived-uniform rule for a uniform binding on this RO, if any: an explicit
   *  `derivedUniform(...)` value in `spec.inputs`, or a standard trafo recipe by name
   *  (recipes apply only when their base-trafo leaves are actually bound on this RO —
   *  otherwise the field falls back to its `spec.inputs` value, if any).
   *  (A uniform binding is either a value — an aval/constant — or a rule.) */
  const ruleForUniform = (spec: HeapDrawSpec, name: string): DerivedRule | undefined => {
    if (derivedScene === undefined) return undefined;
    const v = spec.inputs[name];
    const explicit = isDerivedRule(v);
    // A uniform supplied straight from a uniform column is taken from the
    // column: a standard recipe for the same name (ModelTrafo is one — it
    // is normally produced on the GPU from the supplied transform) would
    // read the cell as an aval, once per draw, which is exactly what a
    // column is there to avoid.
    if (!explicit && isUniformColumnCell(v)) return undefined;
    const rule = explicit ? v : STANDARD_DERIVED_RULES.get(name);
    if (rule === undefined) return undefined;
    // Each input leaf must be a uniform bound on this RO (a value, not another rule): a
    // matrix-typed leaf resolves to a df32 constituent slot (it's expected to be an
    // aval<Trafo3d>); anything else reads the packed value from the drawHeader. If a leaf
    // isn't bound: for an explicit user rule that's a hard error; for a standard recipe it
    // just means "this RO doesn't supply the base trafos", so the field falls back to its
    // packed `spec.inputs` value (or errors later if there is none — same as without §7).
    for (const inp of inputsOf(rule.ir)) {
      // `Model` may be supplied by the GPU transform-propagation chain rather
      // than a ModelTrafo aval — treat it as bound when a modelChain is present
      // (registerRoDerivations points the §7 Model leaf at the chain output).
      if (inp.name === "Model" && spec.modelChain !== undefined) continue;
      const specName = STANDARD_TRAFO_LEAVES.get(inp.name) ?? inp.name;
      const lv = spec.inputs[specName];
      if (lv === undefined || isDerivedRule(lv)) {
        if (explicit) {
          throw new Error(`derivedUniform '${name}': leaf '${inp.name}' is not a uniform bound on this RO`);
        }
        return undefined; // standard recipe, base trafos not bound here — use the packed value
      }
    }
    return rule;
  };

  // ─── Atlas bindings ───────────────────────────────────────────────
  //
  // A bucket whose textures live in the atlas binds N consecutive
  // `texture_2d<f32>` slots per format (linear + srgb), plus a shared
  // atlas sampler. Each AtlasPage is its own independent GPUTexture;
  // unfilled slots get a 1×1 placeholder so the BGL is fully populated.
  // When a fresh page joins via `AtlasPool.onPageAdded`, we rebuild
  // affected bind groups (the new page's slot now points at a real
  // texture instead of the placeholder).
  //
  // Replaces both the failed `binding_array<texture_2d<f32>, N>` design
  // (needs experimental bindless) and the texture_2d_array fallback
  // (needs GPU-side copy on layer-count grow). N independent textures
  // + an N-way `switch pageRef` in the shader is core WebGPU 1.0 and
  // makes page-add a pure allocation.

  // Shared atlas sampler — shader does mip filtering manually, so
  // hardware mipmapFilter stays "nearest". Plan §2.
  const atlasSampler = device.createSampler({
    label: "heapScene/atlasSampler",
    magFilter: "linear", minFilter: "linear", mipmapFilter: "nearest",
  });

  // Placeholder textures (one per format) used for atlas binding slots
  // that don't yet point at an allocated AtlasPage. WebGPU rejects
  // bind-group entries with `undefined` resources, so every slot in
  // the N-wide ladder must hold a valid view at all times.
  // 4-byte placeholder storage buffer — binds user-storage slots on the
  // seed bind group built before the first addDraw delivers the real
  // buffers (rebuilt immediately after).
  let storagePlaceholder: GPUBuffer | undefined;
  function getStoragePlaceholder(): GPUBuffer {
    if (storagePlaceholder === undefined) {
      storagePlaceholder = device.createBuffer({
        label: "heapScene/storagePlaceholder", size: 4, usage: GPUBufferUsage.STORAGE,
      });
    }
    return storagePlaceholder;
  }

  let atlasPlaceholders: Map<AtlasPageFormat, GPUTextureView> | undefined;
  function getAtlasPlaceholder(format: AtlasPageFormat): GPUTextureView {
    if (atlasPlaceholders === undefined) {
      atlasPlaceholders = new Map();
    }
    const cached = atlasPlaceholders.get(format);
    if (cached !== undefined) return cached;
    const tex = device.createTexture({
      label: `heapScene/atlasPlaceholder/${format}`,
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format,
      textureBindingViewDimension: "2d-array",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const view = tex.createView({ dimension: "2d-array" });
    atlasPlaceholders.set(format, view);
    return view;
  }

  // Map a texture binding's WGSL type to the WebGPU view dimension the
  // BGL entry and the bound view must BOTH declare. Standalone textures
  // default to "2d"; a cube / array / 3d sampler needs its dimension so
  // the bound view matches the layout — and, for cube, so hardware
  // seamless cross-face filtering kicks in.
  function viewDimForTex(wgslType: string): GPUTextureViewDimension | undefined {
    switch (wgslType) {
      case "texture_cube":       return "cube";
      case "texture_cube_array": return "cube-array";
      case "texture_2d_array":   return "2d-array";
      case "texture_3d":         return "3d";
      case "texture_1d":         return "1d";
      default:                   return undefined; // 2d / depth_2d / multisampled_2d
    }
  }

  // ─── BGL + pipeline-layout cache (schema-driven) ──────────────────
  //
  // Bindings 0–3 are the four heap data views; 4..N are textures
  // (one per surviving schema entry); N+1..M are samplers. Different
  // (textureCount, samplerCount) pairs need different layouts; we
  // build them lazily and cache.
  interface BglEntry { bgl: GPUBindGroupLayout; pipelineLayout: GPUPipelineLayout }
  const bglCache = new Map<string, BglEntry>();
  function getBgl(layout: BucketLayout, withAtlasArrays: boolean): BglEntry {
    const key =
      `t${layout.textureBindings.map(t => t.wgslType).join(",")}` +
      `|s${layout.samplerBindings.map(s => s.wgslType).join(",")}` +
      `|sb${layout.storageBindings.map(b => `${b.binding}${b.access === "read_write" ? "w" : "r"}`).join(",")}` +
      `|a${withAtlasArrays ? 1 : 0}`;
    let e = bglCache.get(key);
    if (e !== undefined) return e;
    // Heap data buffers are read by both stages: FS uniform-via-varying
    // threading reads `heapF32` / `heapV4f` to decode uniforms inside
    // the fragment shader. Visibility = VERTEX | FRAGMENT for all four.
    const heapVis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: heapVis, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: heapVis, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: heapVis, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: heapVis, buffer: { type: "read-only-storage" } },
    ];
    entries.push(
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 6, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    );
    if (gl) entries.push({ binding: HEAP_PREFIX_BINDING, visibility: heapVis, buffer: { type: "read-only-storage" } });
    for (const t of layout.textureBindings) {
      const vd = viewDimForTex(t.wgslType);
      entries.push({
        binding: t.binding, visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: t.wgslType === "texture_depth_2d" ? "depth" : "float",
          ...(vd !== undefined ? { viewDimension: vd } : {}),
        },
      });
    }
    for (const s of layout.samplerBindings) {
      entries.push({
        binding: s.binding, visibility: GPUShaderStage.FRAGMENT,
        sampler: { type: s.wgslType === "sampler_comparison" ? "comparison" : "filtering" },
      });
    }
    for (const sb of layout.storageBindings) {
      // FRAGMENT only: WebGPU forbids writable storage in vertex stages,
      // and the OIT writers are fragment-side anyway.
      entries.push({
        binding: sb.binding, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: sb.access === "read_write" ? "storage" : "read-only-storage" },
      });
    }
    if (withAtlasArrays) {
      // 3 entries: linear array texture, srgb array texture, sampler.
      // Pages are layers — the shader indexes `pageRef` at runtime. Both
      // stages: a vertex stage may read a table off the atlas too.
      entries.push({
        binding: ATLAS_LINEAR_BINDING_BASE, visibility: heapVis,
        texture: { sampleType: "float", viewDimension: "2d-array" },
      });
      entries.push({
        binding: ATLAS_SRGB_BINDING_BASE, visibility: heapVis,
        texture: { sampleType: "float", viewDimension: "2d-array" },
      });
      entries.push({
        binding: ATLAS_SAMPLER_BINDING, visibility: heapVis,
        sampler: { type: "filtering" },
      });
    }
    const bgl = device.createBindGroupLayout({ label: `heapScene/bgl/${key}`, entries });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    e = { bgl, pipelineLayout };
    bglCache.set(key, e);
    return e;
  }

  // ─── Megacall compute (prefix-sum) pipelines ──────────────────────
  // Built once per scene (not per bucket — pipelines are identical;
  // only the bind-group differs). All three pipelines share one
  // bind-group layout with 5 bindings (drawTable, blockSums,
  // blockOffsets, indirect, params).
  let scanBgl: GPUBindGroupLayout | undefined;
  let scanPipeTile:   GPUComputePipeline | undefined;
  let scanPipeBlocks: GPUComputePipeline | undefined;
  let scanPipeAdd:   GPUComputePipeline | undefined;
  let scanPipeBuildTileIndex: GPUComputePipeline | undefined;
  const glScan: GatherScan | undefined = gl ? createGatherScan(device) : undefined;
  if (!gl) {
    scanBgl = device.createBindGroupLayout({
      label: "heapScene/scanBgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });
    const scanLayout = device.createPipelineLayout({ bindGroupLayouts: [scanBgl] });
    const scanModule = device.createShaderModule({ code: HEAP_SCAN_WGSL, label: "heapScene/scan" });
    scanPipeTile = device.createComputePipeline({
      label: "heapScene/scan/tile", layout: scanLayout,
      compute: { module: scanModule, entryPoint: "scanTile" },
    });
    scanPipeBlocks = device.createComputePipeline({
      label: "heapScene/scan/blocks", layout: scanLayout,
      compute: { module: scanModule, entryPoint: "scanBlocks" },
    });
    scanPipeAdd = device.createComputePipeline({
      label: "heapScene/scan/add", layout: scanLayout,
      compute: { module: scanModule, entryPoint: "addOffsets" },
    });
    scanPipeBuildTileIndex = device.createComputePipeline({
      label: "heapScene/scan/buildTileIndex", layout: scanLayout,
      compute: { module: scanModule, entryPoint: "buildTileIndex" },
    });
  }

  function buildScanBindGroup(bucket: Bucket, slotIdx = 0): GPUBindGroup | undefined {
    if (gl) return undefined; // the fragment kernels take their buffers per run
    if (scanBgl === undefined) throw new Error("heapScene: scan BGL missing");
    const s = bucket.slots[slotIdx]!;
    return device.createBindGroup({
      label: `heapScene/${bucket.label}/slot${slotIdx}/scanBg`,
      layout: scanBgl,
      entries: [
        { binding: 0, resource: { buffer: s.drawTableBuf!.buffer } },
        { binding: 1, resource: { buffer: s.blockSumsBuf!.buffer } },
        { binding: 2, resource: { buffer: s.blockOffsetsBuf!.buffer } },
        { binding: 3, resource: { buffer: s.indirectBuf! } },
        { binding: 4, resource: { buffer: s.paramsBuf! } },
        { binding: 5, resource: { buffer: s.firstDrawInTileBuf!.buffer } },
        // per-record visibility; a placeholder while the bucket does not cull
        { binding: 6, resource: { buffer: s.visibleBuf ?? noVisibility() } },
      ],
    });
  }

  // ─── Frustum culling ──────────────────────────────────────────────
  // Runs for every bucket that holds a draw with a bounding box, in front
  // of the scan, each frame: the view changes without anything else in
  // the bucket changing. See HEAP_CULL_WGSL.
  let noVisibilityBuf: GPUBuffer | undefined;
  function noVisibility(): GPUBuffer {
    return noVisibilityBuf ??= device.createBuffer({
      label: "heapScene/noVisibility", size: 4, usage: GPUBufferUsage.STORAGE,
    });
  }
  let cullBgl: GPUBindGroupLayout | undefined;
  let cullPipe: GPUComputePipeline | undefined;
  function ensureCullPipeline(): void {
    if (cullPipe !== undefined) return;
    const ro = { type: "read-only-storage" as const };
    cullBgl = device.createBindGroupLayout({
      label: "heapScene/cullBgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: ro },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: ro },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: ro },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      ],
    });
    cullPipe = device.createComputePipeline({
      label: "heapScene/cull",
      layout: device.createPipelineLayout({ bindGroupLayouts: [cullBgl] }),
      compute: { module: device.createShaderModule({ code: HEAP_CULL_WGSL, label: "heapScene/cull" }), entryPoint: "cull" },
    });
  }
  /** Whether this bucket's draws are culled this frame. */
  function bucketCulls(b: Bucket): boolean {
    // (a GPU-routed bucket's draw tables are rewritten by the partition
    // kernel each frame; culling those is not wired up)
    return b.cullCount > 0 && b.cull !== undefined && !b.gpuRouted;
  }
  /** Encode the culling pass of one slot (its `visibleBuf` is current afterwards). */
  function encodeCull(pass: GPUComputePassEncoder, b: Bucket, slotIdx: number): void {
    const slot = b.slots[slotIdx]!;
    const n = slot.recordCount;
    if (slot.visibleBuf === undefined || (slot.visibleCap ?? 0) < n) {
      slot.visibleBuf?.destroy();
      slot.visibleCap = Math.max(256, 2 ** Math.ceil(Math.log2(Math.max(1, n))));
      slot.visibleBuf = device.createBuffer({
        label: `heapScene/${b.label}/slot${slotIdx}/visible`,
        size: slot.visibleCap * 4, usage: GPUBufferUsage.STORAGE,
      });
      const sbg = buildScanBindGroup(b, slotIdx);
      if (sbg !== undefined) slot.scanBindGroup = sbg;
    }
    slot.cullParamsBuf ??= device.createBuffer({
      label: `heapScene/${b.label}/slot${slotIdx}/cullParams`, size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const c = b.cull!, NONE = 0xffffffff;
    device.queue.writeBuffer(slot.cullParamsBuf, 0, new Uint32Array([
      n, b.layout.strideU32, c.bounds, c.mats[0] ?? NONE, c.mats[1] ?? NONE, c.mats[2] ?? NONE, 0, 0,
    ]));
    // (rebuilt each time: the arena, the header heap and the draw table
    // can all have been reallocated since the last frame)
    const bg = device.createBindGroup({
      layout: cullBgl!,
      entries: [
        { binding: 0, resource: { buffer: slot.drawTableBuf!.buffer } },
        { binding: 1, resource: { buffer: b.drawHeap.buffer } },
        { binding: 2, resource: { buffer: arena.attrs.chunk(b.chunkIdx).buffer } },
        { binding: 3, resource: { buffer: slot.visibleBuf } },
        { binding: 4, resource: { buffer: slot.cullParamsBuf } },
      ],
    });
    pass.setPipeline(cullPipe!);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.max(1, Math.ceil(n / HEAP_CULL_WG_SIZE)));
  }

  // ─── Buckets ──────────────────────────────────────────────────────
  const buckets: Bucket[] = [];
  const bucketByKey = new Map<string, Bucket>();

  /**
   * Scene-level pipeline cache keyed on `(famId, modeKey)` — when an
   * RO mode-flip renames a bucket, the new pipeline is fetched from
   * this cache rather than re-created. Cache misses fall back to
   * `device.createRenderPipeline` and stash the result. Pre-warming
   * (when ROs are added with rules) extends this cache so the cache
   * always hits on subsequent flips. See Phase 5c.2.
   */
  const pipelineByModeKey = new Map<string, GPURenderPipeline>();

  /** Build a GPURenderPipeline from a descriptor + family + bucket
   *  layout. Cached by `(familyId, modeKey)`. */
  function getOrCreatePipeline(
    fam: ReturnType<typeof familyFor>,
    layout: BucketLayout,
    isAtlasBucket: boolean,
    desc: PipelineStateDescriptor,
  ): GPURenderPipeline {
    const modeKey = encodeModeKey(desc);
    const cacheKey = `f${fam.schema.id}|mk${modeKey.toString(16)}`;
    const cached = pipelineByModeKey.get(cacheKey);
    if (cached !== undefined) return cached;
    const { pipelineLayout } = getBgl(layout, isAtlasBucket);
    // Per-descriptor color targets: blend + write mask come from the RO's
    // PipelineState (`desc.attachments`, ordered by signature colorNames —
    // the same values the modeKey encodes). Using the bare scene-level
    // `colorTargets` here silently dropped blends/write-masks from every
    // heap pipeline: transparent heap leaves painted opaque, and the OIT
    // pick passes' write-mask-0 "Colors" leaked color onto the composite.
    // Locations the family's fragment shader actually writes — a
    // signature target the shader has NO output for must set
    // writeMask 0 (WebGPU: non-zero writeMask without a fragment
    // output is a validation error; e.g. a non-picking leaf in a
    // Colors+pickId pass writes only Colors).
    const writtenLocations = new Set<number>();
    for (const e of fam.schema.effects) {
      const sc = fam.schema.perEffectSchema.get(e)!;
      for (const fo of sc.fragmentOutputs) writtenLocations.add(fo.location);
    }
    const targets: GPUColorTargetState[] = colorTargets.map((t, i) => {
      if (!writtenLocations.has(i)) return { format: t.format, writeMask: 0 };
      const a = desc.attachments[i];
      if (a === undefined) return { format: t.format };
      return {
        format: t.format,
        writeMask: a.writeMask,
        ...(a.enabled
          ? { blend: {
                color: { operation: a.color.operation, srcFactor: a.color.srcFactor, dstFactor: a.color.dstFactor },
                alpha: { operation: a.alpha.operation, srcFactor: a.alpha.srcFactor, dstFactor: a.alpha.dstFactor },
              } }
          : {}),
      };
    });
    const pipeline = device.createRenderPipeline({
      label: `heapScene/cached/${cacheKey}`,
      layout: pipelineLayout,
      vertex:   { module: fam.vsModule, entryPoint: fam.vsEntryName, buffers: [] },
      fragment: { module: fam.fsModule, entryPoint: fam.fsEntryName, targets },
      // A depth clamp as the prepared path makes it (preparedRenderObject.ts): where the device has depth-clip-control;
      // without it a pipeline asking for unclippedDepth fails validation.
      primitive: {
        topology: desc.topology, cullMode: desc.cullMode, frontFace: desc.frontFace,
        ...(desc.depth?.clamp === true && device.features?.has("depth-clip-control") === true ? { unclippedDepth: true } : {}),
      },
      ...(depthFormat !== undefined && desc.depth !== undefined
        ? { depthStencil: {
              format: depthFormat, depthWriteEnabled: desc.depth.write, depthCompare: desc.depth.compare,
              // The rasterizer's depth bias, as the prepared path sets it (preparedRenderObject.ts).
              ...(desc.depth.bias !== undefined ? {
                depthBias: desc.depth.bias.constant, depthBiasSlopeScale: desc.depth.bias.slopeScale, depthBiasClamp: desc.depth.bias.clamp,
              } : {}),
            } }
        : depthFormat !== undefined
          ? { depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: "always" as GPUCompareFunction } }
          : {}),
    });
    pipelineByModeKey.set(cacheKey, pipeline);
    return pipeline;
  }

  // ─── Family state (§6 family-merge, slice 3c) ─────────────────────
  // Built lazily on the first addDraw batch from the union of all
  // effects in that batch. A NEW effect appearing later is registered
  // on the fly (ensureFamilyForSpec) — families are independent per
  // effect (merge disabled), so the scene can mix effects added over time.
  //
  // Bucket key collapses to (familyId, pipelineState): every effect
  // in the family shares one bucket per pipelineState. The family
  // VS/FS dispatches to per-effect helpers via `layoutId`.
  /**
   * Per-family compiled state. With merge enabled, every Effect in
   * `familyByEffect` points at the same `FamilyState`. With merge
   * disabled (`opts.disableFamilyMerge`), each Effect gets its own
   * single-member family + its own shader module + pipeline.
   */
  interface FamilyState {
    schema: ShaderFamilySchema;
    vsModule: GPUShaderModule;
    fsModule: GPUShaderModule;
    /** Actual @vertex entry-point name in `vsModule`. */
    vsEntryName: string;
    /** Actual @fragment entry-point name in `fsModule`. */
    fsEntryName: string;
    fieldsForEffect: Map<string, Set<string>>;
  }
  // Keyed by `effect.id` (content hash), NOT object identity. Two
  // Effect objects with identical content (e.g. produced by separate
  // calls to `effect(...)` or the pickChain composer) share one
  // FamilyState. This is the right correctness/perf knob: building a
  // family by content means an upstream caller that legitimately
  // produces different-but-identical Effect objects per leaf still
  // reuses one pipeline + one bucket.
  // The key is `effect.id` PLUS the effect's closure-hole values
  // (`effectHoleKey`): the id hashes the template only, and hole values
  // are baked into the emitted shader, so two effects of one template
  // with different captures (`constantColor(red)`, `constantColor(green)`)
  // are different programs and must not share a family.
  const effectKeys = new WeakMap<Effect, string>();
  const effectKey = (e: Effect): string => {
    let k = effectKeys.get(e);
    if (k === undefined) { k = e.id + effectHoleKey(e); effectKeys.set(e, k); }
    return k;
  };
  const familyByEffectId = new Map<string, FamilyState>();
  let familyBuilt = false;
  const enableFamilyMerge = opts.enableFamilyMerge === true;

  function compileFamilyFor(
    effects: readonly Effect[],
    perInstanceByEffect: ReadonlyMap<Effect, { attributes: Set<string>; uniforms: Set<string>; storage?: Set<string> }>,
  ): FamilyState {
    // Family-merge (multi-effect dispatch via layoutId switch) has been
    // disabled — it was a perf illusion. Every effect compiles to its
    // own standalone pipeline; the per-bucket WGSL comes from
    // `compileHeapEffectIR(effect, layout, opts, "standalone")` and is
    // used directly as the bucket's shader module (no wrapper, no
    // dispatch). The schema is still derived from the same
    // `buildShaderFamily` path so the runtime's drawHeader packer,
    // bind-group layout, etc. don't change shape — `__layoutId`
    // remains a u32 slot that's written as 0 per RO (harmless).
    //
    // `heapShaderFamily.compileShaderFamily` is kept around but
    // unused; the function and its tests stay disabled.
    if (effects.length !== 1) {
      throw new Error(
        "heapScene: multi-effect family-merge disabled (was a perf illusion). " +
        "Build one bucket per effect.",
      );
    }
    const effect = effects[0]!;
    const schema = buildShaderFamily(
      [effect], opts.fragmentOutputLayout, undefined,
      {
        atlasizeAllTextures: atlasPool !== undefined,
        perEffectPerInstance: perInstanceByEffect,
      },
    );
    const target = gl ? "glsl" as const : "wgsl" as const;
    const compileOpts: CompileOptions = opts.fragmentOutputLayout !== undefined
      ? { target, fragmentOutputLayout: opts.fragmentOutputLayout }
      : { target };
    const ir = compileHeapEffectIR(effect, schema.drawHeaderUnion, compileOpts, "standalone");
    // (the compile is shared by every device; the row width of this one's storage textures goes in here)
    const code = (src: string): string => gl ? withStorageWidth(src, storageWidthLog2Of(device)) : src;
    const vsModule = device.createShaderModule({ code: code(ir.vs), label: `heapScene/standalone/${schema.id}/vs` });
    const fsModule = device.createShaderModule({ code: code(ir.fs), label: `heapScene/standalone/${schema.id}/fs` });
    const fieldsForEffect = new Map<string, Set<string>>();
    const s = schema.perEffectSchema.get(effect)!;
    const fields = new Set<string>();
    for (const a of s.attributes) fields.add(a.name);
    for (const u of s.uniforms)   fields.add(u.name);
    for (const t of s.textures)   fields.add(t.name);
    for (const n of schema.drawHeaderUnion.heapStorageBuffers) fields.add(n);
    fieldsForEffect.set(effectKey(effect), fields);
    return {
      schema, vsModule, fsModule, fieldsForEffect,
      vsEntryName: ir.vsEntry,
      fsEntryName: ir.fsEntry,
    };
  }

  function buildFamilyFromSpecs(specs: readonly HeapDrawSpec[]): void {
    if (familyBuilt) return;
    if (specs.length === 0) {
      throw new Error("heapScene: cannot build shader family from an empty spec set");
    }
    // Deduplicate by Effect identity preserving order; derive per-effect
    // per-instance info from the spec's `instanceAttributes` map. The
    // IR substitution needs `perInstanceAttributes` set on the family
    // layout to address per-instance attribute reads via `instId`
    // instead of `vertex_index` — without this, instanced effects
    // produce broken geometry.
    // De-dupe by effect.id so two Effects with identical content but
    // distinct object identities collapse to one family + one bucket.
    const seenIds = new Set<string>();
    const unique: Effect[] = [];
    const perInstanceByEffectId = new Map<string, {
      attributes: Set<string>;
      uniforms: Set<string>;
      storage: Set<string>;
    }>();
    for (const spec of specs) {
      const e = spec.effect;
      const key = effectKey(e);
      let entry = perInstanceByEffectId.get(key);
      if (entry === undefined) {
        entry = { attributes: new Set<string>(), uniforms: new Set<string>(), storage: new Set<string>() };
        perInstanceByEffectId.set(key, entry);
      }
      if (spec.storageArrays !== undefined) for (const name of spec.storageArrays.keys()) entry.storage.add(name);
      if (spec.instanceAttributes !== undefined) {
        for (const name of Object.keys(spec.instanceAttributes)) entry.attributes.add(name);
      }
      if (!seenIds.has(key)) { seenIds.add(key); unique.push(e); }
    }
    // Family-merge disabled: always one bucket per effect.
    // `enableFamilyMerge` is ignored.
    void enableFamilyMerge;
    for (const e of unique) {
      const perI = perInstanceByEffectId.get(effectKey(e));
      const singleMap = new Map<Effect, { attributes: Set<string>; uniforms: Set<string>; storage?: Set<string> }>();
      if (perI !== undefined) singleMap.set(e, perI);
      familyByEffectId.set(effectKey(e), compileFamilyFor([e], singleMap));
    }
    familyBuilt = true;
  }

  function familyFor(effect: Effect): FamilyState {
    const f = familyByEffectId.get(effectKey(effect));
    if (f === undefined) {
      const known = [...familyByEffectId.keys()].join(",");
      throw new Error(
        `heapScene: family is frozen; effect ${effect.id} not in {${known}}; ` +
        `reactive family rebuild is v2`,
      );
    }
    return f;
  }

  function ensureFamilyKnowsEffect(effect: Effect): void {
    if (!familyBuilt) {
      throw new Error("heapScene: ensureFamilyKnowsEffect called before family build");
    }
    familyFor(effect); // throws if unknown
  }

  /**
   * Reactive family rebuild: register a new effect's family when it first
   * appears after the initial freeze. Family-merge is disabled, so every
   * Effect already gets its OWN independent single-member family (its own
   * shader modules + buckets); a late effect just needs its family compiled
   * and added — no rebuild of existing families. Idempotent.
   */
  function ensureFamilyForSpec(spec: HeapDrawSpec): void {
    if (!familyBuilt) { buildFamilyFromSpecs([spec]); return; }
    if (familyByEffectId.has(effectKey(spec.effect))) return;
    const entry = {
      attributes: new Set<string>(), uniforms: new Set<string>(),
      storage: new Set<string>(spec.storageArrays?.keys() ?? []),
    };
    if (spec.instanceAttributes !== undefined) {
      for (const name of Object.keys(spec.instanceAttributes)) entry.attributes.add(name);
    }
    const singleMap = new Map<Effect, { attributes: Set<string>; uniforms: Set<string>; storage?: Set<string> }>();
    singleMap.set(spec.effect, entry);
    familyByEffectId.set(effectKey(spec.effect), compileFamilyFor([spec.effect], singleMap));
  }

  // ─── id-of helpers ────────────────────────────────────────────────
  const idOf = (s: Effect): string => `effect#${s.id}`;
  const textureIds = new WeakMap<HeapTextureSet, string>();
  let texCounter = 0;
  const texIdOf = (t: HeapTextureSet | undefined): string => {
    if (t === undefined) return "tex#none";
    let id = textureIds.get(t);
    if (id === undefined) { id = `tex#${texCounter++}`; textureIds.set(t, id); }
    return id;
  };
  // PipelineState content key. Hashes by the identities of the inner
  // aval references rather than the wrapper object itself: callers
  // (notably `wombat.dom`'s `derivePipelineState`) construct a fresh
  // PipelineState object per leaf even when every contributing aval
  // is shared — without a content-aware key, every leaf gets its own
  // bucket and the heap path's drawIndirect coalescing collapses to
  // one record per bucket. With this key, two leaves that pulled the
  // same `state.mode` / `state.cullMode` / `state.depthTest` / … avals
  // bucket together.
  //
  // For CONSTANT avals (`isConstant === true`) we key by *value* — two
  // distinct `AVal.constant(0)` objects produced at different call
  // sites must collapse to the same bucket. Reactive avals fall back
  // to reference identity (the right semantic — value can tick).
  const avalIds = new WeakMap<object, number>();
  const valueIds = new Map<string, number>();
  let avalCounter = 0;
  const avalIdOf = (av: aval<unknown> | undefined): string => {
    if (av === undefined) return "_";
    // Reactive aval — key by reference. (`isConstant` is on the
    // public IAdaptive surface; guard via runtime check so off-spec
    // duck-types don't blow up.)
    const isConst = (av as { isConstant?: unknown }).isConstant === true;
    if (!isConst) {
      let id = avalIds.get(av);
      if (id === undefined) { id = avalCounter++; avalIds.set(av, id); }
      return `a${id}`;
    }
    // Constant: key by value. Force is safe (constant: no upstream
    // dep) and only runs once per distinct aval-object thanks to the
    // outer avalIds cache below.
    let id = avalIds.get(av);
    if (id !== undefined) return `c${id}`;
    // Constant avals ignore the token; use AdaptiveToken.top to satisfy
    // the type and traverse a no-op evaluation.
    const v = av.getValue(AdaptiveToken.top);
    // Value-typed (`equals` + `getHashCode`)? Try to intern by hash
    // bucket + equals so two distinct AVal.constant(M44d.identity)
    // collapse. Falls back to a per-value string key otherwise.
    let vKey: string;
    if (
      v !== null && typeof v === "object" &&
      typeof (v as { getHashCode?: unknown }).getHashCode === "function" &&
      typeof (v as { equals?: unknown }).equals === "function"
    ) {
      const hc = (v as { getHashCode(): number }).getHashCode() | 0;
      vKey = `hv:${hc}`;
    } else if (v === null || typeof v !== "object") {
      vKey = `pv:${typeof v}:${String(v)}`;
    } else {
      // Plain object — fall back to reference identity (matches the
      // memo runtime's behaviour for unhashable objects).
      let oid = avalIds.get(v as object);
      if (oid === undefined) { oid = avalCounter++; avalIds.set(v as object, oid); }
      vKey = `ov:${oid}`;
    }
    let vid = valueIds.get(vKey);
    if (vid === undefined) { vid = avalCounter++; valueIds.set(vKey, vid); }
    avalIds.set(av, vid);
    return `c${vid}`;
  };
  // (psIdOf removed in Phase 5b — replaced by snapshotDescriptor +
  // encodeModeKey at the findOrCreateBucket call site, which keys on
  // the VALUE of the pipeline state rather than aval identity. The
  // 20k-cvals-with-same-value pathology now collapses correctly.)

  /** Resolved (forced) snapshot of the user's PipelineState. */
  interface ResolvedPipelineState {
    readonly topology:  GPUPrimitiveTopology;
    readonly cullMode:  GPUCullMode;
    readonly frontFace: GPUFrontFace;
    readonly depth?: { readonly write: boolean; readonly compare: GPUCompareFunction };
  }
  function resolvePipelineState(ps: PipelineState | undefined): ResolvedPipelineState {
    if (ps === undefined) {
      return {
        topology: "triangle-list", cullMode: "back", frontFace: "ccw",
        depth: { write: true, compare: "less" },
      };
    }
    const r = ps.rasterizer;
    const out: ResolvedPipelineState = {
      topology:  r.topology.force(/* allow-force */),
      cullMode:  r.cullMode.force(/* allow-force */),
      frontFace: r.frontFace.force(/* allow-force */),
      ...(ps.depth !== undefined ? {
        depth: {
          write:   ps.depth.write.force(/* allow-force */),
          compare: ps.depth.compare.force(/* allow-force */),
        },
      } : {}),
    };
    return out;
  }

  // ─── Per-bucket bind-group construction ───────────────────────────
  // The bind-group LAYOUT (binding types) is shared across all
  // pipelines via noTexBgl/texBgl; the bind-group itself binds this
  // bucket's drawHeap (binding 1) + its globals UBO (binding 0) +
  // the global arena's heapF32 view (binding 2) + textures if any.
  function buildBucketBindGroup(bucket: Bucket, slotIdx = 0): GPUBindGroup {
    // heapU32 / heapF32 / heapV4f are different typed views of the
    // SAME global arena GPUBuffer (emscripten-style aliasing). The
    // WGSL prelude declares one binding per view; the shader picks
    // whichever matches its read.
    const attrsBuf = arena.attrs.chunk(bucket.chunkIdx).buffer;
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: attrsBuf } },                    // heapU32
      { binding: 1, resource: { buffer: bucket.drawHeap.buffer } },      // headersU32
      { binding: 2, resource: { buffer: attrsBuf } },                    // heapF32
      { binding: 3, resource: { buffer: attrsBuf } },                    // heapV4f
    ];
    {
      const s = bucket.slots[slotIdx]!;
      if (s.drawTableBuf === undefined) {
        throw new Error("heapScene: megacall bucket without drawTableBuf");
      }
      // Bind drawTable with size = recordCount * RECORD_BYTES so the VS
      // prelude's `arrayLength(&drawTable)/RECORD_U32` returns exactly
      // the live record count — keeps stale tail entries out of the
      // binary search. Minimum one zero-record to satisfy WebGPU non-
      // zero size constraint when the bucket is empty.
      const dtBytes = Math.max(RECORD_BYTES, s.recordCount * RECORD_BYTES);
      entries.push(
        { binding: 4, resource: { buffer: s.drawTableBuf.buffer, offset: 0, size: dtBytes } },
        // Index data lives in the attr arena now (the VS storage-decodes it);
        // bind the same buffer as the gather views.
        { binding: 5, resource: { buffer: attrsBuf } },
        { binding: 6, resource: { buffer: s.firstDrawInTileBuf!.buffer } },
      );
      if (gl) entries.push({ binding: HEAP_PREFIX_BINDING, resource: { buffer: s.prefixBuf!.buffer } });
      s.renderBoundRecordCount = s.recordCount;
    }
    // Schema-driven texture + sampler entries. v1 user surface still
    // accepts a single (texture, sampler) pair via HeapTextureSet —
    // we map it onto the schema's discovered names by position. If
    // the schema has more than one of either, the user must extend
    // the spec (a future, multi-binding API).
    const texLayout = bucket.layout.textureBindings;
    const smpLayout = bucket.layout.samplerBindings;
    if (texLayout.length > 0 || smpLayout.length > 0) {
      if (bucket.textures === undefined) {
        throw new Error(
          `heapScene: bucket needs ${texLayout.length} texture(s) + ${smpLayout.length} sampler(s) ` +
          `but spec.textures is undefined`,
        );
      }
      if (texLayout.length > 1 || smpLayout.length > 1) {
        throw new Error(
          `heapScene: only single texture/sampler per bucket supported in v1 ` +
          `(schema declares ${texLayout.length}/${smpLayout.length})`,
        );
      }
      const ts = bucket.textures;
      if (ts.kind === "standalone") {
        if (texLayout.length === 1) {
          if (ts.texture.kind !== "gpu") {
            throw new Error(
              "heapScene: standalone texture must be ITexture.kind === 'gpu' " +
              "(adapter is responsible for materialising host textures)",
            );
          }
          const vd = viewDimForTex(texLayout[0]!.wgslType);
          entries.push({
            binding: texLayout[0]!.binding,
            resource: ts.textureView ?? ts.texture.texture.createView(
              vd !== undefined ? { dimension: vd } : undefined),
          });
        }
        if (smpLayout.length === 1) {
          if (ts.sampler.kind !== "gpu") {
            throw new Error(
              "heapScene: standalone sampler must be ISampler.kind === 'gpu' " +
              "(adapter is responsible for materialising descriptor samplers)",
            );
          }
          entries.push({
            binding: smpLayout[0]!.binding,
            resource: ts.sampler.sampler,
          });
        }
      }
      // Atlas-variant: textureBindings/samplerBindings were stripped at
      // buildBucketLayout time (the schema's user-named texture entries
      // are served via the binding_array path instead). Nothing to push
      // here — the atlas slots come from the per-format page tracking
      // below.
    }
    for (const sb of bucket.layout.storageBindings) {
      const av = bucket.storageBuffers?.get(sb.name);
      if (av === undefined) {
        // Buffers arrive with the first addDraw; the seed slot built at
        // bucket creation is rebuilt right after they land. Bind a
        // 4-byte placeholder so the seed bind group validates.
        entries.push({ binding: sb.binding, resource: { buffer: getStoragePlaceholder() } });
        continue;
      }
      const ib = av.force(/* allow-force */);
      if (ib.kind !== "gpu") {
        throw new Error(
          `heapScene: user storage buffer '${sb.name}' must be a GPU-backed IBuffer`,
        );
      }
      entries.push({ binding: sb.binding, resource: { buffer: ib.buffer } });
    }
    if (bucket.isAtlasBucket) {
      if (atlasPool === undefined) {
        throw new Error(
          "heapScene: atlas-variant bucket needs `atlasPool` in BuildHeapSceneOptions",
        );
      }
      // One `texture_2d_array` per format family — pages are layers,
      // drawHeader's `pageRef` is the runtime layer index. A 1×1
      // single-layer placeholder binds before the first page exists.
      for (const format of ATLAS_PAGE_FORMATS) {
        const binding = format === "rgba8unorm-srgb"
          ? ATLAS_SRGB_BINDING_BASE : ATLAS_LINEAR_BINDING_BASE;
        const solo = bucket.soloPage !== undefined && bucket.soloPage.format === format ? bucket.soloPage.texture : undefined;
        const tex = solo ?? atlasPool.textureFor(format);
        entries.push({
          binding,
          resource: tex !== undefined
            ? tex.createView({ dimension: "2d-array" })
            : getAtlasPlaceholder(format),
        });
      }
      entries.push({ binding: ATLAS_SAMPLER_BINDING, resource: atlasSampler });
    }
    return device.createBindGroup({
      label: `heapScene/${bucket.label}/bg`,
      layout: getBgl(bucket.layout, bucket.isAtlasBucket).bgl,
      entries,
    });
  }

  // Atlas pages are owned by the AtlasPool; heapScene wires each
  // page's GPUTexture into a fixed slot in the BGL ladder via
  // `atlasPool.pagesFor(format)` when building bind groups. Buckets
  // carry strong refcount handles (`localAtlasReleases`) that drive
  // `pool.release` on removeDraw.

  /** Rebuild every slot's render bind group across every bucket.
   *  Used when a global resource (arena.attrs, arena.indices, atlas
   *  page set) reallocates and invalidates every bind group at once. */
  function rebuildAllBindGroups(filterAtlasOnly = false): void {
    for (const b of buckets) {
      if (filterAtlasOnly && !b.isAtlasBucket) continue;
      for (let i = 0; i < b.slots.length; i++) {
        b.slots[i]!.bindGroup = buildBucketBindGroup(b, i);
      }
    }
  }

  arenaSubs.push(arena.attrs.onAnyResize((resizedChunkIdx) => {
    // Only rebuild bind groups for buckets that bind THIS chunk —
    // a resize in chunk K doesn't affect a bucket reading chunk N≠K.
    for (const b of buckets) {
      if (b.chunkIdx !== resizedChunkIdx) continue;
      for (let i = 0; i < b.slots.length; i++) {
        b.slots[i]!.bindGroup = buildBucketBindGroup(b, i);
      }
      if (b.gpuRouted && b.partitionScene !== undefined) {
        b.partitionScene.rebindSlotDrawBufs(b.slots.map(s => s.drawTableBuf!.buffer));
      }
    }
    // §7: each chunk's main-heap getter is registered via
    // `derivedScene.setMainHeapForChunk` (at construction + on
    // onChunkAdded). The getter returns the chunk's current
    // GPUBuffer; the dispatcher's bind groups consult it per
    // dispatch, so no explicit rebind needed here.
  }));
  // Atlas placements lost with a layer the device could not allocate
  // (AtlasPool out of memory): their draws sample nothing until placed
  // again, which `update` retries every frame until there is room.
  let atlasLostPending = false;
  if (atlasPool !== undefined) {
    // a solo page the device refused: its draws are placed again, as lost layers are
    atlasPool.onSoloLost(() => {
      atlasLostPending = true;
      redoGpuWork();
      transact(() => markOutdated(sceneObj));
    });
  }
  if (atlasPool !== undefined) {
    for (const f of ATLAS_PAGE_FORMATS) {
      atlasPool.onPageAdded(f, () => rebuildAllBindGroups(true));
      // (the loss is reported asynchronously: mark the scene so a frame
      // runs and places them)
      atlasPool.onLayersLost(f, () => {
        atlasLostPending = true;
        redoGpuWork();
        transact(() => markOutdated(sceneObj));
      });
    }
  }

  /** The scene's GPU-side work encoded since the invalid array went into the
   *  bind groups was in command buffers the device rejected (the scans, the
   *  derived uniforms): run all of it again with the next frame. */
  let redoDerived = false;
  /** Uniform values in the arena changed since the mode partitions last ran. */
  let ruleInputsChanged = false;
  function redoGpuWork(): void {
    redoDerived = true;
    for (const b of buckets) {
      if (b.gpuRouted) b.partitionDirty = true;
      for (const slot of b.slots) slot.scanDirty = true;
    }
  }
  // A durable device (../durable) that was lost comes back with what the CPU wrote, but not with what the scene's
  // compute passes wrote: all of that is run again with the next frame.
  const offRestored = durableOf(device)?.onRestored(redoGpuWork);

  /** Places every live atlas draw whose placement was lost again; returns
   *  the header bytes rewritten. Draws that do not fit stay pending. */
  // Draws whose texture moved to another page kind or solo page (a texture
  // that grew past the shared pages' cap, or a solo page placed again):
  // their bucket key changed, so they are added again (`update`).
  const soloMoves = new Set<number>();
  const soloIdOf = (p: AtlasPage | undefined): number => p?.soloId ?? 0;
  /** Point a draw's atlas texture set at a new placement; a draw whose
   *  page kind changed is queued to move bucket. Returns true if it moves. */
  function retargetAtlas(bucket: Bucket, localSlot: number, ts: HeapTextureSet & { kind: "atlas" }, acq: { pageId: number; origin: V2f; size: V2f; numMips: number; page: AtlasPage; ref: number }): boolean {
    (ts as { pageId: number }).pageId = acq.pageId;
    (ts as { origin: V2f }).origin = acq.origin;
    (ts as { size: V2f }).size = acq.size;
    (ts as { numMips: number }).numMips = acq.numMips;
    (ts as { page: AtlasPage }).page = acq.page;
    (ts as { poolRef: number }).poolRef = acq.ref;
    if (soloIdOf(acq.page) === soloIdOf(bucket.soloPage)) return false;
    const drawId = bucket.localToDrawId[localSlot];
    const spec = drawId === undefined ? undefined : drawIdToSpec[drawId];
    if (drawId === undefined || spec === undefined) return false;
    // the spec carries the texture set the draw is added with again
    if (spec.textures !== ts && spec.textures?.kind === "atlas") retargetAtlasSet(spec.textures, acq);
    soloMoves.add(drawId);
    return true;
  }
  function retargetAtlasSet(ts: HeapTextureSet & { kind: "atlas" }, acq: { pageId: number; origin: V2f; size: V2f; numMips: number; page: AtlasPage; ref: number }): void {
    (ts as { pageId: number }).pageId = acq.pageId;
    (ts as { origin: V2f }).origin = acq.origin;
    (ts as { size: V2f }).size = acq.size;
    (ts as { numMips: number }).numMips = acq.numMips;
    (ts as { page: AtlasPage }).page = acq.page;
    (ts as { poolRef: number }).poolRef = acq.ref;
  }

  function replaceLostAtlasPlacements(): number {
    if (!atlasLostPending || atlasPool === undefined) return 0;
    let pending = false;
    let bytes = 0;
    for (const bucket of buckets) {
      if (!bucket.isAtlasBucket) continue;
      for (let localSlot = 0; localSlot < bucket.localAtlasTextures.length; localSlot++) {
        const list = bucket.localAtlasTextures[localSlot];
        if (list === undefined) continue;
        for (const bound of list) {
          const ts = bound.set;
          if (atlasPool.isLive(ts.poolRef)) continue;
          const sourceAval = ts.sourceAval as aval<ITexture> | undefined;
          if (sourceAval === undefined) continue;
          const w = ts.size.x, h = ts.size.y;
          const acq = atlasPool.acquire(ts.page.format, sourceAval, w, h, {
            wantsMips: ts.numMips > 1,
            ...(ts.gpuTexture !== undefined
              ? { source: { width: w, height: h, gpuTexture: ts.gpuTexture } }
              : ts.host !== undefined
                ? { source: { width: w, height: h, host: ts.host } }
                : {}),
          });
          if (acq === null) { pending = true; continue; }
          const retarget = (ts as unknown as { __retarget?: (ref: number) => void }).__retarget;
          if (retarget !== undefined) retarget(acq.ref);
          if (retargetAtlas(bucket, localSlot, ts, acq)) continue;
          packAtlasTextureFields(bucket, localSlot, ts, bound.binding);
          const byteOff = localSlot * bucket.layout.drawHeaderBytes;
          if (byteOff < bucket.headerDirtyMin) bucket.headerDirtyMin = byteOff;
          const end = byteOff + bucket.layout.drawHeaderBytes;
          if (end > bucket.headerDirtyMax) bucket.headerDirtyMax = end;
          bytes += bucket.layout.drawHeaderBytes;
        }
      }
    }
    atlasLostPending = pending;
    return bytes;
  }
  // ─── findOrCreateBucket ───────────────────────────────────────────
  // Slice 3c: the bucket key collapses to (familyId, pipelineState).
  // Every member effect in the family shares one bucket per
  // pipelineState; layoutId dispatch in the family VS/FS picks the
  // right per-effect helper at draw time. Atlas-binding shape follows
  // from `family.drawHeaderUnion.atlasTextureBindings.size > 0`.
  void texIdOf; // retained for future per-bucket diagnostics
  /**
   * Allocate a brand-new BucketSlot inside `bucket` covering
   * `descriptor` (modeKey = encode(descriptor)). Builds the per-slot
   * GPU resources: pipeline (via cache), drawTable + scan buffers +
   * indirect + paramsBuf, and the slot's render/scan bind groups
   * (the latter rebuilt on resize). The bucket's drawHeap +
   * texture bindings are shared across slots.
   */
  function createSlot(bucket: Bucket, descriptor: PipelineStateDescriptor): BucketSlot {
    const fam = familyForBucket.get(bucket)!;
    const pipeline = getOrCreatePipeline(fam, bucket.layout, bucket.isAtlasBucket, descriptor);
    const modeKey = encodeModeKey(descriptor);
    const slotIdx = bucket.slots.length;
    const slotLabel = `${bucket.label}/slot${slotIdx}`;

    const dtBuf = new GrowBuffer(
      device, `heapScene/${slotLabel}/drawTable`,
      GPUBufferUsage.STORAGE, 1024,
    );
    // WebGL2: the two hold the scan's sums of 64 and of 4096 records, and
    // `prefixBuf` its result (heapScene/scanGatherKernel.ts).
    const glSizes = gatherScanSizes(Math.ceil(dtBuf.capacity / RECORD_BYTES));
    const blockSumsBuf = new GrowBuffer(
      device, `heapScene/${slotLabel}/blockSums`,
      GPUBufferUsage.STORAGE,
      4 * (gl ? glSizes.sums64 : Math.max(1, Math.ceil((dtBuf.capacity / RECORD_BYTES) / SCAN_TILE_SIZE))),
    );
    const blockOffsetsBuf = new GrowBuffer(
      device, `heapScene/${slotLabel}/blockOffsets`,
      GPUBufferUsage.STORAGE,
      4 * (gl ? glSizes.sums4096 : Math.max(1, Math.ceil((dtBuf.capacity / RECORD_BYTES) / SCAN_TILE_SIZE))),
    );
    const prefixBuf = gl
      ? new GrowBuffer(device, `heapScene/${slotLabel}/prefix`, GPUBufferUsage.STORAGE, 4 * glSizes.prefix)
      : undefined;
    const firstDrawInTileBuf = new GrowBuffer(
      device, `heapScene/${slotLabel}/firstDrawInTile`,
      GPUBufferUsage.STORAGE, 128,
    );
    const indirectBuf = device.createBuffer({
      label: `heapScene/${slotLabel}/indirect`, size: 16,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(indirectBuf, 0, new Uint32Array([0, 1, 0, 0]));
    const paramsBuf = device.createBuffer({
      label: `heapScene/${slotLabel}/params`, size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const slot: BucketSlot = {
      pipeline, modeKey,
      cpuDescriptor: descriptor,
      drawTableDirtyMin: Infinity, drawTableDirtyMax: 0,
      recordCount: 0, slotToRecord: [], recordToSlot: [],
      totalEmitEstimate: 0, scanDirty: false,
      drawTableBuf: dtBuf,
      drawTableShadow: new Uint32Array(dtBuf.capacity / 4),
      blockSumsBuf, blockOffsetsBuf, firstDrawInTileBuf,
      indirectBuf, paramsBuf,
      ...(prefixBuf !== undefined ? { prefixBuf } : {}),
    };
    bucket.slots.push(slot);
    const thisSlotIdx = bucket.slots.length - 1;

    const ensureScanBuffers = (): void => {
      if (prefixBuf !== undefined) {
        const need = gatherScanSizes(Math.ceil(dtBuf.capacity / RECORD_BYTES));
        blockSumsBuf.ensureCapacity(need.sums64 * 4);
        blockOffsetsBuf.ensureCapacity(need.sums4096 * 4);
        prefixBuf.ensureCapacity(need.prefix * 4);
        return;
      }
      const needBlocks = Math.max(1, Math.ceil(slot.recordCount / SCAN_TILE_SIZE));
      blockSumsBuf.ensureCapacity(needBlocks * 4);
      blockOffsetsBuf.ensureCapacity(needBlocks * 4);
    };
    const rebuildScanBg = (): void => {
      const sbg = buildScanBindGroup(bucket, thisSlotIdx);
      if (sbg !== undefined) slot.scanBindGroup = sbg;
    };
    // (a grown prefix buffer holds nothing: the scan fills it again)
    prefixBuf?.onResize(() => { slot.bindGroup = buildBucketBindGroup(bucket, thisSlotIdx); slot.scanDirty = true; });
    dtBuf.onResize(() => {
      const grown = new Uint32Array(dtBuf.capacity / 4);
      grown.set(slot.drawTableShadow!);
      slot.drawTableShadow = grown;
      ensureScanBuffers();
      slot.bindGroup = buildBucketBindGroup(bucket, thisSlotIdx);
      rebuildScanBg();
      slot.drawTableDirtyMin = 0;
      slot.drawTableDirtyMax = slot.recordCount * RECORD_BYTES;
      // Phase 5c.3: partition's bind group references every slot's
      // drawTable. When ANY slot's GPUBuffer reallocates we rebind all.
      // (a slot the partition does not know yet: growSlots brings all of them)
      if (bucket.gpuRouted && bucket.partitionScene !== undefined && bucket.partitionScene.totalSlots === bucket.slots.length) {
        bucket.partitionScene.rebindSlotDrawBufs(bucket.slots.map(s => s.drawTableBuf!.buffer));
      }
    });
    blockSumsBuf.onResize(rebuildScanBg);
    blockOffsetsBuf.onResize(rebuildScanBg);
    firstDrawInTileBuf.onResize(() => {
      rebuildScanBg();
      slot.bindGroup = buildBucketBindGroup(bucket, thisSlotIdx);
    });
    rebuildScanBg();
    slot.bindGroup = buildBucketBindGroup(bucket, thisSlotIdx);

    return slot;
  }

  /** Side map from Bucket → family. Populated by findOrCreateBucket. */
  const familyForBucket = new WeakMap<Bucket, ReturnType<typeof familyFor>>();

  /** Canonical axis order — every part of the GPU routing path uses
   *  this ordering so the kernel's params layout, the per-slot mixed-
   *  radix mode key, and the declared-aval lookup stay in lockstep. */
  const AXIS_ORDER: ReadonlyArray<ModeAxis> = [
    "cull", "frontFace", "topology",
    "depthCompare", "depthWrite", "alphaToCoverage",
  ];

  function collectRules(modeRules: NonNullable<HeapDrawSpec["modeRules"]>): DerivedModeRule<ModeAxis>[] {
    const out: DerivedModeRule<ModeAxis>[] = [];
    for (const axis of AXIS_ORDER) {
      const r = (modeRules as Record<string, DerivedModeRule<ModeAxis> | undefined>)[axis];
      if (r !== undefined) out.push(r);
    }
    return out;
  }

  /** Apply a per-axis enum value to a `PipelineStateDescriptor` and
   *  return the patched copy. Used to materialise one descriptor per
   *  slot (= one per cartesian-product point across the rule domains). */
  function patchDescriptor(
    base: PipelineStateDescriptor,
    axis: ModeAxis,
    value: unknown,
  ): PipelineStateDescriptor {
    switch (axis) {
      case "cull":            return { ...base, cullMode:  value as CullMode };
      case "frontFace":       return { ...base, frontFace: value as FrontFace };
      case "topology": {
        const topology = value as Topology;
        return { ...base, topology, stripIndexFormat: stripFormatForTopology(topology) };
      }
      case "depthCompare":
        return base.depth !== undefined
          ? { ...base, depth: { ...base.depth, compare: value as GPUCompareFunction } }
          : base;
      case "depthWrite":
        return base.depth !== undefined
          ? { ...base, depth: { ...base.depth, write: value as boolean } }
          : base;
      case "alphaToCoverage": return { ...base, alphaToCoverage: value as boolean };
      case "blend": {
        // Blend is per-attachment; apply the resolved AttachmentBlend
        // to attachment 0 (the main color target). Multi-attachment
        // structured rules can extend this when needed.
        const blend = value as import("./pipelineCache/index.js").AttachmentBlend;
        const atts = base.attachments.slice();
        if (atts.length === 0) atts.push(blend);
        else atts[0] = blend;
        return { ...base, attachments: atts };
      }
      default: return base;
    }
  }

  function stripFormatForTopology(t: Topology): GPUIndexFormat | undefined {
    return t === "line-strip" || t === "triangle-strip" ? "uint32" : undefined;
  }

  /** Per-axis enum order. The rule body produces u32 indices into
   *  this array, and the heap renderer uses the same order to map
   *  resolved-set integers back to pipeline descriptor values. The
   *  ordering MUST match the bitfield encoder in pipelineCache. */
  const AXIS_ENUM_TABLE: { readonly [A in ModeAxis]: ReadonlyArray<unknown> } = {
    cull:            ["none", "front", "back"],
    frontFace:       ["ccw", "cw"],
    topology:        ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"],
    depthCompare:    ["never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"],
    depthWrite:      [false, true],
    alphaToCoverage: [false, true],
    // Blend has no canonical enum table — the rule's `resolve` /
    // `values` callback MUST be supplied so the heap renderer knows
    // how to map u32 outputs to AttachmentBlend objects.
    blend:           [],
  };

  /**
   * Map a resolved slot value (from `evaluateStructuralSet`) to the
   * axis-shape value used for descriptor patching.
   *
   *  - If the resolved value is a JS object: it's already the full
   *    axis value (e.g. an `AttachmentBlend` from a blend rule's
   *    object-literal return) — use it directly.
   *  - If it's a number: for enum axes, look up the canonical
   *    table; for structured axes without a table, pass through.
   */
  function resolveAxisValue<A extends ModeAxis>(
    rule: DerivedModeRule<A>,
    value: unknown,
  ): unknown {
    if (typeof value === "object" && value !== null) return value;
    if (typeof value === "number") {
      const table = AXIS_ENUM_TABLE[rule.axis];
      if (table.length > 0) {
        const v = table[value];
        if (v !== undefined) return v;
      }
      return value;
    }
    return value;
  }

  /**
   * Resolve an axis's `declared` value to a u32 index.
   *
   *  - omitted: `0` (the rule body either doesn't reference `declared`
   *    or wants the canonical zero of its axis as the default).
   *  - number: passed through directly (e.g. `declared: 2` for cull "back").
   *  - aval / string / boolean: looked up in the canonical enum table.
   */
  function resolveDeclaredU32<A extends ModeAxis>(rule: DerivedModeRule<A>, tok: AdaptiveToken): number {
    const d = rule.declared;
    if (d === undefined) return 0;
    const v = (typeof d === "object" && d !== null && "getValue" in (d as object))
      ? (d as aval<unknown>).getValue(tok)
      : d;
    if (typeof v === "number") return v >>> 0;
    const table = AXIS_ENUM_TABLE[rule.axis];
    if (table.length === 0) {
      throw new Error(
        `heapScene/gpuRouting: axis '${rule.axis}' has no canonical enum table; ` +
        `pass \`declared\` as a u32 index or omit it`,
      );
    }
    const i = table.indexOf(v);
    if (i < 0) {
      throw new Error(
        `heapScene/gpuRouting: declared value '${String(v)}' for axis '${rule.axis}' ` +
        `not in canonical enum table ${JSON.stringify(table)}`,
      );
    }
    return i;
  }

  /** Extract the rule body Stmt from a RuleExpr's Module. The plugin
   *  emits one `Entry` ValueDef whose body is the user's closure body
   *  (with the synthetic compute-stage scaffolding stripped). */
  function ruleBodyOf(rule: DerivedModeRule<ModeAxis>): Stmt {
    const tmpl = rule.expr.template as { values: ReadonlyArray<{ kind: string; entry?: { body: Stmt } }> };
    for (const v of tmpl.values) {
      if (v.kind === "Entry" && v.entry !== undefined) return v.entry.body;
    }
    throw new Error(
      `heapScene/gpuRouting: rule for axis '${rule.axis}' has no Entry in its template (id=${rule.expr.id})`,
    );
  }

  /**
   * Specialise a rule for the current declared u32 value:
   *   1. Bake `declared` as a Const in the rule body (so the kernel
   *      has no per-dispatch uniform — declared marks trigger a
   *      re-specialise + cached-kernel swap).
   *   2. Run `analyseOutputSet` to collect distinct return Exprs.
   *   3. `evaluateStructuralSet` folds each Expr to a JS value (a
   *      number for enum axes; a full object for structured axes
   *      like blend). Distinct values define the slot count.
   *   4. Build a stableStringify-keyed `exprToSlot` map.
   *   5. Rewrite the body so every ReturnValue emits a Const u32
   *      slot index.
   *   6. emitPartitionKernel produces the WGSL.
   */
  /** WeakMap-based stable identity for aval objects. Two `cval`s
   *  have different identity; the same cval observed twice has the
   *  same identity. Used in `ruleContentHash` so rules differing
   *  only in their `declared` aval are recognised as distinct. */
  const avalIdentityMap = new WeakMap<object, number>();
  let nextAvalIdentity = 0;
  function avalIdentity(av: object): number {
    let id = avalIdentityMap.get(av);
    if (id === undefined) {
      id = ++nextAvalIdentity;
      avalIdentityMap.set(av, id);
    }
    return id;
  }

  /** Content hash for rule identity within a bucket. Two rules
   *  hashing the same can share a `ruleId` and one body; rules
   *  hashing differently get distinct ids. */
  function ruleContentHash(rule: DerivedModeRule<ModeAxis>): string {
    const dec = rule.declared;
    let dKey: string;
    if (dec === undefined) {
      dKey = "u";
    } else if (typeof dec === "object" && dec !== null && "getValue" in (dec as object)) {
      dKey = `a${avalIdentity(dec as object)}`;
    } else {
      dKey = `v${String(dec)}`;
    }
    return `${rule.axis}|${rule.expr.id}|${dKey}`;
  }

  /** Read baseDescriptor's value for a given axis (the value used by
   *  combos that have no rule on that axis). */
  function axisValueOfDesc(desc: PipelineStateDescriptor, axis: ModeAxis): unknown {
    switch (axis) {
      case "cull":            return desc.cullMode;
      case "frontFace":       return desc.frontFace;
      case "topology":        return desc.topology;
      case "depthCompare":    return desc.depth?.compare;
      case "depthWrite":      return desc.depth?.write;
      case "alphaToCoverage": return desc.alphaToCoverage;
      case "blend":           return desc.attachments[0];
    }
  }

  /**
   * Specialise the WHOLE bucket — N-D cartesian over per-axis
   * unions:
   *   1. Per (axis, rule): bake declared as Const, analyse the body,
   *      `evaluateStructuralSet` to fold each return Expr to a JS
   *      value. Collect the per-axis union (dedup by stableStringify,
   *      sorted deterministically). If any combo lacks a rule on
   *      this axis, also include baseDesc's value for that axis.
   *   2. Active axes = axes with ≥1 registered rule, in AXIS_ORDER.
   *      Cardinalities Cₐ = |axisValues[a]|; totalSlots = ∏ Cₐ.
   *   3. Per axis-rule: rewrite the body so every `ReturnValue`
   *      emits a `Const u32` PER-AXIS index (into axisValues[axis]).
   *   4. Per combo: assemble a ComboCodegenSpec (per-axis source =
   *      rule or compile-time const index).
   *   5. Emit the kernel.
   *
   * Returns the cartesian slot descriptors + the kernel WGSL.
   */
  function specialiseBucket(
    bucket: Bucket,
  ): { slotDescs: ReadonlyArray<PipelineStateDescriptor>; kernelWGSL: string } {
    const Tu32 = { kind: "Int", signed: false, width: 32 } as const;
    const rulesByAxis = bucket.rulesByAxis!;
    const axisRuleOrder = bucket.axisRuleOrder!;
    const combosByKey = bucket.combosByKey!;
    const comboOrder  = bucket.comboOrder!;
    if (comboOrder.length === 0) {
      throw new Error("heapScene/gpuRouting: specialiseBucket called with no registered combos");
    }
    const base = bucket.baseDescriptor!;
    // An axis is "active" (gets cartesian-product cardinality) if it
    // has at least one rule, OR any combo overrides baseDesc with a
    // distinct fixed value. Both grow the per-axis value union.
    const baseAxisValues = new Map<ModeAxis, unknown>(AXIS_ORDER.map(a => [a, axisValueOfDesc(base, a)] as const));
    const activeAxes: ModeAxis[] = AXIS_ORDER.filter(a => {
      if ((rulesByAxis.get(a)?.size ?? 0) > 0) return true;
      const baseVal = baseAxisValues.get(a);
      const baseKey = stableStringify(baseVal);
      for (const k of comboOrder) {
        const c = combosByKey.get(k)!;
        const fixed = c.axisFixedValues.get(a);
        if (fixed !== undefined && stableStringify(fixed) !== baseKey) return true;
      }
      return false;
    });

    // Step 1: per-axis-rule analyse + collect per-axis union.
    interface PerRule {
      entry: AxisRuleEntry;
      bakedBody: Stmt;
      resolved: ReadonlyArray<unknown>;
      declaredU32: number;
    }
    const perAxisRules = new Map<ModeAxis, PerRule[]>();
    for (const axis of activeAxes) {
      const list: PerRule[] = [];
      for (const hash of axisRuleOrder.get(axis)!) {
        const entry = rulesByAxis.get(axis)!.get(hash)!;
        const declaredU32 = resolveDeclaredU32(entry.rule, AdaptiveToken.top);
        const declaredConst: Expr = {
          kind: "Const", type: Tu32 as never,
          value: { kind: "Int", value: declaredU32 >>> 0, signed: false } as never,
        } as Expr;
        const bakedBody = substituteReadInputInStmt(entry.body, "Uniform", "declared", declaredConst);
        const symbolic = analyseOutputSet(bakedBody);
        const env = new Map<string, number>([["declared", declaredU32]]);
        const { resolved, unresolvedCount } = evaluateStructuralSet(symbolic, env, new Map());
        let outputs = resolved.slice();
        if (outputs.length === 0 || unresolvedCount > 0) {
          const table = AXIS_ENUM_TABLE[entry.rule.axis];
          if (table.length > 0 && unresolvedCount > 0) {
            outputs = table.map((_, i) => i);
          } else if (outputs.length === 0) {
            throw new Error(
              `heapScene/gpuRouting: rule on axis '${entry.rule.axis}' could not be ` +
              `statically resolved AND the axis has no canonical enum table. ` +
              `Simplify the rule body so analyseOutputSet can fold each branch.`,
            );
          }
        }
        list.push({ entry, bakedBody, resolved: outputs, declaredU32 });
        entry.lastDeclaredU32 = declaredU32;
      }
      perAxisRules.set(axis, list);
    }

    // Per axis: union of resolved values across rules + each combo's
    // effective value when it has no rule on this axis. Combos that
    // declare an explicit `axisFixedValues[axis]` contribute that
    // value; combos without an entry default to baseDesc.value.
    interface AxisInfo {
      readonly axis: ModeAxis;
      readonly values: ReadonlyArray<unknown>;          // resolved axis values, sorted
      readonly keyToIdx: ReadonlyMap<string, number>;   // stableStringify(value) → idx
      readonly baseValue: unknown;                       // baseDesc's value for this axis
      readonly baseIdx: number;                          // index of baseValue in values
    }
    const axisInfos: AxisInfo[] = [];
    for (const axis of activeAxes) {
      const list = perAxisRules.get(axis) ?? [];
      const dummyRule = { axis } as DerivedModeRule<ModeAxis>;
      const byKey = new Map<string, unknown>();
      for (const p of list) {
        for (const v of p.resolved) {
          const av = resolveAxisValue(dummyRule, v);
          byKey.set(stableStringify(av), av);
        }
      }
      const baseValue = baseAxisValues.get(axis);
      // Include every combo's effective value for this axis (so
      // const-source idx lookups always succeed).
      for (const k of comboOrder) {
        const c = combosByKey.get(k)!;
        if (c.axisRules.has(axis)) continue;
        const effective = c.axisFixedValues.has(axis) ? c.axisFixedValues.get(axis) : baseValue;
        byKey.set(stableStringify(effective), effective);
      }
      const sortedKeys = [...byKey.keys()].sort();
      const values = sortedKeys.map(k => byKey.get(k)!);
      const keyToIdx = new Map(sortedKeys.map((k, i) => [k, i] as const));
      const baseIdx = keyToIdx.get(stableStringify(baseValue)) ?? 0;
      axisInfos.push({ axis, values, keyToIdx, baseValue, baseIdx });
    }

    // Step 2: cartesian shape.
    const cards = axisInfos.map(a => a.values.length);
    const totalSlots = cards.reduce((m, n) => m * n, 1);

    // Step 3: rewrite each axis-rule body to emit per-axis indices.
    const ruleSpecs: import("./derivedModes/kernelCodegen.js").RuleCodegenSpec[] = [];
    for (const info of axisInfos) {
      const list = perAxisRules.get(info.axis)!;
      const dummyRule = { axis: info.axis } as DerivedModeRule<ModeAxis>;
      for (const p of list) {
        const env = new Map<string, number>([["declared", p.declaredU32]]);
        const exprToAxisIdx = (e: Expr): number | undefined => {
          const v = evaluateStructural(e, env, new Map());
          if (v === undefined) return undefined;
          const av = resolveAxisValue(dummyRule, v);
          return info.keyToIdx.get(stableStringify(av));
        };
        const rewrittenBody = rewriteOutputsToSlotIndices(p.bakedBody, exprToAxisIdx);
        ruleSpecs.push({
          axis: info.axis,
          axisRuleId: p.entry.axisRuleId,
          body: rewrittenBody,
          intrinsics: new Map(),
          helpersWGSL: "",
          inputUniforms: ["ModelTrafo"],
        });
      }
    }

    // Step 4: per-combo axis sources. Rule axes → rule source.
    // Non-rule axes → const idx of (axisFixedValues.get(axis)
    // ?? baseValue) within the axis's sorted union.
    const comboSpecs: import("./derivedModes/kernelCodegen.js").ComboCodegenSpec[] = [];
    for (const comboKey of comboOrder) {
      const combo = combosByKey.get(comboKey)!;
      const axes = axisInfos.map(info => {
        const axisRuleId = combo.axisRules.get(info.axis);
        if (axisRuleId !== undefined) {
          return {
            axis: info.axis,
            cardinality: info.values.length,
            source: { kind: "rule" as const, axisRuleId },
          };
        }
        const effective = combo.axisFixedValues.has(info.axis)
          ? combo.axisFixedValues.get(info.axis)
          : info.baseValue;
        const idx = info.keyToIdx.get(stableStringify(effective)) ?? info.baseIdx;
        return {
          axis: info.axis,
          cardinality: info.values.length,
          source: { kind: "const" as const, idx },
        };
      });
      comboSpecs.push({ comboId: combo.comboId, axes });
    }

    // Step 5: enumerate cartesian → slot descriptors (mixed-radix
    // decode in the same axis order the kernel uses).
    const slotDescs: PipelineStateDescriptor[] = [];
    for (let slotIdx = 0; slotIdx < totalSlots; slotIdx++) {
      let desc = base;
      let rem = slotIdx;
      // Match kernel: strides[i] = ∏_{j>i} cards[j]. Decode:
      // idx[i] = (slotIdx / strides[i]) % cards[i].
      const strides: number[] = new Array(axisInfos.length).fill(1);
      for (let i = axisInfos.length - 2; i >= 0; i--) strides[i] = strides[i + 1]! * cards[i + 1]!;
      for (let i = 0; i < axisInfos.length; i++) {
        const info = axisInfos[i]!;
        const ai = Math.floor(rem / strides[i]!) % cards[i]!;
        rem -= ai * strides[i]!;
        desc = patchDescriptor(desc, info.axis, info.values[ai]);
      }
      slotDescs.push(desc);
    }

    const kernelWGSL = (gl ? emitPartitionGatherKernel : emitPartitionKernel)({
      rules: ruleSpecs,
      combos: comboSpecs,
      totalSlots,
      uniformOrder: bucket.uniformOrder ?? [],
      layoutSlots: Math.max(totalSlots, bucket.slots.length),
    });
    return { slotDescs, kernelWGSL };
  }

  /** Build pipeline + slot for each cartesian slot descriptor. */
  function ensureSlotsForResolved(
    bucket: Bucket,
    slotDescs: ReadonlyArray<PipelineStateDescriptor>,
  ): void {
    const fam = familyForBucket.get(bucket)!;
    for (let slotIdx = 0; slotIdx < slotDescs.length; slotIdx++) {
      const desc = slotDescs[slotIdx]!;
      const key = encodeModeKey(desc);
      if (slotIdx < bucket.slots.length) {
        const slot = bucket.slots[slotIdx]!;
        if (slot.modeKey !== key) {
          slot.pipeline = getOrCreatePipeline(fam, bucket.layout, bucket.isAtlasBucket, desc);
          slot.modeKey  = key;
        }
      } else {
        createSlot(bucket, desc);
        // A slot of a GPU-routed bucket holds every record of the bucket
        // (the partition fills it): size it like the ones that exist.
        const partition = bucket.partitionScene;
        const first = bucket.slots[0]!;
        const s = bucket.slots[bucket.slots.length - 1]!;
        if (partition !== undefined && s !== first && partition.numRecords > 0) {
          const numRecords = partition.numRecords;
          const recBytes = numRecords * RECORD_BYTES;
          const needBlocks = Math.max(1, Math.ceil(numRecords / SCAN_TILE_SIZE));
          s.drawTableBuf!.ensureCapacity(recBytes);
          s.drawTableBuf!.setUsed(Math.max(s.drawTableBuf!.usedBytes, recBytes));
          s.blockSumsBuf!.ensureCapacity(needBlocks * 4);
          s.blockOffsetsBuf!.ensureCapacity(needBlocks * 4);
          s.recordCount = numRecords;
          s.totalEmitEstimate = first.totalEmitEstimate;
          s.firstDrawInTileBuf!.ensureCapacity((Math.max(1, Math.ceil(s.totalEmitEstimate / TILE_K)) + 1) * 4);
          s.scanDirty = true;
        }
      }
    }
  }

  /** Register a combo (set of axis rules, ≤ one per axis) on a GPU-
   *  routed bucket (or promote the bucket on first call). Returns
   *  the bucket-unique `comboId` to bake into master-pool records. */
  function registerCombo(
    bucket: Bucket,
    axisRules: ReadonlyArray<DerivedModeRule<ModeAxis>>,
    baseDesc: PipelineStateDescriptor,
  ): number {
    // CPU→GPU promotion: capture pre-existing CPU-routed ROs so they
    // can be migrated into the master pool after the partition is up.
    // Each RO is tagged with its CPU descriptor (read off the slot's
    // `cpuDescriptor` snapshot); we synthesise a const-source combo
    // per distinct descriptor below, with `axisFixedValues` set on
    // any axis the descriptor differs from baseDescriptor on.
    interface CpuMigration {
      localSlot: number;
      drawId: number;
      firstIndex: number;
      indexCount: number;
      instanceCount: number;
      perDrawRefs: Int32Array;
      descriptor: PipelineStateDescriptor;
      /** Filled in below after synthetic combos are registered. */
      targetComboId: number;
    }
    let cpuMigration: CpuMigration[] | undefined;
    if (!bucket.gpuRouted && bucket.drawSlots.size > 0) {
      cpuMigration = [];
      for (const ls of bucket.drawSlots) {
        const e = bucket.localEntries[ls]!;
        const drawId = bucket.localToDrawId[ls]!;
        const slotIdx = drawIdToSlotIdx[drawId];
        const slot = slotIdx !== undefined ? bucket.slots[slotIdx] : undefined;
        const descriptor = slot?.cpuDescriptor;
        if (descriptor === undefined) {
          throw new Error(
            `heapScene/gpuRouting: pre-existing CPU RO (drawId=${drawId}, localSlot=${ls}) ` +
            `has no captured descriptor — bucket promotion cannot synthesise a migration combo.`,
          );
        }
        // Read EFFECTIVE indexCount from the CPU slot's drawTable shadow
        // — for an active=false draw this is 0, so the new GPU master
        // record must carry the 0, not the original entry.indexCount.
        // Otherwise the CPU→GPU bucket promotion silently resurrects
        // every hidden draw.
        const cpuRecIdx = slot !== undefined ? slot.slotToRecord[ls] : undefined;
        const effIc = (cpuRecIdx !== undefined && cpuRecIdx >= 0 && slot !== undefined)
          ? slot.drawTableShadow![cpuRecIdx * RECORD_U32 + 3]!
          : e.indexCount;
        const effInst = (cpuRecIdx !== undefined && cpuRecIdx >= 0 && slot !== undefined)
          ? slot.drawTableShadow![cpuRecIdx * RECORD_U32 + 4]!
          : e.instanceCount;
        cpuMigration.push({
          localSlot:     ls,
          drawId,
          firstIndex:    e.firstIndex,
          indexCount:    effIc,
          instanceCount: effInst,
          perDrawRefs:   bucket.localPerDrawRefs[ls]!,
          descriptor,
          targetComboId: 0,
        });
      }
    }
    if (!bucket.gpuRouted) {
      bucket.baseDescriptor = baseDesc;
      bucket.rulesByAxis    = new Map();
      bucket.axisRuleOrder  = new Map();
      bucket.uniformOrder   = [];
      bucket.uniformIdx     = new Map();
      bucket.combosByKey    = new Map();
      bucket.comboOrder     = [];
      bucket.drawIdToComboId = new Map();
      bucket.drawIdToRecord = new Map();
      bucket.recordToDrawId = [];
      // Synthesise one combo per distinct pre-existing CPU
      // descriptor. Each carries `axisFixedValues` on axes where the
      // descriptor differs from baseDescriptor; specialiseBucket
      // expands the per-axis union to include each variant value
      // and emits a const-source combo fn that routes to the right
      // cartesian slot.
      if (cpuMigration !== undefined) {
        const baseVals = new Map<ModeAxis, unknown>(AXIS_ORDER.map(a => [a, axisValueOfDesc(baseDesc, a)] as const));
        const synthByKey = new Map<string, number>();
        for (const m of cpuMigration) {
          const axisFixedValues = new Map<ModeAxis, unknown>();
          const keyParts: string[] = [];
          for (const a of AXIS_ORDER) {
            const v = axisValueOfDesc(m.descriptor, a);
            const baseKey = stableStringify(baseVals.get(a));
            const vKey = stableStringify(v);
            if (vKey !== baseKey) {
              axisFixedValues.set(a, v);
              keyParts.push(`${a}:_:fixed:${vKey}`);
            } else {
              keyParts.push(`${a}:_`);
            }
          }
          const comboKey = keyParts.join("|");
          let comboId = synthByKey.get(comboKey);
          if (comboId === undefined) {
            comboId = bucket.comboOrder.length;
            bucket.combosByKey.set(comboKey, {
              comboId, comboKey,
              axisRules:       new Map(),
              axisFixedValues,
            });
            bucket.comboOrder.push(comboKey);
            synthByKey.set(comboKey, comboId);
          }
          m.targetComboId = comboId;
        }
      }
    }
    // Per-axis: dedupe rule by content hash; assign axisRuleId.
    const perAxisRuleId = new Map<ModeAxis, number>();
    let respec = false;
    for (const rule of axisRules) {
      if (perAxisRuleId.has(rule.axis)) {
        throw new Error(
          `heapScene/gpuRouting: combo has two rules on the same axis '${rule.axis}'`,
        );
      }
      const hash = ruleContentHash(rule);
      let axisMap = bucket.rulesByAxis!.get(rule.axis);
      if (axisMap === undefined) {
        axisMap = new Map();
        bucket.rulesByAxis!.set(rule.axis, axisMap);
        bucket.axisRuleOrder!.set(rule.axis, []);
      }
      let entry = axisMap.get(hash);
      if (entry === undefined) {
        const order = bucket.axisRuleOrder!.get(rule.axis)!;
        const body = ruleBodyOf(rule);
        entry = {
          axis: rule.axis,
          axisRuleId: order.length,
          contentHash: hash,
          rule,
          body,
          lastDeclaredU32: undefined,
        };
        axisMap.set(hash, entry);
        order.push(hash);
        // Discover the arena uniforms this rule reads — append unseen
        // ones to the bucket-wide uniformOrder so master records
        // carry refs for them. `declared` is a CPU-baked Const, not
        // an arena uniform; skip it.
        for (const uName of collectUniformReadsInStmt(body)) {
          if (uName === "declared") continue;
          if (!bucket.uniformIdx!.has(uName)) {
            const idx = bucket.uniformOrder!.length;
            bucket.uniformOrder!.push(uName);
            bucket.uniformIdx!.set(uName, idx);
          }
        }
        respec = true;
      }
      perAxisRuleId.set(rule.axis, entry.axisRuleId);
    }
    // Combo key = canonical-axis-order list of (axis, contentHash).
    const comboKeyParts: string[] = [];
    for (const axis of AXIS_ORDER) {
      const axisRuleId = perAxisRuleId.get(axis);
      if (axisRuleId === undefined) {
        comboKeyParts.push(`${axis}:_`);
      } else {
        comboKeyParts.push(`${axis}:${bucket.axisRuleOrder!.get(axis)![axisRuleId]!}`);
      }
    }
    const comboKey = comboKeyParts.join("|");
    let combo = bucket.combosByKey!.get(comboKey);
    if (combo === undefined) {
      const comboId = bucket.comboOrder!.length;
      const axisRules = new Map<ModeAxis, number>();
      for (const [axis, id] of perAxisRuleId) axisRules.set(axis, id);
      combo = { comboId, comboKey, axisRules, axisFixedValues: new Map() };
      bucket.combosByKey!.set(comboKey, combo);
      bucket.comboOrder!.push(comboKey);
      respec = true;
    }
    // First time gpuRouted? Build the partition scene now.
    if (!bucket.gpuRouted) {
      const { slotDescs, kernelWGSL } = specialiseBucket(bucket);
      ensureSlotsForResolved(bucket, slotDescs);
      const partition = new GpuPartitionScene(device, `${bucket.label}/partition`, {
        totalSlots: slotDescs.length,
        slotDrawBufs: bucket.slots.map(s => s.drawTableBuf!.buffer),
        kernelWGSL,
        initialRecords: Math.max(16, (cpuMigration?.length ?? 0) + 16),
        numUniforms: bucket.uniformOrder!.length,
      });
      bucket.gpuRouted      = true;
      bucket.partitionScene = partition;
      bucket.partitionDirty = true;
      // Migrate any captured CPU records into the master pool, each
      // using the synthetic combo registered for its CPU descriptor.
      if (cpuMigration !== undefined) {
        let totalEmit = 0;
        for (const m of cpuMigration) {
          const uRefs = bucket.uniformOrder!.map(n => {
            const i = bucket.fieldIdx.get(n);
            const r = i === undefined ? -1 : m.perDrawRefs[i]!;
            return r < 0 ? 0 : r + (bucket.localRefDeltas[m.localSlot]?.[i!] ?? 0);
          });
          const recIdx = partition.appendRecord(
            m.localSlot, m.firstIndex, m.indexCount, m.instanceCount, m.targetComboId, uRefs,
          );
          bucket.drawIdToRecord!.set(m.drawId, recIdx);
          bucket.recordToDrawId![recIdx] = m.drawId;
          bucket.drawIdToComboId!.set(m.drawId, m.targetComboId);
          totalEmit += m.indexCount * m.instanceCount;
        }
        const numRecords = partition.numRecords;
        const recBytes = numRecords * RECORD_BYTES;
        const needBlocks = Math.max(1, Math.ceil(numRecords / SCAN_TILE_SIZE));
        for (const s of bucket.slots) {
          s.drawTableBuf!.ensureCapacity(recBytes);
          s.drawTableBuf!.setUsed(Math.max(s.drawTableBuf!.usedBytes, recBytes));
          s.blockSumsBuf!.ensureCapacity(needBlocks * 4);
          s.blockOffsetsBuf!.ensureCapacity(needBlocks * 4);
          s.recordCount = numRecords;
          s.totalEmitEstimate += totalEmit;
          const newNumTiles = Math.max(1, Math.ceil(s.totalEmitEstimate / TILE_K));
          s.firstDrawInTileBuf!.ensureCapacity((newNumTiles + 1) * 4);
          s.scanDirty = true;
        }
      }
    } else if (respec) {
      const { slotDescs, kernelWGSL } = specialiseBucket(bucket);
      ensureSlotsForResolved(bucket, slotDescs);
      const newCount = bucket.slots.length;
      const draws = bucket.slots.map(s => s.drawTableBuf!.buffer);
      if (newCount > bucket.partitionScene!.totalSlots) {
        bucket.partitionScene!.growSlots(newCount, draws);
      } else {
        bucket.partitionScene!.rebindSlotDrawBufs(draws);
      }
      // Bucket-wide uniformOrder may have grown (a new rule reads a
      // previously-unseen uniform). Widen master records before
      // rebuilding the kernel — the WGSL struct width changes too.
      if (bucket.uniformOrder!.length > bucket.partitionScene!.numUniforms) {
        bucket.partitionScene!.growUniforms(bucket.uniformOrder!.length);
      }
      bucket.partitionScene!.rebuildKernel(kernelWGSL);
      bucket.partitionDirty = true;
    }
    return combo.comboId;
  }

  /**
   * Per-frame partition dispatch. Detects per-rule `declared`
   * changes and re-specialises the whole bucket if any rule's
   * declared value differs from what was used at the last
   * dispatch (cheap — analysis runs on cached IR).
   */
  function dispatchPartition(bucket: Bucket, enc: GPUCommandEncoder, tok: AdaptiveToken): void {
    if (!bucket.gpuRouted || bucket.partitionScene === undefined) return;
    let needRespec = false;
    outer: for (const axisMap of bucket.rulesByAxis!.values()) {
      for (const entry of axisMap.values()) {
        const declaredU32 = resolveDeclaredU32(entry.rule, tok);
        if (declaredU32 !== entry.lastDeclaredU32) { needRespec = true; break outer; }
      }
    }
    if (needRespec) {
      const { slotDescs, kernelWGSL } = specialiseBucket(bucket);
      ensureSlotsForResolved(bucket, slotDescs);
      const newCount = bucket.slots.length;
      const draws = bucket.slots.map(s => s.drawTableBuf!.buffer);
      if (newCount > bucket.partitionScene.totalSlots) {
        bucket.partitionScene.growSlots(newCount, draws);
      } else {
        bucket.partitionScene.rebindSlotDrawBufs(draws);
      }
      bucket.partitionScene.rebuildKernel(kernelWGSL);
    }
    bucket.partitionScene.flush();
    bucket.partitionScene.dispatch(arena.attrs.chunk(bucket.chunkIdx).buffer, enc);
    for (let i = 0; i < bucket.slots.length; i++) {
      // (WebGL2: every slot holds every record, the others' with nothing to emit)
      if (!gl) {
        enc.copyBufferToBuffer(
          bucket.partitionScene.slotCountBufs[i]!, 0,
          bucket.slots[i]!.paramsBuf!, 0, 4,
        );
      }
      bucket.slots[i]!.scanDirty = true;
    }
    bucket.partitionDirty = false;
  }


  // Standalone (non-atlas) textures bind at the BUCKET level (a fixed
  // texture_2d + sampler in the bind group, shared by every RO in the
  // bucket). The atlas path threads per-RO texture placement through the
  // drawHeader, so its bucket key is texture-independent — but standalone
  // must fold the (texture, sampler) identity into the key so two ROs
  // sharing an effect but binding DIFFERENT standalone textures land in
  // separate buckets (each with its own bind group). Atlas / untextured
  // buckets get an empty suffix.
  const standaloneTexId = new WeakMap<object, number>();
  let standaloneTexCounter = 0;
  const saIdOf = (o: object): number => {
    let v = standaloneTexId.get(o);
    if (v === undefined) { v = ++standaloneTexCounter; standaloneTexId.set(o, v); }
    return v;
  };
  function standaloneTexKey(ts: HeapTextureSet | undefined): string {
    if (ts === undefined || ts.kind !== "standalone") return "";
    const t = ts.texture.kind === "gpu" ? saIdOf(ts.texture.texture) : 0;
    const s = ts.sampler.kind === "gpu" ? saIdOf(ts.sampler.sampler) : 0;
    return `/sa${t}_${s}`;
  }

  function findOrCreateBucket(
    effect: Effect,
    textures: HeapTextureSet | undefined,
    pipelineState: PipelineState | undefined,
    chunkIdx: number,
    /**
     * Optional precomputed descriptor. addDrawImpl passes this when
     * the spec carries `modeRules` so the bucket key reflects the
     * rule-evaluated value (not the raw PS aval values). When omitted
     * the descriptor is snapshotted from PS as before.
     */
    precomputedDescriptor?: PipelineStateDescriptor,
  ): Bucket {
    if (!familyBuilt) {
      throw new Error("heapScene: findOrCreateBucket called before family build");
    }
    const fam = familyFor(effect);
    // §3: bucket key includes `chunkIdx` — two ROs with the same
    // effect/family that landed in different arena chunks live in
    // separate buckets so each bucket can bind exactly one chunk's
    // GPUBuffers in its draw call. The shaders are unchanged
    // (refs are byte offsets within whichever chunk's buffer is
    // currently bound).
    const solo = textures?.kind === "atlas" ? textures.page.soloId : undefined;
    const bk = `family#${fam.schema.id}/c${chunkIdx}${standaloneTexKey(textures)}${solo !== undefined ? `/solo${solo}` : ""}`;
    const existing = bucketByKey.get(bk);
    if (existing !== undefined) return existing;

    const layout: BucketLayout = fam.schema.drawHeaderUnion;
    const isAtlasBucket = layout.atlasTextureBindings.size > 0;
    const drawHeapBuf = new GrowBuffer(
      device, `heapScene/${bk}/drawHeap`, GPUBufferUsage.STORAGE,
      Math.max(layout.drawHeaderBytes, 64),
    );
    const drawHeap = new DrawHeap(drawHeapBuf, layout.drawHeaderBytes);

    const fieldIdx = new Map<string, number>();
    layout.drawHeaderFields.forEach((f, i) => fieldIdx.set(f.name, i));
    const bucket: Bucket = {
      // Standalone texture set binds at bucket level (see standaloneTexKey);
      // atlas/untextured buckets leave this undefined (atlas threads texture
      // placement per-RO through the drawHeader instead).
      label: bk, textures: textures?.kind === "standalone" ? textures : undefined, layout, chunkIdx,
      storageBuffers: undefined, storageDirty: false, storageSubs: [],
      cull: cullFieldsOf(layout), cullCount: 0,
      slots: [],  // populated lazily by ensureSlot per modeKey
      bindGroup: null as unknown as GPUBindGroup,  // legacy field; slot.bindGroup is the real one
      drawHeap,
      drawHeaderStaging: new Float32Array(drawHeapBuf.capacity / 4),
      headerDirtyMin: Infinity, headerDirtyMax: 0,
      localPosRefs: [], localNorRefs: [],
      localEntries: [], localToDrawId: [],
      localPerDrawAvals: [], localPerDrawAvalFieldIdx: [], localPerDrawRawFieldIdx: [], fieldIdxLists: [], localPerDrawRefs: [], localRefDeltas: [], localLayoutIds: [], localActive: [], localDerived: [],
      fieldIdx,
      posFieldIdx: fieldIdx.get("Positions") ?? -1,
      norFieldIdx: fieldIdx.get("Normals") ?? -1,
      drawSlots: new Set<number>(), dirty: new Set<number>(),
      isAtlasBucket,
      ...(solo !== undefined && textures?.kind === "atlas" ? { soloPage: textures.page } : {}),
      localAtlasReleases: [],
      localAtlasTextures: [],
      localAtlasArrIdx: [],
      gpuRouted: false,
      partitionScene: undefined,
      drawIdToRecord: undefined,
      recordToDrawId: undefined,
      rulesByAxis: undefined,
      axisRuleOrder: undefined,
      uniformOrder: undefined,
      uniformIdx: undefined,
      combosByKey: undefined,
      comboOrder: undefined,
      drawIdToComboId: undefined,
      baseDescriptor: undefined,
      partitionDirty: false,
    };
    familyForBucket.set(bucket, fam);

    drawHeap.onResize(() => {
      bucket.drawHeaderStaging = new Float32Array(drawHeapBuf.capacity / 4);
      for (const s of bucket.drawSlots) bucket.dirty.add(s);
      // Rebuild every slot's render bind group (binding 1 = drawHeap
      // points at the new buffer).
      for (let i = 0; i < bucket.slots.length; i++) {
        bucket.slots[i]!.bindGroup = buildBucketBindGroup(bucket, i);
      }
    });

    // Ensure the bucket has a slot for the supplied descriptor — at
    // bucket-creation time we eagerly seed slot 0 from the caller's
    // descriptor so the first addDraw doesn't pay a slot-create cost.
    const seedDescriptor = precomputedDescriptor ?? snapshotDescriptor(pipelineState, sig);
    createSlot(bucket, seedDescriptor);

    buckets.push(bucket);
    bucketByKey.set(bk, bucket);
    return bucket;
  }

  /**
   * Return the existing BucketSlot for `descriptor` inside `bucket`,
   * or create one on miss. The mode-flip hot path calls this when an
   * RO's tracker.modeKey lands on a slot that doesn't exist yet.
   */
  function ensureSlot(bucket: Bucket, descriptor: PipelineStateDescriptor, modeKey?: bigint): BucketSlot {
    const wanted = modeKey ?? encodeModeKey(descriptor);
    for (const s of bucket.slots) {
      if (s.modeKey === wanted) return s;
    }
    return createSlot(bucket, descriptor);
  }
  /** Find an RO's slot by drawId; null if the drawId is dead. */
  function slotForDrawId(drawId: number): BucketSlot | null {
    const idx = drawIdToSlotIdx[drawId];
    const bucket = drawIdToBucket[drawId];
    if (idx === undefined || bucket === undefined) return null;
    return bucket.slots[idx] ?? null;
  }

  // ─── Per-bucket header writer (refs only, post step 3) ────────────
  // The DrawHeader is now a flat list of u32 refs into the arena —
  // values themselves live in arena allocations the pool manages.
  // This function packs the refs into the bucket's staging mirror;
  // callers writeBuffer the result to the GPU.
  function packBucketHeader(
    bucket: Bucket, localSlot: number,
    perDrawRefs: Int32Array,
    layoutId: number,
  ): void {
    const dst = bucket.drawHeaderStaging;
    const u32 = new Uint32Array(dst.buffer, dst.byteOffset, dst.length);
    const baseFloat = (localSlot * bucket.layout.drawHeaderBytes) / 4;
    const fields = bucket.layout.drawHeaderFields;
    const deltas = bucket.localRefDeltas[localSlot];
    for (let i = 0; i < fields.length; i++) {
      const f = fields[i]!;
      // texture-ref fields carry inline values (pageRef/formatBits as u32,
      // origin/size as vec2<f32>) and are filled by packAtlasTextureFields.
      if (f.kind === "texture-ref") continue;
      const fOff = baseFloat + f.byteOffset / 4;
      // §6 family-merge slice 3c: write the layoutId selector inline.
      // Field kind stays `uniform-ref` so the IR's load expression
      // (`headersU32[base + offset]`) reads it as a u32 directly,
      // exactly matching the inline integer we store here.
      if (f.name === "__layoutId") {
        u32[fOff] = layoutId >>> 0;
        continue;
      }
      const ref = perDrawRefs[i]!;
      // Family-merge: a slot's effect doesn't populate every field of
      // the union (−1); leave the unused slots zero — the layoutId
      // switch ensures they're never read by the wrong effect's helper.
      u32[fOff] = ref < 0 ? 0 : ref + (deltas !== undefined ? deltas[i]! : 0);
    }
  }

  // ─── Atlas drawHeader packing + page-set tracking ─────────────────
  //
  // Sampler-state extraction. Atlas-variant ROs serve their texture
  // through the binding_array path, so the user's per-draw ISampler
  // becomes "sampler state bits" packed into formatBits. The plan
  // calls this `force()`-ing the sampler — for `kind: "desc"` the
  // descriptor is right there; for `kind: "gpu"` we don't have one
  // and fall back to a sensible default (linear/linear/clamp/clamp/
  // nearest), matching the shared atlasSampler.
  function samplerStateBits(s: ISampler): number {
    let mag: GPUFilterMode = "linear";
    let min: GPUFilterMode = "linear";
    let mip: GPUMipmapFilterMode = "nearest";
    let aU: GPUAddressMode = "clamp-to-edge";
    let aV: GPUAddressMode = "clamp-to-edge";
    if (s.kind === "desc") {
      mag = s.descriptor.magFilter ?? mag;
      min = s.descriptor.minFilter ?? min;
      mip = s.descriptor.mipmapFilter ?? mip;
      aU = s.descriptor.addressModeU ?? aU;
      aV = s.descriptor.addressModeV ?? aV;
    }
    const addrCode = (m: GPUAddressMode): number =>
      m === "repeat" ? 1 : m === "mirror-repeat" ? 2 : 0;
    const filterCode = (m: GPUFilterMode): number => m === "linear" ? 1 : 0;
    return (
      (addrCode(aU)    & 0x3) << 4 |
      (addrCode(aV)    & 0x3) << 6 |
      (filterCode(mag) & 0x3) << 8 |
      (filterCode(min) & 0x3) << 10 |
      // mipmapFilter not separately encoded — atlas does software mip,
      // hardware mipmapFilter is fixed to "nearest" on atlasSampler.
      (mip === "linear" ? 1 : 0) << 12
    );
  }

  /** Write every atlas texture of a draw into its header. */
  function packAtlasTextures(bucket: Bucket, localSlot: number): void {
    const list = bucket.localAtlasTextures[localSlot];
    if (list === undefined) return;
    for (const bound of list) packAtlasTextureFields(bucket, localSlot, bound.set, bound.binding);
  }

  /**
   * Write one atlas placement into a draw's header: into the fields of the
   * texture binding `binding` of the effect, or (undefined) of every
   * texture binding.
   */
  function packAtlasTextureFields(
    bucket: Bucket, localSlot: number,
    textures: HeapTextureSet & { kind: "atlas" },
    binding?: string,
  ): void {
    const f32 = bucket.drawHeaderStaging;
    const u32 = new Uint32Array(f32.buffer, f32.byteOffset, f32.length);
    const baseBytes = localSlot * bucket.layout.drawHeaderBytes;
    const fmt: AtlasPageFormat = textures.page.format;
    const slotIdx = ensureAtlasPageSlot(bucket, fmt, textures.pageId, textures.page);
    const fmtIdx = atlasFormatIndex(fmt);
    // formatBits: bit 0 the format, bits 4..12 the sampler state (samplerStateBits), bits 16..19 the pyramid's level
    // count as the pool reserved it: up to 15 levels, past the 14 of a solo page's largest side (SOLO_MAX_DIM).
    const numMips = Math.max(1, Math.min(15, textures.numMips));
    const formatBits =
      (fmtIdx & 0x1) |
      samplerStateBits(textures.sampler) |
      ((numMips & 0xF) << 16);
    for (const f of bucket.layout.drawHeaderFields) {
      if (f.kind !== "texture-ref") continue;
      if (binding !== undefined && f.textureBindingName !== binding) continue;
      const off = baseBytes + f.byteOffset;
      const offU32 = off / 4;
      const offF32 = off / 4;
      switch (f.textureSub) {
        case "pageRef":     u32[offU32] = slotIdx >>> 0; break;
        case "formatBits":  u32[offU32] = formatBits >>> 0; break;
        case "origin":
          f32[offF32]     = textures.origin.x;
          f32[offF32 + 1] = textures.origin.y;
          break;
        case "size":
          f32[offF32]     = textures.size.x;
          f32[offF32 + 1] = textures.size.y;
          break;
      }
    }
  }

  // pageId IS the slot index in the format's BGL binding sequence.
  // No per-bucket slot mapping is needed — the shader's
  // `switch pageRef` ladder picks `atlasLinear<pageRef>` /
  // `atlasSrgb<pageRef>` directly. Kept as a function for callsite-
  // symmetry with the pre-pivot code.
  function ensureAtlasPageSlot(
    _bucket: Bucket, _format: AtlasPageFormat, pageId: number, _page: AtlasPage,
  ): number {
    return pageId;
  }

  // ─── Stats (declared early so addDraw/removeDraw can mutate it) ───
  const stats: HeapSceneStats = {
    groups: 0,
    slotCount: 0,
    totalDraws: 0,
    drawBytes: 0,
    geometryBytes: 0,
    compactions: 0,
    derivedPullMs:   0,
    derivedUploadMs: 0,
    derivedEncodeMs: 0,
    derivedRecords:  0,
    deferredAvals:   0,
    requeuedAvals:   0,
  };
  Object.defineProperty(stats, "groups", { get: () => buckets.length, configurable: true });
  Object.defineProperty(stats, "slotCount", {
    get: () => {
      let n = 0;
      for (const b of buckets) n += b.slots.length;
      return n;
    },
    configurable: true,
  });

  // ─── addDraw / removeDraw ─────────────────────────────────────────
  // Public addDraw wrapper. Establishes a sceneObj.evaluateAlways
  // scope so external callers (no batched outer eval) still register
  // sceneObj as an output of any aval the spec touches. Internal call
  // sites (drainAsetWith, batched initial-population) already run
  // inside a single outer evaluateAlways and invoke addDrawImpl
  // directly with their token — collapsing 1000× nested
  // evaluateAlways into 1× outer.
  // DEBUG counters.
  let __addDrawCalls = 0;
  let __removeDrawCalls = 0;
  (sceneObj as unknown as { __addDrawCalls: () => number }).__addDrawCalls = () => __addDrawCalls;
  (sceneObj as unknown as { __removeDrawCalls: () => number }).__removeDrawCalls = () => __removeDrawCalls;
  // A pipeline state none of whose values can change gives the same
  // descriptor and mode key for every draw that uses it. Those are worked
  // out once per state OBJECT and the tracker is shared by all its draws
  // (a scene graph hands the same state object to everything below the
  // node that set it). `null`: the state has a value that can change, so
  // each draw keeps a tracker of its own, as before.
  const staticStates = new WeakMap<PipelineState, ModeKeyTracker | null>();
  const staticTrackerOf = (ps: PipelineState | undefined): ModeKeyTracker | undefined => {
    if (ps === undefined) return undefined;
    let t = staticStates.get(ps);
    if (t === undefined) {
      const made = new ModeKeyTracker(ps, sig, NOOP, { skipSubscribe: true });
      let constant = true;
      made.forEachLeaf((av) => { if (!av.isConstant) constant = false; });
      t = constant ? made : null;
      staticStates.set(ps, t);
    }
    return t ?? undefined;
  };
  const isSharedTracker = (t: ModeKeyTracker): boolean => t.ps !== undefined && staticStates.get(t.ps) === t;

  /** `list` as one of the bucket's shared field-index lists (see
   *  `Bucket.fieldIdxLists`); a bucket with many distinct lists stops
   *  sharing new ones and keeps an exact-size copy per draw. */
  const sharedFieldIdxList = (bucket: Bucket, list: readonly number[]): readonly number[] => {
    const lists = bucket.fieldIdxLists;
    outer: for (let k = 0; k < lists.length; k++) {
      const l = lists[k]!;
      if (l.length !== list.length) continue;
      for (let i = 0; i < l.length; i++) if (l[i] !== list[i]) continue outer;
      return l;
    }
    const own = list.slice();
    if (lists.length < 16) lists.push(own);
    return own;
  };
  // Per-draw ref arrays are views into shared slabs: a typed array of its
  // own costs a separate backing store per draw (the allocation showed up
  // as the single most expensive line of an add).
  let refSlab = new Int32Array(1 << 15), refSlabUsed = 0;
  const allocRefs = (n: number, fill: number): Int32Array => {
    if (refSlabUsed + n > refSlab.length) { refSlab = new Int32Array(Math.max(1 << 15, n)); refSlabUsed = 0; }
    const out = refSlab.subarray(refSlabUsed, refSlabUsed + n);
    refSlabUsed += n;
    out.fill(fill);
    return out;
  };
  // ─── Draw plans ──────────────────────────────────────────────────
  // For specs that share a `shape` (see HeapDrawSpec.shape): where the
  // first of them went and the pool entries of what they share. A plan
  // owns nothing — every draw still counts its own uses of each entry —
  // and is checked each time it is used: an entry that was freed since
  // has a zero count, a ref that moved (compaction, a resized payload) is
  // read from the entry, and a plan that no longer fits is replaced by
  // the next draw that goes the full way.
  type PoolEntryRef = NonNullable<ReturnType<UniformPool["entry"]>>;
  interface DrawPlan {
    readonly bucket: Bucket;
    readonly slot: BucketSlot;
    readonly chunkIdx: number;
    readonly index: ReturnType<IndexPool["bindingOf"]>;
    /** Per header field: the entry of an input every draw of the shape shares (attributes,
     *  storage, bounds), or MAY share (a uniform: taken when the draw supplies the same aval). */
    readonly entries: (PoolEntryRef | undefined)[];
    readonly avals: (aval<unknown> | undefined)[];
    /** Fields whose entry every draw of the shape needs alive (the non-uniform ones). */
    readonly needed: number[];
    /** Uniform fields: what a draw may still have to allocate for itself. */
    readonly uniformFields: number[];
    readonly ownBytes: number;
  }
  const drawPlans = new WeakMap<object, DrawPlan>();
  let __plannedAdds = 0;
  (sceneObj as unknown as { __plannedAdds: () => number }).__plannedAdds = () => __plannedAdds;
  /** Whether a spec may be planned at all (also: a texture on a page of its own picks its bucket by that page). */
  const plannable = (spec: HeapDrawSpec): boolean =>
    enableDrawPlans && spec.shape !== undefined && spec.modeRules === undefined && spec.geometry === undefined
    && spec.instanceAttributes === undefined
    && !(spec.textures?.kind === "atlas" && spec.textures.page.soloId !== undefined)
    && !(spec.textureSets !== undefined && spec.textureSets.some((b) => b.set.page.soloId !== undefined));
  const planFor = (spec: HeapDrawSpec): DrawPlan | undefined => {
    if (!plannable(spec)) return undefined;
    const plan = drawPlans.get(spec.shape!);
    if (plan === undefined) return undefined;
    const bucket = plan.bucket;
    if (bucketByKey.get(bucket.label) !== bucket || bucket.gpuRouted) return undefined;
    for (const fi of plan.needed) if (plan.entries[fi]!.refcount <= 0) return undefined;
    if (plan.index !== undefined && plan.index.perAvalCount <= 0) return undefined;
    // what the draw allocates itself must fit on the plan's page ...
    if (arena.attrs.bumpHeadroom(plan.chunkIdx) < plan.ownBytes) return undefined;
    // ... and a column it reads must already be there (a column is large)
    const fields = bucket.layout.drawHeaderFields;
    for (const fi of plan.uniformFields) {
      const v = spec.inputs[fields[fi]!.name];
      if (isUniformColumnCell(v) && !pool.has(v.column.data as aval<unknown>, plan.chunkIdx)) return undefined;
    }
    return plan;
  };
  const NO_NAMES: ReadonlySet<string> = new Set<string>();
  const NO_RULES: ReturnType<typeof collectRules> = [];
  function addDraw(spec: HeapDrawSpec): number {
    let id = -1;
    sceneObj.evaluateAlways(AdaptiveToken.top, (tok) => {
      id = addDrawImpl(spec, tok);
    });
    return id;
  }
  function addDrawImpl(specIn: HeapDrawSpec, outerTok: AdaptiveToken, reuseDrawId?: number): number {
    __addDrawCalls++;
    // `reuseDrawId`: the strip re-add below keeps the draw's id, which
    // the caller (specToDrawId, addDraw's result) already holds.
    const drawId = reuseDrawId ?? nextDrawId++;
    // A changing count (spec.geometry): its current value, read with the
    // scene's token so a change marks the scene (and `geometryDirty`).
    let specCur = specIn;
    if (specIn.geometry !== undefined) {
      const g = specIn.geometry.getValue(outerTok);
      // Chained, not spread: row specs (heapAdapter) keep shared fields
      // like `effect` on their prototype, which a spread would drop.
      const own = (value: unknown): PropertyDescriptor => ({ value, enumerable: true });
      specCur = Object.create(specIn, specIn.indices !== undefined
        ? { indexCount: own(g.count), firstIndex: own(g.firstIndex) }
        : { vertexCount: own(g.count) }) as HeapDrawSpec;
      subscribeGeometry(specIn.geometry, drawId);
    }
    // A strip is drawn as the list of its primitives — a bucket is ONE
    // draw over all its records, which would join the strips of
    // different records (see heapScene/stripToList.ts). Everything
    // below sees the list spec; `drawIdToSpec` keeps the original.
    const stripKind = stripKindOfSpec(specCur);
    const spec = stripKind !== undefined ? stripSpecToList(specCur, stripKind) : specCur;
    drawIdToStripKind[drawId] = stripKind;
    // Family-merge (slice 3c): build the family lazily from this
    // single spec when no batched lazy-build occurred earlier (e.g.
    // direct addDraw at runtime). The aset / array initial-population
    // paths build from the full effect set up front.
    // Build the family lazily from this spec (first addDraw), or register a
    // newly-seen effect's family on the fly (reactive rebuild) — supports a
    // scene mixing multiple effects added over time (tiles + markers + …).
    ensureFamilyForSpec(spec);
    const perInstanceUniforms: ReadonlySet<string> = NO_NAMES;
    const perInstanceAttributes: ReadonlySet<string> = spec.instanceAttributes !== undefined
      ? new Set(Object.keys(spec.instanceAttributes))
      : NO_NAMES;

    // If the spec has modeRules, pre-snapshot the rule-evaluated
    // descriptor so the bucket key + pipeline reflect post-rule
    // values. Without this, two ROs with identical PS but different
    // rule outputs would collide on the same bucket.
    let precomputedDescriptor: PipelineStateDescriptor | undefined;
    if (spec.modeRules !== undefined) {
      const uAvals = new Map<string, aval<unknown>>();
      for (const [name, val] of Object.entries(spec.inputs)) {
        uAvals.set(name, asAval(val as aval<unknown> | unknown));
      }
      precomputedDescriptor = snapshotDescriptor(spec.pipelineState, sig, {
        modeRules:    spec.modeRules,
        uniformAvals: uAvals,
        token:        outerTok,
      });
    }
    // ─── Group-fit page placement (§3) ───────────────────────────────
    // A draw's whole group — uniforms + attributes + INDEX data (all one
    // arena now) — must land on ONE chunk/page (the draw binds one buffer).
    // Estimate the group's arena bytes (exact per-field via the same
    // placement helpers, ignoring dedup ⇒ an upper bound on the NEW bytes a
    // chunk must absorb), then place the group on a chunk with room — prefer
    // one already holding a shared input, else the newest, else open a fresh
    // page. This replaces the old cross-chunk spill → throw, so a scene can
    // grow past one buffer's cap (WebGPU's storage-buffer binding limit).
    const fam = familyFor(spec.effect);
    const effectFields = fam.fieldsForEffect.get(effectKey(spec.effect))!;
    const layout = fam.schema.drawHeaderUnion;
    const hasIndices = spec.indices !== undefined;
    const indicesAval = hasIndices ? (asAval(spec.indices!) as aval<Uint32Array>) : undefined;
    const indexArr = hasIndices ? (readPlain(spec.indices!) as Uint32Array) : undefined;
    const icAval =
      spec.instanceCount !== undefined && typeof spec.instanceCount === "object"
      && typeof (spec.instanceCount as { getValue?: unknown }).getValue === "function"
        ? (spec.instanceCount as aval<number>)
        : undefined;
    const instanceCount = spec.instanceCount !== undefined
      ? (readPlain(spec.instanceCount) as number) : 1;
    if (icAval !== undefined && perInstanceUniforms.size > 0) {
      // Per-instance UNIFORM arrays are packed `instanceCount` deep at
      // addDraw — a changing count would need a repack protocol those
      // packers don't have. Attribute-backed instancing (BufferViews /
      // raw arrays) is unaffected: the payload rides the sized-repack
      // path and the count merely selects a prefix.
      throw new Error(
        "heapScene: adaptive instanceCount is not supported together with per-instance UNIFORM values " +
        `(fields: ${[...perInstanceUniforms].join(", ")}) — use instance attributes instead`,
      );
    }

    // A plan of the draw's shape answers everything up to the uniforms.
    const plan = icAval === undefined ? planFor(spec) : undefined;
    if (plan !== undefined) __plannedAdds++;

    let estBytes = indexArr !== undefined ? ALIGN16(ALLOC_HEADER_PAD_TO + indexArr.byteLength) : 0;
    // Large allocations many draws share (a uniform column, a storage
    // array): they cost a page nothing when it already holds them, so
    // they are counted per candidate page instead of once up front.
    const shared: { av: aval<unknown>; bytes: number }[] = [];
    const addShared = (av: aval<unknown>, dataBytes: number): void => {
      if (!shared.some(e => e.av === av)) shared.push({ av, bytes: ALIGN16(ALLOC_HEADER_PAD_TO + dataBytes) });
    };
    // The derived rule of a field is asked for three times below (the
    // estimate, the acquire, the registration): looked up once per field.
    const headerFields = layout.drawHeaderFields;
    const ruleMemo: (DerivedRule | undefined | null)[] = new Array(headerFields.length).fill(null);
    const ruleOf = (fi: number, name: string): DerivedRule | undefined => {
      let r = ruleMemo[fi];
      if (r === null) { r = ruleForUniform(spec, name); ruleMemo[fi] = r; }
      return r;
    };
    for (let fi = 0; plan === undefined && fi < headerFields.length; fi++) {
      const f = headerFields[fi]!;
      if (f.kind === "bounds-ref") {
        if (spec.bounds !== undefined) estBytes += ALIGN16(ALLOC_HEADER_PAD_TO + BOUNDS_BYTES);
        continue;
      }
      if (f.kind === "texture-ref" || f.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(f.name) || !effectFields.has(f.name)) continue;
      if (ruleOf(fi, f.name) !== undefined) {
        estBytes += ALIGN16(ALLOC_HEADER_PAD_TO + PACKER_MAT4.dataBytes); // §7 derived dummy mat4
        continue;
      }
      if (f.kind === "storage-ref") {
        const sav = spec.storageArrays?.get(f.name);
        if (sav !== undefined) addShared(sav as aval<unknown>, storagePlacement(sav.getValue(outerTok)).dataBytes);
        continue; // (a missing one throws in the acquire loop)
      }
      if (f.kind === "uniform-ref") {
        const cell = spec.inputs[f.name];
        if (isUniformColumnCell(cell)) {
          addShared(cell.column.data as aval<unknown>, columnPlacement(cell.column.data.getValue(outerTok)).dataBytes);
          continue;
        }
      }
      const perInstUniform = f.kind === "uniform-ref" && perInstanceUniforms.has(f.name);
      const perInstAttr = f.kind === "attribute-ref" && perInstanceAttributes.has(f.name);
      const provided = perInstAttr ? spec.instanceAttributes![f.name] : spec.inputs[f.name];
      if (provided === undefined) continue; // the acquire loop throws with a precise message
      let dataBytes: number;
      if (f.kind === "attribute-ref" && !perInstUniform && isBufferView(provided)) {
        dataBytes = bufferViewPlacement(f, provided).dataBytes;
      } else {
        const value = asAval(provided as aval<unknown> | unknown).getValue(outerTok);
        dataBytes = (perInstUniform
          ? perInstancePlacementFor(f, value, instanceCount)
          : poolPlacementFor(f, value)).dataBytes;
      }
      estBytes += ALIGN16(ALLOC_HEADER_PAD_TO + dataBytes);
    }

    let chunkIdx: number;
    if (plan !== undefined) chunkIdx = plan.chunkIdx;
    else {
      let preferred: number | undefined;
      for (const key in spec.inputs) {
        const val = spec.inputs[key];
        const av = (typeof val === "object" && val !== null && "getValue" in (val as object))
          ? (val as aval<unknown>) : undefined;
        if (av !== undefined) {
          const where = pool.firstChunkContaining(av);
          if (where !== undefined) { preferred = where; break; }
        }
      }
      // ... or a shared allocation (a uniform column, a bone table)
      if (preferred === undefined) {
        for (const e of shared) {
          const where = pool.firstChunkContaining(e.av);
          if (where !== undefined) { preferred = where; break; }
        }
      }
      const fits = (c: number): boolean => {
        let need = estBytes;
        for (const e of shared) if (!pool.has(e.av, c)) need += e.bytes;
        return arena.attrs.bumpHeadroom(c) >= need;
      };
      const newest = arena.attrs.chunkCount - 1;
      chunkIdx =
        preferred !== undefined && fits(preferred) ? preferred
          : fits(newest) ? newest
            : arena.attrs.openPage();
    }
    // A solo page freed while the spec sat idle (a removed draw added again
    // a frame later): placed again BEFORE the bucket is chosen, since the new
    // page is another bucket's (the shared pages are one array, so atlas
    // entries are re-placed further down, in the bucket they had).
    if (atlasPool !== undefined && spec.textures?.kind === "atlas" && spec.textures.page.soloId !== undefined
        && !atlasPool.isLive(spec.textures.poolRef) && spec.textures.sourceAval !== undefined) {
      const ts = spec.textures;
      const w = ts.size.x, h = ts.size.y;
      const acq = atlasPool.acquire(ts.page.format as AtlasPageFormat, ts.sourceAval as aval<ITexture>, w, h, {
        wantsMips: ts.numMips > 1,
        ...(ts.host !== undefined ? { source: { width: w, height: h, host: ts.host } } : {}),
      });
      if (acq !== null) {
        retargetAtlasSet(ts, acq);
        const retarget = (ts as unknown as { __retarget?: (ref: number) => void }).__retarget;
        if (retarget !== undefined) retarget(acq.ref);
        // the ref counted below (incRef) is the draw's
        atlasPool.release(acq.ref);
      }
    }
    const bucket = plan !== undefined ? plan.bucket
      : findOrCreateBucket(spec.effect, spec.textures, spec.pipelineState, chunkIdx, precomputedDescriptor);
    // User storage buffers (layout.storageBindings): bucket-level, set once.
    if (bucket.layout.storageBindings.length > 0 && bucket.storageBuffers === undefined) {
      if (spec.storageBuffers === undefined) {
        throw new Error(
          `heapScene: bucket '${bucket.label}' needs storage buffers ` +
          `(${bucket.layout.storageBindings.map(b => b.name).join(", ")}) but spec.storageBuffers is undefined`,
        );
      }
      bucket.storageBuffers = spec.storageBuffers;
      // A storage aval marking (e.g. the OIT head buffer reallocating on a
      // canvas resize) invalidates every slot bind group of this bucket.
      for (const av of spec.storageBuffers.values()) {
        const disposer = (av as unknown as { addMarkingCallback?: (cb: () => void) => () => void })
          .addMarkingCallback?.(() => { bucket.storageDirty = true; });
        if (disposer !== undefined) bucket.storageSubs.push(disposer);
      }
      // Slots seeded before the buffers were known carry incomplete bind
      // groups — rebuild them now.
      for (let i = 0; i < bucket.slots.length; i++) {
        bucket.slots[i]!.bindGroup = buildBucketBindGroup(bucket, i);
      }
    }
    // Phase 5c.3 — every RO carrying a derived-mode rule is registered
    // on the bucket (lazy-promoting it to GPU-routed on the first
    // call). ROs may carry DIFFERENT rules even when they share the
    // bucket's `(effect, textureSet)` — each gets its own `ruleId`
    // baked into the master-pool record and the partition kernel's
    // dispatch switch picks the right body per record.
    const collectedRules = spec.modeRules !== undefined ? collectRules(spec.modeRules) : NO_RULES;
    const sharedTracker = spec.modeRules === undefined ? staticTrackerOf(spec.pipelineState) : undefined;
    const roDescriptor = precomputedDescriptor
      ?? (sharedTracker !== undefined ? sharedTracker.descriptor : snapshotDescriptor(spec.pipelineState, sig));
    let roComboId = 0;
    if (collectedRules.length > 0) {
      roComboId = registerCombo(bucket, collectedRules, roDescriptor);
    } else if (bucket.gpuRouted) {
      // An unruled RO joining an already-GPU-routed bucket needs a
      // real combo to land on. Register the trivial all-fixed combo
      // (every axis falls back to baseDescriptor) so this record's
      // `comboId` doesn't silently alias to combo 0 (which is
      // whichever combo was registered first — almost never the
      // "no rules" intent).
      roComboId = registerCombo(bucket, [], roDescriptor);
    }
    // Phase 5c.2: route this RO to the bucket's slot covering its
    // current descriptor. ensureSlot creates a new slot on miss; the
    // pipeline lookup hits the scene-level cache. For GPU-routed
    // buckets the slot decision is made each frame on the GPU; we
    // still pin the RO to slot 0 (declared) CPU-side so existing
    // accounting paths (slotToRecord, dirty bookkeeping) keep
    // working. The partition kernel overwrites both slots' draw
    // tables every frame from the master.
    const roSlot       = bucket.gpuRouted ? bucket.slots[0]!
      : plan !== undefined ? plan.slot
      : ensureSlot(bucket, roDescriptor, sharedTracker !== undefined && precomputedDescriptor === undefined ? sharedTracker.modeKey : undefined);
    const roSlotIdx    = bucket.slots.indexOf(roSlot);

    // Indices ride the same arena as attributes/uniforms (the VS storage-
    // decodes them). Aval-keyed: 19K instanced clones of the same mesh share
    // one index allocation + one upload. NON-INDEXED draws (spec.indices
    // omitted) skip the pool: the drawTable record stores firstIndex =
    // HEAP_NONINDEXED (sentinel) and indexCount = vertexCount, and the
    // megacall prelude uses the local vertex index directly. `indicesAval` /
    // `indexArr` were read above for the group estimate; the group landed
    // wholly on `bucket.chunkIdx`, so this allocation can't spill.
    const idxAlloc = hasIndices
      ? (plan?.index !== undefined ? indexPool.retain(plan.index) : undefined)
        ?? indexPool.acquire(device, arena.attrs, indicesAval!, bucket.chunkIdx, indexArr!)
      : undefined;
    // Emit count per instance + the firstIndex field written to the record.
    // Slice: emit only [firstIndex, firstIndex+indexCount) of the (shared,
    // whole-buffer) index allocation. firstIndex folds into indexStart;
    // indexCount defaults to the whole buffer.
    const emitCount = hasIndices ? (spec.indexCount ?? idxAlloc!.count) : (spec.vertexCount ?? 0);
    const firstIndexField = hasIndices ? (idxAlloc!.firstIndex + (spec.firstIndex ?? 0)) : HEAP_NONINDEXED;

    const localSlot = bucket.drawHeap.alloc();

    // Walk the bucket's schema-driven DrawHeader fields. Per-instance
    // attributes pull from `spec.instanceAttributes` and pack into an
    // array allocation; everything else pulls from `spec.inputs` and
    // packs as a single value. Both go through the same pool — sharing
    // emerges from aval identity either way.
    const perDrawAvals: aval<unknown>[] = [];
    const perDrawAvalFieldIdx: number[] = [];
    let perDrawRawFieldIdx: number[] | undefined;
    // (the bucket's fields are the family's; should they ever differ, the
    // rules looked up above were looked up for other positions)
    const bucketFields = bucket.layout.drawHeaderFields;
    if (bucketFields !== headerFields) {
      ruleMemo.length = bucketFields.length;
      ruleMemo.fill(null);
    }
    const perDrawRefs = allocRefs(bucketFields.length, -1);
    /** Column-backed uniforms: offset of this draw's value within the column (see `localRefDeltas`). */
    let refDeltas: Int32Array | undefined;
    /** What the header holds for a field: the allocation's ref plus the draw's offset into it. */
    const getRef = (name: string): number | undefined => {
      const i = bucket.fieldIdx.get(name);
      if (i === undefined) return undefined;
      const r = perDrawRefs[i]!;
      return r < 0 ? undefined : r + (refDeltas !== undefined ? refDeltas[i]! : 0);
    };
    // The first draw of a shape that goes the full way leaves a plan for
    // the others: the entries of what it acquired, noted as it goes.
    const capture = plan === undefined && plannable(spec) && sharedTracker !== undefined
      && !bucket.gpuRouted && icAval === undefined
      ? { entries: new Array<PoolEntryRef | undefined>(bucketFields.length).fill(undefined),
          avals: new Array<aval<unknown> | undefined>(bucketFields.length).fill(undefined), ok: true }
      : undefined;
    {
      const tok = outerTok;
      for (let fi = 0; fi < bucketFields.length; fi++) {
        const f = bucketFields[fi]!;
        // By the plan: an input the draw shares with its shape (for a
        // uniform: when it supplies the very aval the plan saw) is the
        // entry the plan knows, counted once more.
        if (plan !== undefined) {
          const pe = plan.entries[fi];
          if (pe !== undefined && pe.refcount > 0 && (f.kind !== "uniform-ref" || spec.inputs[f.name] === plan.avals[fi])) {
            pe.refcount++;
            perDrawRefs[fi] = pe.ref;
            perDrawAvals.push(plan.avals[fi]!);
            perDrawAvalFieldIdx.push(fi);
            if (f.kind === "bounds-ref") bucket.cullCount++;
            ruleMemo[fi] = undefined;
            continue;
          }
        }
        // Atlas-variant texture bindings carry inline values rather than
        // pool refs; packAtlasTextureFields fills them after this loop.
        if (f.kind === "texture-ref") continue;
        // The draw's bounding box, for the culling pass: pooled like a
        // uniform (draws sharing the aval share the allocation), 0 when
        // the draw has none or its effect's transforms are not known.
        if (f.kind === "bounds-ref") {
          if (spec.bounds !== undefined && bucket.cull !== undefined) {
            const bav = spec.bounds as aval<unknown>;
            const ref = pool.acquire(
              device, arena.attrs, bav, bucket.chunkIdx, bav.getValue(tok),
              BOUNDS_BYTES, 0, 1, packBounds,
            );
            if (capture !== undefined) { capture.entries[fi] = pool.entry(bav, bucket.chunkIdx); capture.avals[fi] = bav; }
            perDrawRefs[fi] = ref;
            perDrawAvals.push(bav);
            perDrawAvalFieldIdx.push(fi);
            bucket.cullCount++;
          }
          continue;
        }
        // Family-merge: the union drawHeader includes fields from every
        // member effect. Skip fields this effect doesn't declare — its
        // layoutId branch never reads them, so the slot stays zero.
        if (f.name === "__layoutId") continue;
        if (!effectFields.has(f.name)) continue;
        // Inline header uniforms (PickId): the header word IS the u32
        // value — write it via perDrawRefs (packBucketHeader copies
        // refs verbatim), skip the pool entirely. A provider-supplied
        // PickId aval still works below as the (slow) fallback.
        if (INLINE_HEADER_UNIFORMS.has(f.name)) {
          const iv = f.name === "PickId" ? spec.pickId : undefined;
          if (iv !== undefined) {
            perDrawRefs[fi] = iv >>> 0;
            continue;
          }
          const provInline = spec.inputs[f.name];
          if (typeof provInline === "number") {
            perDrawRefs[fi] = provInline >>> 0;
            continue;
          }
          if (provInline === undefined) {
            // No id at all (picking disabled but the effect still
            // reads the uniform): 0 = "no pick", a reserved id.
            perDrawRefs[fi] = 0;
            continue;
          }
          // fall through: aval-provided → legacy pooled path
        }
        // §7: derived-uniform fields are produced by the compute
        // pre-pass. We still allocate an arena slot here so the
        // drawHeader gets a valid ref written by packBucketHeader; §7
        // overwrites the arena data each frame the inputs are dirty.
        if (ruleOf(fi, f.name) !== undefined) {
          // Raw (aval-less) slot: §7's compute pre-pass overwrites the
          // data every dirty frame, so a keyed pool entry (placeholder
          // ConstantVal + Map per draw) bought nothing. The ref lives
          // in the drawHeader cell (compaction re-seats it there);
          // removeDraw frees it via `perDrawRawFieldIdx`.
          const ref = pool.allocRaw(
            arena.attrs, bucket.chunkIdx,
            PACKER_MAT4.dataBytes, PACKER_MAT4.typeId, 1,
          );
          perDrawRefs[fi] = ref;
          (perDrawRawFieldIdx ??= []).push(fi);
          continue;
        }
        // Heap-managed storage buffer: one arena allocation per distinct
        // aval (draws sharing the buffer share the bytes), re-placed like
        // an attribute when its size changes.
        if (f.kind === "storage-ref") {
          const sav = spec.storageArrays?.get(f.name);
          if (sav === undefined) {
            throw new Error(
              `heapScene: ${spec.debugName ?? `a draw (effect ${spec.effect.id})`}: spec.storageArrays missing ` +
              `required entry '${f.name}' (the effect reads it as a heap-managed storage buffer)`,
            );
          }
          const sval = sav.getValue(tok);
          const sp = storagePlacement(sval);
          const ref = pool.acquire(
            device, arena.attrs, sav as aval<unknown>, bucket.chunkIdx, sval,
            sp.dataBytes, sp.typeId, sp.length, sp.pack, storagePlacement,
          );
          if (capture !== undefined) { capture.entries[fi] = pool.entry(sav as aval<unknown>, bucket.chunkIdx); capture.avals[fi] = sav as aval<unknown>; }
          perDrawRefs[fi] = ref;
          perDrawAvals.push(sav as aval<unknown>);
          perDrawAvalFieldIdx.push(fi);
          continue;
        }
        // A cell of a uniform column (core/uniformColumn.ts): the WHOLE
        // column is one allocation, shared by every draw that takes a
        // value from it and uploaded as one piece when it changes; the
        // draw's header points at its own value inside it. The cell is
        // never evaluated here, so nothing is marked per draw.
        if (f.kind === "uniform-ref" && !INLINE_HEADER_UNIFORMS.has(f.name)) {
          const cell = spec.inputs[f.name];
          if (isUniformColumnCell(cell)) {
            const col = cell.column;
            const who = spec.debugName ?? `a draw (effect ${spec.effect.id})`;
            const want = packerForWgslType(f.uniformWgslType ?? "").dataBytes;
            if (col.bytes !== want) {
              throw new Error(
                `heapScene: ${who}: uniform '${f.name}' is ${f.uniformWgslType ?? "?"} (${want} bytes) ` +
                `but is supplied from a column of '${col.type}' (${col.bytes} bytes)`,
              );
            }
            const data = col.data.getValue(tok);
            // (read with the scene's token: a changed row marks the scene)
            const row = typeof cell.index === "number" ? cell.index : cell.index.getValue(tok);
            const delta = row * col.stride + col.offset;
            if (!(row >= 0) || delta + col.bytes > data.byteLength) {
              throw new Error(
                `heapScene: ${who}: uniform '${f.name}' takes row ${row} of a column with ` +
                `${Math.floor(data.byteLength / col.stride)} rows`,
              );
            }
            if (typeof cell.index !== "number") subscribeColumnIndex(cell.index, drawId);
            const cp = columnPlacement(data);
            const ref = pool.acquire(
              device, arena.attrs, col.data as aval<unknown>, bucket.chunkIdx, data,
              cp.dataBytes, cp.typeId, cp.length, cp.pack, columnPlacement,
            );
            perDrawRefs[fi] = ref;
            (refDeltas ??= allocRefs(perDrawRefs.length, 0))[fi] = delta;
            perDrawAvals.push(col.data as aval<unknown>);
            perDrawAvalFieldIdx.push(fi);
            continue;
          }
        }
        const isPerInstanceUniformField =
          f.kind === "uniform-ref" && perInstanceUniforms.has(f.name);
        const isPerInstanceAttrField =
          f.kind === "attribute-ref" && perInstanceAttributes.has(f.name);
        const provided = isPerInstanceAttrField
          ? spec.instanceAttributes![f.name]
          : spec.inputs[f.name];
        if (provided === undefined) {
          const where = isPerInstanceAttrField
            ? "spec.instanceAttributes"
            : "spec.inputs";
          const given = [
            ...Object.keys(spec.inputs).filter((n) => isBufferView(spec.inputs[n])),
            ...Object.keys(spec.instanceAttributes ?? {}),
          ];
          throw new Error(
            `heapScene: ${spec.debugName ?? `a draw (effect ${spec.effect.id})`}: ${where} missing required entry '${f.name}' ` +
            `(effect declares ${f.kind === "uniform-ref"
              ? `uniform ${f.uniformWgslType ?? "unknown"}`
              : `attribute ${f.attributeWgslType ?? "unknown"}`}; ` +
            `attributes given: ${given.length === 0 ? "none" : given.join(", ")})`,
          );
        }

        // Attribute-ref + BufferView: pivot the pool key onto the
        // BufferView's `aval<IBuffer>` so identity-based sharing works
        // naturally across draws (two ROs with the same `buffer` aval
        // share the arena allocation). The packer extracts host data.
        // Both per-vertex and per-instance attribute BufferViews flow
        // through the same arena pool (the heap path doesn't need a
        // separate "instance arena").
        let av: aval<unknown>;
        let value: unknown;
        let placement: ReturnType<typeof poolPlacementFor>;
        let releasable: { _v: unknown } | undefined;
        let replanFn: ((v: unknown) => PoolPlacement) | undefined;
        if (f.kind === "attribute-ref" && !isPerInstanceUniformField && isBufferView(provided)) {
          const bv = provided;
          placement = bufferViewPlacement(f, bv);
          // Size-variable payload: geometry morphing re-derives the
          // placement from the view's CURRENT buffer value.
          replanFn = () => bufferViewPlacement(f, bv);
          av = bv.buffer as aval<unknown>;
          value = bv.buffer.getValue(tok);
        } else if (
          releaseConstantAttributes
          && f.kind === "attribute-ref"
          && !isPerInstanceUniformField
          && !(typeof provided === "object" && provided !== null
               && typeof (provided as { getValue?: unknown }).getValue === "function")
        ) {
          // Plain value (raw array / packed marker) → CONSTANT by definition.
          // Wrap in a droppable holder: after this field's arena write the GPU
          // copy is the only copy the heap ever reads again, so the payload is
          // released (real avals never take this branch — changeable data
          // stays alive by contract).
          const holder = {
            _v: provided as unknown,
            getValue(): unknown {
              if (holder._v === null) {
                throw new Error("heapScene: constant attribute payload was released after staging (releaseConstantAttributes)");
              }
              return holder._v;
            },
          };
          releasable = holder;
          av = holder as unknown as aval<unknown>;
          value = provided;
          placement = poolPlacementFor(f, value);
        } else {
          av = asAval(provided as aval<unknown> | unknown);
          value = av.getValue(tok);
          placement = isPerInstanceUniformField
            ? perInstancePlacementFor(f, value, instanceCount)
            : poolPlacementFor(f, value);
          if (f.kind === "attribute-ref" && !isPerInstanceUniformField) {
            replanFn = (v) => poolPlacementFor(f, v);
          }
        }
        const ref = pool.acquire(
          device, arena.attrs, av, bucket.chunkIdx, value,
          placement.dataBytes, placement.typeId, placement.length, placement.pack,
          replanFn,
        );
        if (releasable !== undefined) releasable._v = null;   // staged — drop the CPU copy
        if (capture !== undefined) {
          if (releasable === undefined && !isPerInstanceUniformField && !isPerInstanceAttrField && !STANDARD_DERIVED_RULES.has(f.name)) {
            capture.entries[fi] = pool.entry(av, bucket.chunkIdx); capture.avals[fi] = av;
          } else if (f.kind !== "uniform-ref") {
            capture.ok = false;   // an attribute the plan could not vouch for
          }
        }
        perDrawRefs[fi] = ref;
        perDrawAvals.push(av);
        perDrawAvalFieldIdx.push(fi);
      }
    }

    if (capture !== undefined && capture.ok) {
      const needed: number[] = [], uniformFields: number[] = [];
      let ownBytes = 0, ok = true;
      for (let fi = 0; fi < bucketFields.length && ok; fi++) {
        const f = bucketFields[fi]!;
        if (f.kind === "uniform-ref") {
          if (f.name === "__layoutId" || !effectFields.has(f.name)) continue;
          uniformFields.push(fi);
          // (a derived uniform's slot is a matrix; anything else has the size of its type)
          let bytes = PACKER_MAT4.dataBytes;
          if (!INLINE_HEADER_UNIFORMS.has(f.name)) {
            try { bytes = Math.max(bytes, packerForWgslType(f.uniformWgslType ?? "").dataBytes); }
            catch { ok = false; }
          }
          ownBytes += ALIGN16(ALLOC_HEADER_PAD_TO + bytes);
        } else if (capture.entries[fi] !== undefined) {
          needed.push(fi);
        }
      }
      if (ok) {
        drawPlans.set(spec.shape!, {
          bucket, slot: roSlot, chunkIdx: bucket.chunkIdx,
          index: hasIndices ? indexPool.bindingOf(indicesAval!, bucket.chunkIdx) : undefined,
          entries: capture.entries, avals: capture.avals, needed, uniformFields, ownBytes,
        });
      }
    }

    bucket.localPosRefs[localSlot] = getRef("Positions");
    bucket.localNorRefs[localSlot] = getRef("Normals");
    bucket.localEntries[localSlot] = {
      indexCount: emitCount, firstIndex: firstIndexField, instanceCount,
    };
    bucket.localToDrawId[localSlot] = drawId;
    bucket.drawSlots.add(localSlot);
    // Kept at their exact size (a list grown by `push` holds spare room:
    // 17 slots for 4 entries), the index lists shared between the draws
    // that fill the same fields.
    bucket.localPerDrawAvals[localSlot] = perDrawAvals.slice();
    bucket.localPerDrawAvalFieldIdx[localSlot] = sharedFieldIdxList(bucket, perDrawAvalFieldIdx);
    bucket.localPerDrawRawFieldIdx[localSlot] = perDrawRawFieldIdx === undefined ? undefined : sharedFieldIdxList(bucket, perDrawRawFieldIdx);
    bucket.localPerDrawRefs[localSlot]  = perDrawRefs;
    bucket.localRefDeltas[localSlot] = refDeltas;
    const layoutId = fam.schema.layoutIdOf.get(spec.effect)!;
    bucket.localLayoutIds[localSlot] = layoutId;

    packBucketHeader(bucket, localSlot, perDrawRefs, layoutId);
    // Every atlas texture of the draw: its placement into the header fields
    // of its binding, one atlas reference counted for it, and (a texture
    // that can change) the draw registered with its aval.
    const boundTextures: HeapBoundTexture[] | undefined = !bucket.isAtlasBucket ? undefined
      : spec.textureSets !== undefined ? spec.textureSets.map((b) => ({ binding: b.binding, set: b.set }))
        : spec.textures !== undefined && spec.textures.kind === "atlas" ? [{ binding: undefined, set: spec.textures }]
          : undefined;
    if (boundTextures !== undefined) {
      const arrIdx: (number | undefined)[] = [];
      for (let k = 0; k < boundTextures.length; k++) {
        const bound = boundTextures[k]!, ts = bound.set;
        packAtlasTextureFields(bucket, localSlot, ts, bound.binding);
        // Pair this addDraw with one atlas refcount bump. The set's
        // release closure (fired in removeDraw) decrements exactly once
        // per add/remove cycle; without this incRef the refcount
        // underflows when the same cached spec is re-introduced across
        // several aset add/remove cycles.
        //
        // Falls back to a full re-acquire if the entry was evicted while
        // the cached spec sat idle (incRef returns false): the set's
        // stored placement is stale then. The captured `host` /
        // `gpuTexture` goes along as `source` so the pool uploads the
        // pixels into the fresh sub-rect (without it the header would
        // point at uninitialised atlas memory: black holes on things
        // that cycled out and back in).
        if (atlasPool !== undefined && !atlasPool.incRef(ts.poolRef, ts.sourceAval as aval<ITexture> | undefined)) {
          const reW = ts.size.x, reH = ts.size.y;
          const acq = atlasPool.acquire(ts.page.format, ts.sourceAval as aval<ITexture>, reW, reH, {
            wantsMips: ts.numMips > 1,
            ...(ts.gpuTexture !== undefined
              ? { source: { width: reW, height: reH, gpuTexture: ts.gpuTexture } }
              : ts.host !== undefined
                ? { source: { width: reW, height: reH, host: ts.host } }
                : {}),
          });
          // ATLAS FULL (acq === null): this one cannot be placed again right
          // now. The set keeps its old sub-rect (stale pixels) and
          // `replaceLostAtlasPlacements` tries again on later frames.
          if (acq !== null) {
            retargetAtlasSet(ts, acq);
            // (the release closure reads a per-aval cell that must name the LATEST ref)
            const retarget = (ts as unknown as { __retarget?: (ref: number) => void }).__retarget;
            if (retarget !== undefined) retarget(acq.ref);
            packAtlasTextureFields(bucket, localSlot, ts, bound.binding);
          } else {
            atlasLostPending = true;
          }
        }
        // Reactivity: subscribe to the texture's aval (so sceneObj.inputChanged
        // sees its marks) and record (bucket, slot, k) for the drain loop.
        const sourceAval = ts.sourceAval;
        const repackFn = ts.repack;
        if (sourceAval !== undefined && repackFn !== undefined) {
          sourceAval.getValue(outerTok);
          let arr = atlasAvalRefs.get(sourceAval);
          if (arr === undefined) { arr = []; atlasAvalRefs.set(sourceAval, arr); }
          arrIdx[k] = arr.length;
          arr.push({ bucket, localSlot, repack: repackFn, sampler: ts.sampler, k });
        }
      }
      bucket.localAtlasReleases[localSlot] = boundTextures.length === 1
        ? boundTextures[0]!.set.release
        : () => { for (const b of bucket.localAtlasTextures[localSlot] ?? boundTextures) b.set.release(); };
      bucket.localAtlasTextures[localSlot] = boundTextures;
      bucket.localAtlasArrIdx[localSlot] = arrIdx;
    }
    const byteOff = localSlot * bucket.layout.drawHeaderBytes;
    if (byteOff < bucket.headerDirtyMin) bucket.headerDirtyMin = byteOff;
    const end = byteOff + bucket.layout.drawHeaderBytes;
    if (end > bucket.headerDirtyMax) bucket.headerDirtyMax = end;

    if (bucket.gpuRouted) {
      // Phase 5c.3 GPU routing: master pool is authoritative.
      // Both slot[0] and slot[1] get the SAME accounting (counts,
      // emit estimates, buffer capacities) — partition overwrites
      // their GPU drawTables every frame, so per-slot CPU shadows
      // are irrelevant. We still grow their buffers in lockstep so
      // the scan dispatch shape covers every possible record.
      const partition = bucket.partitionScene!;
      const recIdx = partition.numRecords;
      if (recIdx >= SCAN_MAX_RECORDS) {
        throw new Error(
          `heapScene: GPU-routed bucket exceeds SCAN_MAX_RECORDS (${SCAN_MAX_RECORDS})`,
        );
      }
      // Pack the bucket's per-RO uniform refs (arena byte offsets) in
      // the same order as `bucket.uniformOrder`. ROs whose perDrawRefs
      // don't carry a given name (e.g. their effect doesn't declare
      // it) get 0 — the kernel only reads refs through combo fns that
      // gate on `r.comboId`, so an unread 0 is harmless.
      const uniformRefs: number[] = (bucket.uniformOrder ?? []).map(
        name => getRef(name) ?? 0,
      );
      partition.appendRecord(localSlot, firstIndexField, emitCount, instanceCount, roComboId, uniformRefs);
      bucket.drawIdToRecord!.set(drawId, recIdx);
      bucket.recordToDrawId![recIdx] = drawId;
      bucket.drawIdToComboId!.set(drawId, roComboId);
      // Master grew? Invalidate partition's bind group so it picks
      // up the new masterBuf.  (rebindSlotDrawBufs nulls bindGroup.)
      // grow() inside appendRecord already does this when capacity
      // is exceeded; nothing to do here.
      const numRecords = recIdx + 1;
      const recBytes = numRecords * RECORD_BYTES;
      const needBlocks = Math.max(1, Math.ceil(numRecords / SCAN_TILE_SIZE));
      const emitDelta = emitCount * instanceCount;
      for (const s of bucket.slots) {
        s.drawTableBuf!.ensureCapacity(recBytes);
        s.drawTableBuf!.setUsed(Math.max(s.drawTableBuf!.usedBytes, recBytes));
        s.blockSumsBuf!.ensureCapacity(needBlocks * 4);
        s.blockOffsetsBuf!.ensureCapacity(needBlocks * 4);
        s.recordCount = numRecords;
        s.totalEmitEstimate += emitDelta;
        const newNumTiles = Math.max(1, Math.ceil(s.totalEmitEstimate / TILE_K));
        s.firstDrawInTileBuf!.ensureCapacity((newNumTiles + 1) * 4);
        s.scanDirty = true;
      }
      bucket.partitionDirty = true;
    } else {
      const dtBuf = roSlot.drawTableBuf!;
      const recIdx = roSlot.recordCount;
      if (recIdx >= SCAN_MAX_RECORDS) {
        throw new Error(
          `heapScene: bucket exceeds SCAN_MAX_RECORDS (${SCAN_MAX_RECORDS}); ` +
          `extend the scan to multi-level if you need more`,
        );
      }
      const byteOff = recIdx * RECORD_BYTES;
      dtBuf.ensureCapacity(byteOff + RECORD_BYTES);
      dtBuf.setUsed(Math.max(dtBuf.usedBytes, byteOff + RECORD_BYTES));
      // Grow scan-side buffers if recordCount crosses a tile boundary.
      const needBlocks = Math.max(1, Math.ceil((recIdx + 1) / SCAN_TILE_SIZE));
      roSlot.blockSumsBuf!.ensureCapacity(needBlocks * 4);
      roSlot.blockOffsetsBuf!.ensureCapacity(needBlocks * 4);
      const shadow = roSlot.drawTableShadow!;
      // firstEmit is GPU-overwritten by the prefix-sum pass; 0 is fine.
      shadow[recIdx * RECORD_U32 + 0] = 0;
      shadow[recIdx * RECORD_U32 + 1] = localSlot;
      shadow[recIdx * RECORD_U32 + 2] = firstIndexField;
      shadow[recIdx * RECORD_U32 + 3] = emitCount;
      shadow[recIdx * RECORD_U32 + 4] = instanceCount;
      roSlot.recordCount = recIdx + 1;
      roSlot.slotToRecord[localSlot] = recIdx;
      roSlot.recordToSlot[recIdx] = localSlot;
      if (byteOff < roSlot.drawTableDirtyMin) roSlot.drawTableDirtyMin = byteOff;
      if (byteOff + RECORD_BYTES > roSlot.drawTableDirtyMax) roSlot.drawTableDirtyMax = byteOff + RECORD_BYTES;
      roSlot.totalEmitEstimate += emitCount * instanceCount;
      const newNumTiles = Math.max(1, Math.ceil(roSlot.totalEmitEstimate / TILE_K));
      roSlot.firstDrawInTileBuf!.ensureCapacity((newNumTiles + 1) * 4);
      roSlot.scanDirty = true;
    }

    drawIdToBucket[drawId]    = bucket;
    drawIdToLocalSlot[drawId] = localSlot;
    drawIdToSlotIdx[drawId]   = roSlotIdx;
    drawIdToIndexAval[drawId] = indicesAval;

    // ─── HeapDrawSpec.active wire-up ──────────────────────────────────
    // Track the visibility aval (if any) and apply its initial value
    // immediately. After this point, ticks on the aval are routed via
    // `subscribeActive` → `activeDirty` and drained in `update()`.
    if (spec.active !== undefined) {
      drawIdToActiveAval.set(drawId, spec.active);
      drawIdToOrigIndexCount.set(drawId, emitCount);
      const initial = spec.active.getValue(outerTok);
      subscribeActive(spec.active, drawId);
      if (initial === false) {
        // Apply the off state synchronously so the very first frame
        // already skips this RO (no flash of un-gated geometry while
        // we wait for the next update tick).
        setEffectiveIndexCount(drawId, 0);
      }
      setDrawActive(drawId, initial !== false);
    } else {
      setDrawActive(drawId, true);
    }
    if (icAval !== undefined) {
      subscribeCount(icAval, drawId);
    }

    // ─── Reactive rebucket: track PS-modeKey changes ────────────────
    // When any mode-axis aval marks (e.g. cullCval.value = 'front'),
    // schedule this RO for rebucket on the next update(). Today's
    // bucket key is the modeKey VALUE (Phase 5b), so changing the
    // value must move the RO to a different bucket. Without this
    // tracker the cval flip would be silently ignored.
    drawIdToSpec[drawId] = specIn;
    // skipSubscribe: this tracker doesn't install its own callbacks.
    // The scene-level `modeAvalToDrawIds` does it once per unique aval
    // (the 20k-ROs-share-one-cullCval optimization).
    // If the spec has modeRules, pre-build a uniforms-aval map the
    // rule closures will read against; the tracker auto-discovers
    // which avals each rule reads and surfaces them via forEachLeaf.
    let uniformAvals: ReadonlyMap<string, aval<unknown>> | undefined;
    if (spec.modeRules !== undefined) {
      const m = new Map<string, aval<unknown>>();
      for (const [name, val] of Object.entries(spec.inputs)) {
        m.set(name, asAval(val as aval<unknown> | unknown));
      }
      uniformAvals = m;
    }
    // (a state that cannot change: the tracker all its draws share, nothing to subscribe)
    if (sharedTracker !== undefined) drawIdToModeTracker[drawId] = sharedTracker;
    else {
    const tracker = new ModeKeyTracker(
      spec.pipelineState, sig,
      // skipSubscribe means the tracker never invokes onDirty itself
      // (scene-level modeAvalToDrawIds dispatches instead) — a shared
      // noop avoids one closure per draw.
      NOOP,
      {
        skipSubscribe: true,
        ...(spec.modeRules  !== undefined ? { modeRules: spec.modeRules } : {}),
        ...(uniformAvals    !== undefined ? { uniformAvals } : {}),
      },
    );
    drawIdToModeTracker[drawId] = tracker;
    tracker.forEachLeaf((av) => subscribeModeLeaf(av, drawId));
    }

    // ─── Derived-mode rule registration ────────────────────────────
    // Subscribe to each rule's `declared` aval so the bucket's
    // partition kernel re-dispatches when it changes. Slot pipelines
    // for every (axis, declared) combination are pre-built eagerly
    // in `initGpuRouting` (one per cartesian-product point), so
    // declared flips are pipeline-cache hits.
    if (spec.modeRules !== undefined) {
      for (const rule of Object.values(spec.modeRules) as Array<DerivedModeRule<ModeAxis> | undefined>) {
        if (rule === undefined) continue;
        const d = rule.declared;
        if (typeof d === "object" && d !== null && "getValue" in (d as object)) {
          subscribeModeLeaf(d as aval<unknown>, drawId);
        }
      }
    }

    // ─── §7 derived-uniforms registration ────────────────────────────
    // A uniform binding on this RO is either a value (aval/constant) or a rule —
    // collect the rules (explicit `derivedUniform(...)` values + standard trafo
    // recipes) for fields the effect declares. The kernel writes each result into
    // this RO's drawHeader region in the bucket's drawHeap (its arena slot).
    if (derivedScene !== undefined) {
      const ruleSubset = new Map<string, DerivedRule>();
      const outOffsetByName = new Map<string, number>();
      for (let fi = 0; fi < bucketFields.length; fi++) {
        const f = bucketFields[fi]!;
        if (f.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(f.name)) continue;
        if (!effectFields.has(f.name)) continue;
        const rule = ruleOf(fi, f.name);
        if (rule === undefined) continue;
        const ref = getRef(f.name);
        if (ref === undefined) continue;
        ruleSubset.set(f.name, rule);
        outOffsetByName.set(f.name, ref + ALLOC_HEADER_PAD_TO);
      }
      if (ruleSubset.size > 0) {
        // Trafo avals a rule leaf may reference: the standard `Model`/`View`/`Proj`
        // leaf names (mapped to their `*Trafo` bindings), plus every aval-valued input
        // by its own name (so a `derivedUniform(u => u.ViewTrafo.mul(u.ModelTrafo))`
        // resolves `u.ViewTrafo` to that binding). resolveSource only uses these for
        // matrix-typed leaves; a non-matrix leaf falls through to the (unsupported-in-v0)
        // host path.
        const trafoAvals = new Map<string, aval<Trafo3d>>();
        for (const [leaf, specName] of STANDARD_TRAFO_LEAVES) {
          const av = spec.inputs[specName];
          if (av !== undefined && !isDerivedRule(av)) trafoAvals.set(leaf, av as aval<Trafo3d>);
        }
        for (const n of Object.keys(spec.inputs)) {
          const v = spec.inputs[n];
          if (v !== undefined && !isDerivedRule(v) && !trafoAvals.has(n)) trafoAvals.set(n, v as aval<Trafo3d>);
        }
        const reg = registerRoDerivations(derivedScene, {}, {
          rules: ruleSubset,
          trafoAvals,
          ...(spec.modelChain !== undefined ? { modelChain: spec.modelChain } : {}),
          hostUniformOffset: (n) => {
            const r = getRef(n);
            return r === undefined ? undefined : r + ALLOC_HEADER_PAD_TO;
          },
          outputOffset: (n) => outOffsetByName.get(n),
          drawHeaderBaseByte: 0,
          chunkIdx: bucket.chunkIdx,
        });
        bucket.localDerived[localSlot] = reg;
      }
    }

    stats.totalDraws++;
    stats.geometryBytes = arenaBytes(arena);
    return drawId;
  }

  function removeDraw(drawId: number): void {
    __removeDrawCalls++;
    const bucket    = drawIdToBucket[drawId];
    const localSlot = drawIdToLocalSlot[drawId];
    if (bucket === undefined || localSlot === undefined) return;
    // Its avals' active uses go (before the pool entries do, below).
    setDrawActive(drawId, false);
    bucket.localActive[localSlot] = undefined;
    // Tear down `active` subscription (if any) so its callback won't
    // fire after the underlying drawTable record is gone.
    unsubscribeActive(drawId);
    unsubscribeCount(drawId);
    unsubscribeGeometry(drawId);
    // §7: deregister this RO's derivation records and release slots.
    if (derivedScene !== undefined) {
      const reg = bucket.localDerived[localSlot];
      if (reg !== undefined) {
        deregisterRoDerivations(derivedScene, reg);
        bucket.localDerived[localSlot] = undefined;
      }
    }
    if (bucket.gpuRouted) {
      const partition = bucket.partitionScene!;
      const recIdx = bucket.drawIdToRecord!.get(drawId);
      const removedEntry = bucket.localEntries[localSlot];
      // Read the EFFECTIVE indexCount from masterShadow (already 0 for
      // an inactive draw via setEffectiveIndexCount). Using the original
      // count from localEntries would double-subtract for inactive draws
      // (whose contribution was already removed when active flipped false).
      const effectiveIndexCount = recIdx !== undefined
        ? partition.masterShadow[recIdx * partition.recordU32 + 3]!
        : (removedEntry?.indexCount ?? 0);
      const instanceCount = removedEntry?.instanceCount ?? 0;
      const removedCount = effectiveIndexCount * instanceCount;
      if (recIdx !== undefined) {
        const moved = partition.removeRecord(recIdx);
        if (moved >= 0) {
          // The record at `moved` (the old tail) now lives at recIdx.
          // Fix maps for the moved drawId.
          const movedDrawId = bucket.recordToDrawId![moved]!;
          bucket.drawIdToRecord!.set(movedDrawId, recIdx);
          bucket.recordToDrawId![recIdx] = movedDrawId;
          bucket.recordToDrawId![moved] = -1;
        } else {
          bucket.recordToDrawId![recIdx] = -1;
        }
        bucket.drawIdToRecord!.delete(drawId);
      }
      // Mirror the count + emit-estimate decrement across every slot
      // (both share the master's accounting).
      for (const s of bucket.slots) {
        s.recordCount = partition.numRecords;
        s.totalEmitEstimate = Math.max(0, s.totalEmitEstimate - removedCount);
        s.scanDirty = true;
      }
      bucket.partitionDirty = true;
    } else {
      const slotIdx = drawIdToSlotIdx[drawId];
      const slot = slotIdx !== undefined ? bucket.slots[slotIdx]! : bucket.slots[0]!;
      const removedEntry = bucket.localEntries[localSlot];
      const localSlotRec = slot.slotToRecord[localSlot];
      // Effective (post-active) indexCount, read from shadow so that
      // inactive draws contribute 0 here (their contribution was
      // already removed when active flipped false).
      const effectiveIndexCount = localSlotRec !== undefined && localSlotRec >= 0
        ? slot.drawTableShadow![localSlotRec * RECORD_U32 + 3]!
        : (removedEntry?.indexCount ?? 0);
      const instanceCount = removedEntry?.instanceCount ?? 0;
      const removedCount = effectiveIndexCount * instanceCount;
      slot.totalEmitEstimate = Math.max(0, slot.totalEmitEstimate - removedCount);
      // Swap-pop: move the last record into the freed slot, decrement
      // recordCount. firstEmit is GPU-rewritten by the next scan, so
      // we only fix (drawIdx, indexStart, indexCount, instanceCount).
      const recIdx     = slot.slotToRecord[localSlot]!;
      const lastRecIdx = slot.recordCount - 1;
      const shadow = slot.drawTableShadow!;
      if (recIdx !== lastRecIdx) {
        const dst = recIdx * RECORD_U32;
        const src = lastRecIdx * RECORD_U32;
        shadow[dst + 0] = 0;
        shadow[dst + 1] = shadow[src + 1]!;
        shadow[dst + 2] = shadow[src + 2]!;
        shadow[dst + 3] = shadow[src + 3]!;
        shadow[dst + 4] = shadow[src + 4]!;
        const movedSlot = slot.recordToSlot[lastRecIdx]!;
        slot.slotToRecord[movedSlot] = recIdx;
        slot.recordToSlot[recIdx] = movedSlot;
        const byteOff = recIdx * RECORD_BYTES;
        if (byteOff < slot.drawTableDirtyMin) slot.drawTableDirtyMin = byteOff;
        if (byteOff + RECORD_BYTES > slot.drawTableDirtyMax) slot.drawTableDirtyMax = byteOff + RECORD_BYTES;
      }
      slot.slotToRecord[localSlot] = -1;
      slot.recordToSlot[lastRecIdx] = -1;
      slot.recordCount = lastRecIdx;
      slot.scanDirty = true;
    }

    // Release pool entries — refcount drops; if zero, allocation freed.
    const avals = bucket.localPerDrawAvals[localSlot];
    if (avals !== undefined) {
      for (const av of avals) {
        pool.release(arena.attrs, av, bucket.chunkIdx);
        if (!pool.hasAny(av)) deferredAlloc.delete(av);
      }
    }
    // Raw §7 slots: the live ref is the drawHeader cell (compaction
    // keeps it current); free it directly.
    const rawIdxs = bucket.localPerDrawRawFieldIdx[localSlot];
    if (rawIdxs !== undefined) {
      const rawRefs = bucket.localPerDrawRefs[localSlot];
      if (rawRefs !== undefined) {
        for (const fi of rawIdxs) {
          const ref = rawRefs[fi]!;
          if (ref >= 0) pool.releaseRaw(arena.attrs, bucket.chunkIdx, ref, PACKER_MAT4.dataBytes);
        }
      }
      bucket.localPerDrawRawFieldIdx[localSlot] = undefined;
    }
    const idxAval = drawIdToIndexAval[drawId];
    if (idxAval !== undefined) indexPool.release(arena.attrs, idxAval, bucket.chunkIdx);
    const atlasRel = bucket.localAtlasReleases[localSlot];
    if (atlasRel !== undefined) atlasRel();
    // Drop atlas-aval ref (if any). When the last ref is dropped we
    // also remove the aval from the dirty set — a marking after the
    // last RO is gone is a no-op.
    const atlasList = bucket.localAtlasTextures[localSlot];
    const atlasIdx = bucket.localAtlasArrIdx[localSlot];
    if (atlasList !== undefined && atlasIdx !== undefined) {
      for (let k = 0; k < atlasList.length; k++) {
        const sourceAval = atlasList[k]!.set.sourceAval;
        const i = atlasIdx[k];
        if (sourceAval === undefined || i === undefined) continue;
        const arr = atlasAvalRefs.get(sourceAval);
        if (arr === undefined) continue;
        // Swap-pop: O(1) regardless of array length.
        const last = arr.length - 1;
        if (i !== last) {
          const moved = arr[last]!;
          arr[i] = moved;
          const movedIdx = moved.bucket.localAtlasArrIdx[moved.localSlot];
          if (movedIdx !== undefined) movedIdx[moved.k] = i;
        }
        arr.pop();
        if (arr.length === 0) {
          atlasAvalRefs.delete(sourceAval);
          atlasAvalDirty.delete(sourceAval);
        }
      }
    }
    bucket.localAtlasReleases[localSlot] = undefined;
    bucket.localAtlasTextures[localSlot] = undefined;
    bucket.localAtlasArrIdx[localSlot] = undefined;

    bucket.localPerDrawAvals[localSlot] = undefined;
    bucket.localPerDrawAvalFieldIdx[localSlot] = undefined;
    {
      const bi = bucket.fieldIdx.get("__bounds");
      const refs = bucket.localPerDrawRefs[localSlot];
      if (bi !== undefined && refs !== undefined && refs[bi]! >= 0) {
        // the last culled draw leaving: one more scan, now without visibility
        if (--bucket.cullCount === 0) for (const sl of bucket.slots) sl.scanDirty = true;
      }
    }
    bucket.localPerDrawRefs[localSlot]  = undefined;
    bucket.localRefDeltas[localSlot] = undefined;
    bucket.localLayoutIds[localSlot]    = undefined;
    bucket.localPosRefs[localSlot]  = undefined;
    bucket.localNorRefs[localSlot]  = undefined;
    bucket.localEntries[localSlot]  = undefined;
    bucket.localToDrawId[localSlot] = undefined;
    bucket.drawSlots.delete(localSlot);
    bucket.dirty.delete(localSlot);
    bucket.drawHeap.release(localSlot);

    drawIdToBucket[drawId]    = undefined;
    drawIdToLocalSlot[drawId] = undefined;
    drawIdToSlotIdx[drawId]   = undefined;
    drawIdToIndexAval[drawId] = undefined;
    drawIdToSpec[drawId]      = undefined;
    drawIdToStripKind[drawId] = undefined;
    const oldTracker = drawIdToModeTracker[drawId];
    if (oldTracker !== undefined && !isSharedTracker(oldTracker)) {
      oldTracker.forEachLeaf((av) => unsubscribeModeLeaf(av, drawId));
      oldTracker.dispose();
    }
    drawIdToModeTracker[drawId] = undefined;
    dirtyModeKeyDrawIds.delete(drawId);

    stats.totalDraws--;
    stats.geometryBytes = arenaBytes(arena);

    // GC the bucket if it just emptied (common after reactive
    // PS rebucket leaves the source bucket with zero live ROs).
    gcBucket(bucket);
  }

  // ─── Aset reader (pull-driven on each frame) ──────────────────────
  let asetReader: HeapDrawFeed | undefined;
  const specToDrawId = new Map<HeapDrawSpec, number>();
  function drainAsetWith(tok: AdaptiveToken): void {
    if (asetReader === undefined) return;
    const delta = asetReader.getChanges(tok);
    // Process removals before adds. A remove+add in the same
    // transaction must free its slot / arena region / atlas tile
    // before the add allocates, so the freelist reuses the just-freed
    // block instead of growing the high-water toward
    // live + removed-this-tick. (Matches Aardvark's removals-first
    // delta discipline.)
    const adds: HeapDrawSpec[] = [];
    delta.iter((op: { value: HeapDrawSpec; count: number }) => {
      if (op.count > 0) {
        adds.push(op.value);
      } else {
        const id = specToDrawId.get(op.value);
        if (id !== undefined) {
          removeDraw(id);
          specToDrawId.delete(op.value);
        }
      }
    });
    // Re-use the outer evaluateAlways scope's token (caller is already
    // sceneObj) — collapses N nested evaluateAlways into one for a bulk
    // add. Saves a per-RO setUnsafeEvaluationDepth + outputs.add round trip.
    for (const value of adds) {
      const id = addDrawImpl(value, tok);
      specToDrawId.set(value, id);
    }
  }

  // ─── Initial population ───────────────────────────────────────────
  if (Array.isArray(initialDraws)) {
    // Pre-build the family from all initial effects so the first
    // bucket is built against the union right away. Skipped when the
    // array is empty (family will build lazily when an addDraw fires).
    const arr = initialDraws as readonly HeapDrawSpec[];
    if (arr.length > 0) buildFamilyFromSpecs(arr);
    sceneObj.evaluateAlways(AdaptiveToken.top, (tok) => {
      for (const d of arr) addDrawImpl(d, tok);
    });
  } else {
    asetReader = typeof (initialDraws as { getReader?: unknown }).getReader === "function"
      ? (initialDraws as aset<HeapDrawSpec>).getReader() as unknown as HeapDrawFeed
      : initialDraws as HeapDrawFeed;
    sceneObj.evaluateAlways(AdaptiveToken.top, (tok) => {
      // First drain: snapshot all add-ops, build the family from their
      // effects up front, then run addDraw. Subsequent drains reuse the
      // family, or register a newly-seen effect's family on the fly
      // (ensureFamilyForSpec, via addDrawImpl).
      if (!familyBuilt) {
        const reader = asetReader!;
        const delta = reader.getChanges(tok);
        const adds: HeapDrawSpec[] = [];
        const remaining: { value: HeapDrawSpec; count: number }[] = [];
        delta.iter((op) => {
          remaining.push(op);
          if (op.count > 0) adds.push(op.value);
        });
        if (adds.length > 0) buildFamilyFromSpecs(adds);
        for (const op of remaining) {
          if (op.count > 0) {
            const id = addDrawImpl(op.value, tok);
            specToDrawId.set(op.value, id);
          } else {
            const id = specToDrawId.get(op.value);
            if (id !== undefined) {
              removeDraw(id);
              specToDrawId.delete(op.value);
            }
          }
        }
      } else {
        drainAsetWith(tok);
      }
    });
  }

  // ─── Heap compaction (attribute arena + index buffer) ────────────
  /**
   * Compact every arena/index chunk whose fragmentation waste crosses the
   * floor (or unconditionally when `force`), then re-seat EVERY cached ref so
   * the relocated allocations stay addressable. Attribute arena:
   *   • uniform-pool entries (`pool.remapRefs`)
   *   • §7 derived-uniform record handles (`derivedScene.remapHostHeap`)
   *   • modes partition master refs (`partitionScene.remapUniformRefs`)
   *   • drawHeader cells + the Pos/Nor caches (re-`packBucketHeader`)
   * Index buffer (ref = `allocBase + slice`, held in the drawTable / partition
   * master + IndexPool entry):
   *   • per-draw `indexStart` in the CPU drawTable or partition master
   *   • `localEntries[slot].firstIndex` + IndexPool entry base
   * Must run with the buffers current (we flush first) and before the
   * per-bucket header / drawTable flush so the re-seated records upload.
   */
  // Per-scene ref re-seat after the shared store relocates regions. Registered
  // with `storage`; the store calls it (for THIS scene + any others sharing the
  // store) inside `storage.compact`. Re-seats derived records, partition master
  // refs, drawHeader cells, and index `_indexStart` — everything this scene
  // caches that points into the arena. (The storage-level uniform/index pools
  // are re-seated by the store itself, around this call.)
  function applyRemap(chunkIdx: number, remapIn: ReadonlyMap<number, number>): void {
    // `remapIn` maps allocation starts. A column-backed uniform's header
    // cell (and whatever was told that address: the partition kernel's
    // uniform refs, §7's host offsets) points INSIDE an allocation, so
    // those interior addresses are added for the consumers that match by
    // exact address. The per-draw refs below hold allocation starts and
    // use the same map.
    let remap = remapIn;
    for (const bucket of buckets) {
      if (bucket.chunkIdx !== chunkIdx) continue;
      for (const localSlot of bucket.drawSlots) {
        const deltas = bucket.localRefDeltas[localSlot];
        const refs = bucket.localPerDrawRefs[localSlot];
        if (deltas === undefined || refs === undefined) continue;
        for (let i = 0; i < deltas.length; i++) {
          const d = deltas[i]!;
          if (d === 0 || refs[i]! < 0) continue;
          const nn = remapIn.get(refs[i]!);
          if (nn === undefined) continue;
          if (remap === remapIn) remap = new Map(remapIn);
          (remap as Map<number, number>).set(refs[i]! + d, nn + d);
        }
      }
    }
    if (derivedScene !== undefined) {
      // §7 handles store DATA offsets (ref + header pad), not header refs.
      const dataRemap = new Map<number, number>();
      for (const [o, n] of remap) {
        dataRemap.set(o + ALLOC_HEADER_PAD_TO, n + ALLOC_HEADER_PAD_TO);
      }
      derivedScene.remapHostHeap(chunkIdx, dataRemap);
    }
    {
      for (const bucket of buckets) {
        if (bucket.chunkIdx !== chunkIdx) continue;
        if (bucket.gpuRouted && bucket.partitionScene !== undefined) {
          if (bucket.partitionScene.remapUniformRefs(remap) > 0) {
            bucket.partitionDirty = true;
          }
        }
        for (const localSlot of bucket.drawSlots) {
          // (a) Index region re-seat. Index data is an attr-arena region now,
          // so it relocates in THIS pass. Its draw stores `_indexStart` (an
          // element offset = allocBase + slice) in the drawTable / partition
          // master; shift it by the region's element delta. Independent of the
          // uniform re-seat below (a slot's indices may move while its uniforms
          // don't), so it runs before the `changed` gate.
          const drawId = bucket.localToDrawId[localSlot];
          if (drawId !== undefined) {
            const iav = drawIdToIndexAval[drawId];
            const oldRef = iav !== undefined ? indexPool.baseFor(iav, chunkIdx) : undefined;
            const newRef = oldRef !== undefined ? remap.get(oldRef) : undefined;
            const entry = bucket.localEntries[localSlot];
            if (oldRef !== undefined && newRef !== undefined && entry !== undefined) {
              const newStart = entry.firstIndex + ((newRef - oldRef) >> 2);
              entry.firstIndex = newStart;
              if (bucket.gpuRouted && bucket.partitionScene !== undefined) {
                const recIdx = bucket.drawIdToRecord?.get(drawId);
                if (recIdx !== undefined) {
                  bucket.partitionScene.setRecordIndexStart(recIdx, newStart);
                  bucket.partitionDirty = true;
                }
              } else {
                const slotIdx = drawIdToSlotIdx[drawId];
                const slot = slotIdx !== undefined ? bucket.slots[slotIdx] : bucket.slots[0];
                const recIdx = slot?.slotToRecord[localSlot];
                if (slot !== undefined && recIdx !== undefined && recIdx >= 0) {
                  slot.drawTableShadow![recIdx * RECORD_U32 + 2] = newStart >>> 0;
                  const off = recIdx * RECORD_BYTES;
                  if (off < slot.drawTableDirtyMin) slot.drawTableDirtyMin = off;
                  if (off + RECORD_BYTES > slot.drawTableDirtyMax) slot.drawTableDirtyMax = off + RECORD_BYTES;
                  // The upload overwrites the records' first emits, which only the GPU has: scan again.
                  slot.scanDirty = true;
                }
              }
            }
          }
          // (b) Uniform/attr drawHeader cells (+ Pos/Nor caches).
          const refs = bucket.localPerDrawRefs[localSlot];
          if (refs === undefined) continue;
          let changed = false;
          for (let i = 0; i < refs.length; i++) {
            const ref = refs[i]!;
            if (ref < 0) continue;
            const fld = bucket.layout.drawHeaderFields[i]!;
            // Inline header values (PickId/__layoutId) are NOT arena
            // refs — a numeric collision with an old offset must not
            // remap them.
            if (fld.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(fld.name)) continue;
            const nn = remap.get(ref);
            if (nn !== undefined) { refs[i] = nn; changed = true; }
          }
          if (!changed) continue;
          const pr = bucket.posFieldIdx >= 0 ? refs[bucket.posFieldIdx]! : -1;
          const nr = bucket.norFieldIdx >= 0 ? refs[bucket.norFieldIdx]! : -1;
          bucket.localPosRefs[localSlot] = pr < 0 ? undefined : pr;
          bucket.localNorRefs[localSlot] = nr < 0 ? undefined : nr;
          packBucketHeader(bucket, localSlot, refs, bucket.localLayoutIds[localSlot] ?? 0);
          if (bucket.isAtlasBucket) packAtlasTextures(bucket, localSlot);
          const byteOff = localSlot * bucket.layout.drawHeaderBytes;
          if (byteOff < bucket.headerDirtyMin) bucket.headerDirtyMin = byteOff;
          const end = byteOff + bucket.layout.drawHeaderBytes;
          if (end > bucket.headerDirtyMax) bucket.headerDirtyMax = end;
        }
      }
    }
  }

  // Register this scene as a consumer of the (possibly shared) store, so a
  // compaction — triggered by THIS scene or any other sharing the store —
  // re-seats this scene's refs. Disposed in `dispose()`.
  const storageReg = storage.register({ applyRemap });

  // ─── Compaction (delegates to the shared store) ──────────────────
  function runCompaction(force: boolean): void {
    const compacted = storage.compact(device, compactionWasteFloor, force);
    stats.compactions += compacted;
    // update() flushes the re-seated drawHeaders via its own per-bucket loop
    // right after this returns; the forced (test) path runs outside update(),
    // so it flushes this scene's dirtied headers itself.
    if (force) {
      for (const bucket of buckets) {
        if (bucket.headerDirtyMax > bucket.headerDirtyMin) {
          device.queue.writeBuffer(
            bucket.drawHeap.buffer, bucket.headerDirtyMin,
            bucket.drawHeaderStaging.buffer,
            bucket.drawHeaderStaging.byteOffset + bucket.headerDirtyMin,
            bucket.headerDirtyMax - bucket.headerDirtyMin,
          );
          bucket.headerDirtyMin = Infinity;
          bucket.headerDirtyMax = 0;
        }
      }
    }
  }

  // ─── update / encodeIntoPass / frame / dispose ───────────────────
  /**
   * CPU-side data refresh: drain pending aset deltas, repack any
   * pool-tracked aval that marked since last frame, re-write any
   * bucket headers that the drawHeap grew under. After this returns,
   * the GPU state mirrors the current adaptive snapshot — caller is
   * free to encode draws.
   */
  function update(token: AdaptiveToken): void {
    let totalDirtyBytes = 0;
    sceneObj.evaluateAlways(token, (tok) => {
      drainAsetWith(tok);

      // User storage buffers that marked (e.g. the OIT head buffer
      // reallocating on a resize) invalidate the bucket's bind groups.
      for (const b of buckets) {
        if (!b.storageDirty) continue;
        b.storageDirty = false;
        for (let i = 0; i < b.slots.length; i++) {
          b.slots[i]!.bindGroup = buildBucketBindGroup(b, i);
        }
      }

      // 0. Reactive rebucket: any RO whose PipelineState modeKey
      //    changed since last frame moves to its new bucket.
      //    `dirtyModeKeyDrawIds` was populated by ModeKeyTracker's
      //    onDirty callbacks (one per leaf aval per RO). Calling
      //    `recompute()` here re-snapshots the descriptor and tells
      //    us whether the modeKey actually changed (vs the aval just
      //    being marked-but-equal). If the key changed, we remove +
      //    re-add the RO via the retained spec; addDraw routes it to
      //    the correct (new) bucket via the value-keyed lookup.
      if (dirtyModeKeyDrawIds.size > 0) {
        const dirty = [...dirtyModeKeyDrawIds];
        dirtyModeKeyDrawIds.clear();

        // Phase 5c.2 reslot pass. For each dirty drawId whose
        // tracker.modeKey changed:
        //   1. Find its bucket + current slot.
        //   2. ensureSlot for the new modeKey (within the same bucket).
        //   3. Move the record from oldSlot.drawTable to
        //      newSlot.drawTable (swap-pop + push). Bucket-shared
        //      drawHeap + pool entries stay put.
        //   4. Update drawIdToSlotIdx.
        // No bucket rename, no createRenderPipeline (pre-warm + cache
        // mean ensureSlot is a hit). No removeDraw+addDraw arena
        // churn.

        for (const drawId of dirty) {
          const tracker = drawIdToModeTracker[drawId];
          if (tracker === undefined) continue;
          // A topology that changed between a strip and a list (or
          // between the two strips) needs other index data, not just
          // another slot: take the draw out and add it again, under
          // its id.
          const original = drawIdToSpec[drawId];
          if (original !== undefined && stripKindOfSpec(original) !== drawIdToStripKind[drawId]) {
            removeDraw(drawId);
            addDrawImpl(original, tok, drawId);
            continue;
          }
          const bucket = drawIdToBucket[drawId];
          // Phase 5c.3: GPU-routed buckets never reslot CPU-side.
          // The partition kernel handles re-routing per frame.
          // Just mark the bucket so the next encodeComputePrep
          // dispatches partition.
          if (bucket !== undefined && bucket.gpuRouted) {
            bucket.partitionDirty = true;
            continue;
          }
          const oldKey = tracker.modeKey;
          if (!tracker.recompute()) continue;
          if (tracker.modeKey === oldKey) continue;

          const localSlot = drawIdToLocalSlot[drawId];
          const oldSlotIdx = drawIdToSlotIdx[drawId];
          if (bucket === undefined || localSlot === undefined || oldSlotIdx === undefined) continue;

          const newSlot = ensureSlot(bucket, tracker.descriptor);
          const newSlotIdx = bucket.slots.indexOf(newSlot);
          if (newSlotIdx === oldSlotIdx) continue;

          // Swap-pop from old slot's drawTable.
          const oldSlot = bucket.slots[oldSlotIdx]!;
          const entry = bucket.localEntries[localSlot];
          const oldRecIdx = oldSlot.slotToRecord[localSlot]!;
          const lastRecIdx = oldSlot.recordCount - 1;
          const oldShadow = oldSlot.drawTableShadow!;
          // Read the EFFECTIVE indexCount from the old slot's drawTable
          // shadow — for an active=false draw this is already 0, so the
          // emit accounting on the OLD slot must NOT subtract the
          // original (entry.indexCount) which would double-decrement and
          // also pin the carried-over count below.
          const effectiveIndexCount = oldShadow[oldRecIdx * RECORD_U32 + 3]!;
          const effectiveInstanceCount = oldShadow[oldRecIdx * RECORD_U32 + 4]!;
          const emit = effectiveIndexCount * effectiveInstanceCount;
          if (oldRecIdx !== lastRecIdx) {
            const dst = oldRecIdx * RECORD_U32;
            const src = lastRecIdx * RECORD_U32;
            oldShadow[dst + 0] = 0;
            oldShadow[dst + 1] = oldShadow[src + 1]!;
            oldShadow[dst + 2] = oldShadow[src + 2]!;
            oldShadow[dst + 3] = oldShadow[src + 3]!;
            oldShadow[dst + 4] = oldShadow[src + 4]!;
            const movedLocal = oldSlot.recordToSlot[lastRecIdx]!;
            oldSlot.slotToRecord[movedLocal] = oldRecIdx;
            oldSlot.recordToSlot[oldRecIdx] = movedLocal;
            const off = oldRecIdx * RECORD_BYTES;
            if (off < oldSlot.drawTableDirtyMin) oldSlot.drawTableDirtyMin = off;
            if (off + RECORD_BYTES > oldSlot.drawTableDirtyMax) oldSlot.drawTableDirtyMax = off + RECORD_BYTES;
          }
          oldSlot.slotToRecord[localSlot] = -1;
          oldSlot.recordToSlot[lastRecIdx] = -1;
          oldSlot.recordCount = lastRecIdx;
          oldSlot.totalEmitEstimate = Math.max(0, oldSlot.totalEmitEstimate - emit);
          oldSlot.scanDirty = true;

          // Push into new slot's drawTable.
          const newRecIdx = newSlot.recordCount;
          const dtBuf = newSlot.drawTableBuf!;
          const byteOff = newRecIdx * RECORD_BYTES;
          dtBuf.ensureCapacity(byteOff + RECORD_BYTES);
          dtBuf.setUsed(Math.max(dtBuf.usedBytes, byteOff + RECORD_BYTES));
          const needBlocks = Math.max(1, Math.ceil((newRecIdx + 1) / SCAN_TILE_SIZE));
          newSlot.blockSumsBuf!.ensureCapacity(needBlocks * 4);
          newSlot.blockOffsetsBuf!.ensureCapacity(needBlocks * 4);
          const newShadow = newSlot.drawTableShadow!;
          newShadow[newRecIdx * RECORD_U32 + 0] = 0;
          newShadow[newRecIdx * RECORD_U32 + 1] = localSlot;
          newShadow[newRecIdx * RECORD_U32 + 2] = entry !== undefined ? entry.firstIndex : 0;
          // Carry over the EFFECTIVE indexCount (read from oldShadow
          // above) so an active=false draw remains hidden after the
          // reslot. Using entry.indexCount here was the bug: it always
          // wrote the ORIGINAL count, resurrecting hidden draws every
          // time a mode-key flip moved them between slots.
          newShadow[newRecIdx * RECORD_U32 + 3] = effectiveIndexCount;
          newShadow[newRecIdx * RECORD_U32 + 4] = effectiveInstanceCount;
          newSlot.recordCount = newRecIdx + 1;
          newSlot.slotToRecord[localSlot] = newRecIdx;
          newSlot.recordToSlot[newRecIdx] = localSlot;
          if (byteOff < newSlot.drawTableDirtyMin) newSlot.drawTableDirtyMin = byteOff;
          if (byteOff + RECORD_BYTES > newSlot.drawTableDirtyMax) newSlot.drawTableDirtyMax = byteOff + RECORD_BYTES;
          newSlot.totalEmitEstimate += emit;
          const newNumTiles = Math.max(1, Math.ceil(newSlot.totalEmitEstimate / TILE_K));
          newSlot.firstDrawInTileBuf!.ensureCapacity((newNumTiles + 1) * 4);
          newSlot.scanDirty = true;

          drawIdToSlotIdx[drawId] = newSlotIdx;
        }
      }

      // 1c. HeapDrawSpec.active drain — flip drawTable.indexCount
      //     between origIndexCount (visible) and 0 (hidden) for any RO
      //     whose active aval ticked since last frame. Set is small in
      //     steady state (only the ROs whose visibility actually
      //     changed). No pool / arena / freelist activity.
      if (activeDirty.size > 0) {
        for (const did of activeDirty) {
          const av = drawIdToActiveAval.get(did);
          if (av === undefined) continue;
          const a = av.getValue(tok);
          const orig = drawIdToOrigIndexCount.get(did) ?? 0;
          setEffectiveIndexCount(did, a ? orig : 0);
          // (before the pool drain: avals set aside while hidden are
          // re-queued and drained below, this update)
          setDrawActive(did, a);
        }
        activeDirty.clear();
      }

      // 1. Pool: re-pack any aval whose value changed since last frame.
      //    One writeBuffer per dirty aval, regardless of how many draws
      //    reference it — sharing pays off here.
      if (allocDirty.size > 0) {
        // aval → (chunkIdx → newRef) for allocations the sized repack
        // moved (payload grew/shrank → realloc'd within the chunk).
        let movedByAval: Map<aval<unknown>, Map<number, number>> | undefined;
        for (const av of allocDirty) {
          // used by inactive draws only: set aside, unread
          if (!activeUses.has(av)) { deferredAlloc.add(av); continue; }
          const moved = pool.repack(device, arena.attrs, av, av.getValue(tok));
          ruleInputsChanged = true;
          totalDirtyBytes += pool.totalDataBytes(av);
          if (moved !== undefined) {
            for (const m of moved) {
              let byChunk = (movedByAval ??= new Map()).get(m.av);
              if (byChunk === undefined) { byChunk = new Map(); movedByAval.set(m.av, byChunk); }
              byChunk.set(m.chunkIdx, m.newRef);
            }
          }
        }
        allocDirty.clear();
        stats.deferredAvals = deferredAlloc.size;
        if (movedByAval !== undefined) {
          // Re-seat every drawHeader field whose aval's allocation
          // moved. Matched by AVAL IDENTITY via the parallel
          // `localPerDrawAvalFieldIdx` — never by numeric offset (a
          // released offset can be re-issued to a DIFFERENT aval in
          // this same drain). Mirrors the compaction remap loop.
          for (const bucket of buckets) {
            for (const localSlot of bucket.drawSlots) {
              const avals = bucket.localPerDrawAvals[localSlot];
              const fidx = bucket.localPerDrawAvalFieldIdx[localSlot];
              const refs = bucket.localPerDrawRefs[localSlot];
              if (avals === undefined || fidx === undefined || refs === undefined) continue;
              let changed = false;
              for (let i = 0; i < avals.length; i++) {
                const byChunk = movedByAval.get(avals[i]!);
                if (byChunk === undefined) continue;
                const nn = byChunk.get(bucket.chunkIdx);
                if (nn === undefined) continue;
                if (bucket.gpuRouted) {
                  throw new Error(
                    "heapScene: payload realloc under a GPU-routed (derived-modes) bucket is not supported yet",
                  );
                }
                if (refs[fidx[i]!]! !== nn) { refs[fidx[i]!] = nn; changed = true; }
              }
              if (!changed) continue;
              const pr = bucket.posFieldIdx >= 0 ? refs[bucket.posFieldIdx]! : -1;
              const nr = bucket.norFieldIdx >= 0 ? refs[bucket.norFieldIdx]! : -1;
              bucket.localPosRefs[localSlot] = pr < 0 ? undefined : pr;
              bucket.localNorRefs[localSlot] = nr < 0 ? undefined : nr;
              packBucketHeader(bucket, localSlot, refs, bucket.localLayoutIds[localSlot] ?? 0);
              if (bucket.isAtlasBucket) packAtlasTextures(bucket, localSlot);
              const byteOff = localSlot * bucket.layout.drawHeaderBytes;
              if (byteOff < bucket.headerDirtyMin) bucket.headerDirtyMin = byteOff;
              const end = byteOff + bucket.layout.drawHeaderBytes;
              if (end > bucket.headerDirtyMax) bucket.headerDirtyMax = end;
            }
          }
        }
      }

      // 1g. A count that changed (HeapDrawSpec.geometry): the draw is added
      //     again under its id with the current count (its index and vertex
      //     data follow their own avals).
      if (geometryDirty.size > 0) {
        const ids = [...geometryDirty];
        geometryDirty.clear();
        for (const id of ids) {
          const spec = drawIdToSpec[id];
          if (spec === undefined) continue;
          removeDraw(id);
          addDrawImpl(spec, tok, id);
        }
      }

      // 1d. HeapDrawSpec.instanceCount aval drain — write the new
      //     count into drawTable word 4 (emit = indexCount × count;
      //     0 draws nothing). One record write + re-scan per tick.
      if (countDirty.size > 0) {
        for (const did of countDirty) {
          const av = drawIdToCountAval.get(did);
          if (av === undefined) continue;
          setEffectiveInstanceCount(did, Math.max(0, av.getValue(tok) | 0));
        }
        countDirty.clear();
      }

      // 1b. Atlas-texture aval reactivity: an `aval<ITexture>` that
      //     drives an atlas placement was marked. Repack the pool entry
      //     and rewrite the drawHeader fields of every (bucket, slot)
      //     referencing this aval. The replaced HeapTextureSet's
      //     `release` closure points at the OLD pool ref — that's
      //     fine, it still resolves correctly under the pool's
      //     ref-by-id lookup; we replace it with a closure over the
      //     new ref so removeDraw frees the right one.
      if (atlasAvalDirty.size > 0) {
        for (const av of atlasAvalDirty) {
          const refs = atlasAvalRefs.get(av);
          if (refs === undefined || refs.length === 0) continue;
          const newTex = av.getValue(tok);
          const acq = refs[0]!.repack(newTex);
          // Atlas full → the texture keeps its current sub-rect this cycle; the
          // draw shows the previous pixels rather than the pass dying.
          if (acq === null) continue;
          for (const r of [...refs]) {
            const bound = r.bucket.localAtlasTextures[r.localSlot]?.[r.k];
            if (bound === undefined) continue;
            const cur = bound.set;
            if (soloIdOf(acq.page) !== soloIdOf(r.bucket.soloPage)) {
              // another page kind: the draw moves bucket (below)
              retargetAtlas(r.bucket, r.localSlot, cur, acq);
              continue;
            }
            const newTextures: HeapTextureSet & { kind: "atlas" } = {
              kind: "atlas",
              format: acq.page.format,
              pageId: acq.pageId,
              origin: acq.origin,
              size: acq.size,
              numMips: acq.numMips,
              sampler: r.sampler,
              page: acq.page,
              poolRef: acq.ref,
              release: cur.release,
              sourceAval: av,
              repack: r.repack,
            };
            bound.set = newTextures;
            packAtlasTextureFields(r.bucket, r.localSlot, newTextures, bound.binding);
            const byteOff = r.localSlot * r.bucket.layout.drawHeaderBytes;
            if (byteOff < r.bucket.headerDirtyMin) r.bucket.headerDirtyMin = byteOff;
            const end = byteOff + r.bucket.layout.drawHeaderBytes;
            if (end > r.bucket.headerDirtyMax) r.bucket.headerDirtyMax = end;
            totalDirtyBytes += r.bucket.layout.drawHeaderBytes;
          }
        }
        atlasAvalDirty.clear();
      }

      // 1e. Atlas placements lost with an out-of-memory layer: place again.
      totalDirtyBytes += replaceLostAtlasPlacements();

      // 1f. Draws whose texture moved between page kinds: added again, so
      //     they land in the bucket of their page.
      if (soloMoves.size > 0) {
        const moves = [...soloMoves];
        soloMoves.clear();
        for (const drawId of moves) {
          const spec = drawIdToSpec[drawId];
          if (spec === undefined) continue;
          removeDraw(drawId);
          addDrawImpl(spec, tok, drawId);
        }
      }
      // solo pages no draw holds any more go now (no LRU for them)
      atlasPool?.freeIdleSolo();

      // 2. Per-bucket: (rare) header re-pack — only fires when the
      //    bucket's drawHeap GrowBuffer reallocated and we need to
      //    re-write all live slots into the new staging mirror.
      for (const bucket of buckets) {
        if (bucket.dirty.size === 0) continue;
        for (const localSlot of bucket.dirty) {
          const refs = bucket.localPerDrawRefs[localSlot];
          if (refs === undefined) continue;
          packBucketHeader(bucket, localSlot, refs, bucket.localLayoutIds[localSlot] ?? 0);
          if (bucket.isAtlasBucket) packAtlasTextures(bucket, localSlot);
          const byteOff = localSlot * bucket.layout.drawHeaderBytes;
          if (byteOff < bucket.headerDirtyMin) bucket.headerDirtyMin = byteOff;
          const end = byteOff + bucket.layout.drawHeaderBytes;
          if (end > bucket.headerDirtyMax) bucket.headerDirtyMax = end;
          totalDirtyBytes += bucket.layout.drawHeaderBytes;
        }
        bucket.dirty.clear();
      }
    });
    stats.drawBytes = totalDirtyBytes;

    // ─── Flush staged uploads (one writeBuffer per dirty range) ──────
    // Replaces N small writeBuffer calls (per addDraw, per dirty alloc,
    // per dirty header slot) with at most one per logical buffer. At
    // initial population for 10K ROs this collapses ~30K calls into
    // ~5 (arena, indices, plus one per bucket).
    arena.attrs.flush(device);

    // ─── Waste-triggered attribute-arena compaction ─────────────────
    // Relocate live allocations to the front of each chunk once
    // fragmentation waste crosses the floor — exact-size freelist reuse
    // can't reclaim a drifting size distribution, so the arena would
    // otherwise ratchet to its high-water forever. Runs AFTER the arena
    // flush (GPU buffer current) and BEFORE the header flush (so the
    // re-seated drawHeaders upload below). Indices live in a separate
    // buffer and are not compacted here.
    if (enableCompaction) runCompaction(false);

    for (const bucket of buckets) {
      if (bucket.headerDirtyMax > bucket.headerDirtyMin) {
        device.queue.writeBuffer(
          bucket.drawHeap.buffer, bucket.headerDirtyMin,
          bucket.drawHeaderStaging.buffer,
          bucket.drawHeaderStaging.byteOffset + bucket.headerDirtyMin,
          bucket.headerDirtyMax - bucket.headerDirtyMin,
        );
        bucket.headerDirtyMin = Infinity;
        bucket.headerDirtyMax = 0;
      }
      // Phase 5c.2: each slot has its own drawTable + shadow. Upload
      // the dirty range of every slot, not just slots[0].
      // Phase 5c.3: GPU-routed buckets skip this entirely — the
      // partition kernel writes slot drawTables directly each frame.
      if (bucket.gpuRouted) continue;
      for (const slot of bucket.slots) {
        if (slot.drawTableDirtyMax <= slot.drawTableDirtyMin) continue;
        const shadow = slot.drawTableShadow!;
        device.queue.writeBuffer(
          slot.drawTableBuf!.buffer, slot.drawTableDirtyMin,
          shadow.buffer,
          shadow.byteOffset + slot.drawTableDirtyMin,
          slot.drawTableDirtyMax - slot.drawTableDirtyMin,
        );
        slot.drawTableDirtyMin = Infinity;
        slot.drawTableDirtyMax = 0;
      }
    }
  }

  /**
   * Encode all live bucket draws into an existing render pass. No
   * begin/end — caller owns the pass. Used by both the convenience
   * `frame()` below and (eventually) the hybrid render task.
   */
  function encodeIntoPass(pass: GPURenderPassEncoder): void {
    noteHeapEncode();
    let curBg: GPUBindGroup | null = null;
    for (const b of buckets) {
      // Phase 5c.2: iterate the bucket's slots, drawIndirect per
      // non-empty slot. Empty slots draw zero (skipped to save the
      // setPipeline/setBindGroup overhead).
      for (const slot of b.slots) {
        if (slot.recordCount === 0) continue;
        const bg = slot.bindGroup;
        if (bg !== undefined && bg !== curBg) {
          pass.setBindGroup(0, bg);
          curBg = bg;
        }
        pass.setPipeline(slot.pipeline);
        // WebGL2 has no indirect draw: the count is the CPU's upper bound, and the
        // shader puts what lies past the scan's total outside the clip volume.
        if (gl) pass.draw(slot.totalEmitEstimate);
        else if (slot.indirectBuf !== undefined) pass.drawIndirect(slot.indirectBuf, 0);
      }
    }
  }

  /**
   * Compute prep — must be called BEFORE `beginRenderPass`. For each
   * megacall bucket whose drawTable changed since the last frame: write
   * fresh `params`, rebuild the render bind group if recordCount
   * changed (drawTable view tightened), and dispatch the three-pass
   * Blelloch scan that fills `firstEmit` and the indirect args.
   *
   * Single compute pass over all dirty buckets — pipelines are shared,
   * we just swap the bind group + dispatch shape per bucket.
   */
  function encodeComputePrep(enc: GPUCommandEncoder, token: AdaptiveToken): void {
    noteHeapEncode();
    // §7: derived-uniforms dispatch first — writes into per-bucket
    // drawHeap regions before the scan reads anything. One dispatcher
    // per bucket; constituents are shared so dirty state propagates
    // correctly. O(changed) per dispatcher.
    if (derivedScene !== undefined) {
      const _t0 = performance.now();
      // pullDirty's getValue(t) needs an evaluateAlways scope to
      // re-establish our subscription on the firing avals (getValue
      // adds the evaluating object to the aval's outputs). Without
      // this scope, view changes never propagate again — the scene
      // freezes after one frame.
      let dirty: ReturnType<typeof derivedScene.pullDirty> | undefined;
      sceneObj.evaluateAlways(token, (t) => {
        dirty = derivedScene.pullDirty(t);
      });
      const _t1 = performance.now();
      derivedScene.uploadDirty(dirty!);
      const _t2 = performance.now();
      if (dirty!.size > 0 || redoDerived || derivedScene.recordsChanged) {
        derivedScene.encode(enc);
        ruleInputsChanged = true;
      }
      redoDerived = false;
      const _t3 = performance.now();
      stats.derivedPullMs   = _t1 - _t0;
      stats.derivedUploadMs = _t2 - _t1;
      stats.derivedEncodeMs = _t3 - _t2;
      stats.derivedRecords  = derivedScene.totalRecordCount;
    }
    // A uniform value changed: what the mode rules make of their draws may
    // have changed with it, so the partitions run again.
    if (ruleInputsChanged) {
      ruleInputsChanged = false;
      for (const b of buckets) if (b.gpuRouted) b.partitionDirty = true;
    }
    let anyDirty = false;
    outer: for (const b of buckets) {
      if (b.gpuRouted && b.partitionDirty) { anyDirty = true; break outer; }
      if (bucketCulls(b)) { anyDirty = true; break outer; }
      for (const s of b.slots) {
        if (s.scanDirty) { anyDirty = true; break outer; }
      }
    }
    if (!anyDirty) return;
    // Culling: which records are in view this frame. Its own pass, in
    // front of the scan, which then lets the others emit nothing.
    {
      let cullPass: GPUComputePassEncoder | undefined;
      for (const b of buckets) {
        if (!bucketCulls(b)) continue;
        for (let i = 0; i < b.slots.length; i++) {
          const slot = b.slots[i]!;
          if (slot.recordCount === 0) continue;
          // records added or changed this frame: the draw table the pass reads must be current
          ensureCullPipeline();
          cullPass ??= enc.beginComputePass({ label: "heapScene/cull" });
          encodeCull(cullPass, b, i);
          slot.scanDirty = true;
        }
      }
      cullPass?.end();
    }
    // Phase 5c.3: per GPU-routed bucket — dispatch partition (its own
    // compute pass), then copyBufferToBuffer slot counts into scan
    // paramsBuf. Must happen BEFORE the shared scan pass below.
    for (const b of buckets) {
      if (b.gpuRouted && b.partitionDirty) {
        dispatchPartition(b, enc, token);
      }
    }
    if (glScan !== undefined) {
      for (const b of buckets) {
        for (let i = 0; i < b.slots.length; i++) {
          const slot = b.slots[i]!;
          if (!slot.scanDirty) continue;
          if (slot.renderBoundRecordCount !== slot.recordCount) slot.bindGroup = buildBucketBindGroup(b, i);
          const numRecords = slot.recordCount;
          const culls = bucketCulls(b) && slot.visibleBuf !== undefined;
          device.queue.writeBuffer(slot.paramsBuf!, 0, new Uint32Array([numRecords, 0, culls ? 1 : 0, 0]));
          glScan.encode(enc, {
            drawTable: slot.drawTableBuf!.buffer, visible: culls ? slot.visibleBuf! : noVisibility(), params: slot.paramsBuf!,
            sums64: slot.blockSumsBuf!.buffer, sums4096: slot.blockOffsetsBuf!.buffer,
            prefix: slot.prefixBuf!.buffer, firstDrawInTile: slot.firstDrawInTileBuf!.buffer,
          }, numRecords, Math.max(1, Math.ceil(slot.totalEmitEstimate / TILE_K)));
          slot.scanDirty = false;
        }
      }
      return;
    }
    const pass = enc.beginComputePass({ label: "heapScene/scan" });
    for (const b of buckets) {
      for (let i = 0; i < b.slots.length; i++) {
        const slot = b.slots[i]!;
        if (!slot.scanDirty) continue;
        // Rebuild render bind group if recordCount changed — drawTable
        // binding is sized to recordCount * RECORD_BYTES.
        if (slot.renderBoundRecordCount !== slot.recordCount) {
          slot.bindGroup = buildBucketBindGroup(b, i);
        }
        const numRecords = slot.recordCount;
        const numBlocks = Math.max(1, Math.ceil(numRecords / SCAN_TILE_SIZE));
        device.queue.writeBuffer(
          slot.paramsBuf!, 0,
          new Uint32Array([numRecords, numBlocks, bucketCulls(b) && slot.visibleBuf !== undefined ? 1 : 0, 0]),
        );
        pass.setBindGroup(0, slot.scanBindGroup!);
        pass.setPipeline(scanPipeTile!);
        pass.dispatchWorkgroups(numBlocks, 1, 1);
        pass.setPipeline(scanPipeBlocks!);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.setPipeline(scanPipeAdd!);
        pass.dispatchWorkgroups(numBlocks, 1, 1);
        const SCAN_WG_SIZE = 256;
        const numTilesCap = Math.max(1, Math.ceil(slot.totalEmitEstimate / TILE_K));
        const tileWgs = Math.max(1, Math.ceil((numTilesCap + 1) / SCAN_WG_SIZE));
        pass.setPipeline(scanPipeBuildTileIndex!);
        pass.dispatchWorkgroups(tileWgs, 1, 1);
        slot.scanDirty = false;
      }
    }
    pass.end();
  }

  /**
   * Convenience: open a command encoder + render pass against
   * `framebuffer`, drive update + encodeIntoPass, end pass, submit.
   * For hybrid composition use `update` + `encodeIntoPass` directly.
   */
  function frame(
    framebuffer: import("../core/index.js").IFramebuffer,
    token: AdaptiveToken,
  ): void {
    update(token);
    const colorView = framebuffer.colors.tryFind(colorAttachmentName!)!;
    const depthView = framebuffer.depthStencil;
    const enc = device.createCommandEncoder({ label: "heapScene: encoder" });
    encodeComputePrep(enc, token);
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: colorView,
        clearValue: { r: 0.07, g: 0.07, b: 0.08, a: 1.0 },
        loadOp: "clear", storeOp: "store",
      }],
      ...(depthView !== undefined && depthFormat !== undefined ? {
        depthStencilAttachment: {
          view: depthView,
          depthClearValue: 1.0,
          depthLoadOp: "clear", depthStoreOp: "store",
        } satisfies GPURenderPassDepthStencilAttachment,
      } : {}),
    });
    encodeIntoPass(pass);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  function destroyBucketResources(b: Bucket): void {
    b.drawHeap.destroy();
    for (const slot of b.slots) {
      slot.drawTableBuf?.destroy();
      slot.blockSumsBuf?.destroy();
      slot.blockOffsetsBuf?.destroy();
      slot.firstDrawInTileBuf?.destroy();
      slot.prefixBuf?.destroy();
      slot.indirectBuf?.destroy();
      slot.visibleBuf?.destroy();
      slot.cullParamsBuf?.destroy();
      slot.paramsBuf?.destroy();
    }
  }

  /**
   * Remove an empty bucket from the scene's bucket list + key index +
   * destroy its GPU resources. Called from removeDraw when an RO's
   * removal leaves the bucket with zero live slots — common after
   * reactive PS rebucket leaves the source bucket empty.
   */
  function gcBucket(b: Bucket): void {
    if (b.drawSlots.size !== 0) return;
    const idx = buckets.indexOf(b);
    if (idx >= 0) buckets.splice(idx, 1);
    for (const [k, v] of bucketByKey) {
      if (v === b) { bucketByKey.delete(k); break; }
    }
    destroyBucketResources(b);
  }

  function dispose(): void {
    offRestored?.();
    // The pool's listeners close over this scene: left in the global, a
    // disposed scene stays reachable until the next scene replaces it.
    const g = globalThis as Record<string, unknown>;
    if (atlasPool !== undefined && g.__wombatAtlasPool === atlasPool) delete g.__wombatAtlasPool;
    // Stop receiving compaction remaps and growth for the shared store.
    storageReg.dispose();
    for (const s of arenaSubs) s.dispose();
    // Shared storage: release this scene's allocations so the shared pool's
    // refcounts stay correct (another scene may still hold the same regions),
    // but don't destroy the buffers — the storage owner does that. Private
    // storage: the whole arena is torn down wholesale, so per-draw release is
    // unnecessary.
    if (!ownsStorage) {
      for (let drawId = 0; drawId < drawIdToBucket.length; drawId++) {
        if (drawIdToBucket[drawId] !== undefined) removeDraw(drawId);
      }
      // What this scene alone held is free now (another camera's frame let
      // go of): compact and give the room back, now — the scenes left may not
      // update for a while (nothing of theirs changed), and until one does the
      // arena would hold this scene's peak. Safe outside a frame: every scene
      // updates (flushing what the compaction re-seated) before it draws.
      if (enableCompaction) storage.compact(device, compactionWasteFloor, false);
    }
    for (const b of buckets) destroyBucketResources(b);
    if (ownsStorage) storage.dispose();
  }

  // Test-only escape hatch for inspecting megacall bucket state. Not
  // part of the public API surface — keep cast at use-site.
  const _debug = {
    /** Force a full heap compaction pass (attribute arena + index buffer)
     *  regardless of the waste heuristics (bypasses the floor + 50%-live
     *  gate), re-seat all refs, flush. Returns residual waste afterwards in
     *  bytes (attr bytes + index elements×4; 0 when fully packed). Test-only —
     *  drives relocation deterministically without engineering megabytes of
     *  fragmentation. Callers should `update()` afterward to flush drawTables /
     *  re-dispatch the partition (the render path does this). */
    forceCompact(): number {
      runCompaction(true);
      return arena.attrs.totalWasteBytes();
    },
    /** Current arena fragmentation waste (bytes) — covers uniforms,
     *  attributes, and index regions (all one arena now). */
    attrWasteBytes(): number { return arena.attrs.totalWasteBytes(); },
    /** Number of arena chunks (pages) currently open. >1 means group
     *  placement rolled past one buffer cap. */
    pageCount(): number { return arena.attrs.chunkCount; },
    bucketsForTest(): readonly {
      indirectBuf: GPUBuffer | undefined;
      drawTableBuf: GPUBuffer | undefined;
      firstDrawInTileBuf: GPUBuffer | undefined;
      /** WebGL2 only: the scan's result (element 0 the total, 1 + r record r's first emit). */
      prefixBuf: GPUBuffer | undefined;
      totalEmitEstimate: number;
      recordCount: number;
      layout: BucketLayout;
      /** The draw headers as last packed (one `layout.drawHeaderBytes` block per local slot). */
      drawHeaderStaging: Float32Array;
    }[] {
      return buckets.map(b => ({
        indirectBuf: b.slots[0]!.indirectBuf,
        drawTableBuf: b.slots[0]!.drawTableBuf?.buffer,
        firstDrawInTileBuf: b.slots[0]!.firstDrawInTileBuf?.buffer,
        prefixBuf: b.slots[0]!.prefixBuf?.buffer,
        totalEmitEstimate: b.slots[0]!.totalEmitEstimate,
        recordCount: b.slots[0]!.recordCount,
        layout: b.layout,
        drawHeaderStaging: b.drawHeaderStaging,
      }));
    },
    /** How many draws were added by a draw plan (HeapDrawSpec.shape). */
    plannedAdds(): number { return __plannedAdds; },
    /**
     * The CPU side of everything a draw's placement decides, as plain
     * data: per bucket (by label) the header words of its live slots and
     * each slot's draw records, plus the pools' use counts. Two scenes fed
     * the same draws in the same order must agree on it.
     */
    stateForTest(): unknown {
      const out = buckets.map((b) => {
        const words = b.layout.drawHeaderBytes / 4;
        const u32 = new Uint32Array(b.drawHeaderStaging.buffer, b.drawHeaderStaging.byteOffset, b.drawHeaderStaging.length);
        const headers: Record<number, number[]> = {};
        for (const ls of [...b.drawSlots].sort((x, y) => x - y)) headers[ls] = Array.from(u32.subarray(ls * words, (ls + 1) * words));
        return {
          label: b.label, cullCount: b.cullCount, headers,
          slots: b.slots.map((sl) => ({
            records: sl.recordCount,
            table: Array.from(sl.drawTableShadow!.subarray(0, sl.recordCount * RECORD_U32)),
            emit: sl.totalEmitEstimate,
          })),
        };
      }).sort((x, y) => x.label < y.label ? -1 : x.label > y.label ? 1 : 0);
      return { buckets: out, uniformUses: pool.debugUses(), indexUses: indexPool.debugUses(), draws: stats.totalDraws };
    },
    /** §7 debug: bucket drawHeap GPU buffers. */
    drawHeapBufsForTest(): readonly GPUBuffer[] {
      return buckets.map(b => b.drawHeap.buffer);
    },
    /** Download arena + drawHeaps + drawTables + indices and validate
     *  the heap renderer's invariants:
     *    1. drawHeader refs land inside arena.
     *    2. drawTable rows (firstEmit, drawIdx, indexStart, indexCount,
     *       instanceCount) reference valid slots / indices / instances.
     *    3. firstEmit is a correct prefix-sum of `indexCount *
     *       instanceCount` over drawTable rows in record-index order.
     *    4. Index range [indexStart, indexStart+indexCount) lies within
     *       arena.indices.buffer.
     *  Returns a list of issue strings + counters. Async, safe to
     *  call any frame.
     */
    async validateHeap(): Promise<{
      arenaBytes: number;
      issues: string[];
      okRefs: number;
      badRefs: number;
      drawTableRows: number;
      drawTableErrs: number;
      prefixSumErrs: number;
      attrAllocsChecked: number;
      attrAllocsBad: number;
      tilesChecked: number;
      tilesBad: number;
      vidChecks: number;
      vidBad: number;
      indicesHash: string;
    }> {
      const issues: string[] = [];
      let okRefs = 0, badRefs = 0;
      let drawTableRows = 0, drawTableErrs = 0, prefixSumErrs = 0;
      let attrAllocsChecked = 0, attrAllocsBad = 0;
      let tilesChecked = 0, tilesBad = 0;
      let vidChecks = 0, vidBad = 0;
      const push = (s: string) => { if (issues.length < 60) issues.push(s); };
      // §3 v1: validateHeap currently only diagnoses chunk 0 — a
      // multi-chunk-aware validator needs per-bucket-chunkIdx
      // staging which is a bigger refactor; assert for now so
      // multi-chunk callers don't get false-passes.
      if (arena.attrs.chunkCount > 1) {
        throw new Error(
          "heapScene/validateHeap: multi-chunk arenas not yet supported by this validator (chunk-0-only). " +
          "Run with the default chunk cap (no second chunk opened) for now.",
        );
      }
      const arenaSize = arena.attrs.chunk(0).buffer.size;
      const indicesSize = arenaSize; // indices live in the attr arena now

      const enc = device.createCommandEncoder({ label: "validateHeap" });
      const stage = (src: GPUBuffer, size: number): GPUBuffer => {
        const c = device.createBuffer({
          size: size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        enc.copyBufferToBuffer(src, 0, c, 0, size);
        return c;
      };

      const arenaCopy = stage(arena.attrs.chunk(0).buffer, arenaSize);
      const indicesCopy = arenaCopy; // same buffer; _indexStart is an element offset into it
      type DC = {
        bucket: typeof buckets[number];
        drawHeap: GPUBuffer;
        drawTable?: GPUBuffer;
        firstDrawInTile?: GPUBuffer;
        indirect?: GPUBuffer;
        numTiles: number;
      };
      const TILE_K_LOCAL = 64;
      const dcs: DC[] = [];
      for (const b of buckets) {
        const dhSize = Math.min(b.drawHeap.buffer.size, b.slots[0]!.recordCount * b.layout.drawHeaderBytes);
        if (dhSize === 0) continue;
        const dh = stage(b.drawHeap.buffer, dhSize);
        const dt = b.slots[0]!.drawTableBuf !== undefined && b.slots[0]!.recordCount > 0
          ? stage(b.slots[0]!.drawTableBuf.buffer, b.slots[0]!.recordCount * RECORD_BYTES)
          : undefined;
        const totalEmit = b.slots[0]!.totalEmitEstimate;
        const numTiles = totalEmit > 0 ? Math.ceil(totalEmit / TILE_K_LOCAL) : 0;
        const fdt = b.slots[0]!.firstDrawInTileBuf !== undefined && numTiles > 0
          ? stage(b.slots[0]!.firstDrawInTileBuf.buffer, Math.min(b.slots[0]!.firstDrawInTileBuf.buffer.size, (numTiles + 1) * 4))
          : undefined;
        const ind = b.slots[0]!.indirectBuf !== undefined ? stage(b.slots[0]!.indirectBuf, 16) : undefined;
        dcs.push({
          bucket: b, drawHeap: dh, numTiles,
          ...(dt !== undefined ? { drawTable: dt } : {}),
          ...(fdt !== undefined ? { firstDrawInTile: fdt } : {}),
          ...(ind !== undefined ? { indirect: ind } : {}),
        });
      }
      device.queue.submit([enc.finish()]);

      await arenaCopy.mapAsync(GPUMapMode.READ);
      // indicesCopy may alias arenaCopy (indices live in the attr arena) —
      // mapping the same buffer twice throws "already mapped".
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) await indicesCopy.mapAsync(GPUMapMode.READ);
      for (const dc of dcs) {
        await dc.drawHeap.mapAsync(GPUMapMode.READ);
        if (dc.drawTable !== undefined) await dc.drawTable.mapAsync(GPUMapMode.READ);
        if (dc.firstDrawInTile !== undefined) await dc.firstDrawInTile.mapAsync(GPUMapMode.READ);
        if (dc.indirect !== undefined) await dc.indirect.mapAsync(GPUMapMode.READ);
      }

      // ── 1+4. drawHeader refs inside arena, drawTable indices in range,
      //         + attribute alloc-header sanity (typeId / length / data).
      const arenaU32 = new Uint32Array(arenaCopy.getMappedRange());
      const arenaF32 = new Float32Array(arenaU32.buffer, arenaU32.byteOffset, arenaU32.length);
      // Track unique attribute-alloc refs we've already inspected so we
      // don't re-validate the same shared alloc 20K times.
      const attrAllocsSeen = new Set<number>();
const KNOWN_TYPE_IDS = new Set<number>([0, 1, 2, 3]);

      let bucketIdx = 0;
      for (const dc of dcs) {
        const u32 = new Uint32Array(dc.drawHeap.getMappedRange());
        const stride = dc.bucket.layout.drawHeaderBytes;
        const recordCount = dc.bucket.slots[0]!.recordCount;

        for (let slot = 0; slot < recordCount; slot++) {
          const slotOff = slot * stride;
          for (const f of dc.bucket.layout.drawHeaderFields) {
            if (f.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(f.name)) continue;
            if (f.kind !== "uniform-ref" && f.kind !== "attribute-ref") continue;
            const ref = u32[(slotOff + f.byteOffset) >>> 2];
            if (ref === undefined || ref === 0) continue;
            const payloadStart = ref + ALLOC_HEADER_PAD_TO;
            if (payloadStart >= arenaSize) {
              push(`bucket#${bucketIdx} slot=${slot} field='${f.name}' ` +
                `ref=0x${ref.toString(16)} payload=0x${payloadStart.toString(16)} >= arena=0x${arenaSize.toString(16)}`);
              badRefs++;
              continue;
            }
            okRefs++;

            // For attribute-ref fields, decode the alloc header at
            // [ref, ref+16): typeId @ +0, length @ +4. Then sanity-
            // check the data range covers what the shader will index.
            if (f.kind !== "attribute-ref") continue;
            if (attrAllocsSeen.has(ref)) continue;
            attrAllocsSeen.add(ref);
            attrAllocsChecked++;

            const refU32 = ref >>> 2;
            const typeId = arenaU32[refU32]!;
            const length = arenaU32[refU32 + 1]!;

            if (!KNOWN_TYPE_IDS.has(typeId)) {
              // Dump the first 8 u32s of the alloc to help diagnose
              // what wrote garbage onto the header. Also peek the
              // FOUR u32s BEFORE the alloc to see if a neighbour
              // overran into us.
              const before = refU32 >= 4
                ? `prev=[${arenaU32[refU32 - 4]},${arenaU32[refU32 - 3]},${arenaU32[refU32 - 2]},${arenaU32[refU32 - 1]}] `
                : "";
              const here = `here=[${arenaU32[refU32]},${arenaU32[refU32 + 1]},${arenaU32[refU32 + 2]},${arenaU32[refU32 + 3]},${arenaU32[refU32 + 4]},${arenaU32[refU32 + 5]},${arenaU32[refU32 + 6]},${arenaU32[refU32 + 7]}]`;
              // (Mirror-less arena: no CPU shadow to cross-check against —
              // the GPU read-back is the only copy.)
              push(`bucket#${bucketIdx} slot=${slot} field='${f.name}' alloc@0x${ref.toString(16)} typeId=${typeId} unknown ${before}${here}`);
              attrAllocsBad++;
              continue;
            }
            if (length === 0) {
              push(`bucket#${bucketIdx} slot=${slot} field='${f.name}' alloc@0x${ref.toString(16)} length=0`);
              attrAllocsBad++;
              continue;
            }
            const eltFloats =
              f.attributeWgslType === "vec3<f32>" ? 3 :
              f.attributeWgslType === "vec4<f32>" ? 4 :
              f.attributeWgslType === "vec2<f32>" ? 2 : 1;
            const dataStartF32 = (ref + ALLOC_HEADER_PAD_TO) >>> 2;
            const dataEndF32   = dataStartF32 + length * eltFloats;
            if (dataEndF32 * 4 > arenaSize) {
              push(`bucket#${bucketIdx} slot=${slot} field='${f.name}' alloc@0x${ref.toString(16)} ` +
                `data extends to f32[${dataEndF32}] = ${dataEndF32 * 4}B > arena=${arenaSize}B`);
              attrAllocsBad++;
              continue;
            }
            // Check finite-ness on the data we're about to read.
            let nonFinite = 0;
            for (let i = dataStartF32; i < dataEndF32; i++) {
              const v = arenaF32[i]!;
              if (!Number.isFinite(v)) nonFinite++;
            }
            if (nonFinite > 0) {
              push(`bucket#${bucketIdx} slot=${slot} field='${f.name}' alloc@0x${ref.toString(16)} ` +
                `${nonFinite} non-finite floats in data range`);
              attrAllocsBad++;
            }
          }
        }

        // ── 2. drawTable validation
        if (dc.drawTable !== undefined) {
          const dt = new Uint32Array(dc.drawTable.getMappedRange());
          let runningSum = 0;
          for (let r = 0; r < recordCount; r++) {
            const off = r * RECORD_U32;
            const firstEmit     = dt[off + 0]!;
            const drawIdx       = dt[off + 1]!;
            const indexStart    = dt[off + 2]!;
            const indexCount    = dt[off + 3]!;
            const instanceCount = dt[off + 4]!;
            drawTableRows++;

            // 2a. drawIdx must be a valid local slot in this bucket
            if (drawIdx >= dc.bucket.layout.drawHeaderBytes * 0 + recordCount + 8 /* loose: should be < total addDraws */) {
              // can't easily check upper without an externally known max — skip
            }

            // 2b. instanceCount > 0
            if (instanceCount === 0) {
              push(`bucket#${bucketIdx} drawTable[${r}] instanceCount=0`);
              drawTableErrs++;
            }

            // 2c. indexCount > 0 (or the record is dead — but live records should have count)
            if (indexCount === 0) {
              push(`bucket#${bucketIdx} drawTable[${r}] indexCount=0`);
              drawTableErrs++;
            }

            // 2d. indices range inside arena.indices
            const indexBytes = (indexStart + indexCount) * 4;
            if (indexBytes > indicesSize) {
              push(`bucket#${bucketIdx} drawTable[${r}] index range ` +
                `[${indexStart}, ${indexStart + indexCount}) bytes=${indexBytes} > indicesSize=${indicesSize}`);
              drawTableErrs++;
            }

            // 3. prefix sum
            if (firstEmit !== runningSum) {
              push(`bucket#${bucketIdx} drawTable[${r}] firstEmit=${firstEmit} ≠ expected=${runningSum} ` +
                `(indexCount=${indexCount} instanceCount=${instanceCount})`);
              prefixSumErrs++;
            }
            runningSum += indexCount * instanceCount;
          }
          // ── 5. firstDrawInTile validation: per-tile CPU binary
          //       search using the drawTable.firstEmit values must
          //       match the GPU-computed values in firstDrawInTile.
          //       firstEmit was just verified vs CPU prefix-sum, so
          //       we use the GPU-stored values as the trusted truth.
          if (dc.firstDrawInTile !== undefined && dc.numTiles > 0) {
            const fdt = new Uint32Array(dc.firstDrawInTile.getMappedRange());
            const firstEmits: number[] = [];
            for (let r = 0; r < recordCount; r++) {
              firstEmits.push(dt[r * RECORD_U32 + 0]!);
            }
            for (let t = 0; t < dc.numTiles; t++) {
              const tileStart = t * TILE_K_LOCAL;
              let lo = 0, hi = recordCount - 1;
              while (lo < hi) {
                const mid = (lo + hi + 1) >>> 1;
                if (firstEmits[mid]! <= tileStart) lo = mid;
                else hi = mid - 1;
              }
              const got = fdt[t]!;
              tilesChecked++;
              if (got !== lo) {
                push(`bucket#${bucketIdx} firstDrawInTile[${t}] (tileStart=${tileStart}) ` +
                  `got=${got} expected=${lo}`);
                tilesBad++;
              }
            }
            // The scan kernel intentionally writes `numRecords - 1` as the
            // sentinel (not `numRecords`) — the render VS's binary search
            // uses `hi = firstDrawInTile[_tileIdx + 1u]` as an *inclusive*
            // upper bound, so the sentinel must point at the last valid
            // record slot. See scanKernel.ts `buildTileIndex` for the
            // full rationale.
            const expectedSentinel = recordCount === 0 ? 0 : recordCount - 1;
            const sentinel = fdt[dc.numTiles]!;
            tilesChecked++;
            if (sentinel !== expectedSentinel) {
              push(`bucket#${bucketIdx} firstDrawInTile[${dc.numTiles}] sentinel ` +
                `got=${sentinel} expected=${expectedSentinel}`);
              tilesBad++;
            }
            dc.firstDrawInTile.unmap();
            dc.firstDrawInTile.destroy();
          }
          dc.drawTable.unmap();
          dc.drawTable.destroy();
        }

        // ── 6. indirect[0] (totalEmit) must match CPU prefix sum.
        if (dc.indirect !== undefined) {
          const ind = new Uint32Array(dc.indirect.getMappedRange());
          const expectedTotal = dc.bucket.slots[0]!.totalEmitEstimate;
          const got = ind[0]!;
          if (got !== expectedTotal) {
            push(`bucket#${bucketIdx} indirect[0]=${got} ≠ expected totalEmit=${expectedTotal}`);
            drawTableErrs++;
          }
          // [1]=instanceCount must be 1 (megacall pattern).
          if (ind[1] !== 1) {
            push(`bucket#${bucketIdx} indirect[1]=${ind[1]} ≠ 1`);
            drawTableErrs++;
          }
          dc.indirect.unmap();
          dc.indirect.destroy();
        }

        dc.drawHeap.unmap();
        dc.drawHeap.destroy();
        bucketIdx++;
      }
      // ── 7. Content fingerprints over scene-deterministic regions.
      //       Hashing the FULL arena would change per frame because
      //       view/proj uniforms are repacked each tick — not useful
      //       for cross-device comparison. Restrict to what's stable
      //       across the whole scene lifetime: indices buffer (vertex
      //       indices, written once at addDraw and never touched).
      //       fnv1a is fast and good enough.
      const fnv1a = (u32: Uint32Array): string => {
        let h = 0x811c9dc5 >>> 0;
        for (let i = 0; i < u32.length; i++) {
          const v = u32[i]!;
          h = (h ^ (v & 0xff)) >>> 0;     h = Math.imul(h, 0x01000193) >>> 0;
          h = (h ^ ((v >>> 8) & 0xff)) >>> 0;  h = Math.imul(h, 0x01000193) >>> 0;
          h = (h ^ ((v >>> 16) & 0xff)) >>> 0; h = Math.imul(h, 0x01000193) >>> 0;
          h = (h ^ ((v >>> 24) & 0xff)) >>> 0; h = Math.imul(h, 0x01000193) >>> 0;
        }
        return h.toString(16).padStart(8, "0");
      };
      const indicesHash = indicesCopy !== undefined
        // aliased buffer: reuse the arena mapping (a second getMappedRange
        // on the same range throws)
        ? fnv1a(indicesCopy === arenaCopy
            ? arenaU32.subarray(0, indicesSize >>> 2)
            : new Uint32Array(indicesCopy.getMappedRange(), 0, indicesSize >>> 2))
        : "—";

      arenaCopy.unmap();
      arenaCopy.destroy();
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) {
        indicesCopy.unmap();
        indicesCopy.destroy();
      }

      return {
        arenaBytes: arenaSize,
        issues,
        okRefs, badRefs,
        drawTableRows, drawTableErrs, prefixSumErrs,
        attrAllocsChecked, attrAllocsBad,
        tilesChecked, tilesBad,
        vidChecks, vidBad,
        indicesHash,
      };
    },
    /** Per-emit CPU draw simulator. Samples N emits across all
     *  buckets; for each, performs the same binary search the render
     *  kernel does, recovers (slot, _local, instId, vid), and verifies
     *  every storage-buffer read address the vertex shader would
     *  perform lands inside its bound buffer.
     *
     *  Returns counts + first few sites of any OOB read. The shader's
     *  cyclic addressing on per-vertex attrs and direct (non-cyclic)
     *  addressing on per-instance attrs are both modelled. */
    async simulateDraws(samples = 50_000): Promise<{
      emitsChecked: number;
      oob: number;
      issues: string[];
    }> {
      const issues: string[] = [];
      let oob = 0;
      let emitsChecked = 0;
      const push = (s: string) => { if (issues.length < 30) issues.push(s); };

      // §3 v1: chunk-0-only like validateHeap.
      if (arena.attrs.chunkCount > 1) {
        throw new Error("heapScene/simulateDraws: multi-chunk arenas not yet supported (chunk-0-only).");
      }
      const arenaSize = arena.attrs.chunk(0).buffer.size;
      const indicesSize = arenaSize; // indices live in the attr arena now

      // Stage all buffers we'll need.
      const enc = device.createCommandEncoder({ label: "simulateDraws" });
      const stage = (src: GPUBuffer, size: number): GPUBuffer => {
        const c = device.createBuffer({
          size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        enc.copyBufferToBuffer(src, 0, c, 0, size);
        return c;
      };
      const arenaCopy = stage(arena.attrs.chunk(0).buffer, arenaSize);
      const indicesCopy = arenaCopy; // same buffer; _indexStart is an element offset into it
      type DC = {
        bucket: typeof buckets[number];
        drawHeap: GPUBuffer;
        drawTable: GPUBuffer;
        firstEmit: number[];
        totalEmit: number;
      };
      const dcs: DC[] = [];
      for (const b of buckets) {
        if (b.slots[0]!.recordCount === 0 || b.slots[0]!.totalEmitEstimate === 0) continue;
        const dh = stage(b.drawHeap.buffer, Math.min(b.drawHeap.buffer.size, b.slots[0]!.recordCount * b.layout.drawHeaderBytes));
        const dt = stage(b.slots[0]!.drawTableBuf!.buffer, b.slots[0]!.recordCount * RECORD_BYTES);
        dcs.push({ bucket: b, drawHeap: dh, drawTable: dt, firstEmit: [], totalEmit: b.slots[0]!.totalEmitEstimate });
      }
      device.queue.submit([enc.finish()]);

      await arenaCopy.mapAsync(GPUMapMode.READ);
      // indicesCopy may alias arenaCopy (indices live in the attr arena) —
      // mapping the same buffer twice throws "already mapped".
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) await indicesCopy.mapAsync(GPUMapMode.READ);
      for (const dc of dcs) {
        await dc.drawHeap.mapAsync(GPUMapMode.READ);
        await dc.drawTable.mapAsync(GPUMapMode.READ);
      }

      const arenaU32 = new Uint32Array(arenaCopy.getMappedRange());
      const arenaF32 = new Float32Array(arenaU32.buffer, arenaU32.byteOffset, arenaU32.length);
      const indicesU32 = indicesCopy !== undefined
        // aliased buffer: reuse the arena mapping (a second getMappedRange throws)
        ? (indicesCopy === arenaCopy ? arenaU32 : new Uint32Array(indicesCopy.getMappedRange()))
        : undefined;

      // Compute per-bucket cumulative emit ranges + cache mapped views.
      const bucketCumEmit: number[] = [];
      const bucketDt:     Uint32Array[] = [];
      const bucketHdr:    Uint32Array[] = [];
      let totalEmitGlobal = 0;
      for (const dc of dcs) {
        const dt = new Uint32Array(dc.drawTable.getMappedRange());
        bucketDt.push(dt);
        bucketHdr.push(new Uint32Array(dc.drawHeap.getMappedRange()));
        for (let r = 0; r < dc.bucket.slots[0]!.recordCount; r++) {
          dc.firstEmit.push(dt[r * RECORD_U32 + 0]!);
        }
        bucketCumEmit.push(totalEmitGlobal);
        totalEmitGlobal += dc.totalEmit;
      }

      // For each bucket, precompute per-field metadata: byteOffset in
      // drawHeader, eltFloats, isInstance.
      type Field = {
        name: string;
        byteOffset: number;
        kind: "uniform-ref" | "attribute-ref";
        eltFloats: number;     // floats per element
        isInstance: boolean;   // per-instance attr (non-cyclic)
        uniSizeFloats: number; // for uniform: 16 (mat4), 4 (vec4), 3 (vec3), …
      };
      const fieldMap = new Map<typeof buckets[number], Field[]>();
      for (const dc of dcs) {
        const fs: Field[] = [];
        for (const f of dc.bucket.layout.drawHeaderFields) {
          if (f.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(f.name)) continue;
          if (f.kind !== "uniform-ref" && f.kind !== "attribute-ref") continue;
          const wt = f.kind === "uniform-ref" ? f.uniformWgslType : f.attributeWgslType;
          const eltF =
            wt === "vec3<f32>" ? 3 :
            wt === "vec4<f32>" ? 4 :
            wt === "vec2<f32>" ? 2 :
            wt === "mat4x4<f32>" ? 16 : 1;
          const isInstance = f.kind === "attribute-ref" && dc.bucket.layout.perInstanceAttributes.has(f.name);
          fs.push({
            name: f.name,
            byteOffset: f.byteOffset,
            kind: f.kind,
            eltFloats: eltF,
            isInstance,
            uniSizeFloats: eltF,
          });
        }
        fieldMap.set(dc.bucket, fs);
      }

      // Sample emits uniformly.
      const sampleCount = Math.min(samples, totalEmitGlobal);
      const stride = Math.max(1, Math.floor(totalEmitGlobal / sampleCount));
      for (let s = 0; s < totalEmitGlobal && emitsChecked < sampleCount; s += stride) {
        // Find which bucket this global emit lands in.
        let dc = dcs[0]!;
        let dcIdx = 0;
        let emit = s;
        for (let i = 0; i < dcs.length; i++) {
          if (s < bucketCumEmit[i]! + dcs[i]!.totalEmit) {
            dc = dcs[i]!; dcIdx = i; emit = s - bucketCumEmit[i]!; break;
          }
        }
        emitsChecked++;

        // Binary search for slot.
        const recCount = dc.bucket.slots[0]!.recordCount;
        let lo = 0, hi = recCount - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >>> 1;
          if (dc.firstEmit[mid]! <= emit) lo = mid;
          else hi = mid - 1;
        }
        const slot = lo;
        const dt = bucketDt[dcIdx]!;
        const off = slot * RECORD_U32;
        const firstEmit     = dt[off + 0]!;
        const drawIdx       = dt[off + 1]!;
        const indexStart    = dt[off + 2]!;
        const indexCount    = dt[off + 3]!;
        const instanceCount = dt[off + 4]!;

        // Recover _local, instId, vid.
        const _local = emit - firstEmit;
        const instId = Math.floor(_local / indexCount);
        const idxIdx = indexStart + (_local % indexCount);
        if (idxIdx * 4 >= indicesSize) {
          push(`emit=${s} bucket=${dcIdx} slot=${slot} idxIdx=${idxIdx} OOB indices`);
          oob++; continue;
        }
        if (instId >= instanceCount) {
          push(`emit=${s} slot=${slot} instId=${instId} ≥ instanceCount=${instanceCount}`);
          oob++; continue;
        }
        const vid = indicesU32![idxIdx]!;

        // Walk drawHeader fields for this drawIdx.
        const stride2 = dc.bucket.layout.drawHeaderBytes;
        const headerU32 = bucketHdr[dcIdx]!;
        const headerOff = drawIdx * stride2;

        const fs = fieldMap.get(dc.bucket)!;
        for (const f of fs) {
          const ref = headerU32[(headerOff + f.byteOffset) >>> 2];
          if (ref === undefined || ref === 0) continue;
          const allocBase = ref + ALLOC_HEADER_PAD_TO;
          const length = arenaU32[(ref >>> 2) + 1]!;
          if (length === 0) {
            push(`emit=${s} field='${f.name}' alloc length=0`);
            oob++;
            continue;
          }
          let elemIdx: number;
          if (f.kind === "uniform-ref") {
            elemIdx = 0;
          } else if (f.isInstance) {
            // direct: iidx * eltFloats. (`cyclic=false` codepath I added.)
            elemIdx = instId;
          } else {
            // cyclic: vid % length.
            elemIdx = vid % length;
          }
          const byteOffset = allocBase + elemIdx * (f.eltFloats * 4);
          const endByte = byteOffset + f.eltFloats * 4;
          if (endByte > arenaSize) {
            push(
              `emit=${s} bucket=${dcIdx} slot=${slot} drawIdx=${drawIdx} ` +
              `field='${f.name}' kind=${f.kind} isInstance=${f.isInstance} ` +
              `vid=${vid} instId=${instId} length=${length} elemIdx=${elemIdx} ` +
              `byteOffset=${byteOffset} endByte=${endByte} > arenaSize=${arenaSize}`,
            );
            oob++;
            continue;
          }
          // Check finiteness of the data we're reading.
          let nonFinite = 0;
          const baseF = byteOffset >>> 2;
          for (let i = 0; i < f.eltFloats; i++) {
            const v = arenaF32[baseF + i]!;
            if (!Number.isFinite(v)) nonFinite++;
          }
          if (nonFinite > 0) {
            push(
              `emit=${s} field='${f.name}' kind=${f.kind} isInstance=${f.isInstance} ` +
              `vid=${vid} instId=${instId} elemIdx=${elemIdx} ` +
              `nonFinite=${nonFinite}/${f.eltFloats}`,
            );
            oob++;
          }
        }

        // ── Bounding-box check: read ModelTrafo + Positions, transform
        //    the vertex, verify it lands near the RO's origin (the
        //    modelTrafo's translation column). Distance > MAX × geometry
        //    extent flags overlapping-write corruption: if two ROs'
        //    arena allocs got cross-wired, the transformed position
        //    will land in a different RO's region, far from this RO's
        //    expected origin.
        const fsMap = new Map(fs.map(x => [x.name, x] as const));
        const modelF = fsMap.get("ModelTrafo");
        const positionsF = fsMap.get("Positions");
        if (modelF !== undefined && positionsF !== undefined) {
          const modelRef = headerU32[(headerOff + modelF.byteOffset) >>> 2];
          const posRef = headerU32[(headerOff + positionsF.byteOffset) >>> 2];
          if (modelRef !== undefined && modelRef !== 0 && posRef !== undefined && posRef !== 0) {
            const mBase = (modelRef + ALLOC_HEADER_PAD_TO) >>> 2;
            const posLen = arenaU32[(posRef >>> 2) + 1]!;
            // Aardvark M44d is row-major; CPU mirror packs row-major.
            // M[r][c] = arenaF32[mBase + r*4 + c]. Multiply M·v with
            // v = (px, py, pz, 1).
            const m = new Float32Array(16);
            for (let i = 0; i < 16; i++) m[i] = arenaF32[mBase + i]!;
            // RO origin = M·(0,0,0,1) = column 3 (translation).
            const ox = m[0 * 4 + 3]!;
            const oy = m[1 * 4 + 3]!;
            const oz = m[2 * 4 + 3]!;
            // Read vertex (cyclic vid%length).
            const vidWrap = vid % posLen;
            const pBase = (posRef + ALLOC_HEADER_PAD_TO) >>> 2;
            const px = arenaF32[pBase + vidWrap * 3 + 0]!;
            const py = arenaF32[pBase + vidWrap * 3 + 1]!;
            const pz = arenaF32[pBase + vidWrap * 3 + 2]!;
            // World = M·vec4(px,py,pz,1).
            const wx = m[0 * 4 + 0]! * px + m[0 * 4 + 1]! * py + m[0 * 4 + 2]! * pz + m[0 * 4 + 3]!;
            const wy = m[1 * 4 + 0]! * px + m[1 * 4 + 1]! * py + m[1 * 4 + 2]! * pz + m[1 * 4 + 3]!;
            const wz = m[2 * 4 + 0]! * px + m[2 * 4 + 1]! * py + m[2 * 4 + 2]! * pz + m[2 * 4 + 3]!;
            const dx = wx - ox, dy = wy - oy, dz = wz - oz;
            const dist = Math.sqrt(dx*dx + dy*dy + dz*dz);
            // Conservative bound: scale ≤ ~3 in any axis × max-vertex-mag ≤ ~1.5
            // → expected dist ≤ ~5. Anything > 50 is corruption.
            if (!Number.isFinite(wx + wy + wz) || dist > 50) {
              push(
                `emit=${s} bucket=${dcIdx} slot=${slot} drawIdx=${drawIdx} vid=${vid} ` +
                `pos=(${px.toFixed(2)},${py.toFixed(2)},${pz.toFixed(2)}) ` +
                `world=(${wx.toFixed(2)},${wy.toFixed(2)},${wz.toFixed(2)}) ` +
                `origin=(${ox.toFixed(2)},${oy.toFixed(2)},${oz.toFixed(2)}) ` +
                `distFromOrigin=${dist.toFixed(2)}`,
              );
              oob++;
            }
          }
        }
      }

      // Cleanup
      arenaCopy.unmap(); arenaCopy.destroy();
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) { indicesCopy.unmap(); indicesCopy.destroy(); }
      for (const dc of dcs) {
        dc.drawHeap.unmap(); dc.drawHeap.destroy();
        dc.drawTable.unmap(); dc.drawTable.destroy();
      }

      return { emitsChecked, oob, issues };
    },
    /** Triangle-level coherence: walks N triangle bases (3 consecutive
     *  emits each) and verifies all three vertices of each triangle
     *  resolve to the SAME slot. A mismatch means the rasterizer would
     *  stitch a triangle across two ROs — the cross-RO stretched-band
     *  bug. Vertex-level OOB / BB checks miss this because they sample
     *  individual emits in isolation. */
    async checkTriangleCoherence(samples = 50_000): Promise<{
      trianglesChecked: number;
      crossSlot: number;
      issues: string[];
    }> {
      const issues: string[] = [];
      let crossSlot = 0;
      const push = (s: string) => { if (issues.length < 30) issues.push(s); };

      let trianglesChecked = 0;
      let bucketIdx = 0;
      // Cross-bucket paranoia: collect every (ref, allocBytes, owner)
      // claimed by any drawHeader of any bucket. After all buckets are
      // walked, sort and verify no two distinct refs overlap in arena.
      // Distinct refs that overlap = arena allocator handed the same
      // bytes to two avals → two ROs reading each other's data → the
      // cross-RO triangle symptom.
      const allocClaims: { ref: number; bytes: number; owner: string }[] = [];

      // §3 v1: chunk-0-only (see validateHeap).
      if (arena.attrs.chunkCount > 1) {
        throw new Error("heapScene/checkTriangleCoherence: multi-chunk arenas not yet supported (chunk-0-only).");
      }
      const arenaBuf0 = arena.attrs.chunk(0).buffer;
      const indicesBuf0 = arena.attrs.chunk(0).buffer;
      // Stage arena + arena.indices once (shared across buckets).
      const arenaCopy = device.createBuffer({
        size: arenaBuf0.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const indicesCopy = indicesBuf0.size > 0 ? device.createBuffer({
        size: indicesBuf0.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }) : undefined;
      {
        const enc = device.createCommandEncoder({ label: "checkTriangleCoherence.arena" });
        enc.copyBufferToBuffer(arenaBuf0, 0, arenaCopy, 0, arenaBuf0.size);
        if (indicesCopy !== undefined) enc.copyBufferToBuffer(indicesBuf0, 0, indicesCopy, 0, indicesBuf0.size);
        device.queue.submit([enc.finish()]);
      }
      await arenaCopy.mapAsync(GPUMapMode.READ);
      // indicesCopy may alias arenaCopy (indices live in the attr arena) —
      // mapping the same buffer twice throws "already mapped".
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) await indicesCopy.mapAsync(GPUMapMode.READ);
      const arenaU32 = new Uint32Array(arenaCopy.getMappedRange());
      const arenaF32 = new Float32Array(arenaU32.buffer, arenaU32.byteOffset, arenaU32.length);
      const indicesU32 = indicesCopy !== undefined
        // aliased buffer: reuse the arena mapping (a second getMappedRange throws)
        ? (indicesCopy === arenaCopy ? arenaU32 : new Uint32Array(indicesCopy.getMappedRange()))
        : new Uint32Array(0);

      for (const target of buckets) {
        if (target.slots[0]!.recordCount === 0 || target.slots[0]!.totalEmitEstimate === 0) { bucketIdx++; continue; }
        const recordCount = target.slots[0]!.recordCount;
        const totalEmit = target.slots[0]!.totalEmitEstimate;
        const totalTris = Math.floor(totalEmit / 3);
        const remainder = totalEmit % 3;
        if (remainder !== 0) {
          push(`bucket#${bucketIdx} totalEmit=${totalEmit} not multiple of 3 (remainder ${remainder}) — partial triangle from indirect-draw`);
          crossSlot++;
        }

        // drawTable + drawHeap readback (per-bucket).
        const dtCopy = device.createBuffer({
          size: recordCount * RECORD_BYTES,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const dhCopy = device.createBuffer({
          size: recordCount * target.layout.drawHeaderBytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const enc0 = device.createCommandEncoder({ label: "checkTriangleCoherence.dt" });
        enc0.copyBufferToBuffer(target.slots[0]!.drawTableBuf!.buffer, 0, dtCopy, 0, recordCount * RECORD_BYTES);
        enc0.copyBufferToBuffer(target.drawHeap.buffer, 0, dhCopy, 0, recordCount * target.layout.drawHeaderBytes);
        device.queue.submit([enc0.finish()]);
        await dtCopy.mapAsync(GPUMapMode.READ);
        await dhCopy.mapAsync(GPUMapMode.READ);
        const dtU32 = new Uint32Array(dtCopy.getMappedRange());
        const dhU32 = new Uint32Array(dhCopy.getMappedRange());
        const firstEmits: number[] = [];
        const drawIdxs:    number[] = [];
        const indexStarts: number[] = [];
        const indexCounts: number[] = [];
        const instCounts:  number[] = [];
        for (let r = 0; r < recordCount; r++) {
          firstEmits.push(dtU32[r * RECORD_U32 + 0]!);
          drawIdxs.push(dtU32[r * RECORD_U32 + 1]!);
          indexStarts.push(dtU32[r * RECORD_U32 + 2]!);
          indexCounts.push(dtU32[r * RECORD_U32 + 3]!);
          instCounts.push(dtU32[r * RECORD_U32 + 4]!);
        }
        // Resolve drawHeader field offsets for ModelTrafo + Positions.
        let mtOff = -1, posOff = -1;
        for (const f of target.layout.drawHeaderFields) {
          if (f.name === "ModelTrafo")  mtOff  = f.byteOffset;
          if (f.name === "Positions")   posOff = f.byteOffset;
        }
        const stride2 = target.layout.drawHeaderBytes;

        // Per-record correctness: indexCount * instanceCount must be
        // a multiple of 3, otherwise THIS record's last triangle would
        // lack a third vertex and the next record's first emit would
        // be pulled into it by the rasterizer.
        for (let r = 0; r < recordCount; r++) {
          const sub = indexCounts[r]! * instCounts[r]!;
          if (sub % 3 !== 0) {
            push(`bucket#${bucketIdx} record[${r}] indexCount=${indexCounts[r]} instanceCount=${instCounts[r]} ` +
              `→ sub-emit=${sub} not multiple of 3 (CROSS-RO TRIANGLE!)`);
            crossSlot++;
          }
        }

        // Read firstDrawInTile so we can bound the search EXACTLY the
        // same way the VS does — `lo = fdt[tileIdx]; hi = fdt[tileIdx+1]`.
        const numTilesLocal = Math.ceil(totalEmit / 64);
        const fdtSize = (numTilesLocal + 1) * 4;
        const fdtCopy = device.createBuffer({
          size: fdtSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        {
          const enc1 = device.createCommandEncoder();
          enc1.copyBufferToBuffer(target.slots[0]!.firstDrawInTileBuf!.buffer, 0, fdtCopy, 0, fdtSize);
          device.queue.submit([enc1.finish()]);
          await fdtCopy.mapAsync(GPUMapMode.READ);
        }
        const fdt = new Uint32Array(fdtCopy.getMappedRange().slice(0));
        fdtCopy.unmap(); fdtCopy.destroy();

        const slotFor = (emit: number): number => {
          // Match the VS preamble exactly: bound by firstDrawInTile.
          const tileIdx = emit >>> 6;
          let lo = fdt[tileIdx]!;
          let hi = fdt[tileIdx + 1]!;
          while (lo < hi) {
            const mid = (lo + hi + 1) >>> 1;
            if (firstEmits[mid]! <= emit) lo = mid;
            else hi = mid - 1;
          }
          return lo;
        };

        // Exhaustive — walk EVERY triangle. For each:
        //   1. Verify all 3 emits resolve to the same slot AND the
        //      same instId (cross-RO or cross-instance triangle).
        //   2. Read drawHeader[drawIdx] for ModelTrafo + Positions.
        //   3. Look up the 3 vid values via indexStorage.
        //   4. Apply ModelTrafo to each vertex, verify world position
        //      lies within a sane radius of the trafo's translation.
        let here = 0;
        for (let t = 0; t < totalTris; t++) {
          const e0 = t * 3;
          const e1 = e0 + 1;
          const e2 = e0 + 2;
          const s0 = slotFor(e0);
          const s1 = slotFor(e1);
          const s2 = slotFor(e2);
          here++;
          if (s0 !== s1 || s1 !== s2) {
            crossSlot++;
            push(
              `bucket#${bucketIdx} tri=${t} emits=(${e0},${e1},${e2}) slots=(${s0},${s1},${s2}) ` +
              `firstEmits[${s0}]=${firstEmits[s0]} [${s1}]=${firstEmits[s1]} [${s2}]=${firstEmits[s2]}`,
            );
            continue;
          }
          // Paranoid re-derive: drawIdx + ModelTrafoRef per-emit. If
          // any of these read paths gives a different value across
          // the three emits of one triangle, the triangle is using
          // multiple model trafos.
          const drawIdxA = drawIdxs[s0]!;
          const drawIdxB = drawIdxs[s1]!;
          const drawIdxC = drawIdxs[s2]!;
          if (drawIdxA !== drawIdxB || drawIdxB !== drawIdxC) {
            crossSlot++;
            push(`bucket#${bucketIdx} tri=${t} drawIdx mismatch across emits: ${drawIdxA},${drawIdxB},${drawIdxC}`);
            continue;
          }
          if (mtOff >= 0) {
            const mtRefA = dhU32[(drawIdxA * stride2 + mtOff) >>> 2]!;
            const mtRefB = dhU32[(drawIdxB * stride2 + mtOff) >>> 2]!;
            const mtRefC = dhU32[(drawIdxC * stride2 + mtOff) >>> 2]!;
            if (mtRefA !== mtRefB || mtRefB !== mtRefC) {
              crossSlot++;
              push(`bucket#${bucketIdx} tri=${t} ModelTrafoRef mismatch: ${mtRefA.toString(16)},${mtRefB.toString(16)},${mtRefC.toString(16)}`);
              continue;
            }
            // Triple-read mat4 bytes and assert identical (in case
            // the per-vertex shader gets different bytes from
            // arena due to some aliasing/coherency anomaly the CPU
            // can model only as identical reads).
            if (mtRefA !== 0) {
              const mb = (mtRefA + ALLOC_HEADER_PAD_TO) >>> 2;
              for (let k = 0; k < 16; k++) {
                const a = arenaF32[mb + k]!;
                if (!Number.isFinite(a)) {
                  crossSlot++;
                  push(`bucket#${bucketIdx} tri=${t} ModelTrafo[${k}] non-finite=${a}`);
                  break;
                }
              }
            }
          }
          const slot = s0;
          const indexCount = indexCounts[slot]!;
          const indexStart = indexStarts[slot]!;
          const drawIdx = drawIdxs[slot]!;
          const fe = firstEmits[slot]!;
          const localBase = e0 - fe;
          const inst0 = Math.floor(localBase / indexCount);
          const inst1 = Math.floor((localBase + 1) / indexCount);
          const inst2 = Math.floor((localBase + 2) / indexCount);
          if (inst0 !== inst1 || inst1 !== inst2) {
            crossSlot++;
            push(
              `bucket#${bucketIdx} tri=${t} slot=${slot} cross-instance: ` +
              `instIds=(${inst0},${inst1},${inst2}) localBase=${localBase} indexCount=${indexCount}`,
            );
            continue;
          }
          if (mtOff < 0 || posOff < 0) continue;  // bucket lacks one of the fields
          const mtRef = dhU32[(drawIdx * stride2 + mtOff) >>> 2]!;
          const posRef = dhU32[(drawIdx * stride2 + posOff) >>> 2]!;
          if (mtRef === 0 || posRef === 0) continue;
          const mBase = (mtRef + ALLOC_HEADER_PAD_TO) >>> 2;
          const posLen = arenaU32[(posRef >>> 2) + 1]!;
          const pBase = (posRef + ALLOC_HEADER_PAD_TO) >>> 2;
          // Aardvark M44d row-major: M[r][c] = arenaF32[mBase + r*4+c].
          // Translation column = (M[0][3], M[1][3], M[2][3]).
          const ox = arenaF32[mBase + 0 * 4 + 3]!;
          const oy = arenaF32[mBase + 1 * 4 + 3]!;
          const oz = arenaF32[mBase + 2 * 4 + 3]!;
          // Three vid lookups via indexStorage[indexStart + (local % indexCount)].
          const v0 = indicesU32[indexStart + (localBase % indexCount)]! % posLen;
          const v1 = indicesU32[indexStart + ((localBase + 1) % indexCount)]! % posLen;
          const v2 = indicesU32[indexStart + ((localBase + 2) % indexCount)]! % posLen;
          let triBad = false;
          for (const v of [v0, v1, v2]) {
            const px = arenaF32[pBase + v * 3 + 0]!;
            const py = arenaF32[pBase + v * 3 + 1]!;
            const pz = arenaF32[pBase + v * 3 + 2]!;
            const wx = arenaF32[mBase + 0 * 4 + 0]! * px + arenaF32[mBase + 0 * 4 + 1]! * py + arenaF32[mBase + 0 * 4 + 2]! * pz + arenaF32[mBase + 0 * 4 + 3]!;
            const wy = arenaF32[mBase + 1 * 4 + 0]! * px + arenaF32[mBase + 1 * 4 + 1]! * py + arenaF32[mBase + 1 * 4 + 2]! * pz + arenaF32[mBase + 1 * 4 + 3]!;
            const wz = arenaF32[mBase + 2 * 4 + 0]! * px + arenaF32[mBase + 2 * 4 + 1]! * py + arenaF32[mBase + 2 * 4 + 2]! * pz + arenaF32[mBase + 2 * 4 + 3]!;
            const dx = wx - ox, dy = wy - oy, dz = wz - oz;
            const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (!Number.isFinite(wx + wy + wz) || dist > 50) {
              if (!triBad) {
                push(
                  `bucket#${bucketIdx} tri=${t} slot=${slot} drawIdx=${drawIdx} ` +
                  `vid=${v} pos=(${px.toFixed(2)},${py.toFixed(2)},${pz.toFixed(2)}) ` +
                  `world=(${wx.toFixed(2)},${wy.toFixed(2)},${wz.toFixed(2)}) ` +
                  `origin=(${ox.toFixed(2)},${oy.toFixed(2)},${oz.toFixed(2)}) dist=${dist.toFixed(2)}`,
                );
              }
              triBad = true;
            }
          }
          if (triBad) crossSlot++;
        }
        trianglesChecked += here;
        dtCopy.unmap(); dtCopy.destroy();
        dhCopy.unmap(); dhCopy.destroy();
        bucketIdx++;
      }
      // ── Cross-bucket arena allocation overlap detection. ──────────
      // Walk every drawHeader of every bucket, collect (ref, size,
      // owner) for every uniform-ref + attribute-ref field. Sort by
      // ref. Verify: two consecutive entries with DIFFERENT ref do
      // NOT have overlapping byte ranges. Distinct refs overlapping
      // = the arena allocator handed the same bytes to two distinct
      // allocations → two ROs read each other's data → cross-RO
      // triangle. Bug is invisible to per-triangle checks because
      // each individual triangle reads "valid" bytes (just not its
      // own bytes).
      bucketIdx = 0;
      for (const target of buckets) {
        if (target.slots[0]!.recordCount === 0) { bucketIdx++; continue; }
        // Re-stage drawHeap for this bucket.
        const dhBytes = target.slots[0]!.recordCount * target.layout.drawHeaderBytes;
        const dhCopy = device.createBuffer({
          size: dhBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const enc1 = device.createCommandEncoder();
        enc1.copyBufferToBuffer(target.drawHeap.buffer, 0, dhCopy, 0, dhBytes);
        device.queue.submit([enc1.finish()]);
        await dhCopy.mapAsync(GPUMapMode.READ);
        const dhU32 = new Uint32Array(dhCopy.getMappedRange());
        const stride2 = target.layout.drawHeaderBytes;
        for (let slot = 0; slot < target.slots[0]!.recordCount; slot++) {
          for (const f of target.layout.drawHeaderFields) {
            if (f.kind !== "uniform-ref" && f.kind !== "attribute-ref") continue;
            const cellRef = dhU32[(slot * stride2 + f.byteOffset) >>> 2];
            if (cellRef === undefined || cellRef === 0) continue;
            // (a column-backed uniform points inside its allocation: back to the start)
            const ref = cellRef - (target.localRefDeltas[slot]?.[target.fieldIdx.get(f.name) ?? -1] ?? 0);
            // Read alloc length (u32 at ref/4 + 1) → derive bytes.
            const len = arenaU32[(ref >>> 2) + 1]!;
            const stride = arenaU32[(ref >>> 2) + 2]!;  // stride bytes
            const dataBytes = stride > 0 ? stride * len : 64; // fallback for uniform-ref
            const allocBytes = ALIGN16(ALLOC_HEADER_PAD_TO + dataBytes);
            allocClaims.push({ ref, bytes: allocBytes, owner: `b${bucketIdx}.slot${slot}.${f.name}` });
          }
        }
        dhCopy.unmap(); dhCopy.destroy();
        bucketIdx++;
      }
      // Sort + walk for overlap. Group by ref first — same ref is OK
      // (legit dedup). Different refs whose ranges intersect = bug.
      allocClaims.sort((a, b) => a.ref - b.ref);
      let prevRef = -1, prevEnd = -1, prevOwner = "";
      for (const c of allocClaims) {
        if (c.ref === prevRef) continue;  // shared (legit)
        if (prevEnd > c.ref) {
          crossSlot++;
          push(
            `arena overlap: ${prevOwner} [0x${prevRef.toString(16)}, 0x${prevEnd.toString(16)}) ` +
            `vs ${c.owner} [0x${c.ref.toString(16)}, 0x${(c.ref + c.bytes).toString(16)})`,
          );
        }
        prevRef = c.ref;
        prevEnd = c.ref + c.bytes;
        prevOwner = c.owner;
      }

      arenaCopy.unmap(); arenaCopy.destroy();
      if (indicesCopy !== undefined && indicesCopy !== arenaCopy) { indicesCopy.unmap(); indicesCopy.destroy(); }
      void samples;

      return { trianglesChecked, crossSlot, issues };
    },
    /** GPU-side binary-search probe: dispatches a tiny compute kernel
     *  that, for each sampled global emit-index, runs the SAME binary
     *  search the render VS does (using firstDrawInTile + drawTable)
     *  and writes the resulting slot into a debug buffer. Returns the
     *  list of (emit, gpuSlot, cpuSlot) where the GPU disagrees with
     *  the CPU. Cross-device comparison: if Chromium reports 0
     *  disagreements but iOS reports any, we've localized the bug to
     *  Apple's WGSL-lowered binary-search loop.
     *
     *  Bucket selection: validates the FIRST non-empty bucket only
     *  (most diagnostic, simpler kernel; expand later if needed). */
    async probeBinarySearch(samples = 50_000): Promise<{
      emitsChecked: number;
      gpuMismatches: number;
      issues: string[];
    }> {
      const issues: string[] = [];
      let gpuMismatches = 0;
      const push = (s: string) => { if (issues.length < 30) issues.push(s); };

      const target = buckets.find(b => b.slots[0]!.recordCount > 0 && b.slots[0]!.totalEmitEstimate > 0);
      if (target === undefined) return { emitsChecked: 0, gpuMismatches: 0, issues };

      const recordCount = target.slots[0]!.recordCount;
      const totalEmit = target.slots[0]!.totalEmitEstimate;
      const sampleCount = Math.min(samples, totalEmit);
      const stride = Math.max(1, Math.floor(totalEmit / sampleCount));

      // CPU's firstEmit is GPU-computed — must read it back from the
      // drawTable GPU buffer (the CPU shadow's firstEmit field is
      // always 0, written by the scan kernel only). Otherwise the
      // CPU binary search would compare against zeros.
      const dtCopy = device.createBuffer({
        size: recordCount * RECORD_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      {
        const enc0 = device.createCommandEncoder({ label: "probeBinarySearch.dtCopy" });
        enc0.copyBufferToBuffer(target.slots[0]!.drawTableBuf!.buffer, 0, dtCopy, 0, recordCount * RECORD_BYTES);
        device.queue.submit([enc0.finish()]);
        await dtCopy.mapAsync(GPUMapMode.READ);
      }
      // Snapshot ALL drawTable u32s into a regular array — we'll need
      // them after unmap to compute the per-emit CPU expectation.
      const dtSnapshot = new Uint32Array(dtCopy.getMappedRange().slice(0));
      const cpuFirstEmit: number[] = [];
      for (let r = 0; r < recordCount; r++) cpuFirstEmit.push(dtSnapshot[r * RECORD_U32 + 0]!);
      dtCopy.unmap(); dtCopy.destroy();

      // Build sample list of emit indices on CPU.
      const sampleIdxArr = new Uint32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) sampleIdxArr[i] = Math.min(i * stride, totalEmit - 1);

      // CPU expected slots.
      const cpuSlots = new Uint32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        const emit = sampleIdxArr[i]!;
        let lo = 0, hi = recordCount - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >>> 1;
          if (cpuFirstEmit[mid]! <= emit) lo = mid;
          else hi = mid - 1;
        }
        cpuSlots[i] = lo;
      }

      // GPU kernel — mirrors the render VS preamble's search exactly.
      // Writes (slot, drawIdx, indexStart, indexCount, instanceCount,
      // _local, instId, vid) per emit so we can verify EVERY field
      // the VS computes, not just the slot. 8 u32 per emit.
      const wgsl = /* wgsl */ `
        @group(0) @binding(0) var<storage, read>       drawTable:       array<u32>;
        @group(0) @binding(1) var<storage, read>       firstDrawInTile: array<u32>;
        @group(0) @binding(2) var<storage, read>       sampleEmits:     array<u32>;
        @group(0) @binding(3) var<storage, read>       indexStorage:    array<u32>;
        @group(0) @binding(4) var<storage, read_write> outRows:         array<u32>;
        @group(0) @binding(5) var<uniform>             P:               vec4<u32>;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          let i = gid.x;
          if (i >= P.x) { return; }
          let emitIdx = sampleEmits[i];
          let _tileIdx = emitIdx >> 6u;
          var lo: u32 = firstDrawInTile[_tileIdx];
          var hi: u32 = firstDrawInTile[_tileIdx + 1u];
          loop {
            if (lo >= hi) { break; }
            let _mid = (lo + hi + 1u) >> 1u;
            if (drawTable[_mid * 5u] <= emitIdx) { lo = _mid; } else { hi = _mid - 1u; }
          }
          let _slot = lo;
          let _firstEmit  = drawTable[_slot * 5u + 0u];
          let _drawIdx    = drawTable[_slot * 5u + 1u];
          let _indexStart = drawTable[_slot * 5u + 2u];
          let _indexCount = drawTable[_slot * 5u + 3u];
          let _instCount  = drawTable[_slot * 5u + 4u];
          let _local      = emitIdx - _firstEmit;
          let _instId     = _local / _indexCount;
          let _li         = _local % _indexCount;
          var _vid: u32   = _li;
          if (_indexStart != 0xffffffffu) { _vid = indexStorage[_indexStart + _li]; }
          let base = i * 8u;
          outRows[base + 0u] = _slot;
          outRows[base + 1u] = _drawIdx;
          outRows[base + 2u] = _indexStart;
          outRows[base + 3u] = _indexCount;
          outRows[base + 4u] = _instCount;
          outRows[base + 5u] = _local;
          outRows[base + 6u] = _instId;
          outRows[base + 7u] = _vid;
        }
      `;
      const module = device.createShaderModule({ code: wgsl });
      const bgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        ],
      });
      const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module, entryPoint: "main" },
      });

      const sampleBuf = device.createBuffer({
        size: sampleCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(sampleBuf, 0, sampleIdxArr.buffer, sampleIdxArr.byteOffset, sampleIdxArr.byteLength);
      const outBuf = device.createBuffer({
        size: sampleCount * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const paramBuf = device.createBuffer({
        size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(paramBuf, 0, new Uint32Array([sampleCount, 0, 0, 0]));

      const bg = device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: target.slots[0]!.drawTableBuf!.buffer } },
          { binding: 1, resource: { buffer: target.slots[0]!.firstDrawInTileBuf!.buffer } },
          { binding: 2, resource: { buffer: sampleBuf } },
          { binding: 3, resource: { buffer: arena.attrs.chunk(target.chunkIdx).buffer } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 5, resource: { buffer: paramBuf } },
        ],
      });

      const enc = device.createCommandEncoder({ label: "probeBinarySearch" });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(sampleCount / 64));
      pass.end();
      const readback = device.createBuffer({
        size: sampleCount * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      enc.copyBufferToBuffer(outBuf, 0, readback, 0, sampleCount * 32);
      device.queue.submit([enc.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const gpuRows = new Uint32Array(readback.getMappedRange().slice(0));
      readback.unmap(); readback.destroy();
      sampleBuf.destroy(); outBuf.destroy(); paramBuf.destroy();

      // Read drawTable + indices for CPU expectation.
      const idxBuf = arena.attrs.chunk(target.chunkIdx).buffer;
      const indicesCopy2 = device.createBuffer({
        size: idxBuf.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const enc2 = device.createCommandEncoder();
      enc2.copyBufferToBuffer(idxBuf, 0, indicesCopy2, 0, idxBuf.size);
      device.queue.submit([enc2.finish()]);
      await indicesCopy2.mapAsync(GPUMapMode.READ);
      const indicesU32 = new Uint32Array(indicesCopy2.getMappedRange().slice(0));
      indicesCopy2.unmap(); indicesCopy2.destroy();

      for (let i = 0; i < sampleCount; i++) {
        const emit = sampleIdxArr[i]!;
        const cpuSlot = cpuSlots[i]!;
        const cpuFirstEmit_  = dtSnapshot[cpuSlot * RECORD_U32 + 0]!;
        const cpuDrawIdx     = dtSnapshot[cpuSlot * RECORD_U32 + 1]!;
        const cpuIndexStart  = dtSnapshot[cpuSlot * RECORD_U32 + 2]!;
        const cpuIndexCount  = dtSnapshot[cpuSlot * RECORD_U32 + 3]!;
        const cpuInstCount   = dtSnapshot[cpuSlot * RECORD_U32 + 4]!;
        const cpuLocal       = emit - cpuFirstEmit_;
        const cpuInstId      = Math.floor(cpuLocal / cpuIndexCount);
        const cpuVid         = indicesU32[cpuIndexStart + (cpuLocal % cpuIndexCount)]!;
        const base = i * 8;
        const got = {
          slot: gpuRows[base + 0]!, drawIdx: gpuRows[base + 1]!,
          indexStart: gpuRows[base + 2]!, indexCount: gpuRows[base + 3]!,
          instCount: gpuRows[base + 4]!, local: gpuRows[base + 5]!,
          instId: gpuRows[base + 6]!, vid: gpuRows[base + 7]!,
        };
        const exp = {
          slot: cpuSlot, drawIdx: cpuDrawIdx,
          indexStart: cpuIndexStart, indexCount: cpuIndexCount,
          instCount: cpuInstCount, local: cpuLocal,
          instId: cpuInstId, vid: cpuVid,
        };
        if (
          got.slot       !== exp.slot       ||
          got.drawIdx    !== exp.drawIdx    ||
          got.indexStart !== exp.indexStart ||
          got.indexCount !== exp.indexCount ||
          got.instCount  !== exp.instCount  ||
          got.local      !== exp.local      ||
          got.instId     !== exp.instId     ||
          got.vid        !== exp.vid
        ) {
          gpuMismatches++;
          push(
            `emit=${emit} GPU vs CPU: ` +
            `slot=${got.slot}/${exp.slot} drawIdx=${got.drawIdx}/${exp.drawIdx} ` +
            `idxStart=${got.indexStart}/${exp.indexStart} idxCount=${got.indexCount}/${exp.indexCount} ` +
            `instCount=${got.instCount}/${exp.instCount} local=${got.local}/${exp.local} ` +
            `instId=${got.instId}/${exp.instId} vid=${got.vid}/${exp.vid}`,
          );
        }
      }
      return { emitsChecked: sampleCount, gpuMismatches, issues };
    },
  };

  const __addDrawCallsGetter = (): number => __addDrawCalls;
  const __removeDrawCallsGetter = (): number => __removeDrawCalls;
  return { frame, update, encodeIntoPass, encodeComputePrep, addDraw, removeDraw, stats, dispose, _debug, __addDrawCalls: __addDrawCallsGetter, __removeDrawCalls: __removeDrawCallsGetter } as HeapScene;
}
