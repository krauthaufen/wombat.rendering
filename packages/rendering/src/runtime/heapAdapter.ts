// heapAdapter — `RenderObject → HeapDrawSpec`.
//
// Reactive: returns the same `HeapDrawSpec` shape the heap path
// already accepts. Per-input wiring:
//
//   - vertexAttributes   → spec.inputs[name] = BufferView (heap path
//                          handles BufferView ingest natively, pivots
//                          the pool aval-key onto the underlying
//                          `aval<IBuffer>` for share-by-identity).
//   - uniforms           → spec.inputs[name] = aval<unknown>.
//   - textures/samplers  → folded into a HeapTextureSet (single pair
//                          v1; the eligibility classifier already
//                          rejects multi-binding ROs).
//   - indices            → BufferView's `aval<IBuffer>` mapped to
//                          `aval<Uint32Array>` for the heap path's
//                          IndexPool.
//   - effect             → passed through.
//   - pipelineState      → passed through (heap path bucket-keys it).
//
// Drawcall wedges (instanceCount > 1, baseVertex/firstIndex/
// firstInstance != 0, non-indexed) are screened out by
// `isHeapEligible`; this adapter is the partner that converts the
// heap-eligible subset. If we see something we can't handle, throw —
// that's a classifier/adapter mismatch, a bug.
//
// No multi-binding texture API yet: `ro.textures.count <= 1` and
// `ro.samplers.count <= 1` are classifier invariants.

import { type aval, AdaptiveToken, AVal } from "@aardworx/wombat.adaptive";
import { IBuffer, type HostBufferSource } from "../core/buffer.js";
import { BufferView } from "../core/bufferView.js";
import { ITexture, type HostTextureSource } from "../core/texture.js";
import { ISampler } from "../core/sampler.js";

/** Map shader-defined sampler state (FShade Filter/WrapMode names) to a
 *  GPUSamplerDescriptor (heap path). */
function samplerDescriptorFromState(
  state: {
    readonly filter: string;
    readonly addressU: string;
    readonly addressV: string;
    readonly addressW?: string;
    readonly comparison?: string;
    readonly maxAnisotropy?: number;
    readonly minLod?: number;
    readonly maxLod?: number;
    readonly mipLodBias?: number;
  },
): GPUSamplerDescriptor {
  // FShade WrapMode names. WebGPU has no Border / MirrorOnce — map them to
  // their closest modes (clamp-to-edge / mirror-repeat).
  const addr = (a: string): GPUAddressMode =>
    a === "Clamp" || a === "Border" ? "clamp-to-edge"
    : a === "Mirror" || a === "MirrorOnce" ? "mirror-repeat"
    : "repeat";
  // Full FShade Filter vocabulary: the name spells Min/Mag/Mip in order;
  // a missing Mip part means "use the trailing mode for mip too".
  // Anisotropic → all-linear + maxAnisotropy.
  let min: GPUFilterMode = "linear";
  let mag: GPUFilterMode = "linear";
  let mip: GPUMipmapFilterMode = "linear";
  let aniso = 1;
  switch (state.filter) {
    case "Anisotropic": aniso = 16; break;
    case "MinMagMipLinear": break;
    case "MinMagMipPoint": min = "nearest"; mag = "nearest"; mip = "nearest"; break;
    case "MinMagLinearMipPoint": mip = "nearest"; break;
    case "MinMagPointMipLinear": min = "nearest"; mag = "nearest"; break;
    case "MinLinearMagMipPoint": mag = "nearest"; mip = "nearest"; break;
    case "MinLinearMagPointMipLinear": mag = "nearest"; break;
    case "MinPointMagLinearMipPoint": min = "nearest"; mip = "nearest"; break;
    case "MinPointMagMipLinear": min = "nearest"; break;
    case "MinMagPoint": min = "nearest"; mag = "nearest"; mip = "nearest"; break;
    case "MinMagLinear": break;
    case "MinPointMagLinear": min = "nearest"; break;
    case "MinLinearMagPoint": mag = "nearest"; break;
    default: break; // unknown → all-linear
  }
  // Explicit maxAnisotropy overrides the Anisotropic-filter default.
  // WebGPU validation: maxAnisotropy > 1 requires all-linear filtering.
  if (state.maxAnisotropy !== undefined) aniso = state.maxAnisotropy;
  if (min !== "linear" || mag !== "linear" || mip !== "linear") aniso = 1;
  const desc: GPUSamplerDescriptor = {
    magFilter: mag, minFilter: min, mipmapFilter: mip,
    addressModeU: addr(state.addressU), addressModeV: addr(state.addressV),
    maxAnisotropy: aniso,
  };
  if (state.addressW !== undefined) (desc as { addressModeW?: GPUAddressMode }).addressModeW = addr(state.addressW);
  if (state.minLod !== undefined) (desc as { lodMinClamp?: number }).lodMinClamp = state.minLod;
  if (state.maxLod !== undefined) (desc as { lodMaxClamp?: number }).lodMaxClamp = state.maxLod;
  // `comparison` is applied by the caller when the binding is a
  // sampler_comparison (a compare function on a filtering sampler would
  // fail WebGPU validation). `mipLodBias` has no WebGPU counterpart.
  return desc;
}

/** FShade ComparisonFunction case name → GPUCompareFunction. */
function compareFunctionOf(name: string): GPUCompareFunction {
  switch (name) {
    case "Never": return "never";
    case "Less": return "less";
    case "Equal": return "equal";
    case "LessOrEqual": return "less-equal";
    case "Greater": return "greater";
    case "GreaterOrEqual": return "greater-equal";
    case "NotEqual": return "not-equal";
    default: return "always";
  }
}
import type { RenderObject } from "../core/renderObject.js";
import type { DrawCall } from "../core/drawCall.js";
import { asAttributeProvider, asUniformProvider } from "../core/provider.js";
import type { HeapBoundTexture, HeapDrawSpec, HeapTextureSet } from "./heapScene.js";
import { textureFormatOf, textureInFormat } from "../core/textureFormats.js";
import { isBufferView } from "./heapScene/pools.js";
import { compileHeapEffect } from "./heapEffect.js";
import { AtlasPool } from "./textureAtlas/atlasPool.js";
import { STRIP_RESTART, stripKindOfSpec } from "./heapScene/stripToList.js";
import { packCubeGrid, type CubePackSource } from "./textureAtlas/cubeGutter.js";

// Packed cube-grid cache: one standalone grid GPUTexture per (device,
// cube ITexture identity). Cube ITextures are value-constant (the viewer
// binds a fixed instance post-decode), so identity keying packs each set
// exactly once and survives spec re-materialisation.
const cubeGridMemo = new WeakMap<GPUDevice, WeakMap<ITexture, GPUTexture>>();
import { STANDARD_DERIVED_RULES, STANDARD_TRAFO_LEAVES } from "./derivedUniforms/recipes.js";
import { inputsOf } from "./derivedUniforms/flatten.js";
import { isDerivedRule, type DerivedRule } from "./derivedUniforms/rule.js";

/**
 * View `HostBufferSource` as `Uint32Array`. Index buffers are u32 in
 * the heap path; non-u32 indices would have to be transcoded (out
 * of scope — eligibility doesn't currently inspect index format).
 */
function asUint32(data: HostBufferSource): Uint32Array {
  if (data instanceof Uint32Array) return data;
  if (ArrayBuffer.isView(data)) {
    return new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4);
  }
  return new Uint32Array(data);
}

// Widen 16-bit indices to u32 (the heap's indexStorage is u32). Copy, not a
// reinterpret view — each u16 index becomes a u32 element.
function widenU16(data: HostBufferSource): Uint32Array {
  const u16 = data instanceof Uint16Array
    ? data
    : ArrayBuffer.isView(data)
      ? new Uint16Array(data.buffer, data.byteOffset, data.byteLength / 2)
      : new Uint16Array(data);
  return Uint32Array.from(u16);
}

// IndexPool keys on aval identity → ROs sharing the same
// `ro.indices.buffer` must produce the SAME downstream
// `aval<Uint32Array>`. A fresh `.map(…)` per RO would defeat the
// pool's identity-based sharing and balloon GPU memory (e.g. 11K
// spheres each allocating their own copy of the 6144-index buffer
// → 270 MB).
// Keyed by (buffer aval, baseVertex). baseVertex is baked into the index
// VALUES (index[i] + baseVertex), so a buffer drawn with two different
// baseVertex offsets needs two distinct transcoded arrays — but the common
// case (baseVertex 0, or per-primitive index buffers that aren't shared)
// keeps one entry per buffer and preserves the pool's identity sharing.
// A STRIP's index buffer may hold primitive restarts (the format's largest
// value, as WebGPU defines for strip topologies): those become the heap's u32
// restart value and take no baseVertex, so strips are transcoded separately.
const indicesAvalCache = new WeakMap<aval<IBuffer>, Map<string, aval<Uint32Array>>>();

// Per-aval shared "current pool ref" cell. ROs that share an
// `aval<ITexture>` (and therefore one AtlasPool entry) all read
// through the same cell; `repack` updates `cell.ref` so every
// `release` closure frees the latest sub-rect after a swap.
const currentRefCellCache = new WeakMap<aval<ITexture>, { ref: number }>();
function currentRefCellFor(av: aval<ITexture>, initial: number): { ref: number } {
  let c = currentRefCellCache.get(av);
  if (c === undefined) {
    c = { ref: initial };
    currentRefCellCache.set(av, c);
  }
  return c;
}
// ─── Value-interned constant wrappers ───────────────────────────────
// Collection rows repeat the same uniform VALUES (class colors, line
// widths) across thousands of rows. Wrapping each pull in a fresh
// `AVal.constant` costs ~100 B per row-pass AND defeats the pool's
// aval-identity sharing (every row gets its own arena slot for an
// identical value). Interning by VALUE makes equal constants share
// ONE wrapper — and therefore one pool entry per chunk.
const constPrimIntern = new Map<unknown, aval<unknown>>();
const constDataIntern = new Map<string, aval<unknown>>();
const constObjIntern = new WeakMap<object, aval<unknown>>();
function internConstant(v: unknown): aval<unknown> {
  const t = typeof v;
  if (t === "number" || t === "string" || t === "boolean") {
    let av = constPrimIntern.get(v);
    if (av === undefined) { av = AVal.constant(v); constPrimIntern.set(v, av); }
    return av;
  }
  if (v !== null && t === "object") {
    // Vector/matrix values expose `_data` (number[] or typed array) —
    // key structurally so per-row `new V4f(...)` instances collapse.
    const data = (v as { _data?: ArrayLike<number> })._data;
    if (data !== undefined && typeof data.length === "number" && data.length <= 16) {
      let key = String(data.length);
      for (let i = 0; i < data.length; i++) key += "," + data[i];
      let av = constDataIntern.get(key);
      if (av === undefined) { av = AVal.constant(v); constDataIntern.set(key, av); }
      return av;
    }
    let av = constObjIntern.get(v as object);
    if (av === undefined) { av = AVal.constant(v); constObjIntern.set(v as object, av); }
    return av;
  }
  return AVal.constant(v);
}
/** True when `v` quacks like an aval (matches `asAval`'s test). */
function isAvalLike(v: unknown): boolean {
  return typeof v === "object" && v !== null
    && typeof (v as { getValue?: unknown }).getValue === "function";
}

function indicesAvalFor(
  ibAval: aval<IBuffer>, indexFormat: GPUIndexFormat, baseVertex: number, strip: boolean,
): aval<Uint32Array> {
  let byBase = indicesAvalCache.get(ibAval);
  if (byBase === undefined) {
    byBase = new Map();
    indicesAvalCache.set(ibAval, byBase);
  }
  const key = strip ? `${baseVertex}:strip` : `${baseVertex}`;
  let av = byBase.get(key);
  if (av === undefined) {
    av = ibAval.map((ib: IBuffer) => {
      if (ib.kind !== "host") {
        throw new Error("heapAdapter: index buffer flipped to native GPUBuffer; classifier should have caught this");
      }
      const u32 = indexFormat === "uint16" ? widenU16(ib.data) : asUint32(ib.data);
      if (!strip) {
        if (baseVertex === 0) return u32;
        // Fold baseVertex into the index values so the megacall decode
        // (vid = indexStorage[...]) lands on the right vertex with no
        // extra record field. Copy (don't mutate the shared view).
        const out = new Uint32Array(u32.length);
        for (let i = 0; i < u32.length; i++) out[i] = u32[i]! + baseVertex;
        return out;
      }
      const restart = indexFormat === "uint16" ? 0xFFFF : STRIP_RESTART;
      if (baseVertex === 0 && restart === STRIP_RESTART) return u32;
      const out = new Uint32Array(u32.length);
      for (let i = 0; i < u32.length; i++) {
        const v = u32[i]!;
        out[i] = v === restart ? STRIP_RESTART : v + baseVertex;
      }
      return out;
    });
    byBase.set(key, av);
  }
  return av;
}

// Byte view over a host buffer source (for the de-interleave gather).
function bytesOf(data: HostBufferSource): Uint8Array {
  if (data instanceof Uint8Array) return data;
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return new Uint8Array(data);
}

// De-interleaved (tight, offset-0) views, keyed by (source buffer aval,
// offset, stride) so ROs sharing one interleaved buffer + the same attribute
// share a single gathered allocation.
const deinterleaveCache = new WeakMap<aval<IBuffer>, Map<string, aval<IBuffer>>>();

/**
 * Make a tight, offset-0 BufferView the arena can ingest. Tight/broadcast
 * views pass through unchanged; interleaved or offset views are gathered
 * into a fresh packed host buffer (every `stride` bytes from `offset`,
 * `byteSize` each) wrapped as a new whole-buffer view.
 */
function tightenBufferView(bv: BufferView): BufferView {
  if (bv.singleValue !== undefined) return bv; // broadcast → lowered to a uniform
  const byteSize = bv.elementType.byteSize;
  const offset = bv.offset ?? 0;
  const stride = (bv.stride !== undefined && bv.stride > 0) ? bv.stride : byteSize;
  if (offset === 0 && stride === byteSize) return bv; // already tight
  let byKey = deinterleaveCache.get(bv.buffer);
  if (byKey === undefined) { byKey = new Map(); deinterleaveCache.set(bv.buffer, byKey); }
  const key = `${offset}:${stride}:${byteSize}`;
  let tight = byKey.get(key);
  if (tight === undefined) {
    tight = bv.buffer.map((ib: IBuffer): IBuffer => {
      if (ib.kind !== "host") {
        throw new Error("heapAdapter: interleaved attribute buffer flipped to native GPUBuffer; classifier should have caught this");
      }
      const src = bytesOf(ib.data);
      const count = Math.max(0, Math.floor((src.byteLength - offset - byteSize) / stride) + 1);
      const out = new Uint8Array(count * byteSize);
      for (let i = 0; i < count; i++) {
        const s = offset + i * stride;
        out.set(src.subarray(s, s + byteSize), i * byteSize);
      }
      return IBuffer.fromHost(out);
    });
    byKey.set(key, tight);
  }
  return BufferView.ofBuffer(tight, bv.elementType);
}

/**
 * Pull `(format, width, height, mipLevelCount)` out of an ITexture so
 * we can run Tier-S eligibility against it. Both variants expose this:
 *
 *   - `kind: "host"` with a `raw` source carries the fields directly
 *     (`width`, `height`, `format`, optional `mipLevelCount`).
 *   - `kind: "host"` with an `external` source (`ImageBitmap`,
 *     `HTMLCanvasElement`, `ImageData`, …) reads `.width`/`.height`
 *     off the image and uses the source's `format` override (default
 *     `rgba8unorm`); `generateMips` triggers a >1 mip count.
 *   - `kind: "gpu"` reads `.format`/`.width`/`.height`/`.mipLevelCount`
 *     off the resolved `GPUTexture`. Width/height come from the WebGPU
 *     texture surface; no host source is exposed (the pool can't
 *     CPU-downscale, so mip generation defers to the existing GPU
 *     mip chain when wantsMips is true).
 *
 * Returns `null` for sources we can't measure (e.g. an `external`
 * source without dimensions — `HTMLVideoElement` whose readyState
 * hasn't given us a video frame yet).
 */
interface TextureDescriptor {
  format: GPUTextureFormat;
  width: number;
  height: number;
  mipLevelCount: number;
  host?: HostTextureSource;
}
function describeTexture(t: ITexture): TextureDescriptor | null {
  if (t.kind === "gpu") {
    const tex = t.texture;
    return {
      format: tex.format,
      width: tex.width,
      height: tex.height,
      mipLevelCount: tex.mipLevelCount,
    };
  }
  // URL-deferred textures are resolved at the Sg layer (placeholder
  // checker until ready); they should never reach the heap adapter.
  if (t.kind === "url") return null;
  // Cube maps take the dedicated packing path (packCubeToGrid), not this one.
  if (t.kind === "cube") return null;
  const src = t.source;
  if (src.kind === "raw") {
    return {
      format: src.format,
      width: src.width,
      height: src.height,
      mipLevelCount: src.mipLevelCount ?? 1,
      host: src,
    };
  }
  // external — prefer the creation-time snapshot (survives
  // ImageBitmap.close()); else read width/height off the source
  // (HTMLVideoElement uses `videoWidth/videoHeight`).
  const ext = src.source as unknown;
  let w = src.width ?? 0, h = src.height ?? 0;
  if (w <= 0 || h <= 0) {
    if (typeof HTMLVideoElement !== "undefined" && ext instanceof HTMLVideoElement) {
      w = ext.videoWidth; h = ext.videoHeight;
    } else if (
      typeof ImageData !== "undefined" && ext instanceof ImageData
    ) {
      w = ext.width; h = ext.height;
    } else {
      const any = ext as { width?: number; height?: number };
      w = any.width ?? 0;
      h = any.height ?? 0;
    }
  }
  if (w <= 0 || h <= 0) return null;
  return {
    format: src.format ?? "rgba8unorm",
    width: w,
    height: h,
    mipLevelCount: src.generateMips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1,
    host: src,
  };
}

/**
 * Convert a heap-eligible `RenderObject` into a `HeapDrawSpec`. The
 * caller (hybrid render task) is responsible for ensuring eligibility
 * before calling — this adapter throws on any disagreement.
 *
 * The `token` is used once to read `drawCall` and the (single) texture
 * + sampler avals at addDraw time. Per-frame data updates flow
 * through the heap path's pool/repack machinery via the returned
 * spec's avals — this function does not subscribe to anything.
 */
/**
 * What many render objects have in common, found by object identity (see
 * `compileHybridScene`): the same effect, vertex attributes, indices,
 * draw call, pipeline state, storage buffer, texture, sampler and bounds
 * OBJECTS — everything but their uniforms. Such objects need not be told
 * apart by the user: a scene graph hands the same objects to every leaf
 * below the node that set them, and a mesh drawn many times is the same
 * attribute set each time.
 *
 * A shape remembers what was worked out for the first object that had
 * it, here (the parts of the draw spec that follow from the shared
 * objects) and in the heap scene, which keeps a draw plan per shape
 * (`HeapDrawSpec.shape`).
 */
export interface DrawShape {
  /** Drawable and heap-eligible for good: checked once, true for every object of the shape. */
  fast: boolean;
  /** Name of the one storage buffer the shape's objects supply ("" for none). */
  readonly storageName: string;
  attrs?: [string, unknown][];
  drawCall?: DrawCall;
  /** `null`: not indexed. */
  indices?: aval<Uint32Array> | null;
  storageArrays?: Map<string, aval<IBuffer>>;
  /** `null`: no texture. */
  textures?: HeapTextureSet | null;
  /** (several textures: one set per texture binding of the effect) */
  textureSets?: HeapBoundTexture[] | null;
}

export function renderObjectToHeapSpec(
  ro: RenderObject,
  token: AdaptiveToken,
  pool?: AtlasPool,
  opts?: { readonly enableDerivedUniforms?: boolean; readonly shape?: DrawShape },
  // Returns null when the RO cannot be placed on the heap RIGHT NOW — today
  // that means the texture atlas is full (every page packed with textures still
  // in use). The caller drops the draw for this cycle rather than rendering it;
  // it comes back as soon as atlas space frees. Previously this condition threw,
  // and the exception escaped into the render loop's frame callback: one full
  // atlas killed the whole viewer, permanently.
): HeapDrawSpec | null {
  const flat = buildFlatSpec(ro, token, pool, opts);
  if (flat === null) return flat;
  // Row specs (prototype-derived ROs — see materializeRow): chain the
  // spec AND its inputs bag onto template-shared prototypes so each
  // row retains only what actually differs. Protocol: the first row's
  // spec stays flat and is remembered; the second row diffs against
  // it (by identity) to mint the shared prototypes; rows 3+ get
  // Object.create + own-only fields. Any shape surprise (different
  // input name sets) falls back to the flat spec — correctness never
  // depends on the chaining.
  const tpl = Object.getPrototypeOf(ro) as RenderObject | null;
  if (tpl === null || tpl === Object.prototype || (tpl as { effect?: unknown }).effect === undefined) {
    return flat;
  }
  let cache = specShareCache.get(tpl);
  if (cache === undefined) {
    cache = { first: flat };
    specShareCache.set(tpl, cache);
    return flat;
  }
  if (cache.specProto === undefined) {
    const first = cache.first;
    if (first === undefined) return flat;
    // Mint prototypes from the identity-agreeing subset.
    const firstInputNames = Object.keys(first.inputs);
    const thisInputNames = Object.keys(flat.inputs);
    if (firstInputNames.length !== thisInputNames.length) return flat;
    const inputsProto: Record<string, unknown> = {};
    for (const n of firstInputNames) {
      if (first.inputs[n] === (flat.inputs as Record<string, unknown>)[n]) inputsProto[n] = first.inputs[n];
    }
    const specProto: Record<string, unknown> = {};
    const f = first as unknown as Record<string, unknown>;
    const g = flat as unknown as Record<string, unknown>;
    for (const k of Object.keys(f)) {
      if (k === "inputs" || k === "instanceAttributes") continue;
      if (f[k] === g[k]) specProto[k] = f[k];
    }
    cache.inputsProto = inputsProto;
    cache.specProto = specProto;
    cache.first = undefined; // release the flat reference
  }
  const inputsProto = cache.inputsProto!;
  const specProto = cache.specProto!;
  const names = Object.keys(flat.inputs);
  // Shape guard: a key present in a prototype but ABSENT from this
  // row would leak the shared value through the chain — bail to flat.
  for (const k of Object.keys(specProto)) {
    if (!(k in (flat as unknown as Record<string, unknown>))) return flat;
  }
  const slimInputs = Object.create(inputsProto) as Record<string, unknown>;
  let protoNamesSeen = 0;
  for (const n of names) {
    const v = (flat.inputs as Record<string, unknown>)[n];
    if (n in inputsProto) {
      protoNamesSeen++;
      if (inputsProto[n] !== v) slimInputs[n] = v;
    } else {
      slimInputs[n] = v;
    }
  }
  // A name in the proto but ABSENT from this row would leak the shared
  // value — bail to flat in that case.
  if (protoNamesSeen !== Object.keys(inputsProto).length) return flat;
  const slim = Object.create(specProto) as Record<string, unknown>;
  const g2 = flat as unknown as Record<string, unknown>;
  for (const k of Object.keys(g2)) {
    if (k === "inputs") continue;
    if ((specProto as Record<string, unknown>)[k] !== g2[k]) slim[k] = g2[k];
  }
  slim["inputs"] = slimInputs;
  return slim as unknown as HeapDrawSpec;
}

/**
 * Whether reading the values a heap draw of `ro` is built from raises:
 * the avals `renderObjectToHeapSpec` hands the heap (the shader-declared
 * attributes and uniforms, a derived uniform's leaves, the trafo
 * constituents, instance attributes, indices, draw call, model chain and
 * textures), each read untracked (cached for the heap to read again). It
 * builds nothing: no spec, no atlas space. For a draw added inactive: one
 * whose values raise is deferred until it is shown (`compileHybridScene`).
 */
export function heapValuesRaise(ro: RenderObject): boolean {
  const top = AdaptiveToken.top;
  const read = (v: unknown): void => {
    if (isBufferView(v)) v.buffer.getValue(top);
    else if (isAvalLike(v)) (v as aval<unknown>).getValue(top);
  };
  try {
    const schema = compileHeapEffect(ro.effect).schema;
    const vAttr = asAttributeProvider(ro.vertexAttributes);
    for (const a of schema.attributes) read(vAttr.tryGet(a.name));
    const uProv = asUniformProvider(ro.uniforms);
    const uniform = (name: string): void => {
      const v = uProv.tryGet(name);
      if (isDerivedRule(v)) {
        for (const inp of inputsOf((v as DerivedRule).ir)) read(uProv.tryGet(STANDARD_TRAFO_LEAVES.get(inp.name) ?? inp.name));
      } else read(v);
    };
    // (GPU-derived trafos are computed from the constituents below)
    for (const u of schema.uniforms) if (!STANDARD_DERIVED_RULES.has(u.name)) uniform(u.name);
    for (const n of ["ModelTrafo", "ViewTrafo", "ProjTrafo"]) uniform(n);
    if (ro.instanceAttributes !== undefined) {
      const iAttr = asAttributeProvider(ro.instanceAttributes);
      for (const n of iAttr.names()) read(iAttr.tryGet(n));
    }
    if (ro.indices !== undefined) read(ro.indices);
    ro.drawCall.getValue(top);
    if (ro.modelChain !== undefined) for (const t of ro.modelChain) read(t);
    ro.textures.iter((_n, av) => read(av));
    return false;
  } catch {
    return true;
  }
}

interface SpecShare {
  first: HeapDrawSpec | undefined;
  inputsProto?: Record<string, unknown>;
  specProto?: Record<string, unknown>;
}
const specShareCache = new WeakMap<object, SpecShare>();


/**
 * A texture's placement in the atlas, as the heap carries it: where it
 * lies, how to release it, how to place it again when it changes or was
 * evicted. Null when the atlas cannot take it (a kind or size it does not
 * hold, or no room right now).
 */
function atlasSetFor(
  pool: AtlasPool, texAval: aval<ITexture>, sampler: ISampler, token: AdaptiveToken,
): (HeapTextureSet & { kind: "atlas" }) | null {
  const texVal = texAval.getValue(token);
  if (texVal === undefined || texVal.kind === "cube") return null;
  const dims = describeTexture(texVal);
  const format = dims === null ? null : AtlasPool.eligibleFormat(dims.format);
  if (dims === null || format === null) return null;
  const wantsMips = dims.mipLevelCount > 1;
  // (too large for a page? then the pages grow: a draw with several textures needs every one on the shared pages)
  if (!AtlasPool.eligibleSize(dims.width, dims.height) && !AtlasPool.soloSize(dims.width, dims.height, wantsMips)) return null;
  const acq = pool.acquire(format, texAval, dims.width, dims.height, {
    wantsMips, shared: true,
    ...(dims.host !== undefined ? { source: { width: dims.width, height: dims.height, host: dims.host } } : {}),
  });
  if (acq === null) return null;
  // (one cell per aval, so every draw sharing it frees the LATEST sub-rect after a repack)
  const cell = currentRefCellFor(texAval, acq.ref);
  // the pool counted this acquire; the count is to follow the DRAWS (addDraw's incRef / the release below)
  pool.release(acq.ref, texAval);
  const set: HeapTextureSet & { kind: "atlas" } = {
    kind: "atlas", format, pageId: acq.pageId, origin: acq.origin, size: acq.size, numMips: acq.numMips,
    sampler, page: acq.page, poolRef: acq.ref,
    release: () => pool.release(cell.ref, texAval),
    sourceAval: texAval,
    repack: (newTex: ITexture) => {
      const next = pool.repack(texAval, newTex, { wantsMips });
      if (next === null) return null;
      cell.ref = next.ref;
      return next;
    },
    ...(dims.host !== undefined ? { host: dims.host } : {}),
  };
  (set as unknown as { __retarget: (r: number) => void }).__retarget = (r: number) => { cell.ref = r; };
  return set;
}

function buildFlatSpec(
  ro: RenderObject,
  token: AdaptiveToken,
  pool?: AtlasPool,
  opts?: { readonly enableDerivedUniforms?: boolean; readonly shape?: DrawShape },
): HeapDrawSpec | null {
  // What follows from the objects a shape's draws share is worked out for
  // the first of them and taken from the shape after that.
  const shape = opts?.shape;
  // 1. Inputs map: vertex attributes (BufferView) + uniforms, pulled
  //    SHADER-DRIVEN from the providers. We compile `ro.effect` (cached
  //    per Effect by the module-level compile cache) to discover the
  //    names it declares, then `tryGet` exactly those — so a lazy
  //    uniform provider (the Sg layer's auto-injected derived trafos)
  //    only ever materialises the ~2-4 trafos an effect actually reads,
  //    not all ~15. Compiling without a `fragmentOutputLayout` yields
  //    the *unreduced* interface — a superset of what the heap
  //    drawHeader ends up with — so we never under-provide; the
  //    over-provided handful (uniforms that feed only pruned outputs)
  //    is harmless (no drawHeader field → ignored).
  const vAttr = asAttributeProvider(ro.vertexAttributes);
  const uProv = asUniformProvider(ro.uniforms);
  // The names this effect declares (post link + DCE) — via the
  // localStorage-backed `compileHeapEffect` cache rather than a raw
  // `effect.compile()`, so a warm reload skips the optimiser pipeline
  // here too. `schema.uniforms` already merges uniform-block fields +
  // loose uniforms and drops names shadowed by an attribute.
  const schema = compileHeapEffect(ro.effect).schema;
  const inputs: { [name: string]: aval<unknown> | unknown } = {};
  if (shape?.attrs !== undefined) {
    for (const e of shape.attrs) inputs[e[0]] = e[1];
  } else {
    const found: [string, unknown][] = [];
    for (const a of schema.attributes) {
      const bv = vAttr.tryGet(a.name);
      if (bv !== undefined) {
        inputs[a.name] = isBufferView(bv) ? tightenBufferView(bv) : bv;
        found.push([a.name, inputs[a.name]]);
      }
    }
    if (shape !== undefined) shape.attrs = found;
  }
  const pullUniform = (name: string): void => {
    if (Object.prototype.hasOwnProperty.call(inputs, name)) return;
    const av = uProv.tryGet(name);
    if (av === undefined) return;
    // Plain (non-aval) uniform values — e.g. row-scope constants
    // resolved through a RowProvider hole — intern by VALUE so equal
    // constants share one wrapper + one pool entry.
    // (a derived-uniform rule is neither: it goes through as it is)
    inputs[name] = isAvalLike(av) || isDerivedRule(av) ? av : internConstant(av);
  };
  // §7-covered derived trafos (ModelViewProjTrafo, NormalMatrix, …) are
  // GPU-computed from the M/V/P constituents — addDraw never reads their
  // `spec.inputs` entry when the rule applies. Deferring the pull keeps
  // the provider from materialising a per-RO derived-aval chain (MapVal +
  // nested closure contexts + a never-forced lazy constant) that would sit
  // in `inputs` as pure ballast. Pulled after all as a fallback only when
  // the recipe's base leaves turn out not to be bound (mirrors
  // heapScene's `ruleForUniform` applicability test).
  const deriveOnGpu = opts?.enableDerivedUniforms !== false;
  const deferredDerived: string[] = [];
  for (const u of schema.uniforms) {
    if (deriveOnGpu && STANDARD_DERIVED_RULES.has(u.name)) {
      // A rule of the provider's own for this name (an anchored /
      // billboard subtree) replaces the recipe; asking costs nothing.
      const own = uProv.tryGetRule?.(u.name);
      if (isDerivedRule(own)) { inputs[u.name] = own; continue; }
      deferredDerived.push(u.name);
      continue;
    }
    pullUniform(u.name);
  }
  // §7 derived-uniforms constituents — cheap (these are the raw
  // `state.model/view/proj` avals, no `compose`/`inverse`) and the
  // compute pre-pass needs them even when the effect itself doesn't
  // declare them. No-ops if the provider doesn't carry them.
  for (const n of ["ModelTrafo", "ViewTrafo", "ProjTrafo"]) pullUniform(n);
  for (const name of deferredDerived) {
    const rule = STANDARD_DERIVED_RULES.get(name)!;
    let leavesBound = true;
    for (const inp of inputsOf(rule.ir)) {
      if (inp.name === "Model" && ro.modelChain !== undefined) continue;
      const specName = STANDARD_TRAFO_LEAVES.get(inp.name) ?? inp.name;
      if (inputs[specName] === undefined) { leavesBound = false; break; }
    }
    if (!leavesBound) pullUniform(name);
  }
  // Explicit `derivedUniform(...)` values: the §7 pass reads their
  // leaves from THIS RO's inputs, but those leaf names are rule-
  // private — the shader schema only declares the rule's OUTPUT name.
  // Pull them here so `ruleForUniform`'s bound-leaf check succeeds
  // (e.g. LineColor = select(AnnotationId == SelectedId, …) needs
  // AnnotationId/SelectedId/… in `spec.inputs`).
  // for-in (NOT Object.keys): row specs chain their input bags onto a
  // template-shared prototype; rule values can live on either level.
  for (const name in inputs) {
    const v = inputs[name];
    if (isDerivedRule(v)) {
      for (const inp of inputsOf((v as DerivedRule).ir)) {
        if (inp.name === "Model" && ro.modelChain !== undefined) continue;
        pullUniform(STANDARD_TRAFO_LEAVES.get(inp.name) ?? inp.name);
      }
    }
  }

  // 1b. Instance attributes — provider is map-backed (user-supplied via
  //     `Sg.instanced({attributes})`), so enumerate its names. Threaded
  //     via the heap path's per-RO instancing fast path.
  let instanceAttributes: { [name: string]: aval<unknown> | unknown } | undefined;
  if (ro.instanceAttributes !== undefined) {
    const iAttr = asAttributeProvider(ro.instanceAttributes);
    const names = [...iAttr.names()];
    if (names.length > 0) {
      instanceAttributes = {};
      for (const n of names) {
        const bv = iAttr.tryGet(n);
        if (bv !== undefined) instanceAttributes[n] = isBufferView(bv) ? tightenBufferView(bv) : bv;
      }
    }
  }

  // DrawCall: read once (snapshot — like instanceCount/vertexCount).
  //    Slice offsets fold in here: firstIndex → record indexStart,
  //    indexCount → record slice length, baseVertex → baked into the
  //    transcoded index values (so it needs no record field).
  const dc = shape?.drawCall ?? ro.drawCall.getValue(token);
  if (shape !== undefined) shape.drawCall = dc;
  const baseVertex = dc.kind === "indexed" ? dc.baseVertex : 0;

  // 2. Indices: BufferView → aval<Uint32Array>. Map the underlying
  //    IBuffer aval; the heap path's IndexPool will key on this aval
  //    (and on baseVertex, since it's baked into the values).
  //    Non-indexed ROs (no `ro.indices`) carry no index aval — the spec
  //    then sets `vertexCount` and the megacall decodes the vertex directly.
  const indices: aval<Uint32Array> | undefined =
    shape?.indices !== undefined ? (shape.indices ?? undefined)
    : ro.indices !== undefined
      ? indicesAvalFor(
          ro.indices.buffer, ro.indices.elementType.indexFormat ?? "uint32", baseVertex,
          stripKindOfSpec(ro) !== undefined,
        )
      : undefined;
  if (shape !== undefined) shape.indices = indices ?? null;

  // 3. Texture/sampler: single-pair v1. The Sg compile layer binds
  //    each texture aval under both `name` and `${name}_view` so the
  //    WGSL schema's binding shape doesn't matter at scene time — that
  //    leaves us with two HashMap entries pointing at the same aval.
  //    Dedupe by identity before applying the single-pair rule.
  // `let` + nulled after use: the spec's long-lived closures share
  // this scope context — a leftover Set here is per-RO ballast.
  let textures: HeapTextureSet | undefined;
  const knownTextures = shape?.textures;
  let textureSets: HeapBoundTexture[] | undefined;
  // SEVERAL textures (or samplers): every texture binding of the effect
  // gets an atlas placement of its own. Which texture feeds which binding
  // is decided by name, as the scene supplied them (`Name` or `Name_view`);
  // a binding's sampler is the one declared at the same position.
  let several = false;
  {
    let firstTex: unknown, firstSmp: unknown;
    ro.textures.iter((_n, av) => { if (firstTex === undefined) firstTex = av; else if (av !== firstTex) several = true; });
    ro.samplers.iter((_n, av) => { if (firstSmp === undefined) firstSmp = av; else if (av !== firstSmp) several = true; });
  }
  const knownSets = shape?.textureSets;
  if (several && knownSets !== undefined && knownSets !== null && pool !== undefined && knownSets.every((b) => pool.isLive(b.set.poolRef))) {
    textureSets = knownSets;
    textures = knownSets[0]?.set;
  } else if (several) {
    if (pool === undefined) throw new Error("heapAdapter: several textures need an AtlasPool");
    const sets: HeapBoundTexture[] = [];
    let anySampler: aval<ISampler> | undefined;
    ro.samplers.iter((_n, av) => { anySampler ??= av as aval<ISampler>; });
    for (let i = 0; i < schema.textures.length; i++) {
      const tb = schema.textures[i]!;
      const base = tb.name.endsWith("_view") ? tb.name.slice(0, -5) : tb.name;
      const supplied = (ro.textures.tryFind(tb.name) ?? ro.textures.tryFind(base) ?? ro.textures.tryFind(`${base}_view`)) as aval<ITexture> | undefined;
      if (supplied === undefined) throw new Error(`heapAdapter: the effect samples "${tb.name}" but the render object has no such texture`);
      // (in the format the effect declares for this texture, if it does: that decides the atlas pages it goes to)
      const texAval = textureInFormat(supplied, textureFormatOf(ro.effect, tb.name));
      const sb = schema.samplers[i] ?? schema.samplers[0];
      let samplerVal: ISampler | undefined;
      if (sb?.state !== undefined) {
        samplerVal = ISampler.fromDescriptor(samplerDescriptorFromState(sb.state));
      } else {
        const sAval = ((sb !== undefined ? ro.samplers.tryFind(sb.name) : undefined) ?? ro.samplers.tryFind(base) ?? anySampler) as aval<ISampler> | undefined;
        samplerVal = sAval?.getValue(token);
      }
      if (samplerVal === undefined) throw new Error(`heapAdapter: no sampler for texture "${tb.name}"`);
      // (the same texture with the same sampler under two bindings is one placement)
      const same = sets.find((b) => b.set.sourceAval === texAval && b.set.sampler === samplerVal);
      const set = same !== undefined ? same.set : atlasSetFor(pool, texAval, samplerVal, token);
      // (the atlas cannot take it right now: see the note at `acquire` below)
      if (set === null) return null;
      sets.push({ binding: tb.name, set });
    }
    textureSets = sets;
    textures = sets[0]?.set;
    if (shape !== undefined) shape.textureSets = sets;
  } else if (knownTextures !== undefined
      && (knownTextures === null || knownTextures.kind !== "atlas" || pool === undefined || pool.isLive(knownTextures.poolRef))) {
    textures = knownTextures ?? undefined;
  } else {
  let distinctTexAvals: Set<aval<ITexture>> | undefined = new Set<aval<ITexture>>();
  ro.textures.iter((_n, av) => { distinctTexAvals!.add(av as aval<ITexture>); });
  let distinctSamplerAvals: Set<aval<ISampler>> | undefined = new Set<aval<ISampler>>();
  // Shader-defined sampler state (from a `sampler2d { filter …; addressU … }`
  // builder, carried through the IR) overrides the scene's default sampler.
  const stateBinding = schema.samplers.find(b => b.state !== undefined);
  if (stateBinding?.state !== undefined) {
    const desc = samplerDescriptorFromState(stateBinding.state);
    if (stateBinding.wgslType === "sampler_comparison") {
      // Shadow sampler: the binding requires a compare function. WebGPU
      // also forbids anisotropy unless all filters are linear; keep the
      // state's choice (samplerDescriptorFromState already clamps).
      (desc as { compare?: GPUCompareFunction }).compare =
        compareFunctionOf(stateBinding.state.comparison ?? "LessOrEqual");
    }
    distinctSamplerAvals.add(
      AVal.constant(ISampler.fromDescriptor(desc)) as aval<ISampler>,
    );
  } else {
    ro.samplers.iter((_n, av) => { distinctSamplerAvals!.add(av as aval<ISampler>); });
  }
  if (distinctTexAvals.size === 1 && distinctSamplerAvals.size === 1) {
    // (in the format the effect declares for its texture, if it does)
    const texAval = textureInFormat([...distinctTexAvals][0]!, schema.textures.length > 0 ? textureFormatOf(ro.effect, schema.textures[0]!.name) : undefined);
    const samplerAval = [...distinctSamplerAvals][0]!;
    const texVal = texAval.getValue(token);
    const samplerVal = samplerAval.getValue(token);
    void samplerAval;
    if (texVal === undefined || samplerVal === undefined) {
      throw new Error("heapAdapter: missing texture/sampler value");
    }

    // ── Cube ITexture → ATLAS-routed 2D face-grid ──
    // A `samplerCube` binding (schema `dim==="cube"`, IR-retargeted to a 2D
    // sampler + `cubeProjectZup` by heapEffectIR) is fed a packed 3×2 face
    // grid, NOT a real texture_cube (iOS-safe). Pack the 6 pre-oriented
    // faces ONCE per cube ITexture into a GPU grid texture, then route it
    // through the ATLAS exactly like a 2D texture (uploaded via
    // copyTextureToTexture). The atlas path composites with the rest of the
    // heap in the shared render pass; the standalone bucket does NOT (it
    // fails to draw and breaks the shared megacall — untested in prod since
    // every texture is atlas-routed). The viewer binds a CONSTANT cube
    // ITexture (post-decode), so this packs + uploads exactly once.
    let cubeGpuSource: GPUTexture | undefined;
    let dims: ReturnType<typeof describeTexture>;
    if (texVal.kind === "cube") {
      if (pool === undefined) {
        throw new Error("heapAdapter: cube ITexture requires an AtlasPool (source of the GPU device)");
      }
      const device = pool.gpuDevice;
      let perTex = cubeGridMemo.get(device);
      if (perTex === undefined) { perTex = new WeakMap(); cubeGridMemo.set(device, perTex); }
      let grid = perTex.get(texVal);
      if (grid === undefined) {
        grid = packCubeGrid(device, texVal.faces as readonly CubePackSource[], texVal.faceSize);
        perTex.set(texVal, grid);
      }
      cubeGpuSource = grid;
      dims = { width: grid.width, height: grid.height, format: "rgba8unorm", mipLevelCount: 1 };
    } else {
      // Inspect format/dimensions/mipLevels from ITexture. Both variants
      // expose enough to classify:
      //   - kind: "host" → carries width/height/format on the source
      //     descriptor (raw) or implicit (external; default rgba8unorm).
      //   - kind: "gpu"  → resolved GPUTexture exposes .format/.width/
      //     .height/.mipLevelCount.
      dims = describeTexture(texVal);
    }

    // Tier-S routing: pool present, format eligible, dims ≤ cap. Mips
    // are honoured if the source advertises them.
    const atlasFormat = dims === null ? null : AtlasPool.eligibleFormat(dims.format);
    if (
      pool !== undefined &&
      dims !== null &&
      atlasFormat !== null &&
      // a texture too large for the shared pages gets a page of its own
      // (a solo page: docs/heap-large-textures.md)
      (AtlasPool.eligibleSize(dims.width, dims.height) || AtlasPool.soloSize(dims.width, dims.height, dims.mipLevelCount > 1))
    ) {
      const wantsMips = dims.mipLevelCount > 1;
      const acq = pool.acquire(
        atlasFormat,
        texAval as aval<ITexture>,
        dims.width,
        dims.height,
        {
          wantsMips,
          ...(cubeGpuSource !== undefined
            ? { source: { width: dims.width, height: dims.height, gpuTexture: cubeGpuSource } }
            : dims.host !== undefined
              ? { source: { width: dims.width, height: dims.height, host: dims.host } }
              : {}),
        },
      );
      // ATLAS FULL — every page is packed with textures still in use. This is
      // resource pressure, not a program error: fall out of the atlas branch and
      // let this leaf take the ordinary (non-atlased) texture binding, which
      // costs it heap eligibility but keeps it on screen. `acquire` used to
      // throw here, and the exception escaped into the render loop's frame
      // callback — one full atlas and the entire viewer stopped rendering,
      // permanently, taking the tile-cut with it (the worker's camera is fed
      // from `OnRendered`).
      if (acq === null) return null;
      const texAvalTyped = texAval as aval<ITexture>;
      // Per-aval shared current-ref cell so all ROs sharing a single
      // `aval<ITexture>` see the same "live" pool ref. After a repack
      // every release closure reads the cell and frees the LATEST
      // sub-rect — no leaks even when multiple ROs are bucket-shared.
      const cell = currentRefCellFor(texAvalTyped, acq.ref);
      // The pool.acquire above bumped refcount to 1; release it
      // immediately so the entry's refcount tracks ACTUAL drawHeader
      // usage, not adapter-call count. heapScene.addDraw bumps refcount
      // via incRef per cycle (paired with our release closure). Without
      // this drop, every cached HeapDrawSpec (re-introduced across
      // aset add/remove cycles) leaves the atlas entry pinned forever.
      pool.release(acq.ref, texAvalTyped);
      // Heap-side re-acquire hook (attached after the literal so the
      // strict HeapTextureSet typing stays clean): if the entry was
      // evicted between heap remove/add cycles, addDraw acquires a
      // fresh sub-rect and uses this to redirect our per-aval cell to
      // the new ref, so the release closure stops freeing the long-
      // evicted one.
      textures = {
        kind: "atlas",
        format: atlasFormat,
        pageId: acq.pageId,
        origin: acq.origin,
        size: acq.size,
        numMips: acq.numMips,
        sampler: samplerVal,
        page: acq.page,
        poolRef: acq.ref,
        release: () => pool.release(cell.ref, texAvalTyped),
        // Reactivity hooks: heapScene subscribes to `sourceAval`; on
        // mark, drains via `repack(newTex)` — the pool frees the old
        // sub-rect, acquires a new one, and the heap path rewrites
        // the drawHeader fields. Mirrors UniformPool.repack(av, val).
        sourceAval: texAvalTyped,
        repack: (newTex: ITexture) => {
          const next = pool.repack(texAvalTyped, newTex, {
            wantsMips: dims.mipLevelCount > 1,
          });
          // Atlas full → keep the current sub-rect (stale pixels for now).
          if (next === null) return null;
          cell.ref = next.ref;
          return next;
        },
        // Captured for the heap-side re-acquire path (see addDraw atlas
        // bucket: when the pool entry was evicted while this spec sat
        // idle, the pool re-acquires a fresh sub-rect and MUST also
        // re-upload the texture pixels — otherwise the drawHeader
        // points at uninitialized atlas memory (or worse, leftover
        // pixels from the just-evicted neighbor).
        ...(dims.host !== undefined ? { host: dims.host } : {}),
        // Cube face-grid: retained GPU source so the heap-side re-acquire
        // re-uploads via copyTextureToTexture after an eviction (the grid
        // is memoised, so it outlives the entry). Mutually exclusive w/ host.
        ...(cubeGpuSource !== undefined ? { gpuTexture: cubeGpuSource } : {}),
      };
      (textures as unknown as { __retarget: (r: number) => void }).__retarget = (r: number) => { cell.ref = r; };
    } else {
      // Tier-L fallback: keep the existing standalone path, which
      // requires a resolved GPUTexture/GPUSampler.
      if (texVal.kind !== "gpu") {
        throw new Error("heapAdapter: standalone path requires ITexture.kind === 'gpu'");
      }
      if (samplerVal.kind !== "gpu") {
        throw new Error("heapAdapter: standalone path requires ISampler.kind === 'gpu'");
      }
      textures = {
        kind: "standalone",
        texture: ITexture.fromGPU(texVal.texture),
        sampler: ISampler.fromGPU(samplerVal.sampler),
      };
    }
  } else if (distinctTexAvals.size > 0 || distinctSamplerAvals.size > 0) {
    throw new Error(
      `heapAdapter: RO has ${distinctTexAvals.size} distinct texture aval(s) and ${distinctSamplerAvals.size} distinct sampler aval(s); ` +
      `single-pair only in v1 (classifier should have caught this)`,
    );
  }
  // Drop the dedup scratch — see the `let` note above.
  distinctTexAvals = undefined;
  distinctSamplerAvals = undefined;
  if (shape !== undefined) shape.textures = textures ?? null;
  }

  // 4. DrawCall geometry. Classifier validates fields are heap-
  //    compatible (instanceCount≥1, firstInstance=0, non-indexed firstVertex=0).
  if (dc.kind === "indexed" && indices === undefined) {
    throw new Error("heapAdapter: indexed drawCall without indices");
  }
  if (dc.kind === "non-indexed" && indices !== undefined) {
    throw new Error("heapAdapter: non-indexed drawCall with an index buffer");
  }
  // Indexed → carry the index aval + the firstIndex/indexCount slice (folded
  // into the record's indexStart/indexCount; baseVertex is already baked into
  // the index values). Non-indexed → carry the vertex count; the megacall uses
  // the local vertex index directly (no index lookup).
  const geom = dc.kind === "indexed"
    ? { indices: indices!, firstIndex: dc.firstIndex, indexCount: dc.indexCount }
    : { vertexCount: dc.vertexCount };
  // A draw call that changes (a mesh whose data changes size) keeps its
  // count live: the snapshot above is only the first value (an empty mesh
  // was never drawn, a grown one drew its first vertices only).
  const geometry = ro.drawCall.isConstant
    ? undefined
    : ro.drawCall.map((d) => d.kind === "indexed"
        ? { count: d.indexCount, firstIndex: d.firstIndex }
        : { count: d.vertexCount, firstIndex: 0 });

  return {
    effect: ro.effect,
    ...(ro.pickId !== undefined ? { pickId: ro.pickId } : {}),
    ...(ro.debugName !== undefined ? { debugName: ro.debugName } : {}),
    pipelineState: ro.pipelineState,
    inputs,
    ...(instanceAttributes !== undefined ? { instanceAttributes } : {}),
    // Count binding, in preference order:
    //   1. The scene layer's shape-invariant drawCall marker carries
    //      the LIVE count aval (`__sgHeapSafeDraw.count`) — bind it so
    //      count ticks flow to the drawTable in place (epoch morphing,
    //      point add/remove) with no per-RO wrapper aval.
    //   2. Another draw call that changes: its count, live, like `geometry`
    //      above (lines whose number grew drew their first ones only).
    //   3. Snapshot ≠ 1 (not > 1): instanceCount 0 must flow through —
    //      the scan kernel emits indexCount × 0 = nothing, matching
    //      what the legacy path draws for zero instances. Omitting it
    //      would default to 1 and pack a garbage instance.
    ...((): { instanceCount?: aval<number> | number } => {
      const marker = (ro.drawCall as {
        __sgHeapSafeDraw?: { kind: string; count?: aval<number> };
      }).__sgHeapSafeDraw;
      if (marker?.count !== undefined) return { instanceCount: marker.count };
      if (!ro.drawCall.isConstant) return { instanceCount: ro.drawCall.map((d) => d.instanceCount) };
      return dc.instanceCount !== 1 ? { instanceCount: dc.instanceCount } : {};
    })(),
    ...geom,
    ...(geometry !== undefined ? { geometry } : {}),
    ...(textures !== undefined ? { textures } : {}),
    ...(textureSets !== undefined ? { textureSets } : {}),
    ...(ro.injectedStorage !== undefined && ro.injectedStorage.count > 0
      ? { storageBuffers: (() => { const m = new Map<string, aval<IBuffer>>(); ro.injectedStorage!.iter((n, av) => { m.set(n, av); }); return m; })() }
      : {}),
    ...(ro.storageBuffers !== undefined && ro.storageBuffers.count > 0
      ? { storageArrays: shape?.storageArrays ?? (() => {
          const m = new Map<string, aval<IBuffer>>();
          ro.storageBuffers!.iter((n, av) => { m.set(n, av); });
          if (shape !== undefined) shape.storageArrays = m;
          return m;
        })() }
      : {}),
    ...(shape !== undefined ? { shape } : {}),
    ...(ro.bounds !== undefined ? { bounds: ro.bounds } : {}),
    ...(ro.modeRules !== undefined ? { modeRules: ro.modeRules } : {}),
    ...(ro.modelChain !== undefined ? { modelChain: ro.modelChain } : {}),
    // Pass `active` through unforced so the heap path can subscribe
    // and react to flips without re-running the spec adapter.
    ...(ro.active !== undefined ? { active: ro.active } : {}),
  };
}
