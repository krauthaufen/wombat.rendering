// heapEffect — effect introspection + bucket-layout generation.
//
// Two stages:
//
//   1. `compileHeapEffect(effect)` — runs `effect.compile({target:"wgsl"})`
//      and returns the raw stage WGSL (untouched) plus a `schema`
//      describing the effect's surviving inputs / uniforms / outputs
//      (post link + DCE). No name hardcoding; everything is read off
//      `CompiledEffect.interface`.
//
//   2. `buildBucketLayout(schema, hasTextures, opts)` — turns a schema
//      into a concrete per-bucket WGSL prelude + a JS-side layout
//      object that knows where each named uniform / attribute lives
//      (struct field offset for packing). The IR rewriter in
//      `heapEffectIR.ts` consumes this layout to substitute uniform /
//      attribute reads with heap loads at the IR level.

import type { Effect } from "@aardworx/wombat.shader";
import { effectHoleKey } from "@aardworx/wombat.shader";
import * as wombatShader from "@aardworx/wombat.shader";

// ─── Schema (extracted from CompiledEffect.interface) ───────────────

export interface HeapEffectInput {
  readonly name: string;
  readonly wgslType: string;
  readonly byteSize: number;        // tightly-packed (vec3<f32> = 12, mat4 = 64)
  readonly location?: number;       // present on vertex-stage attributes
}

/**
 * One field of the VS-output / FS-input inter-stage struct ("VsOut"
 * conventionally). Drives the per-effect VsOut struct generated into
 * the prelude — no hardcoded clipPos/worldPos/etc. The runtime stays
 * agnostic to varying names, just like uniforms.
 */
export interface HeapVarying {
  readonly name: string;
  readonly wgslType: string;
  readonly location?: number;
  readonly builtin?: string;
  readonly interpolation?: "smooth" | "flat" | "centroid" | "sample" | "no-perspective";
}

/** One texture binding the effect declares (post link + DCE). */
export interface HeapTextureBinding {
  readonly name: string;
  /** WGSL type expression, e.g. "texture_2d<f32>", "texture_cube<f32>". */
  readonly wgslType: string;
  /**
   * Sampler dimension recovered from the effect IR. `"cube"` marks a
   * `samplerCube` binding: the heap does NOT bind a real `texture_cube`
   * (WebKit/Metal reject cube views over array textures). Instead the
   * binding is emitted as `texture_2d<f32>` over a packed 3×2 face grid,
   * and the IR rewrite maps `textureSample(cube, smp, dir)` →
   * `textureSample(name, smp, cubeProjectZup(dir))`. Absent → ordinary 2D.
   */
  readonly dim?: "2d" | "cube";
}

/** One sampler binding the effect declares (post link + DCE). */
export interface HeapSamplerBinding {
  readonly name: string;
  /** WGSL type — "sampler" or "sampler_comparison". */
  readonly wgslType: string;
  /** Shader-defined sampler state (filter/address/lod/anisotropy) from the
   *  IR; the adapter builds the GPUSamplerDescriptor from it, overriding the
   *  scene default. */
  readonly state?: {
    readonly filter: string;
    readonly addressU: string;
    readonly addressV: string;
    readonly addressW?: string;
    readonly comparison?: string;
    readonly maxAnisotropy?: number;
    readonly minLod?: number;
    readonly maxLod?: number;
    readonly mipLodBias?: number;
  } | undefined;
}

export interface HeapEffectSchema {
  readonly attributes: readonly HeapEffectInput[];
  readonly uniforms: readonly HeapEffectInput[];
  readonly varyings: readonly HeapVarying[];
  readonly fragmentOutputs: readonly { readonly name: string; readonly location: number; readonly wgslType: string }[];
  readonly textures: readonly HeapTextureBinding[];
  readonly samplers: readonly HeapSamplerBinding[];
  /** User-declared storage buffers (the OIT node pool & co) — bound at
   *  bucket level from scene-shared avals (`HeapDrawSpec.storageBuffers`).
   *  Absent/empty for ordinary effects. */
  readonly storageBuffers?: readonly { readonly name: string; readonly access: "read" | "read_write" }[];
}

export interface CompiledHeapEffect {
  readonly rawVs: string;
  readonly rawFs: string;
  readonly schema: HeapEffectSchema;
}

/**
 * Maps fragment-output names to framebuffer locations. Outputs not
 * in the map are pruned by `linkFragmentOutputs`, which cascades
 * through `pruneCrossStage` / `reduceUniforms` — uniforms that only
 * fed the dropped outputs vanish from the schema entirely.
 */
export interface FragmentOutputLayout {
  readonly locations: ReadonlyMap<string, number>;
}

// ─── Persistence helpers (localStorage, defensive) ──────────────────
//
// Used by the heap-effect compile caches (here + heapEffectIR). The
// persisted key embeds HEAP_PERSIST_VERSION — the "all participating
// repos" invalidation stamp: **bump it on any change to the heap IR
// rewrite, the WGSL emitter, wombat.shader's codegen, or anything else
// that makes a given effect id compile to different WGSL.** All access
// is wrapped — `localStorage` throws in private-browsing, when disabled,
// and on quota; every failure simply degrades to "recompute".

/** Cache-generation stamp for the persistent (localStorage) tier. */
// h12: the atlas PAGE SIZE is embedded in the WGSL (uv divisor) — it
// must be part of the persist key or a cached 4096-shader poisons an
// 8192-page session (black beyond the first quadrant). The size rides
// in the version string so any future size change re-keys too.
// h13: atlas pages became texture_2d_array layers (2 array bindings +
// runtime pageRef index instead of the 2×8 single-texture ladder).
// h14: samplerCube heap support — cube→2D sampler retarget + cubeProjectZup
// FS rewrite (heapEffectIR), cube bindings threaded through BucketLayout.
// h15: wombat.shader fuses every spelling of a builtin output into one port
// (gl_Position / Positions, gl_FragDepth / Depth) — fused WGSL changed, and
// a cached pre-fix compile (two @builtin(position) outputs) must not survive.
// h16: atlas UVs normalized by the bound array's size (solo pages for large
// textures, docs/heap-large-textures.md) instead of the page-size constant.
// h17: heap-managed storage buffers — host-backed read-only `var<storage>`
// reads are rewritten into arena loads (storage-ref drawHeader fields).
// h18: every drawHeader carries a `__bounds` ref (frustum culling), which
// can widen the header stride baked into the shaders.
// h21: atlas textures read in the vertex stage (or a helper) become atlas
// reads there too; the vertex module carries the atlas helpers.
export const HEAP_PERSIST_VERSION_BASE = "h21";
export const HEAP_PERSIST_VERSION = HEAP_PERSIST_VERSION_BASE; // legacy export (see persistVersionNow)
/** The wombat.shader version compiling the cached WGSL: a compiler change
 *  (fusion, linking, emit) re-keys the cache instead of serving WGSL the old
 *  compiler produced. `VERSION` is exported from wombat.shader 0.6.9 on;
 *  older builds key as "unknown" (the h15 base still re-keys them). */
export function shaderVersionNow(): string {
  return ((wombatShader as { VERSION?: string }).VERSION) ?? "unknown";
}
export function persistVersionNow(): string {
  return `${HEAP_PERSIST_VERSION_BASE}-aps${atlasPageSizeNow()}-ws${shaderVersionNow()}`;
}

/**
 * Uniforms whose drawHeader word IS the u32 value (no arena
 * indirection, no pool entry, no per-RO aval) — the `__layoutId`
 * mechanism generalised. Values come from first-class RenderObject
 * fields (`ro.pickId`), not the uniform provider. Fields must be
 * u32-typed.
 */
export const INLINE_HEADER_UNIFORMS: ReadonlySet<string> = new Set(["PickId"]);

/** True for fields read inline from the drawHeader word. */
export function isInlineHeaderField(f: { kind: string; name: string }): boolean {
  return f.kind === "uniform-ref" && (f.name === "__layoutId" || INLINE_HEADER_UNIFORMS.has(f.name));
}
export const HEAP_PERSIST_PREFIX = "wbt.heapfx.";

export function persistKey(version: string, kind: string, contentKey: string): string {
  return HEAP_PERSIST_PREFIX + version + "." + kind + "." + contentKey;
}

export function lsLoad<T>(key: string, isValid: (v: unknown) => v is T): T | undefined {
  try {
    const raw = globalThis.localStorage?.getItem(key);
    if (raw == null) return undefined;
    const v: unknown = JSON.parse(raw);
    return isValid(v) ? v : undefined;
  } catch { return undefined; }
}

export function lsStore(key: string, value: unknown): void {
  try {
    const ls = globalThis.localStorage;
    if (ls == null) return;
    const json = JSON.stringify(value);
    try { ls.setItem(key, json); }
    catch {
      // Likely quota — drop everything under our prefix and retry once.
      try {
        for (let i = ls.length - 1; i >= 0; i--) {
          const k = ls.key(i);
          if (k != null && k.startsWith(HEAP_PERSIST_PREFIX)) ls.removeItem(k);
        }
        ls.setItem(key, json);
      } catch { /* give up — recompute next time */ }
    }
  } catch { /* no storage */ }
}

// `effect.compile()` is itself id-keyed, but it runs the full optimiser
// pipeline on the first call for a given id, and `buildSchema(interface)`
// re-walks the interface every call — and `compileHeapEffect` is invoked
// once per family build. So:
//   tier 1 — module-level Map: no re-walk within a run.
//   tier 2 — localStorage: no re-walk across reloads. `CompiledHeapEffect`
//            is plain data (the post-optimisation WGSL strings + a schema
//            object), so it persists directly.
const _compiledHeapEffectMemCache = new Map<string, CompiledHeapEffect>();

function fboLayoutKey(layout: FragmentOutputLayout | undefined): string {
  if (layout === undefined) return "";
  return ":fbo[" + [...layout.locations.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([n, l]) => `${n}=${l}`).join("|") + "]";
}

// `compileHeapEffect` is asked for the same (effect, layout) once or more
// per draw that is added. The answers are kept per effect object, by
// layout object (a layout is immutable), and reused while the effect's
// holes still have the values they were compiled with; that skips
// building and hashing the content key.
const NO_LAYOUT = {};
const _lastCompiled = new WeakMap<Effect, { holes: string; byLayout: Map<object, CompiledHeapEffect> }>();

function isCompiledHeapEffect(v: unknown): v is CompiledHeapEffect {
  return typeof v === "object" && v !== null
    && typeof (v as CompiledHeapEffect).rawVs === "string"
    && typeof (v as CompiledHeapEffect).rawFs === "string"
    && typeof (v as CompiledHeapEffect).schema === "object";
}

export function compileHeapEffect(effect: Effect, fragmentOutputLayout?: FragmentOutputLayout): CompiledHeapEffect {
  // `effect.id` hashes the TEMPLATE, not the emitted code: closure-hole values
  // are specialised into the source as literals and do NOT move the id when a
  // getter's value changes at runtime. Keying only on the id therefore serves
  // WGSL built from a previous hole value — and because this cache is also
  // persisted, the stale shader outlives the page. Pair the id with a
  // fingerprint of the current holes (empty for the hole-free hot path).
  const holes = effectHoleKey(effect);
  let last = _lastCompiled.get(effect);
  if (last === undefined || last.holes !== holes) {
    last = { holes, byLayout: new Map() };
    _lastCompiled.set(effect, last);
  }
  const layoutKey = fragmentOutputLayout ?? NO_LAYOUT;
  let result = last.byLayout.get(layoutKey);
  if (result === undefined) {
    result = compileHeapEffectByContent(effect, holes, fragmentOutputLayout);
    if (last.byLayout.size < 8) last.byLayout.set(layoutKey, result);
  }
  return result;
}

function compileHeapEffectByContent(effect: Effect, holes: string, fragmentOutputLayout: FragmentOutputLayout | undefined): CompiledHeapEffect {
  const contentKey = effect.id + holes + fboLayoutKey(fragmentOutputLayout);
  const mem = _compiledHeapEffectMemCache.get(contentKey);
  if (mem !== undefined) return mem;
  const lsKey = persistKey(persistVersionNow(), "che", contentKey);
  const persisted = lsLoad(lsKey, isCompiledHeapEffect);
  if (persisted !== undefined) { _compiledHeapEffectMemCache.set(contentKey, persisted); return persisted; }
  const compiled = effect.compile(
    fragmentOutputLayout !== undefined
      ? { target: "wgsl", fragmentOutputLayout }
      : { target: "wgsl" },
  );
  const vsStage = compiled.stages.find(s => s.stage === "vertex");
  const fsStage = compiled.stages.find(s => s.stage === "fragment");
  const result: CompiledHeapEffect = {
    rawVs: vsStage?.source ?? "",
    rawFs: fsStage?.source ?? "",
    schema: buildSchema(compiled.interface),
  };
  _compiledHeapEffectMemCache.set(contentKey, result);
  lsStore(lsKey, result);
  return result;
}

// ─── IR-Type → WGSL-string + packed-size helpers ────────────────────

type ProgramInterface = ReturnType<Effect["compile"]>["interface"];
type IrType = ProgramInterface["uniformBlocks"][number]["fields"][number]["type"];

function buildSchema(iface: ProgramInterface): HeapEffectSchema {
  const attributes: HeapEffectInput[] = iface.attributes.map(a => ({
    name: a.name,
    wgslType: irTypeToWgsl(a.type),
    byteSize: a.byteSize,
    location: a.location,
  }));
  // When `instanceUniforms` (or any other rewrite) converts a uniform
  // read into a vertex-input fetch, the source module still carries the
  // original Uniform declaration. The interface extractor surfaces it
  // here, but the field is now satisfied by the per-instance attribute —
  // collecting it as a uniform too would double-book the name in the
  // drawHeader. Drop uniforms shadowed by an attribute of the same name.
  const attributeNames = new Set(attributes.map(a => a.name));
  const uniforms: HeapEffectInput[] = [];
  for (const block of iface.uniformBlocks) {
    for (const f of block.fields) {
      if (attributeNames.has(f.name)) continue;
      uniforms.push({
        name: f.name,
        wgslType: irTypeToWgsl(f.type),
        byteSize: irTypePackedSize(f.type),
      });
    }
  }
  // GLSL-style "loose" uniforms (no enclosing buffer name). On WGSL these
  // emit as individual `var<uniform>` decls; the heap IR rewrite substitutes
  // each `ReadInput("Uniform", name, ...)` with a per-draw heap load before
  // WGSL emit, so the loose decls never reach the final shader.
  for (const u of iface.uniforms) {
    if (attributeNames.has(u.name)) continue;
    uniforms.push({
      name: u.name,
      wgslType: irTypeToWgsl(u.type),
      byteSize: irTypePackedSize(u.type),
    });
  }
  // Inter-stage varyings: VS outputs (post link + DCE). The FS inputs
  // mirror these — `linkCrossStage` aligns them by semantic, so we
  // can use VS outputs as the single source of truth for VsOut.
  const vsStage = iface.stages.find(s => s.stage === "vertex");
  const varyings: HeapVarying[] = vsStage === undefined
    ? []
    : vsStage.outputs.map(o => {
        const v: {
          name: string; wgslType: string;
          location?: number; builtin?: string;
          interpolation?: "smooth" | "flat" | "centroid" | "sample" | "no-perspective";
        } = { name: o.name, wgslType: irTypeToWgsl(o.type) };
        if (o.location      !== undefined) v.location      = o.location;
        if (o.builtin       !== undefined) v.builtin       = o.builtin;
        if (o.interpolation !== undefined) v.interpolation = o.interpolation;
        return v as HeapVarying;
      });
  const fragmentOutputs = iface.fragmentOutputs.map(o => ({
    name: o.name, location: o.location, wgslType: irTypeToWgsl(o.type),
  }));
  // Texture/sampler bindings post-DCE. Comparison (shadow) samplers pair
  // with depth textures: the legalise pass marks both with
  // `comparison: true` — map them to "texture_depth_2d" /
  // "sampler_comparison". Everything else stays the v1 2D-float kind;
  // specialise further as multi-kind support lands in the DSL.
  const isComparison = (t: unknown): boolean =>
    typeof t === "object" && t !== null && (t as { comparison?: boolean }).comparison === true;
  // `samplerCube` bindings: the IR sampler Type carries `target: "Cube"`.
  // Record the dimension so the heap can route them through the packed
  // 2D face-grid path (buildBucketLayout → cubeTextureBindings) instead
  // of binding a real `texture_cube`. The wgslType stays `texture_2d<f32>`
  // — that IS what the heap binds; the IR rewrite retargets the sampler
  // decl Cube→2D so the emitted shader matches the BGL.
  const isCube = (t: unknown): boolean =>
    typeof t === "object" && t !== null && (t as { target?: string }).target === "Cube";
  const textures: HeapTextureBinding[] = iface.textures.map(t => ({
    name: t.name,
    wgslType: isComparison(t.type) ? "texture_depth_2d" : "texture_2d<f32>",
    ...(isCube(t.type) ? { dim: "cube" as const } : {}),
  }));
  const samplers: HeapSamplerBinding[] = iface.samplers.map(s => ({
    name: s.name, wgslType: isComparison(s.type) ? "sampler_comparison" : "sampler",
    ...(s.state !== undefined ? { state: s.state } : {}),
  }));
  const storageBuffers = iface.storageBuffers.map(sb => ({ name: sb.name, access: sb.access }));
  return {
    attributes, uniforms, varyings, fragmentOutputs, textures, samplers,
    ...(storageBuffers.length > 0 ? { storageBuffers } : {}),
  };
}

function irTypeToWgsl(t: IrType): string {
  switch (t.kind) {
    case "Float":  return "f32";
    case "Int":    return t.signed ? "i32" : "u32";
    case "Bool":   return "bool";
    case "Vector": return `vec${t.dim}<${irTypeToWgsl(t.element)}>`;
    case "Matrix": return `mat${t.cols}x${t.rows}<${irTypeToWgsl(t.element)}>`;
    case "Array": {
      const inner = irTypeToWgsl(t.element);
      return t.length === "runtime" ? `array<${inner}>` : `array<${inner}, ${t.length}>`;
    }
    default:
      throw new Error(`compileHeapEffect: cannot map IR Type kind '${t.kind}' to WGSL`);
  }
}

function irTypePackedSize(t: IrType): number {
  switch (t.kind) {
    case "Float":  return 4;
    case "Int":    return 4;
    case "Bool":   return 4;
    case "Vector": return t.dim * irTypePackedSize(t.element);
    case "Matrix": return t.cols * t.rows * irTypePackedSize(t.element);
    case "Array": {
      if (t.length === "runtime") {
        throw new Error("compileHeapEffect: runtime-sized arrays have no fixed packed size");
      }
      return t.length * irTypePackedSize(t.element);
    }
    default:
      throw new Error(`compileHeapEffect: cannot size IR Type kind '${t.kind}'`);
  }
}

// ─── Bucket layout ──────────────────────────────────────────────────

export interface DrawHeaderField {
  readonly name: string;            // schema name (e.g. "ModelTrafo")
  readonly wgslName: string;        // WGSL field name (e.g. "modelTrafoRef")
  readonly wgslType: string;        // "u32" for refs; "scalar"-packed for atlas texture-ref entries
  readonly byteOffset: number;
  readonly byteSize: number;
  /**
   * `storage-ref`: ref to the arena allocation holding a heap-managed
   * storage buffer (a host-backed, read-only `var<storage>` of the
   * effect). The shader's `Name[i]` reads are rewritten into loads
   * relative to this ref; the bytes are the host buffer's, verbatim.
   *
   * `bounds-ref` (`__bounds`, present in every layout): ref to the
   * draw's bounding box (6 floats: min xyz, max xyz), 0 when the draw
   * has none. Read by the culling pass only, never by the shader.
   */
  readonly kind: "uniform-ref" | "attribute-ref" | "texture-ref" | "storage-ref" | "bounds-ref";
  /**
   * For `uniform-ref`: the uniform's underlying WGSL type. The
   * rewriter uses this to pick the right inline read expression
   * (mat4x4 → 4 vec4 reads, vec3 → 3 f32 reads, etc.).
   */
  readonly uniformWgslType?: string;
  /**
   * For `attribute-ref`: the attribute's declared WGSL type. Drives
   * the inline `attributeLoadExpr` when generating preamble lets.
   */
  readonly attributeWgslType?: string;
  /**
   * For `texture-ref`: which sub-entry this is. Atlas-variant texture
   * bindings expand into four contiguous drawHeader entries —
   * `pageRef` (u32 slot index), `formatBits` (u32 packed sampler
   * state + mip + format), `origin` (vec2<f32>, mip-0 top-left in
   * normalized atlas coords), `size` (vec2<f32>, mip-0 size). The
   * runtime packs these as inline values (not pool refs); the
   * shader pass that consumes them lands in a follow-up PR.
   */
  readonly textureSub?: "pageRef" | "formatBits" | "origin" | "size";
  /** For `texture-ref`: the schema's logical texture binding name (shared by all four sub-entries). */
  readonly textureBindingName?: string;
}

export interface BucketLayout {
  /**
   * Stable content hash of everything in this layout that the IR
   * rewriter (`compileHeapEffectIR`) reads — drawHeader fields, the
   * per-instance sets, texture/sampler bindings, the atlas set, and the
   * prelude. Two `buildBucketLayout` calls with equivalent inputs
   * produce the same `id`, so downstream compiles can cache on
   * `(effect.id, layout.id, …)` instead of re-walking the IR.
   */
  readonly id: string;
  readonly drawHeaderFields: readonly DrawHeaderField[];
  readonly drawHeaderBytes: number;
  /** Generated WGSL prelude — bindings + per-effect VsOut struct. No helper fns, no DrawHeader struct. */
  readonly preludeWgsl: string;
  /** DrawHeader stride in u32 elements (drawHeaderBytes / 4). */
  readonly strideU32: number;
  /**
   * Names (schema-side) of uniforms that vary per instance. Populated
   * from `spec.instances.values` at addDraw time; the rewriter pulls
   * these via `instanceLoadExpr` instead of `uniformLoadExpr`.
   */
  readonly perInstanceUniforms: ReadonlySet<string>;
  /**
   * Names (schema-side) of attributes that vary per instance. Populated
   * from `spec.instanceAttributes` at addDraw time. The rewriter
   * indexes per-instance attribute reads by `iidx` (= `instance_index`
   * the megacall path) instead of `vid`.
   */
  readonly perInstanceAttributes: ReadonlySet<string>;
  /**
   * Texture bindings: name + WGSL type + bind-group binding number
   * (allocated starting at TEX_BINDING_START, after the four heap-
   * data bindings 0–3 and the three megacall bindings 4–6).
   */
  readonly textureBindings: readonly { readonly name: string; readonly wgslType: string; readonly binding: number }[];
  /** Sampler bindings, allocated after textures. */
  readonly samplerBindings: readonly { readonly name: string; readonly wgslType: string; readonly binding: number }[];
  /**
   * Atlas-routed texture binding names, exposed for the FS rewriter so
   * it can substitute `textureSample(name, smp, uv)` with the heap
   * `atlasSample(...)` helper for these names only.
   */
  readonly atlasTextureBindings: ReadonlySet<string>;
  /**
   * `samplerCube` binding names (schema `dim === "cube"`). Unlike
   * `atlasTextureBindings` this is a STATIC property of the effect (not
   * per-draw routing), so it is derived from the schema here rather than
   * threaded from the scene layer. The FS rewriter (heapEffectIR) uses it
   * to retarget the sampler decl Cube→2D and wrap sample dirs with
   * `cubeProjectZup`; the adapter packs the 6 faces into the 3×2 grid.
   */
  readonly cubeTextureBindings: ReadonlySet<string>;
  /**
   * User storage-buffer bindings (allocated from
   * HEAP_USER_STORAGE_BINDING_BASE, above the atlas range). Bound at
   * bucket level from `HeapDrawSpec.storageBuffers` — every RO in the
   * bucket shares the same buffers (they are scene-level injections
   * like the OIT node pool). FRAGMENT visibility only (WebGPU forbids
   * writable storage in vertex stages).
   */
  readonly storageBindings: readonly { readonly name: string; readonly access: "read" | "read_write"; readonly binding: number }[];
  /**
   * Storage buffers of the effect that live IN the arena instead of
   * being bound (each has a `storage-ref` drawHeader field and no entry
   * in `storageBindings`). Per draw, value-keyed like attributes.
   */
  readonly heapStorageBuffers: ReadonlySet<string>;
}

/**
 * First texture binding number; samplers come after the textures.
 * Bindings 0–3 are the four heap arena views, 4–6 are megacall
 * (drawTable, indexStorage, firstDrawInTile).
 */
export const HEAP_TEX_BINDING_START = 7;

/**
 * Legacy page-count constant. Pages are now LAYERS of one
 * `texture_2d_array` per format — the shader indexes `pageRef` at
 * runtime, so nothing in the binding model depends on a fixed count
 * anymore. Kept only as the historical default; the real cap lives in
 * `atlasMaxPagesNow()` (textureAtlas/atlasPool.ts) and layer counts
 * grow on demand.
 */
export const ATLAS_ARRAY_SIZE = 8;

/** Linear atlas array binding (`texture_2d_array<f32>`, all pages). */
export const ATLAS_LINEAR_BINDING_BASE = 11;
/** Srgb atlas array binding (`texture_2d_array<f32>`, all pages). */
export const ATLAS_SRGB_BINDING_BASE = ATLAS_LINEAR_BINDING_BASE + 1;
/** Atlas sampler binding. */
export const ATLAS_SAMPLER_BINDING = ATLAS_LINEAR_BINDING_BASE + 2;
/** First user storage-buffer binding (above the whole atlas range). */
export const HEAP_USER_STORAGE_BINDING_BASE = ATLAS_SAMPLER_BINDING + 1;

export function buildBucketLayout(
  schema: HeapEffectSchema,
  _hasTextures: boolean,
  opts: {
    perInstanceUniforms?: ReadonlySet<string>;
    perInstanceAttributes?: ReadonlySet<string>;
    /**
     * Names of schema texture bindings routed via the atlas binding-array
     * path. Each such binding is dropped from `textureBindings` /
     * `samplerBindings` and replaced with four `texture-ref` drawHeader
     * fields (pageRef / formatBits / origin / size). Pass an empty set
     * (default) for the standalone texture path.
     */
    atlasTextureBindings?: ReadonlySet<string>;
    /**
     * Names of the effect's storage buffers that are heap-managed: the
     * draw supplies host data, the arena holds it, and the shader reads
     * it through a `storage-ref` drawHeader field. Must be declared
     * read-only. The remaining storage buffers keep a bucket binding.
     */
    heapStorageBuffers?: ReadonlySet<string>;
  } = {},
): BucketLayout {
  const perInstanceUniforms = opts.perInstanceUniforms ?? new Set<string>();
  const perInstanceAttributes = opts.perInstanceAttributes ?? new Set<string>();
  const atlasTextureBindings = opts.atlasTextureBindings ?? new Set<string>();
  // Cube bindings are static (effect-level), so derive them from the
  // schema regardless of the caller — no per-spec threading required.
  const cubeTextureBindings = new Set<string>(
    schema.textures.filter(t => t.dim === "cube").map(t => t.name),
  );
  const drawHeaderFields: DrawHeaderField[] = [];

  // Per-draw uniforms → u32 ref slots in the DrawHeader. The runtime
  // (UniformPool) keeps one arena allocation per unique aval; sharing
  // across draws → shared ref → shared upload.
  let dhOff = 0;
  for (const u of schema.uniforms) {
    dhOff = roundUp(dhOff, 4);
    drawHeaderFields.push({
      name: u.name, wgslName: lowerFirst(u.name) + "Ref", wgslType: "u32",
      byteOffset: dhOff, byteSize: 4, kind: "uniform-ref",
      uniformWgslType: u.wgslType,
    });
    dhOff += 4;
  }

  // Attribute refs — same shape as uniform refs, also routed through the pool.
  for (const a of schema.attributes) {
    dhOff = roundUp(dhOff, 4);
    drawHeaderFields.push({
      name: a.name, wgslName: lowerFirst(a.name) + "Ref", wgslType: "u32",
      byteOffset: dhOff, byteSize: 4, kind: "attribute-ref",
      attributeWgslType: a.wgslType,
    });
    dhOff += 4;
  }

  // Heap-managed storage buffers: one ref each, like an attribute.
  const heapStorageBuffers = new Set<string>();
  for (const sb of schema.storageBuffers ?? []) {
    if (opts.heapStorageBuffers?.has(sb.name) !== true) continue;
    if (sb.access !== "read") {
      throw new Error(
        `heap: storage buffer '${sb.name}' is declared read_write; only read-only storage buffers can be heap-managed`,
      );
    }
    heapStorageBuffers.add(sb.name);
    dhOff = roundUp(dhOff, 4);
    drawHeaderFields.push({
      name: sb.name, wgslName: lowerFirst(sb.name) + "Ref", wgslType: "u32",
      byteOffset: dhOff, byteSize: 4, kind: "storage-ref",
    });
    dhOff += 4;
  }

  // Atlas-routed texture bindings: 24 bytes / binding split into
  // pageRef (u32) + formatBits (u32) + origin (vec2<f32>) + size
  // (vec2<f32>). Inline values, not pool refs — the runtime packs
  // them at addDraw time from the atlas acquisition + ISampler.
  for (const t of schema.textures) {
    if (!atlasTextureBindings.has(t.name)) continue;
    const base = lowerFirst(t.name);
    dhOff = roundUp(dhOff, 4);
    drawHeaderFields.push({
      name: `${t.name}.pageRef`, wgslName: `${base}PageRef`, wgslType: "u32",
      byteOffset: dhOff, byteSize: 4, kind: "texture-ref",
      textureSub: "pageRef", textureBindingName: t.name,
    });
    dhOff += 4;
    drawHeaderFields.push({
      name: `${t.name}.formatBits`, wgslName: `${base}FormatBits`, wgslType: "u32",
      byteOffset: dhOff, byteSize: 4, kind: "texture-ref",
      textureSub: "formatBits", textureBindingName: t.name,
    });
    dhOff += 4;
    dhOff = roundUp(dhOff, 8);
    drawHeaderFields.push({
      name: `${t.name}.origin`, wgslName: `${base}Origin`, wgslType: "vec2<f32>",
      byteOffset: dhOff, byteSize: 8, kind: "texture-ref",
      textureSub: "origin", textureBindingName: t.name,
    });
    dhOff += 8;
    drawHeaderFields.push({
      name: `${t.name}.size`, wgslName: `${base}Size`, wgslType: "vec2<f32>",
      byteOffset: dhOff, byteSize: 8, kind: "texture-ref",
      textureSub: "size", textureBindingName: t.name,
    });
    dhOff += 8;
  }

  const drawHeaderBytes = roundUp(dhOff, 16);
  const strideU32 = drawHeaderBytes / 4;

  // Allocate texture + sampler bindings starting at HEAP_TEX_BINDING_START.
  // Order: all SAMPLERS, then all textures. This matches wombat.shader's
  // WGSL emit for the STANDALONE path, where the effect's own decls are
  // kept (not stripped) and their `@binding` numbers come from
  // `compileModule`: a combined `Sampler X` splits into a `sampler` that
  // takes the lower slot and the paired `texture_*` the next. The heap is
  // strictly single-pair (heapScene asserts ≤1 texture + ≤1 sampler per
  // bucket), so "all samplers then all textures" reproduces exactly what
  // the emitter assigns — the BGL entry TYPE at each `@binding` then lines
  // up with the shader decl. Getting this backwards produced a
  // "Binding type in the shader (sampler) doesn't match the type in the
  // layout (texture)" validation error → an invalid pipeline that poisoned
  // the whole shared render pass (every co-resident heap/atlas draw
  // vanished). Atlas-routed bindings drop out entirely (their decls are
  // stripped, data flows through the drawHeader), so ordering only ever
  // matters for the non-atlas standalone bindings.
  // Samplers: drop the matching one when its texture is atlas-routed.
  // Heuristic: assume position-aligned (nth sampler pairs with nth
  // texture). Heap path's v1 surface only ever has 0..1 of each, so
  // this collapses to "if the lone texture is atlas, drop the lone
  // sampler too".
  const atlasSamplerNames = new Set<string>();
  for (let i = 0; i < schema.textures.length; i++) {
    const t = schema.textures[i]!;
    if (atlasTextureBindings.has(t.name)) {
      const s = schema.samplers[i];
      if (s !== undefined) atlasSamplerNames.add(s.name);
    }
  }
  let nextBinding = HEAP_TEX_BINDING_START;
  const samplerBindings = schema.samplers
    .filter(s => !atlasSamplerNames.has(s.name))
    .map(s => ({ name: s.name, wgslType: s.wgslType, binding: nextBinding++ }));
  const textureBindings = schema.textures
    .filter(t => !atlasTextureBindings.has(t.name))
    .map(t => ({ name: t.name, wgslType: t.wgslType, binding: nextBinding++ }));

  const isAtlasBucket = atlasTextureBindings.size > 0;
  // Extend the schema's varyings with flat-interpolated atlas threading
  // slots when atlas is in use — the prelude generator emits these into
  // VsOut so user VS code can write them and FS can read them. The
  // location numbers are picked after the existing varyings.
  const schemaForPrelude = isAtlasBucket
    ? extendSchemaWithAtlasVaryings(schema, atlasTextureBindings)
    : schema;
  const preludeWgsl = generatePrelude(
    schemaForPrelude, textureBindings, samplerBindings,
    isAtlasBucket,
  );

  // User storage buffers: deterministic order (by name) starting above
  // the atlas binding range.
  let nextStorageBinding = HEAP_USER_STORAGE_BINDING_BASE;
  const storageBindings = [...(schema.storageBuffers ?? [])]
    .filter(sb => !heapStorageBuffers.has(sb.name))
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    .map(sb => ({ name: sb.name, access: sb.access, binding: nextStorageBinding++ }));

  const base = {
    drawHeaderFields, drawHeaderBytes, preludeWgsl, strideU32,
    perInstanceUniforms, perInstanceAttributes,
    textureBindings, samplerBindings, atlasTextureBindings, cubeTextureBindings,
    storageBindings, heapStorageBuffers,
  };
  return { id: bucketLayoutId(base), ...base };
}

/** FNV-1a (32-bit) over a string — self-contained, no deps. Good enough
 *  for cache keys (a collision only ever costs a redundant recompile,
 *  never correctness, since these keys are always paired with `effect.id`). */
export function fnv1a32(s: string): number {
  let h = 0x811c9dc5 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) >>> 0;
  }
  return h >>> 0;
}

/** Deterministic content hash of a {@link BucketLayout}'s rewriter-visible
 *  fields. Same inputs ⇒ same id; used by `compileHeapEffectIR`'s cache. */
export function bucketLayoutId(l: Omit<BucketLayout, "id">): string {
  const parts: string[] = [`dhBytes=${l.drawHeaderBytes}`];
  for (const f of l.drawHeaderFields) {
    parts.push(`F:${f.name}|${f.wgslName}|${f.wgslType}|${f.byteOffset}|${f.byteSize}|${f.kind}|${f.uniformWgslType ?? ""}|${f.attributeWgslType ?? ""}|${f.textureSub ?? ""}|${f.textureBindingName ?? ""}`);
  }
  parts.push("PIU:" + [...l.perInstanceUniforms].sort().join(","));
  parts.push("PIA:" + [...l.perInstanceAttributes].sort().join(","));
  for (const t of l.textureBindings) parts.push(`T:${t.name}|${t.wgslType}|${t.binding}`);
  for (const s of l.samplerBindings) parts.push(`S:${s.name}|${s.wgslType}|${s.binding}`);
  for (const sb of l.storageBindings) parts.push(`SB:${sb.name}|${sb.access}|${sb.binding}`);
  parts.push("HSB:" + [...l.heapStorageBuffers].sort().join(","));
  parts.push("ATB:" + [...l.atlasTextureBindings].sort().join(","));
  parts.push("CTB:" + [...l.cubeTextureBindings].sort().join(","));
  // The prelude is derived from the above, but fold its hash in too —
  // cheap insurance against any generator path the field list misses.
  parts.push("PRE:" + fnv1a32(l.preludeWgsl).toString(36));
  return "bl_" + fnv1a32(parts.join("\n")).toString(36);
}

/**
 * Append flat-interpolated atlas threading varyings to a schema.
 * Locations follow the highest existing `@location(N)` so we don't
 * collide with effect-declared varyings.
 */
function extendSchemaWithAtlasVaryings(
  schema: HeapEffectSchema,
  atlasNames: ReadonlySet<string>,
): HeapEffectSchema {
  let nextLoc = 0;
  for (const v of schema.varyings) {
    if (v.location !== undefined) nextLoc = Math.max(nextLoc, v.location + 1);
  }
  const extras: HeapVarying[] = [];
  for (const name of atlasNames) {
    const v = atlasVaryingNames(name);
    extras.push({ name: v.pageRef,    wgslType: "u32",        location: nextLoc++, interpolation: "flat" });
    extras.push({ name: v.formatBits, wgslType: "u32",        location: nextLoc++, interpolation: "flat" });
    extras.push({ name: v.origin,     wgslType: "vec2<f32>",  location: nextLoc++, interpolation: "flat" });
    extras.push({ name: v.size,       wgslType: "vec2<f32>",  location: nextLoc++, interpolation: "flat" });
  }
  return { ...schema, varyings: [...schema.varyings, ...extras] };
}

function lowerFirst(s: string): string {
  return s.length === 0 ? s : s[0]!.toLowerCase() + s.slice(1);
}

function roundUp(value: number, mult: number): number {
  return Math.ceil(value / mult) * mult;
}

// ─── Prelude generation ─────────────────────────────────────────────

function generatePrelude(
  schema: HeapEffectSchema,
  textureBindings: readonly { name: string; wgslType: string; binding: number }[],
  samplerBindings: readonly { name: string; wgslType: string; binding: number }[],
  isAtlasBucket: boolean,
): string {
  // VsOut is generated from the schema's surviving VS outputs (post
  // link + DCE). No hardcoded fields — what the effect declared is
  // what ends up here.
  const vsOutBody = schema.varyings.map(v => `  ${vsOutFieldDecl(v)}: ${v.wgslType},`).join("\n");

  // Textures + samplers — one binding per surviving entry, starting
  // at HEAP_TEX_BINDING_START. The user's WGSL must reference them
  // by their schema name; the rewriter drops any DSL-emitted decls
  // that conflict.
  const texDecls = textureBindings.map(t =>
    `@group(0) @binding(${t.binding}) var ${t.name}: ${t.wgslType};`,
  ).join("\n");
  const smpDecls = samplerBindings.map(s =>
    `@group(0) @binding(${s.binding}) var ${s.name}: ${s.wgslType};`,
  ).join("\n");
  const samplingBlock = (texDecls.length > 0 || smpDecls.length > 0)
    ? `\n${texDecls}${texDecls && smpDecls ? "\n" : ""}${smpDecls}\n`
    : "";

  const megacallDecls = `\n@group(0) @binding(4) var<storage, read> drawTable:       array<u32>;\n@group(0) @binding(5) var<storage, read> indexStorage:    array<u32>;\n@group(0) @binding(6) var<storage, read> firstDrawInTile: array<u32>;`;

  const atlasBlock = isAtlasBucket ? generateAtlasPrelude() : "";

  return /* wgsl */`
@group(0) @binding(0) var<storage, read> heapU32:    array<u32>;
@group(0) @binding(1) var<storage, read> headersU32: array<u32>;
@group(0) @binding(2) var<storage, read> heapF32:    array<f32>;
@group(0) @binding(3) var<storage, read> heapV4f:    array<vec4<f32>>;${megacallDecls}
${samplingBlock}${atlasBlock}
struct VsOut {
${vsOutBody}
};
`;
}

/**
 * Atlas prelude: declares N independent `texture_2d<f32>` bindings
 * per format (linear + srgb), plus a shared atlas sampler. The N-way
 * `switch pageRef` ladder picks the matching texture pair for each
 * draw. Each atlas page is its own `GPUTexture` — adding pages to a
 * format is just a fresh allocation slotted into the next BGL entry,
 * no GPU-side `copyTextureToTexture` required.
 *
 * `binding_array<texture_2d<f32>, N>` would collapse the switch into
 * a runtime index but requires Chrome's experimental bindless
 * feature; the N-consecutive-bindings + switch pattern is native
 * WebGPU 1.0.
 *
 * Mip filtering is software (the GPU's mip walk would walk the
 * texture's mip chain, not our embedded Iliffe pyramid). LOD is
 * computed from screen-space derivatives of `uv * size_px` in mip-0
 * texels-per-screen-pixel.
 *
 * Sample math (verified by `tests-browser/atlas-sampling-conformance.test.ts`
 * to match native hardware bilinear within 1 LSB across clamp/repeat/
 * mirror at any uv):
 *   - Clamp:  atlas_p = origin_px + clamp(uv, 0, 1) * size_px
 *   - Mirror: atlas_p = origin_px + mirrorUv(uv) * size_px
 *   - Repeat: atlas_p = origin_px + fract(uv) * size_px, then shift ∓1
 *             if within 0.5 atlas-pixel of the sub-rect edge, so
 *             hardware bilinear straddles the outer wrap-gutter ring.
 * `origin_px` / `size_px` are atlas-pixel coordinates of mip-0, NOT
 * normalized. Mip-k rect is computed by walking the integer floor-
 * halving sequence that matches the CPU packer's pyramid layout.
 * Each sub-rect (incl. every mip slot) carries a 2-px gutter (inner
 * ring = clamp-replicate edge, outer ring = wrap = opposite edge)
 * filled by the upload kernel; without it bilinear at the edges
 * bleeds across sub-rect boundaries.
 */
// The atlas reads that take their level from screen-space derivatives: fragment stage only (a vertex stage has
// none, and GLSL does not compile dFdx there).
const DERIVATIVE_SAMPLES = /* wgsl */`
// textureSample: the level from the screen-space derivatives of the uv.
fn atlasSample(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  uv: vec2<f32>,
) -> vec4<f32> {
  // LOD on pre-wrap UV. dpdx/dpdy on the wrapped value spikes at the
  // fract/mirror seam (discontinuity → bogus huge derivative → tiny
  // mip selected → blurred band). Multiply by size_px to get
  // texels-per-screen-pixel.
  let dx = dpdx(uv) * size_px;
  let dy = dpdy(uv) * size_px;
  let rho = max(length(dx), length(dy));
  return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)));
}

// textureSampleBias: as textureSample, the level shifted.
fn atlasSampleBias(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  uv: vec2<f32>, bias: f32,
) -> vec4<f32> {
  let rho = max(length(dpdx(uv) * size_px), length(dpdy(uv) * size_px));
  return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)) + bias);
}

`;

export function generateAtlasPrelude(stage: "vertex" | "fragment" = "fragment"): string {
  return /* wgsl */`
${generateAtlasBindings()}

fn mirrorAtlasUv(u: f32) -> f32 {
  let t = u - floor(u * 0.5) * 2.0;
  return 1.0 - abs(t - 1.0);
}

// One axis: produce atlas-pixel coord from logical uv per wrap mode.
// mip_origin / mip_size are in atlas pixels for the target mip slot.
fn atlasAxisAt(uv: f32, mip_origin: f32, mip_size: f32, mode: u32) -> f32 {
  if (mode == 0u) {                       // clamp
    let c = clamp(uv, 0.0, 1.0);
    return mip_origin + c * mip_size;
  }
  if (mode == 2u) {                       // mirror
    let m = mirrorAtlasUv(uv);
    return mip_origin + m * mip_size;
  }
  // repeat
  let f = uv - floor(uv);
  var p = mip_origin + f * mip_size;
  let dL = p - mip_origin;
  let dR = (mip_origin + mip_size) - p;
  if      (dL < 0.5) { p = p - 1.0; }
  else if (dR < 0.5) { p = p + 1.0; }
  return p;
}

// Mip-k rect within the Iliffe pyramid, in atlas pixels. Matches the
// CPU packer's integer floor-halving (so non-pow2 sources still hit
// the right texels). 2-px gutter between adjacent mip slots.
const ATLAS_MIP_GAP: f32 = 4.0;

fn atlasMipOriginPx(origin: vec2<f32>, size: vec2<f32>, k: u32) -> vec2<f32> {
  if (k == 0u) { return origin; }
  let x = origin.x + size.x + ATLAS_MIP_GAP;
  var y = origin.y;
  var j: u32 = 1u;
  loop {
    if (j >= k) { break; }
    let mh = max(1.0, floor(size.y * exp2(-f32(j))));
    y = y + mh + ATLAS_MIP_GAP;
    j = j + 1u;
  }
  return vec2<f32>(x, y);
}

fn atlasMipSizePx(size: vec2<f32>, k: u32) -> vec2<f32> {
  return vec2<f32>(
    max(1.0, floor(size.x * exp2(-f32(k)))),
    max(1.0, floor(size.y * exp2(-f32(k)))),
  );
}

fn atlasSampleAtMip(
  pageRef: u32, format: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  k: u32,
  uv: vec2<f32>,
  addrU: u32, addrV: u32,
  filterNearest: u32,
) -> vec4<f32> {
  let mip_o = atlasMipOriginPx(origin_px, size_px, k);
  let mip_s = atlasMipSizePx(size_px, k);
  var px = atlasAxisAt(uv.x, mip_o.x, mip_s.x, addrU);
  var py = atlasAxisAt(uv.y, mip_o.y, mip_s.y, addrV);
  // Nearest (point) filtering: the atlas has no per-sub-rect GPUSampler —
  // every sub-rect shares one hardware-linear atlasSampler — so point
  // filtering is done here by snapping the atlas-pixel coord to the texel
  // center. Bilinear evaluated exactly at a texel center returns that
  // single texel, i.e. nearest. (Shader-defined sampler state: the
  // mag/min filter bits ride in formatBits, see samplerStateBits.)
  if (filterNearest == 1u) {
    px = floor(px) + 0.5;
    py = floor(py) + 0.5;
  }
  // by the bound array's size: the shared pages, or a solo page sized to
  // one large texture (docs/heap-large-textures.md)
  let atlasUv = vec2<f32>(px, py) / select(vec2<f32>(textureDimensions(atlasLinear)), vec2<f32>(textureDimensions(atlasSrgb)), format == 1u);
${generateAtlasSwitch()}
  return vec4<f32>(0.0);
}

// One texture lookup at an explicit level of detail: the two nearest
// stored mips, blended. Every way of sampling an atlas texture ends here.
fn atlasSampleLod(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  uv: vec2<f32>, lodIn: f32,
) -> vec4<f32> {
  let format  = formatBits & 0x1u;
  let numMips = (formatBits >> 16u) & 0xFu;
  let addrU   = (formatBits >> 4u) & 0x3u;
  let addrV   = (formatBits >> 6u) & 0x3u;
  // mag/min filter bits (samplerStateBits): linear=1, nearest=0. The atlas
  // filters in software, so the mag bit drives a single texel-snap flag for
  // both axes — enough to distinguish MinMagMipPoint from MinMagMipLinear.
  let filterNearest = u32(((formatBits >> 8u) & 0x3u) == 0u);
  let maxLod = f32(max(numMips, 1u) - 1u);
  let lod = clamp(lodIn, 0.0, maxLod);
  let lo = u32(floor(lod));
  let hi = min(lo + 1u, max(numMips, 1u) - 1u);
  let t  = lod - f32(lo);
  let a = atlasSampleAtMip(pageRef, format, origin_px, size_px, lo, uv, addrU, addrV, filterNearest);
  if (numMips <= 1u) { return a; }
  let b = atlasSampleAtMip(pageRef, format, origin_px, size_px, hi, uv, addrU, addrV, filterNearest);
  return mix(a, b, t);
}

${stage === "fragment" ? DERIVATIVE_SAMPLES : ""}// textureSampleLevel: the level given.
fn atlasSampleLevel(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  uv: vec2<f32>, level: f32,
) -> vec4<f32> {
  return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, level);
}

// textureSampleGrad: the level from the derivatives given.
fn atlasSampleGrad(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>,
) -> vec4<f32> {
  let rho = max(length(ddx * size_px), length(ddy * size_px));
  return atlasSampleLod(pageRef, formatBits, origin_px, size_px, uv, log2(max(rho, 1e-6)));
}

// textureLoad: one texel of one stored level, by its integer coordinates.
fn atlasLoad(
  pageRef: u32, formatBits: u32,
  origin_px: vec2<f32>, size_px: vec2<f32>,
  coords: vec2<i32>, level: i32,
) -> vec4<f32> {
  let numMips = (formatBits >> 16u) & 0xFu;
  let k = u32(clamp(level, 0, i32(max(numMips, 1u)) - 1));
  let uv = (vec2<f32>(coords) + vec2<f32>(0.5)) / atlasMipSizePx(size_px, k);
  return atlasSampleAtMip(pageRef, formatBits & 0x1u, origin_px, size_px, k, uv, 0u, 0u, 1u);
}
`;
}

import { atlasPageSizeNow } from "./textureAtlas/atlasPool.js";

/**
 * Emit the 3 atlas binding declarations: one linear
 * `texture_2d_array<f32>` (all linear pages as layers), one srgb
 * array, and the shared atlas sampler. `pageRef` is the runtime layer
 * index — no per-page bindings, no fixed page count.
 */
export function generateAtlasBindings(): string {
  return [
    `@group(0) @binding(${ATLAS_LINEAR_BINDING_BASE}) var atlasLinear: texture_2d_array<f32>;`,
    `@group(0) @binding(${ATLAS_SRGB_BINDING_BASE}) var atlasSrgb: texture_2d_array<f32>;`,
    `@group(0) @binding(${ATLAS_SAMPLER_BINDING}) var atlasSampler: sampler;`,
  ].join("\n");
}

/**
 * Emit the array sample for `atlasSampleAtMip`: `pageRef` indexes the
 * format family's layer at runtime. Out-of-range layers (placeholder
 * bind, page not yet allocated) return vec4(0) via the guard, matching
 * the old ladder's default case.
 */
export function generateAtlasSwitch(): string {
  return [
    `  let _nLayers = select(textureNumLayers(atlasLinear), textureNumLayers(atlasSrgb), format == 1u);`,
    `  if (pageRef < _nLayers) {`,
    // (an explicit level may be sampled inside a branch: ONE lookup, in the array the placement names)
    `    if (format == 1u) { return textureSampleLevel(atlasSrgb, atlasSampler, atlasUv, pageRef, 0.0); }`,
    `    return textureSampleLevel(atlasLinear, atlasSampler, atlasUv, pageRef, 0.0);`,
    `  }`,
  ].join("\n");
}

/** Render one varying as the WGSL field declaration: `[@builtin(...) | @location(N)] [@interpolate(...)] name`. */
function vsOutFieldDecl(v: HeapVarying): string {
  if (v.builtin !== undefined) return `@builtin(${v.builtin}) ${v.name}`;
  const interp = v.interpolation !== undefined ? ` @interpolate(${v.interpolation})` : "";
  if (v.location === undefined) {
    throw new Error(`heapEffect: varying '${v.name}' has neither @builtin nor @location`);
  }
  return `@location(${v.location})${interp} ${v.name}`;
}

/** Atlas-texture varying names used by the VS→FS threading + FS preamble. */
export function atlasVaryingNames(name: string): {
  pageRef: string; formatBits: string; origin: string; size: string;
} {
  return {
    pageRef:    `_h_${name}PageRef`,
    formatBits: `_h_${name}FormatBits`,
    origin:     `_h_${name}Origin`,
    size:       `_h_${name}Size`,
  };
}


/**
 * Megacall VS prelude: binary-search `drawTable` (one record per slot,
 * 5 u32s: firstEmit, drawIdx, indexStart, indexCount, instanceCount)
 * for the slot owning the given `emitIdx`, then split the in-record
 * offset into `(instId, vid)` so per-RO instancing collapses to one
 * record + one drawIndirect. Defines:
 *   - `heap_drawIdx` — per-RO selector for header reads.
 *   - `instId`         — instance index in [0, instanceCount-1].
 *   - `vid`            — vertex index pulled from indexStorage.
 *
 * Layout: each record emits `indexCount * instanceCount` vertices.
 * `local = emitIdx - firstEmit`, `instId = local / indexCount`,
 * `vid = indices[indexStart + local % indexCount]`.
 */
export function megacallSearchPrelude(): string {
  // The shared megacall values (`heap_drawIdx`, `instId`, `vid`) are
  // declared as `let` locals inside the @vertex fn body. Wombat.shader's
  // composed-stage helper functions (extractFusedEntry) that reference
  // these identifiers are post-processed in `applyMegacallToEmittedVs`
  // to receive them as `u32` parameters — module-scope `var<private>`
  // is rejected by some WGSL parsers (Safari/WebKit), so we thread the
  // values through helper signatures instead.
  return `  let _tileIdx = emitIdx >> 6u;\n  var lo: u32 = firstDrawInTile[_tileIdx];\n  var hi: u32 = firstDrawInTile[_tileIdx + 1u];\n  loop {\n    if (lo >= hi) { break; }\n    let _mid = (lo + hi + 1u) >> 1u;\n    if (drawTable[_mid * 5u] <= emitIdx) { lo = _mid; } else { hi = _mid - 1u; }\n  }\n  let _slot = lo;\n  let _firstEmit  = drawTable[_slot * 5u + 0u];\n  let heap_drawIdx: u32 = drawTable[_slot * 5u + 1u];\n  let _indexStart = drawTable[_slot * 5u + 2u];\n  let _indexCount = drawTable[_slot * 5u + 3u];\n  let _local      = emitIdx - _firstEmit;\n  let instId: u32 = _local / _indexCount;\n  let _li: u32    = _local % _indexCount;\n  var vid: u32    = _li;\n  if (_indexStart != 0xffffffffu) { vid = indexStorage[_indexStart + _li]; }\n`;
}
