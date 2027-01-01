// hybridScene — composes the heap-bucket fast path with the legacy
// per-RO path into a single render-pass renderer.
//
// Pipeline (fused — one aset stage per backend):
//   1. `flattenRenderTree(tree)` → `aset<RenderObject>` (drops intra-
//      pass ordering by contract).
//   2. `flat.chooseA(ro => elig(ro).map(e => e ? spec : undefined))`
//      → `aset<HeapDrawSpec>` fed to `buildHeapScene`; the adapter is
//      memoized per-RO so the same RO always maps to the same spec
//      object (delta-driven removal identifies the right entry).
//      Reactive: an RO migrates when its eligibility predicate marks
//      (e.g. an `aval<IBuffer>` flips host↔gpu).
//   3. `flat.chooseA(ro => elig(ro).map(e => e ? undefined : leaf))`
//      wrapped as `RenderTree.unorderedFromSet` and fed to
//      `ScenePass`. Same NodeWalker machinery as the legacy
//      `RenderTask`.
//
// Per-frame:
//   - `update(token)` runs both backends' update phases (CPU work
//     only — pool repacks, RO preparation).
//   - `encodeIntoPass(passEnc, token)` runs both backends' draw
//     emission into the caller-managed render pass.
//
// Order between the two batches inside the pass is irrelevant by
// the aset contract — the framebuffer's depth/blend ops resolve any
// apparent ordering. State changes between batches are limited to
// pipeline + bind-group switches at the boundary; both batches retain
// their internal amortization.

import { ASet, AVal, AbstractReader, AdaptiveObject, AdaptiveToken, HashSetDelta, SetOperation, type IAdaptiveObject, type aset, type aval, type AdaptiveToken as _T, transact, markOutdated } from "@aardworx/wombat.adaptive";
import type { CompiledEffect, Effect } from "../core/shader.js";
import type { FramebufferSignature } from "../core/framebufferSignature.js";
import { RenderTree } from "../core/renderTree.js";
import type { RenderObject } from "../core/renderObject.js";
import { ScenePass } from "./scenePass.js";
import { flattenRenderTree } from "./flattenTree.js";
import { materializeRow, type RenderRowSet } from "../core/index.js";
import { isHeapEligible } from "./heapEligibility.js";
import { renderObjectToHeapSpec } from "./heapAdapter.js";
import { buildHeapScene, type HeapDrawFeed, type HeapDrawSpec, type HeapScene, type HeapStorage } from "./heapScene.js";
import type { DrawShape } from "./heapAdapter.js";
import type { FragmentOutputLayout } from "./heapEffect.js";
import { ATLAS_PAGE_FORMATS, AtlasPool } from "./textureAtlas/atlasPool.js";
import { checkAttributes } from "./missingAttributes.js";
import { isGL, shaderTargetOf } from "../core/backend.js";

void (null as AdaptiveToken | _T | null);

export interface CompileHybridSceneOptions {
  /**
   * Maps each fragment-output name an effect emits to its framebuffer
   * attachment location. Used by both backends — the heap path uses
   * it during effect introspection, the legacy path passes it to
   * `Effect.compile`. Omitted ⇒ derive from `signature.colorNames`
   * by index.
   */
  readonly fragmentOutputLayout?: FragmentOutputLayout;
  /**
   * Override `Effect → CompiledEffect`. Defaults to
   * `effect.compile({ target: "wgsl", fragmentOutputLayout })` with
   * the `fragmentOutputLayout` resolved as above. Used only by the
   * legacy path; the heap path calls `compileHeapEffect` itself.
   */
  readonly compileEffect?: (e: Effect, sig: FramebufferSignature) => CompiledEffect;
  /**
   * Global on/off switch for the heap fast path. When `false`, every
   * `RenderObject` routes through the legacy per-RO path regardless
   * of its own eligibility — equivalent to forcing `isHeapEligible`
   * to `false` for the whole scene. Reactive: flipping it migrates
   * ROs between subsets via the existing `filterA` partition.
   *
   * Use cases:
   *  - A/B perf comparisons (heap vs legacy on identical scenes).
   *  - Quick fallback if a heap-path bug shows up on a specific
   *    workload — flip the cval, ship.
   *
   * Default: `AVal.constant(true)` (heap path on for eligible ROs).
   */
  readonly heapEnabled?: aval<boolean>;
  /**
   * §6 family-merge opt-in — pass-through to `BuildHeapSceneOptions`.
   * When true, all effects collapse into one bucket per pipelineState.
   * Default false (per-effect buckets).
   */
  readonly enableFamilyMerge?: boolean;
  /**
   * §7 derived-uniforms opt-in — pass-through to `BuildHeapSceneOptions`.
   */
  readonly enableDerivedUniforms?: boolean;
  /**
   * §3 — per-arena-chunk byte cap. Pass-through to
   * `BuildHeapSceneOptions.maxChunkBytes`. Demo / test value
   * (e.g. 4 MB) exercises multi-chunk routing without needing
   * massive workloads.
   */
  readonly maxChunkBytes?: number;
  /** Pre-size heap arena chunks (bytes) — pass-through to `BuildHeapSceneOptions.initialArenaBytes`. */
  readonly initialArenaBytes?: number;
  /**
   * Recognise objects made of the same objects apart from their uniforms
   * (`DrawShape`) and bring them in by a shared plan. Default true;
   * `false` translates and adds every object in full (for comparison).
   */
  readonly enableDrawShapes?: boolean;
  /** Heap arena compaction toggle — pass-through to `BuildHeapSceneOptions.enableCompaction`. */
  readonly enableCompaction?: boolean;
  /** Compaction waste floor (bytes) — pass-through to `BuildHeapSceneOptions.compactionWasteFloorBytes`. */
  readonly compactionWasteFloorBytes?: number;
  /** A shared heap arena — pass-through to `BuildHeapSceneOptions.storage`. */
  readonly storage?: HeapStorage;
}

export interface HybridScene {
  /** The heap half (for tests). */
  readonly heapSceneForTest: HeapScene;
  /**
   * Where the scene's objects are drawn: on the heap, on the legacy path
   * (`waiting`: of those, the heap-eligible ones the texture atlas had no
   * room for yet), or by neither (not drawable).
   */
  placement(): { heap: number; legacy: number; waiting: number; neither: number };
  /** The texture atlas of this scene: its page edge, and per format how many pages there are and may be. */
  atlas(): { pageSize: number; formats: Record<string, { pages: number; cap: number }> };
  /**
   * Run both backends' CPU-side update phases. Idempotent within a
   * frame. Call before opening the render pass.
   */
  update(token: AdaptiveToken): void;
  /**
   * Encode pre-pass compute work the heap path needs (drawTable GPU
   * prefix-sum). Must be called BEFORE `beginRenderPass`. No-op when
   * the heap path has no buckets or none are dirty.
   */
  encodeComputePrep(enc: GPUCommandEncoder, token: AdaptiveToken): void;
  /**
   * Encode draws from both backends into the caller-managed render
   * pass. Heap batch first, legacy batch second — order is contract-
   * irrelevant inside one pass.
   */
  encodeIntoPass(passEnc: GPURenderPassEncoder, token: AdaptiveToken): void;
  /**
   * Cheap check for "is there anything to draw?". Lets the caller
   * skip opening the render pass entirely when both backends are
   * empty AND no clear is requested. Must be called after `update`.
   */
  hasDraws(): boolean;
  /**
   * Number of GPU buckets the heap path is currently emitting. With
   * §6 family-merge in v1 this typically collapses to 1 per
   * pipelineState. Useful for status / dev-overlay text.
   */
  heapBucketCount(): number;
  /** DEBUG: outstanding live ROs in the heap path. */
  heapTotalDraws(): number;
  /** DEBUG: cumulative addDraw invocations on the heap scene. */
  __addDrawCalls(): number;
  /** DEBUG: cumulative removeDraw invocations on the heap scene. */
  __removeDrawCalls(): number;
  /** DEBUG: current legacy-path RO count. */
  __legacyCount(): number;
  /** Per-frame breakdown of §7 derived-uniforms work (CPU). */
  heapDerivedTimings(): {
    pullMs: number; uploadMs: number; encodeMs: number; records: number;
  };
  /** Diagnostic: download heap state and verify drawHeader refs land in
   *  arena, drawTable rows reference valid indices, prefix sum is
   *  consistent, attribute alloc headers (typeId/length) are sane and
   *  data is finite. Returns issue strings + counts. */
  validateHeap(): Promise<{
    arenaBytes: number; issues: string[];
    okRefs: number; badRefs: number;
    drawTableRows: number; drawTableErrs: number; prefixSumErrs: number;
    attrAllocsChecked: number; attrAllocsBad: number;
    tilesChecked: number; tilesBad: number;
    vidChecks: number; vidBad: number;
    indicesHash: string;
  }>;
  /** Per-emit CPU draw simulator — samples the global emit space,
   *  reproduces the binary-search + (slot, _local, instId, vid)
   *  recovery, and verifies every storage-buffer read address is
   *  in-bounds and reads finite data. Reports any out-of-bounds. */
  simulateDraws(samples?: number): Promise<{
    emitsChecked: number; oob: number; issues: string[];
  }>;
  /** GPU-side binary-search probe — dispatches a kernel mirroring the
   *  render VS preamble; for each sampled emit, compares GPU-resolved
   *  slot to CPU-resolved slot. Mismatches indicate the search loop
   *  (or one of its inputs as seen by the kernel) miscomputes. */
  probeBinarySearch(samples?: number): Promise<{
    emitsChecked: number; gpuMismatches: number; issues: string[];
  }>;
  /** Triangle-level coherence check — for each sampled triangle base,
   *  verifies all three of its emits resolve to the same slot. */
  checkTriangleCoherence(samples?: number): Promise<{
    trianglesChecked: number; crossSlot: number; issues: string[];
  }>;
  dispose(): void;
}

function defaultFragmentOutputLayout(sig: FramebufferSignature): FragmentOutputLayout {
  const locations = new Map<string, number>();
  sig.colorNames.forEach((name, i) => locations.set(name, i));
  return { locations };
}

export function compileHybridScene(
  device: GPUDevice,
  signature: FramebufferSignature,
  tree: RenderTree,
  opts: CompileHybridSceneOptions = {},
): HybridScene {
  const fragmentOutputLayout =
    opts.fragmentOutputLayout ?? defaultFragmentOutputLayout(signature);
  const compileEffect =
    opts.compileEffect ?? ((e: Effect, _sig: FramebufferSignature) =>
      e.compile({ target: shaderTargetOf(device), fragmentOutputLayout }));

  // ─── Partition ───────────────────────────────────────────────────
  // Memoize the eligibility predicate per-RO so both partition sides
  // share one underlying observation. The per-RO eligibility is ANDed
  // with the global `heapEnabled` toggle — flipping that off forces
  // every RO to legacy.
  //
  // FUSION: each side is ONE `chooseA` straight off `flat` — the old
  // `filterA(elig)` + `choose(spec)` (heap) and `filterA(notElig)` +
  // `map(leaf)` (legacy) pipelines carried an intermediate aset each,
  // i.e. a full History + per-element state of pure plumbing, plus a
  // negation aval per RO. `chooseA`'s per-element wrapper rides
  // `elig(ro).map(...)`, which for a CONSTANT eligibility (asserted
  // rows under a constant `heapEnabled`, or fully-static ROs)
  // collapses to a lazy constant — no adaptive node, no edges.
  const heapEnabled = opts.heapEnabled ?? AVal.constant(true);
  const gl = isGL(device);
  const eligCache = new WeakMap<RenderObject, aval<boolean>>();
  const elig = (ro: RenderObject): aval<boolean> => {
    // Producer-asserted ROs (`heapAsserted: true`) skip the per-RO
    // predicate entirely — they all share the scene-level toggle aval
    // (see RenderObject.heapAsserted).
    if (ro.heapAsserted === true) return heapEnabled;
    let av = eligCache.get(ro);
    if (av === undefined) {
      const perRO = isHeapEligible(ro);
      // Constant collapse (static RO + constant heapEnabled): a plain
      // constant instead of a custom aval + two subscriptions per RO.
      av = heapEnabled.isConstant && perRO.isConstant
        ? AVal.constant(heapEnabled.force(/* allow-force */) && perRO.force(/* allow-force */))
        : AVal.custom(t => heapEnabled.getValue(t) && perRO.getValue(t));
      eligCache.set(ro, av);
    }
    return av;
  };

  // ─── Row sets (instance-tables M2 proper) ────────────────────────
  // `Rows` nodes on the STATIC spine are consumed directly: the heap
  // gets one choose stage per set (row → spec over the shared
  // template), the flat pipeline never sees per-row RenderObjects.
  // Rows under reactive containers stay in the tree and go through
  // the materialization fallback (correct, just not accelerated).
  // Producer contract (dom row lowering): a Rows node's template is
  // heap-asserted and seeded before its first row arrives.
  const rowSets: RenderRowSet[] = [];
  const stripRows = (t: RenderTree): RenderTree => {
    switch (t.kind) {
      case "Rows":
        rowSets.push(t.set);
        return RenderTree.empty;
      case "Ordered":
        return RenderTree.ordered(...t.children.map(stripRows));
      case "Unordered":
        return RenderTree.unordered(...t.children.map(stripRows));
      default:
        return t;
    }
  };
  const strippedTree = stripRows(tree);
  const flat = flattenRenderTree(strippedTree);

  // ─── Atlas pool ──────────────────────────────────────────────────
  // Per-scene Tier-S atlas pool. Owned by this hybrid scene; disposed
  // alongside the heap path. The adapter consults it to classify
  // textures into Tier S (atlas-packed) vs Tier L (standalone). MVP:
  // the adapter currently always returns Tier L (see heapAdapter
  // comments) — the pool is wired here so the next PR can add Tier-S
  // classification without touching this file.
  const atlasPool = new AtlasPool(device);
  (globalThis as { __atlasDebug?: AtlasPool }).__atlasDebug = atlasPool;

  // ─── Heap subset → HeapDrawSpec aset ─────────────────────────────
  // Memoize the adapter: aset removal must identify the SAME spec
  // object that addition produced; the underlying HashSet uses
  // identity/equality and HeapDrawSpec is plain (no structural hash).
  // WeakMap keyed by RO ensures the same RO always maps to the same
  // spec instance, even if the RO migrates out and back in.
  const specCache = new WeakMap<RenderObject, HeapDrawSpec>();
  // A null spec means "cannot be placed right now" — today: the texture atlas is
  // full. Such an RO is dropped from this cycle's heap set instead of rendering,
  // and NOT cached, so the next cycle retries it (by then a released tile will
  // usually have freed atlas space). It costs a missing tile for a frame or two;
  // the alternative was an exception in the frame callback, which killed the
  // render loop outright.
  const specOf = (ro: RenderObject, shape?: DrawShape): HeapDrawSpec | undefined => {
    let spec = specCache.get(ro);
    if (spec === undefined) {
      const built = renderObjectToHeapSpec(ro, AdaptiveToken.top, atlasPool, {
        enableDerivedUniforms: opts.enableDerivedUniforms !== false,
        ...(shape !== undefined ? { shape } : {}),
      });
      if (built === null) return undefined;
      spec = built;
      specCache.set(ro, spec);
    }
    return spec;
  };
  // A draw whose linked shader reads an attribute it lacks reaches
  // neither path: reported once, left out, the rest of the scene draws
  // (runtime/missingAttributes.ts). The choose stages below call this
  // once per RO (the compile it reads is memoized per effect), so it
  // keeps no per-RO state.
  const drawable = (ro: RenderObject): boolean => checkAttributes(device, ro, fragmentOutputLayout);
  // Row sets: one choose stage per set — row → spec via the cached
  // materialized RO (prototype over the shared template). `undefined`
  // (atlas-full) drops the row for the cycle, like the flat path.
  const rowSpecSets = rowSets.map((set) =>
    ASet.bind(
      (on: boolean) =>
        on
          ? set.rows.choose((row) => {
              const ro = materializeRow(set, row);
              return drawable(ro) ? specOf(ro) : undefined;
            })
          : ASet.empty<HeapDrawSpec>(),
      heapEnabled,
    ));

  // ONE fused stage: eligibility routes straight into the spec.
  // Constant eligibility (asserted rows, fully-static ROs) takes the
  // closure-free branch: an eager constant wrapper per RO — and the
  // OTHER side of the partition collapses onto ONE shared
  // `constant(undefined)`, so ChooseAReader's aval-keyed refcount map
  // holds a single entry for the whole eligible population.
  const CONST_UNDEF = AVal.constant(undefined);

  // ─── Draw shapes ─────────────────────────────────────────────────
  // Objects that are made of the same OBJECTS apart from their uniforms
  // (see `DrawShape`) are recognised by walking a trie of those objects'
  // identities. The first object of a shape is checked and translated in
  // full; the others take the verdict (drawable, heap-eligible for good)
  // and the shared parts of the spec from the shape, and the heap scene
  // adds them by the shape's draw plan. Nothing is assumed about objects
  // that share nothing: they find no shape and go the full way.
  const shapesOn = opts.enableDrawShapes !== false;
  const NONE = {};
  const shapeRoot = new WeakMap<object, unknown>();
  const next = (level: WeakMap<object, unknown>, key: object): WeakMap<object, unknown> => {
    let n = level.get(key) as WeakMap<object, unknown> | undefined;
    if (n === undefined) { n = new WeakMap(); level.set(key, n); }
    return n;
  };
  /**
   * Down the trie by every aval of a texture / sampler map, in the map's
   * order (the same names with the same avals walk the same way), closed
   * by a marker so that one map's avals are never taken for the start of
   * the next. Any number of textures: an effect may sample as many as it
   * likes.
   */
  const walk = (level: WeakMap<object, unknown>, m: { iter(f: (k: string, v: object) => void): void }): WeakMap<object, unknown> => {
    m.iter((_k, v) => { level = next(level, v); });
    return next(level, NONE);
  };
  const shapeOfRo = new WeakMap<RenderObject, DrawShape | null>();
  const shapeFor = (ro: RenderObject): DrawShape | undefined => {
    let s = shapeOfRo.get(ro);
    if (s === undefined) { s = findShape(ro) ?? null; shapeOfRo.set(ro, s); }
    return s ?? undefined;
  };
  const findShape = (ro: RenderObject): DrawShape | undefined => {
    if (!shapesOn || ro.instanceAttributes !== undefined || ro.modeRules !== undefined) return undefined;
    if (ro.injectedStorage !== undefined && ro.injectedStorage.count > 0) return undefined;
    if (!ro.drawCall.isConstant || (ro.drawCall as { __sgHeapSafeDraw?: unknown }).__sgHeapSafeDraw !== undefined) return undefined;
    if (Object.getPrototypeOf(ro) !== Object.prototype) return undefined;   // (a row over a template)
    // (a shape keeps the texture placement with the sampler's VALUE: not for a sampler that changes)
    let fixedSamplers = true;
    ro.samplers.iter((_n, av) => { if (!av.isConstant) fixedSamplers = false; });
    if (!fixedSamplers) return undefined;
    let storage: object = NONE, storageName = "";
    if (ro.storageBuffers !== undefined && ro.storageBuffers.count > 0) {
      if (ro.storageBuffers.count > 1) return undefined;
      ro.storageBuffers.iter((n, av) => { storage = av; storageName = n; });
    }
    let level = next(shapeRoot, ro.effect);
    level = next(level, ro.vertexAttributes);
    level = next(level, ro.indices ?? NONE);
    level = next(level, ro.drawCall);
    level = next(level, ro.pipelineState ?? NONE);
    level = next(level, storage);
    level = walk(level, ro.textures as never);
    level = walk(level, ro.samplers as never);
    const key = ro.bounds ?? NONE;
    let shape = level.get(key) as DrawShape | undefined;
    if (shape === undefined) { shape = { fast: false, storageName }; level.set(key, shape); }
    return shape.storageName === storageName ? shape : undefined;
  };

  // ─── The partition: ONE pass over the scene's objects ────────────
  // Every object goes to exactly one of the heap (as its draw spec), the
  // legacy path (as a leaf) or neither (not drawable). The scene's set
  // of objects is read ONCE; each object is placed as it arrives and
  // its place is handed to the side that takes it. (This used to be two
  // filter stages over the same set, one per side, each with a change
  // set, a cache entry and a wrapper value per object.) An object whose
  // eligibility can change is watched and moved when it does.
  const leafCache = new WeakMap<RenderObject, RenderTree>();
  const leafOf = (ro: RenderObject): RenderTree => {
    let l = leafCache.get(ro);
    if (l === undefined) { l = RenderTree.leaf(ro); leafCache.set(ro, l); }
    return l;
  };
  // ─── What a spec takes a VALUE of ────────────────────────────────
  // A draw spec holds most of an object as avals the heap follows. Two
  // things it holds by value, read when it is built: a sampler's state
  // (packed into the draw header) and an indexed draw call's base vertex
  // (added to the index values). When one of them changes the object is
  // translated again: its draw is taken out and put in anew.
  const takenOf = (ro: RenderObject): aval<unknown>[] | undefined => {
    let out: aval<unknown>[] | undefined;
    ro.samplers.iter((_n, av) => { if (!av.isConstant && !(out ??= []).includes(av)) out.push(av); });
    if (!ro.drawCall.isConstant && ro.indices !== undefined) (out ??= []).push(ro.drawCall);
    return out;
  };
  const takenValues = (avs: readonly aval<unknown>[], tok: AdaptiveToken): unknown[] => {
    const out: unknown[] = [];
    for (const av of avs) {
      const v = av.getValue(tok) as { kind?: string; baseVertex?: number };
      if (v === null || typeof v !== "object") { out.push(v); continue; }
      // (a draw call: its kind and base vertex; a sampler: the value itself)
      if (v.kind === "indexed" || v.kind === "non-indexed") out.push(v.kind, v.baseVertex ?? 0); else out.push(v);
    }
    return out;
  };
  const sameValues = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);
  /** The values the cached spec of an object was built with. */
  const specTaken = new WeakMap<RenderObject, unknown[]>();

  const NEITHER = 0, HEAP = 1, LEGACY = 2;
  type Place = typeof NEITHER | typeof HEAP | typeof LEGACY;
  /** What a side is told: net changes since it last asked (an add and a remove cancel). */
  interface Taker { readonly place: Place; put(value: unknown, count: number): void }
  const netPut = (pending: Map<unknown, number>, value: unknown, count: number): void => {
    const n = (pending.get(value) ?? 0) + count;
    if (n === 0) pending.delete(value); else pending.set(value, n);
  };

  class Partition extends AdaptiveObject {
    private readonly reader = flat.getReader();
    private readonly placed = new Map<RenderObject, Place>();
    /** Objects whose eligibility can change, by the value that decides it. */
    private readonly watched = new Map<IAdaptiveObject, RenderObject | Set<RenderObject>>();
    private dirty = new Set<IAdaptiveObject>();
    /** Objects whose spec took a value of an aval (`takenOf`), by that aval. */
    private readonly taken = new Map<IAdaptiveObject, RenderObject | Set<RenderObject>>();
    private takenDirty = new Set<IAdaptiveObject>();
    private readonly takers: Taker[] = [];
    /** Heap-eligible objects the atlas had no room for: on the legacy path until it has. */
    private readonly waiting = new Set<RenderObject>();
    private retryAt = 0;
    private retryNow = false;

    /** A side joins: it is first told everything already in its place. */
    attach(t: Taker): void {
      for (const [ro, p] of this.placed) if (p === t.place) t.put(this.payload(ro, p), 1);
      this.takers.push(t);
    }

    override inputChanged(_t: unknown, o: IAdaptiveObject): void {
      if (this.watched.has(o)) this.dirty.add(o);
      if (this.taken.has(o)) this.takenDirty.add(o);
    }

    /** Bring the placement up to date; `token` is the asking side's (so a change marks it). */
    sync(token: AdaptiveToken): void {
      // (asking again moves objects between the sides, so it has to happen in an
      // evaluation both sides take part in: this one is marked for the next frame)
      if (this.waiting.size > 0 && !this.retryNow && performance.now() >= this.retryAt) {
        this.retryNow = true;
        queueMicrotask(() => transact(() => markOutdated(this)));
      }
      this.evaluateAlways(token, (tok) => {
        if (!this.outOfDate) return;
        if (this.retryNow) {
          this.retryNow = false;
          this.retryAt = performance.now() + 1000;
          for (const ro of [...this.waiting]) {
            if (this.placed.get(ro) !== LEGACY) { this.waiting.delete(ro); continue; }
            if (this.heapOrWait(ro, tok) !== HEAP) continue;
            this.tell(ro, LEGACY, -1);
            this.placed.set(ro, HEAP);
            this.tell(ro, HEAP, 1);
          }
        }
        this.reader.getChanges(tok).iter((op) => {
          const ro = op.value;
          if (op.count > 0) {
            if (this.placed.has(ro)) return;
            const p = this.place(ro, tok);
            this.placed.set(ro, p);
            if (p !== NEITHER) this.tell(ro, p, 1);
          } else {
            const p = this.placed.get(ro);
            if (p === undefined) return;
            this.placed.delete(ro);
            this.waiting.delete(ro);
            this.unwatch(ro);
            this.untake(ro);
            if (p !== NEITHER) this.tell(ro, p, -1);
          }
        });
        if (this.dirty.size > 0) {
          const dirty = this.dirty;
          this.dirty = new Set();
          for (const o of dirty) {
            const ros = this.watched.get(o);
            if (ros === undefined) continue;
            // (read again: that is also what keeps this subscribed to it)
            const on = (o as unknown as aval<boolean>).getValue(tok);
            for (const ro of ros instanceof Set ? [...ros] : [ros]) {
              const was = this.placed.get(ro);
              if (was === undefined) continue;
              const now: Place = on ? this.heapOrWait(ro, tok) : LEGACY;
              if (now === was) continue;
              if (was !== NEITHER) this.tell(ro, was, -1);
              this.placed.set(ro, now);
              if (now !== NEITHER) this.tell(ro, now, 1);
            }
          }
        }
        if (this.takenDirty.size > 0) {
          const dirty = this.takenDirty;
          this.takenDirty = new Set();
          const again = new Set<RenderObject>();
          for (const o of dirty) {
            const ros = this.taken.get(o);
            if (ros === undefined) continue;
            for (const ro of ros instanceof Set ? ros : [ros]) again.add(ro);
          }
          for (const ro of again) {
            const avs = takenOf(ro);
            if (avs === undefined) continue;
            // (read again: that is also what keeps this subscribed to them)
            const values = takenValues(avs, tok);
            // (not on the heap now: its spec is looked at when it comes back, see `heapOrWait`)
            if (this.placed.get(ro) !== HEAP) continue;
            const built = specTaken.get(ro);
            if (built !== undefined && sameValues(built, values)) continue;
            this.tell(ro, HEAP, -1);
            specCache.delete(ro);
            const now = this.heapOrWait(ro, tok);
            this.placed.set(ro, now);
            this.tell(ro, now, 1);
          }
        }
      });
    }

    /**
     * The heap, or (its textures do not fit the atlas right now) the legacy
     * path for the time being. Such an object used to be drawn by NEITHER
     * path: it simply vanished, and stayed gone. Now it is drawn the
     * ordinary way and asked again about once a second.
     */
    private heapOrWait(ro: RenderObject, tok: AdaptiveToken, shape?: DrawShape): Place {
      const avs = takenOf(ro);
      if (avs !== undefined) {
        const values = takenValues(avs, tok);
        const built = specTaken.get(ro);
        // (a spec kept from an earlier time on the heap, built with other values: not that one.
        //  One the heap is drawing right now is exchanged by `sync`, which tells the heap.)
        if (built !== undefined && !sameValues(built, values) && this.placed.get(ro) !== HEAP) specCache.delete(ro);
        if (!specCache.has(ro)) specTaken.set(ro, values);
        for (const av of avs) {
          const o = av as unknown as IAdaptiveObject;
          const ros = this.taken.get(o);
          if (ros === undefined) this.taken.set(o, ro);
          else if (ros instanceof Set) ros.add(ro);
          else if (ros !== ro) this.taken.set(o, new Set([ros, ro]));
        }
      }
      if (specOf(ro, shape) !== undefined) { this.waiting.delete(ro); return HEAP; }
      this.waiting.add(ro);
      return LEGACY;
    }

    private place(ro: RenderObject, tok: AdaptiveToken): Place {
      const shape = shapeFor(ro);
      if (shape !== undefined && shape.fast) return this.heapOrWait(ro, tok, shape);
      if (!drawable(ro)) return NEITHER;
      const e = elig(ro);
      if (e.isConstant) {
        // Why force here: constant — immutable by definition.
        const on = e.force(/* allow-force */);
        if (!on) return LEGACY;
        // (drawable and eligible for good: so is every other object of its shape)
        if (shape !== undefined) shape.fast = true;
        return this.heapOrWait(ro, tok, shape);
      }
      const on = e.getValue(tok);
      const o = e as unknown as IAdaptiveObject;
      const ros = this.watched.get(o);
      if (ros === undefined) this.watched.set(o, ro);
      else if (ros instanceof Set) ros.add(ro);
      else this.watched.set(o, new Set([ros, ro]));
      if (!on) return LEGACY;
      return this.heapOrWait(ro, tok);
    }

    private untake(ro: RenderObject): void {
      if (this.taken.size === 0) return;
      for (const av of takenOf(ro) ?? []) {
        const o = av as unknown as IAdaptiveObject;
        const ros = this.taken.get(o);
        if (ros instanceof Set) { ros.delete(ro); if (ros.size === 0) this.taken.delete(o); }
        else if (ros === ro) this.taken.delete(o);
      }
    }

    private unwatch(ro: RenderObject): void {
      if (this.watched.size === 0) return;
      const o = elig(ro) as unknown as IAdaptiveObject;
      const ros = this.watched.get(o);
      if (ros === undefined) return;
      if (ros instanceof Set) { ros.delete(ro); if (ros.size === 0) this.watched.delete(o); }
      else if (ros === ro) this.watched.delete(o);
    }

    counts(): { heap: number; legacy: number; waiting: number; neither: number } {
      let heap = 0, legacy = 0, neither = 0;
      for (const p of this.placed.values()) { if (p === HEAP) heap++; else if (p === LEGACY) legacy++; else neither++; }
      return { heap, legacy, waiting: this.waiting.size, neither };
    }

    /** What a side gets for an object: its spec (heap) or its leaf (legacy). */
    private payload(ro: RenderObject, p: Place): unknown {
      return p === HEAP ? specCache.get(ro) : leafOf(ro);
    }

    private tell(ro: RenderObject, p: Place, count: number): void {
      const value = this.payload(ro, p);
      for (const t of this.takers) if (t.place === p) t.put(value, count);
    }
  }
  const partition = new Partition();
  /** How many objects are where (for diagnostics): on the heap, on the legacy path, and of those waiting for the atlas. */
  const placementCounts = (): { heap: number; legacy: number; waiting: number; neither: number } => partition.counts();

  /** A side as an ordinary set (the legacy tree; the heap when row sets join it). */
  class SideReader<T> extends AbstractReader<HashSetDelta<T>> implements Taker {
    private readonly pending = new Map<unknown, number>();
    constructor(readonly place: Place) {
      super(HashSetDelta.empty<T>());
      partition.attach(this);
    }
    put(value: unknown, count: number): void { netPut(this.pending, value, count); }
    override compute(tok: AdaptiveToken): HashSetDelta<T> {
      partition.sync(tok);
      if (this.pending.size === 0) return HashSetDelta.empty<T>();
      const ops: SetOperation<T>[] = [];
      for (const [v, c] of this.pending) ops.push(new SetOperation(v as T, c));
      this.pending.clear();
      return HashSetDelta.ofArray(ops);
    }
  }
  /** The heap's side handed over directly: the changes as they are, no set in between. */
  class HeapFeed extends AdaptiveObject implements Taker, HeapDrawFeed {
    readonly place = HEAP;
    private pending = new Map<unknown, number>();
    constructor() { super(); partition.attach(this); }
    put(value: unknown, count: number): void { netPut(this.pending, value, count); }
    getChanges(token: AdaptiveToken): { iter(f: (op: { value: HeapDrawSpec; count: number }) => void): void } {
      return this.evaluateAlways(token, (tok) => {
        partition.sync(tok);
        const taken = this.pending;
        if (taken.size > 0) this.pending = new Map();
        return {
          iter(f: (op: { value: HeapDrawSpec; count: number }) => void): void {
            for (const [value, count] of taken) f({ value: value as HeapDrawSpec, count });
          },
        };
      });
    }
  }

  /**
   * The heap's side AND the row sets' specs handed over directly (the heap
   * toggle being on for good): each row set is read once, a row's spec is
   * made as the row arrives and named again when it leaves. Nothing is
   * kept per row here — a row's object and that object's spec are cached
   * by identity (`materializeRow`, `specCache`), so the row that leaves
   * finds the spec it was added as. (As a union of `choose` stages this
   * held every row three times over: the stage's entry, its result set and
   * the union's set.)
   */
  class RowHeapFeed extends AdaptiveObject implements Taker, HeapDrawFeed {
    readonly place = HEAP;
    private pending = new Map<unknown, number>();
    private readonly readers = rowSets.map((set) => set.rows.getReader());
    constructor() { super(); partition.attach(this); }
    put(value: unknown, count: number): void { netPut(this.pending, value, count); }
    getChanges(token: AdaptiveToken): { iter(f: (op: { value: HeapDrawSpec; count: number }) => void): void } {
      return this.evaluateAlways(token, (tok) => {
        partition.sync(tok);
        const ops: { value: HeapDrawSpec; count: number }[] = [];
        if (this.pending.size > 0) {
          for (const [value, count] of this.pending) ops.push({ value: value as HeapDrawSpec, count });
          this.pending = new Map();
        }
        for (let i = 0; i < this.readers.length; i++) {
          const set = rowSets[i]!;
          this.readers[i]!.getChanges(tok).iter((op) => {
            const ro = materializeRow(set, op.value);
            if (op.count > 0) {
              // (`undefined`: not drawable, or the atlas is full — the row is left out)
              const spec = drawable(ro) ? specOf(ro) : undefined;
              if (spec !== undefined) ops.push({ value: spec, count: 1 });
            } else {
              // (no spec: the row was left out when it arrived)
              const spec = specCache.get(ro);
              if (spec !== undefined) ops.push({ value: spec, count: -1 });
            }
          });
        }
        return {
          iter(f: (op: { value: HeapDrawSpec; count: number }) => void): void {
            for (const op of ops) f(op);
          },
        };
      });
    }
  }
  // Why force here: constant — immutable by definition.
  const heapAlwaysOn = heapEnabled.isConstant && heapEnabled.force(/* allow-force */) === true;

  const allHeapSpecs: aset<HeapDrawSpec> | HeapDrawFeed = rowSpecSets.length === 0
    ? new HeapFeed()
    : heapAlwaysOn ? new RowHeapFeed()
    : ASet.unionMany(ASet.ofArray([ASet.ofReader(() => new SideReader<HeapDrawSpec>(HEAP)), ...rowSpecSets]));

  const heapScene: HeapScene = buildHeapScene(device, signature, allHeapSpecs, {
    fragmentOutputLayout,
    atlasPool,
    ...(opts.enableFamilyMerge === true ? { enableFamilyMerge: true } : {}),
    ...(opts.enableDerivedUniforms === false ? { enableDerivedUniforms: false } : {}),
    ...(opts.maxChunkBytes !== undefined ? { maxChunkBytes: opts.maxChunkBytes } : {}),
    ...(opts.initialArenaBytes !== undefined ? { initialArenaBytes: opts.initialArenaBytes } : {}),
    ...(opts.enableCompaction !== undefined ? { enableCompaction: opts.enableCompaction } : {}),
    ...(opts.compactionWasteFloorBytes !== undefined ? { compactionWasteFloorBytes: opts.compactionWasteFloorBytes } : {}),
    ...(opts.storage !== undefined ? { storage: opts.storage } : {}),
  });

  // ─── Legacy subset → RenderTree → ScenePass ──────────────────────
  // The unordered-from-set wrapper drops index/order info; the legacy
  // path inherits the same "no order inside a pass" contract. Re-using
  // the existing NodeWalker machinery means RO preparation, caching,
  // and resource ref-counting all behave exactly as the master path.
  // ONE fused stage (ineligible → leaf); the leaf wrapper is memoized
  // so eligibility flips re-emit the identical tree object.
  const legacyFromFlat: aset<RenderTree> = ASet.ofReader(() => new SideReader<RenderTree>(LEGACY));
  // Row sets render legacy ONLY when the global heap toggle is off —
  // with the (default) constant-true toggle the bind collapses and
  // this contributes nothing.
  const legacySet = rowSets.length === 0
    ? legacyFromFlat
    : ASet.union(
        legacyFromFlat,
        ASet.bind(
          (on: boolean) =>
            on
              ? ASet.empty<RenderTree>()
              : ASet.unionMany(ASet.ofArray(rowSets.map((set) =>
                  set.rows.choose((r) => {
                    const ro = materializeRow(set, r);
                    return drawable(ro) ? leafOf(ro) : undefined;
                  })))),
          heapEnabled,
        ),
      );
  const legacyTree: RenderTree = RenderTree.unorderedFromSet(legacySet);
  const scenePass = new ScenePass(device, signature, legacyTree, compileEffect);
  // DEBUG registry: per-hybrid-scene live draw counts (heap vs legacy) so
  // multi-task pipelines (OIT) can be inspected from the console.
  const dbgEntry = {
    sig: signature.colorNames.join("+"),
    heap: () => heapScene.stats.totalDraws,
    /** Pool avals set aside unread / re-queued on activation (in total). */
    deferred: () => heapScene.stats.deferredAvals,
    requeued: () => heapScene.stats.requeuedAvals,
    legacy: () => scenePass.collect().length,
    /** GPU geometry arena bytes (the arena is SHARED page-wide — any
     *  entry reports the global figure). */
    gpuBytes: () => heapScene.stats.geometryBytes,
  };
  const dbgArr = ((globalThis as any).__hybridScenes ??= []) as (typeof dbgEntry)[];
  dbgArr.push(dbgEntry);

  return {
    /** (tests: the heap half) */
    heapSceneForTest: heapScene,
    placement: placementCounts,
    atlas: () => ({
      pageSize: atlasPool.pageEdgeNow,
      formats: Object.fromEntries(ATLAS_PAGE_FORMATS.map((f) => [f, { pages: atlasPool.pagesFor(f).length, cap: atlasPool.capFor(f) }])),
    }),
    update(token: AdaptiveToken): void {
      // Batch all of this frame's atlas uploads (tile ingest during
      // heapScene.update → pool.acquire) into ONE queue submission —
      // per-tile submits stall multi-frame when several tiles land at once.
      atlasPool.beginUploadBatch();
      heapScene.update(token);
      atlasPool.flushUploadBatch();
      scenePass.update(token);
    },
    encodeComputePrep(enc: GPUCommandEncoder, token: AdaptiveToken): void {
      heapScene.encodeComputePrep(enc, token);
    },
    encodeIntoPass(passEnc: GPURenderPassEncoder, token: AdaptiveToken): void {
      heapScene.encodeIntoPass(passEnc);
      scenePass.encodeIntoPass(passEnc, token);
    },
    hasDraws(): boolean {
      // Heap path tracks count in stats; legacy path's leaf count is
      // a cheap walker-tree scan when empty (collect into a fresh
      // array). The sentinel here is "both empty" — caller decides
      // whether a clear-only pass is still worth opening.
      if (heapScene.stats.totalDraws > 0) return true;
      return scenePass.collect().length > 0;
    },
    heapBucketCount(): number {
      return heapScene.stats.groups;
    },
    heapTotalDraws(): number {
      return heapScene.stats.totalDraws;
    },
    __addDrawCalls(): number {
      const fn = (heapScene as unknown as { __addDrawCalls?: () => number }).__addDrawCalls;
      return fn ? fn() : -1;
    },
    __removeDrawCalls(): number {
      const fn = (heapScene as unknown as { __removeDrawCalls?: () => number }).__removeDrawCalls;
      return fn ? fn() : -1;
    },
    __legacyCount(): number {
      return scenePass.collect().length;
    },

    heapDerivedTimings() {
      const s = heapScene.stats;
      return {
        pullMs:   s.derivedPullMs,
        uploadMs: s.derivedUploadMs,
        encodeMs: s.derivedEncodeMs,
        records:  s.derivedRecords,
      };
    },
    validateHeap() {
      return (heapScene as unknown as { _debug: { validateHeap(): Promise<{
        arenaBytes: number; issues: string[];
        okRefs: number; badRefs: number;
        drawTableRows: number; drawTableErrs: number; prefixSumErrs: number;
        attrAllocsChecked: number; attrAllocsBad: number;
        tilesChecked: number; tilesBad: number;
        vidChecks: number; vidBad: number;
        indicesHash: string;
      }> } })._debug.validateHeap();
    },
    simulateDraws(samples?: number) {
      return (heapScene as unknown as { _debug: { simulateDraws(s?: number): Promise<{
        emitsChecked: number; oob: number; issues: string[];
      }> } })._debug.simulateDraws(samples);
    },
    probeBinarySearch(samples?: number) {
      return (heapScene as unknown as { _debug: { probeBinarySearch(s?: number): Promise<{
        emitsChecked: number; gpuMismatches: number; issues: string[];
      }> } })._debug.probeBinarySearch(samples);
    },
    checkTriangleCoherence(samples?: number) {
      return (heapScene as unknown as { _debug: { checkTriangleCoherence(s?: number): Promise<{
        trianglesChecked: number; crossSlot: number; issues: string[];
      }> } })._debug.checkTriangleCoherence(samples);
    },
    dispose(): void {
      // Both debug globals hold the scene: left in, a disposed scene's
      // geometry stays reachable for the page's life.
      const i = dbgArr.indexOf(dbgEntry);
      if (i >= 0) dbgArr.splice(i, 1);
      const g = globalThis as { __atlasDebug?: AtlasPool };
      if (g.__atlasDebug === atlasPool) delete g.__atlasDebug;
      heapScene.dispose();
      scenePass.dispose();
      atlasPool.dispose();
    },
  };
}

// `aset` reference keeps the import live for documentation comments.
const _asetTypeGuard: aset<unknown> | undefined = undefined;
void _asetTypeGuard;
// Same for ASet: re-exported here as a hint (the helper uses ASet.* internally).
void ASet;
