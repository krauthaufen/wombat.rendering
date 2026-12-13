import { setAtlasPageSize, setAtlasMaxPages, setAtlasGrowthLayers, atlasLimitsFor } from "./textureAtlas/atlasPool.js";
import { watchDeviceErrors, reportDeviceError } from "./deviceErrors.js";
// Runtime — the user-facing entry point. Holds the device +
// effect-compilation hook, exposes `compile(commands)` and
// (eventually) `renderTo(...)`.

import type { Command, CompiledEffect, Effect, FramebufferSignature, IRenderTask, RenderTree } from "../core/index.js";
import type { alist, aval } from "@aardworx/wombat.adaptive";
import { compileRenderTask, type RuntimeContext } from "./renderTask.js";
import { renderTo, type RenderToOptions, type RenderToResult } from "./renderTo.js";
import { isGL, shaderTargetOf } from "../core/backend.js";
import { AVal } from "@aardworx/wombat.adaptive";

export interface RuntimeOptions {
  readonly device: GPUDevice;
  /**
   * Optional override for `Effect → CompiledEffect`. Defaults to
   * `effect.compile({ target: "wgsl" })`. Override when tests want
   * a hand-built CompiledEffect or when the caller needs custom
   * `CompileOptions` (`skipMatrixReversal`, source-file labelling,
   * …).
   */
  readonly compileEffect?: (effect: Effect, signature: FramebufferSignature) => CompiledEffect;
  /**
   * Global on/off toggle for the heap fast path. When `false`,
   * every RO routes through the legacy per-RO renderer. Reactive:
   * ROs migrate between heap and legacy subsets when the cval
   * flips. Useful for A/B perf comparisons. Default: heap on.
   */
  readonly heapEnabled?: aval<boolean>;
  /**
   * §6 family-merge opt-in. When `true`, all heap-eligible effects
   * collapse into one bucket per pipelineState via layoutId-switch
   * dispatch. Default `false`: each effect lands in its own bucket /
   * shader / pipeline. Per-effect bucketing is at-or-better than
   * merged on tested workloads; merge stays opt-in until the v2
   * trace-based auto-trigger lands.
   */
  readonly enableFamilyMerge?: boolean;
  /**
   * §7 derived-uniforms opt-in. When true, ModelView / ViewProj /
   * ModelViewProj / NormalMatrix / *TrafoInv / etc. are produced by a
   * df32 GPU compute pre-pass instead of being supplied per-RO by the
   * uniform provider. ROs MUST supply ModelTrafo / ViewTrafo /
   * ProjTrafo as `aval<Trafo3d>` for any derived they consume.
   */
  readonly enableDerivedUniforms?: boolean;
  /**
   * §3 — per-arena-chunk byte cap for the heap path. Threaded into
   * `HybridSceneOptions.maxChunkBytes`. Pass a small value (e.g. 4 MB)
   * from a demo / test to exercise multi-chunk routing.
   */
  readonly maxChunkBytes?: number;
  /**
   * Pre-size heap arena chunks (bytes) — threaded into
   * `BuildHeapSceneOptions.initialArenaBytes`. Streaming apps should pass
   * their expected working-set size to avoid pow2 grow-copies (full-arena
   * GPU copy + bind-group rebuilds) mid-navigation.
   */
  readonly initialArenaBytes?: number;
  /** Atlas page edge in texels. Default: from the device's limits
   *  (`atlasLimitsFor`: 4096, 2048 on devices whose 2D textures are
   *  smaller). Desktops may pass 8192 — 4× resident-texture capacity
   *  for streaming scenes. Must be set at Runtime construction (before
   *  shader generation). */
  readonly atlasPageSize?: number;
  /** Max atlas pages (texture-array layers) per format family. Default:
   *  16, at most the device's `maxTextureArrayLayers`. Layers grow on
   *  demand; this caps the growth (as does the device running out of
   *  memory, see AtlasPool). */
  readonly atlasMaxPages?: number;
  /** Layers one atlas growth adds (default 1: the old and the new array
   *  are resident together while it copies, so small steps keep that
   *  peak low). */
  readonly atlasGrowthLayers?: number;
  /**
   * Heap arena compaction toggle — threaded into
   * `BuildHeapSceneOptions.enableCompaction`. Streaming apps with steady
   * churn may prefer `false` to guarantee no mid-frame compaction bounce.
   */
  readonly enableCompaction?: boolean;
  /** Waste floor (bytes) before compaction triggers — see `BuildHeapSceneOptions`. */
  readonly compactionWasteFloorBytes?: number;
}

/**
 * Derive the fragment-output layout from a framebuffer signature:
 * `colorNames[i]` ↔ `@location(i)`. The shader's `linkFragmentOutputs`
 * pass uses this to re-pin and DCE fragment outputs at compile time —
 * so two compiles of the same Effect against differently-ordered
 * signatures produce different shaders.
 */
function layoutFromSignature(sig: FramebufferSignature): { locations: ReadonlyMap<string, number> } {
  const locations = new Map<string, number>();
  sig.colorNames.forEach((name, i) => locations.set(name, i));
  return { locations };
}

export class Runtime {
  private readonly ctx: RuntimeContext;
  private readonly _tasks = new Set<IRenderTask>();
  private _disposed = false;
  private _deviceLost = false;
  /**
   * Resolves to the lost-info when the device is reported lost.
   * Stays pending while the device is alive.
   */
  readonly deviceLost: Promise<GPUDeviceLostInfo>;

  constructor(opts: RuntimeOptions) {
    // atlas sizes: what the caller asks for, else (unless set before) the device's
    const g = globalThis as { __wombatAtlasPageSize?: number; __wombatAtlasMaxPages?: number };
    const limits = atlasLimitsFor((opts.device as { limits?: GPUSupportedLimits }).limits);
    if (opts.atlasPageSize !== undefined) setAtlasPageSize(opts.atlasPageSize);
    else if (g.__wombatAtlasPageSize === undefined) setAtlasPageSize(limits.pageSize);
    if (opts.atlasMaxPages !== undefined) setAtlasMaxPages(opts.atlasMaxPages);
    else if (g.__wombatAtlasMaxPages === undefined) setAtlasMaxPages(limits.maxPages);
    if (opts.atlasGrowthLayers !== undefined) setAtlasGrowthLayers(opts.atlasGrowthLayers);
    // device errors are logged (console.error) and observable (onDeviceError)
    watchDeviceErrors(opts.device);
    this.ctx = {
      device: opts.device,
      compileEffect: opts.compileEffect ?? ((e: Effect, sig: FramebufferSignature) => e.compile({
        target: shaderTargetOf(opts.device),
        fragmentOutputLayout: layoutFromSignature(sig),
      })),
      // WebGL2: the heap path is not there yet, everything takes the classic one.
      ...(opts.heapEnabled !== undefined ? { heapEnabled: opts.heapEnabled } : {}),
      ...(opts.enableFamilyMerge === true ? { enableFamilyMerge: true } : {}),
      ...(opts.enableDerivedUniforms === false ? { enableDerivedUniforms: false } : {}),
      ...(opts.maxChunkBytes !== undefined ? { maxChunkBytes: opts.maxChunkBytes } : {}),
      ...(opts.initialArenaBytes !== undefined ? { initialArenaBytes: opts.initialArenaBytes } : {}),
      ...(opts.enableCompaction !== undefined ? { enableCompaction: opts.enableCompaction } : {}),
      ...(opts.compactionWasteFloorBytes !== undefined ? { compactionWasteFloorBytes: opts.compactionWasteFloorBytes } : {}),
    };
    // `device.lost` is a real-WebGPU promise; mock devices may not
    // expose it. Treat as "never lost" in that case.
    const lost = (opts.device as { lost?: Promise<GPUDeviceLostInfo> }).lost;
    this.deviceLost = lost !== undefined
      ? lost.then((info) => {
          this._deviceLost = true;
          if (info?.reason !== "destroyed") {
            reportDeviceError(opts.device, { kind: "device-lost", recovered: false, message: `${info?.reason ?? "unknown"}: ${info?.message ?? ""}` });
          }
          // Best-effort: dispose all outstanding tasks so user code
          // that still holds them stops trying to encode against a
          // dead device.
          this.disposeAll();
          return info;
        })
      : new Promise(() => { /* never resolves on mock */ });
  }

  get device(): GPUDevice { return this.ctx.device; }
  get isDeviceLost(): boolean { return this._deviceLost; }

  // Recovery story (after `device.lost`):
  //
  // 1. The `lost`-handler above fires `disposeAll()`, releasing all
  //    `IRenderTask`s and the `PreparedRenderObject`s they hold.
  //    User-level avals (`cval`, `clist`, `cset`) survive — they're
  //    device-agnostic.
  // 2. Caller re-requests an adapter + device, constructs a new
  //    `Runtime` from it, and re-`compile()`s their original
  //    `alist<Command>`. The new Runtime builds fresh
  //    PreparedRenderObjects + a fresh ScenePass tree from the same
  //    user data; the per-device caches inside compile-pipeline /
  //    sampler / mip-gen are keyed on `WeakMap<GPUDevice, ...>` so
  //    they re-populate naturally for the new device.
  //
  // We don't expose a single-call `replaceDevice()` because every
  // prepared object's GPU handles are baked in at construction; the
  // cleanest path is to discard the old Runtime and construct a new
  // one from the same source `alist<Command>`.

  /**
   * Compile an `alist<Command>` into a runnable `IRenderTask`. The
   * `signature` is constant across the task's lifetime — pipelines
   * specialise against it at compile time. Framebuffer instances are
   * supplied at `task.run(framebuffer, token)`; their signatures
   * must match.
   */
  compile(signature: FramebufferSignature, commands: alist<Command>): IRenderTask {
    if (this._disposed) throw new Error("Runtime: compile after disposeAll");
    const task = compileRenderTask(this.ctx, signature, commands);
    this._tasks.add(task);
    const origDispose = task.dispose.bind(task);
    task.dispose = () => { origDispose(); this._tasks.delete(task); };
    return task;
  }

  /**
   * Render `scene` into a freshly-allocated framebuffer, returning
   * lazy `aval<ITexture>` handles for each color/depth attachment.
   * The framebuffer + inner render task come live when any
   * returned aval is acquired (transitively, e.g. by binding it
   * to a downstream RenderObject), and shut down on last release.
   */
  renderTo(scene: RenderTree, opts: RenderToOptions): RenderToResult {
    if (this._disposed) throw new Error("Runtime: renderTo after disposeAll");
    return renderTo(this.ctx, scene, opts);
  }

  /**
   * Tear down every IRenderTask compiled through this Runtime.
   * After calling this, `compile()` and `renderTo()` throw.
   * Idempotent. Intended for page-unload + fatal error paths.
   *
   * Note: doesn't destroy the GPUDevice itself — the user still
   * owns its lifecycle.
   */
  disposeAll(): void {
    if (this._disposed) return;
    this._disposed = true;
    for (const t of [...this._tasks]) {
      try { t.dispose(); } catch (e) { console.error("Runtime.disposeAll: task.dispose threw", e); }
    }
    this._tasks.clear();
  }
}
