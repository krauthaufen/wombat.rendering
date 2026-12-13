// prepareRenderObject — turn a `RenderObject` + `CompiledEffect`
// + `FramebufferSignature` into a runnable `PreparedRenderObject`.
//
// Reads the wombat.shader `ProgramInterface` for everything needed
// to lay out vertex buffers, bind groups, color targets, and draw
// state.
//
// Pipeline state is fully reactive: the pipeline-influencing avals
// (rasterizer / depth / stencil ops / blends / alphaToCoverage) are
// snapshotted at token-evaluation time into a cache key; the
// resulting `GPURenderPipeline` is cached per-key in the
// PreparedRenderObject so flipping a non-pipeline-affecting field
// (`stencilReference`, `blendConstant`) does NOT trigger a recompile.

import { glslBlockName } from "@aardworx/wombat.shader/glsl";
import { storageWidthLog2Of } from "../core/backend.js";
import { type IUniformProvider,
  AdaptiveResource,
  AttributeProvider,
  BufferView,
  ElementType,
  asAttributeProvider,
  asUniformProvider,
  type CompiledEffect,
  type FramebufferSignature,
  type ProgramInterface,
  type RenderObject,
} from "../core/index.js";
import { textureFormatOf, textureInFormat } from "../core/textureFormats.js";
import {
  type AdaptiveToken,
  type aval,
  HashMap,
  cval,
  AVal,
} from "@aardworx/wombat.adaptive";
import type { Type } from "@aardworx/wombat.shader/ir";
import { isDerivedRule } from "../runtime/derivedUniforms/rule.js";
import { STANDARD_DERIVED_RULES, STANDARD_TRAFO_LEAVES } from "../runtime/derivedUniforms/recipes.js";
import { interpretExpr } from "../runtime/derivedUniforms/cpuEval.js";
import { evaluateModeRule } from "../runtime/derivedModes/cpuEval.js";
import { prepareAdaptiveBuffer } from "./adaptiveBuffer.js";
import { prepareAdaptiveTexture } from "./adaptiveTexture.js";
import { prepareAdaptiveSampler } from "./adaptiveSampler.js";
import { ISampler } from "../core/index.js";
import { prepareUniformBuffer } from "./uniformBuffer.js";
import { compileRenderPipeline, type CompileRenderPipelineDescription } from "./renderPipeline.js";
import { BufferUsage, ShaderStage } from "./webgpuFlags.js";
import { isGL } from "../core/backend.js";
import { pragmaLines } from "../webgl2/shader.js";

/** Map shader-defined sampler state (FShade Filter/WrapMode names, carried
 *  through the IR) to a GPUSamplerDescriptor. */
function samplerDescriptorFromState(
  state: { readonly filter: string; readonly addressU: string; readonly addressV: string },
): GPUSamplerDescriptor {
  const addr = (a: string): GPUAddressMode =>
    a === "Clamp" || a === "Border" ? "clamp-to-edge"
    : a === "Mirror" ? "mirror-repeat"
    : "repeat";
  let mag: GPUFilterMode = "linear";
  let min: GPUFilterMode = "linear";
  let mip: GPUMipmapFilterMode = "linear";
  switch (state.filter) {
    case "MinMagMipPoint": mag = "nearest"; min = "nearest"; mip = "nearest"; break;
    case "MinMagLinearMipPoint": mip = "nearest"; break;
    default: break; // MinMagMipLinear / Anisotropic → all "linear"
  }
  return {
    magFilter: mag, minFilter: min, mipmapFilter: mip,
    addressModeU: addr(state.addressU), addressModeV: addr(state.addressV),
  };
}

interface VertexBindingInfo {
  readonly name: string;
  readonly slot: number;
  readonly format: GPUVertexFormat;
  readonly byteSize: number;
  /** Byte offset to apply at `setVertexBuffer` time (the group's
   *  common base — per-attribute layout offsets are RELATIVE to it).
   *  Undefined on legacy construction paths → fall back to the
   *  view's own offset. */
  readonly baseOffset?: number;
}

function vertexBindingsFor(iface: ProgramInterface): VertexBindingInfo[] {
  return iface.attributes.map(a => ({
    name: a.name,
    slot: a.location,
    format: a.format as GPUVertexFormat,
    byteSize: a.byteSize,
  }));
}

// ---------------------------------------------------------------------------
// Plain pipeline-state snapshot — what we evaluate avals into per-frame.
// ---------------------------------------------------------------------------

interface BlendComponentSnap {
  readonly operation: GPUBlendOperation;
  readonly srcFactor: GPUBlendFactor;
  readonly dstFactor: GPUBlendFactor;
}
interface BlendSnap {
  readonly color?: BlendComponentSnap;
  readonly alpha?: BlendComponentSnap;
  readonly writeMask: number;
}
interface StencilFaceSnap {
  readonly compare: GPUCompareFunction;
  readonly failOp: GPUStencilOperation;
  readonly depthFailOp: GPUStencilOperation;
  readonly passOp: GPUStencilOperation;
}
interface StencilSnap {
  readonly enabled: boolean;
  readonly readMask: number;
  readonly writeMask: number;
  readonly front: StencilFaceSnap;
  readonly back: StencilFaceSnap;
}
interface PipelineSnap {
  readonly topology: GPUPrimitiveTopology;
  readonly cullMode: import("../core/index.js").CullMode;
  readonly frontFace: import("../core/index.js").FrontFace;
  readonly depthBias: { readonly constant: number; readonly slopeScale: number; readonly clamp: number } | undefined;
  readonly depthWrite: boolean | undefined;
  readonly depthCompare: GPUCompareFunction | undefined;
  readonly depthClamp: boolean | undefined;
  readonly stencil: StencilSnap | undefined;
  readonly blends: ReadonlyArray<readonly [string, BlendSnap]> | undefined;
  readonly alphaToCoverage: boolean;
}

function snapshotPipeline(
  ps: import("../core/index.js").PipelineState,
  token: AdaptiveToken,
): PipelineSnap {
  const r = ps.rasterizer;
  const depthBias = r.depthBias !== undefined ? r.depthBias.getValue(token) : undefined;
  let stencil: StencilSnap | undefined;
  if (ps.stencil !== undefined) {
    const s = ps.stencil;
    stencil = {
      enabled: s.enabled.getValue(token),
      readMask: s.readMask.getValue(token),
      writeMask: s.writeMask.getValue(token),
      front: {
        compare: s.front.compare.getValue(token),
        failOp: s.front.failOp.getValue(token),
        depthFailOp: s.front.depthFailOp.getValue(token),
        passOp: s.front.passOp.getValue(token),
      },
      back: {
        compare: s.back.compare.getValue(token),
        failOp: s.back.failOp.getValue(token),
        depthFailOp: s.back.depthFailOp.getValue(token),
        passOp: s.back.passOp.getValue(token),
      },
    };
  }
  let blends: ReadonlyArray<readonly [string, BlendSnap]> | undefined;
  if (ps.blends !== undefined) {
    const m = ps.blends.getValue(token);
    const arr: [string, BlendSnap][] = [];
    for (const [k, b] of m) {
      arr.push([k, {
        ...(b.color !== undefined ? { color: { operation: b.color.operation.getValue(token), srcFactor: b.color.srcFactor.getValue(token), dstFactor: b.color.dstFactor.getValue(token) } } : {}),
        ...(b.alpha !== undefined ? { alpha: { operation: b.alpha.operation.getValue(token), srcFactor: b.alpha.srcFactor.getValue(token), dstFactor: b.alpha.dstFactor.getValue(token) } } : {}),
        writeMask: b.writeMask.getValue(token),
      }]);
    }
    arr.sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0));
    blends = arr;
  }
  return {
    topology: r.topology.getValue(token),
    cullMode: r.cullMode.getValue(token),
    frontFace: r.frontFace.getValue(token),
    depthBias,
    depthWrite: ps.depth?.write.getValue(token),
    depthCompare: ps.depth?.compare.getValue(token),
    depthClamp: ps.depth?.clamp?.getValue(token),
    stencil,
    blends,
    alphaToCoverage: ps.alphaToCoverage?.getValue(token) ?? false,
  };
}

function pipelineKeyOf(snap: PipelineSnap): string {
  return JSON.stringify(snap);
}

/**
 * One color target per attachment of the signature, in its slot order: a
 * pipeline must match the pass's attachment state, so an attachment the
 * shader does not write (a leaf without the pick outputs in a pass with the
 * pick target) still gets its target, with nothing written (writeMask 0).
 */
export function colorTargetsForSnap(
  iface: ProgramInterface,
  sig: FramebufferSignature,
  blends: ReadonlyArray<readonly [string, BlendSnap]> | undefined,
): GPUColorTargetState[] {
  const out: GPUColorTargetState[] = [];
  const blendMap = blends !== undefined ? new Map<string, BlendSnap>(blends as readonly (readonly [string, BlendSnap])[]) : undefined;
  for (const o of iface.fragmentOutputs) {
    const fmt = sig.colors.tryFind(o.name);
    if (fmt === undefined) {
      throw new Error(`prepareRenderObject: fragment output "${o.name}" has no matching signature attachment`);
    }
    const target: GPUColorTargetState = { format: fmt };
    const blend = blendMap?.get(o.name);
    if (blend !== undefined) {
      // A blend entry with `color`/`alpha` emits a GPU blend; one with only
      // `writeMask` is a write-mask-only target (no blend) — needed for
      // non-blendable formats like rgba32float.
      if (blend.color !== undefined && blend.alpha !== undefined) {
        target.blend = {
          color: { operation: blend.color.operation, srcFactor: blend.color.srcFactor, dstFactor: blend.color.dstFactor },
          alpha: { operation: blend.alpha.operation, srcFactor: blend.alpha.srcFactor, dstFactor: blend.alpha.dstFactor },
        };
      }
      target.writeMask = blend.writeMask;
    }
    out[o.location] = target;
  }
  sig.colorNames.forEach((name, slot) => {
    if (out[slot] !== undefined) return;
    const fmt = sig.colors.tryFind(name);
    if (fmt !== undefined) out[slot] = { format: fmt, writeMask: 0 };
  });
  return out;
}

function depthStencilStateForSnap(
  sig: FramebufferSignature,
  snap: PipelineSnap,
): GPUDepthStencilState | undefined {
  if (sig.depthStencil === undefined) return undefined;
  if (snap.depthCompare === undefined && snap.depthWrite === undefined && snap.stencil === undefined) return undefined;
  const out: GPUDepthStencilState = {
    format: sig.depthStencil.format,
    depthWriteEnabled: snap.depthWrite ?? false,
    depthCompare: snap.depthCompare ?? "always",
  };
  if (snap.stencil !== undefined && snap.stencil.enabled) {
    out.stencilFront = snap.stencil.front;
    out.stencilBack = snap.stencil.back;
    out.stencilReadMask = snap.stencil.readMask;
    out.stencilWriteMask = snap.stencil.writeMask;
  }
  if (snap.depthBias !== undefined) {
    out.depthBias = snap.depthBias.constant;
    out.depthBiasSlopeScale = snap.depthBias.slopeScale;
    out.depthBiasClamp = snap.depthBias.clamp;
  }
  return out;
}

/** Map a wombat.shader IR Type for a sampled texture to WebGPU's GPUTextureSampleType. */
function sampleTypeFor(type: Type): GPUTextureSampleType {
  if (type.kind === "Texture") {
    if (type.comparison === true) return "depth";
    const s = type.sampled;
    if (s.kind === "Int") return s.signed ? "sint" : "uint";
    // Multisampled float textures can't be filtered — bind as unfilterable.
    return type.multisampled ? "unfilterable-float" : "float";
  }
  return "float";
}

function isMultisampled(type: Type): boolean {
  return type.kind === "Texture" && type.multisampled;
}

// The view dimension a texture binding must declare (BGL entry + bound view).
// `undefined` means the WebGPU default ("2d"). Cube / array / 3d samplers need
// their dimension so the bound view matches the layout — and, for cube, so the
// hardware seamless cross-face filtering kicks in.
function viewDimensionFor(type: Type): GPUTextureViewDimension | undefined {
  if (type.kind !== "Texture") return undefined;
  switch (type.target) {
    case "Cube":      return "cube";
    case "CubeArray": return "cube-array";
    case "3D":        return "3d";
    case "1D":        return "1d";
    case "2DArray":   return "2d-array";
    case "2D":        return type.arrayed ? "2d-array" : undefined;
    default:          return undefined;
  }
}

// ---------------------------------------------------------------------------
// Bind-group entry descriptions
// ---------------------------------------------------------------------------

type EntryDesc =
  | { kind: "ubuf";    binding: number; resource: AdaptiveResource<GPUBuffer> }
  | { kind: "sbuf";    binding: number; resource: AdaptiveResource<GPUBuffer>; access: "read" | "read_write" }
  | { kind: "tex";     binding: number; resource: AdaptiveResource<GPUTexture>; sampleType: GPUTextureSampleType; multisampled: boolean; viewDimension?: GPUTextureViewDimension }
  | { kind: "sampler"; binding: number; resource: AdaptiveResource<GPUSampler> };

interface GroupDesc {
  readonly group: number;
  readonly layout: GPUBindGroupLayout;
  readonly entries: readonly EntryDesc[];
}

function buildGroups(device: GPUDevice, descs: readonly EntryDesc[][]): GroupDesc[] {
  const out: GroupDesc[] = [];
  for (let g = 0; g < descs.length; g++) {
    const entries = (descs[g] ?? []).slice().sort((a, b) => a.binding - b.binding);
    const layoutEntries: GPUBindGroupLayoutEntry[] = entries.map(e => {
      const visibility = ShaderStage.VERTEX | ShaderStage.FRAGMENT;
      switch (e.kind) {
        case "ubuf":   return { binding: e.binding, visibility, buffer: { type: "uniform" } };
        case "sbuf":   return {
          // WebGPU forbids read-write ("storage") buffers in the vertex stage;
          // read-only-storage is allowed in any stage. So a read_write storage
          // buffer (e.g. an A-buffer node pool written from the fragment shader)
          // must be bound FRAGMENT-only.
          binding: e.binding,
          visibility: e.access === "read_write" ? ShaderStage.FRAGMENT : visibility,
          buffer: { type: e.access === "read_write" ? "storage" : "read-only-storage" },
        };
        case "tex":    return { binding: e.binding, visibility, texture: { sampleType: e.sampleType, ...(e.multisampled ? { multisampled: true } : {}), ...(e.viewDimension ? { viewDimension: e.viewDimension } : {}) } };
        case "sampler": return { binding: e.binding, visibility, sampler: { type: "filtering" } };
      }
    });
    const layout = device.createBindGroupLayout({ entries: layoutEntries });
    out.push({ group: g, layout, entries });
  }
  return out;
}

// Per-handle identity counter for the bind-group cache key.
const handleIds = new WeakMap<object, number>();
let nextHandleId = 1;
function handleId(h: object): number {
  let id = handleIds.get(h);
  if (id === undefined) { id = nextHandleId++; handleIds.set(h, id); }
  return id;
}

// ---------------------------------------------------------------------------
// PreparedRenderObject
// ---------------------------------------------------------------------------

interface PipelineBuildContext {
  readonly device: GPUDevice;
  readonly iface: ProgramInterface;
  readonly signature: FramebufferSignature;
  readonly vertexLayouts: readonly GPUVertexBufferLayout[];
  readonly bindGroupLayouts: readonly GPUBindGroupLayout[];
  readonly vsSource: string;
  readonly fsSource: string;
  readonly vsEntry: string;
  readonly fsEntry: string;
  readonly vsSourceMap: import("@aardworx/wombat.shader/ir").SourceMap | null | undefined;
  readonly fsSourceMap: import("@aardworx/wombat.shader/ir").SourceMap | null | undefined;
  readonly label?: string | undefined;
  readonly effectId?: string | undefined;
}

function buildPipelineForSnap(
  ctx: PipelineBuildContext,
  snap: PipelineSnap,
): GPURenderPipeline {
  const colorTargets = colorTargetsForSnap(ctx.iface, ctx.signature, snap.blends);
  const ds = depthStencilStateForSnap(ctx.signature, snap);
  const multisample: GPUMultisampleState | undefined =
    ctx.signature.sampleCount > 1 || snap.alphaToCoverage
      ? {
          count: ctx.signature.sampleCount,
          ...(snap.alphaToCoverage ? { alphaToCoverageEnabled: true } : {}),
        }
      : undefined;
  const desc: CompileRenderPipelineDescription = {
    // default label = the effect identity — attributable GPU debugging
    label: ctx.label ?? `classic/${ctx.effectId ?? "anon"}`,
    ...(ctx.effectId !== undefined ? { effectId: ctx.effectId } : {}),
    vertexShaderSource: ctx.vsSource,
    fragmentShaderSource: ctx.fsSource,
    ...(ctx.vsSourceMap ? { vertexSourceMap: ctx.vsSourceMap } : {}),
    ...(ctx.fsSourceMap ? { fragmentSourceMap: ctx.fsSourceMap } : {}),
    vertexEntryPoint: ctx.vsEntry,
    fragmentEntryPoint: ctx.fsEntry,
    vertexBufferLayouts: ctx.vertexLayouts,
    bindGroupLayouts: ctx.bindGroupLayouts,
    colorTargets,
    primitive: {
      topology: snap.topology,
      ...(snap.cullMode !== "none" ? { cullMode: snap.cullMode } : {}),
      frontFace: snap.frontFace,
      // Only where the device has depth-clip-control: without it a pipeline asking for unclippedDepth fails validation.
      ...(snap.depthClamp === true && ctx.device.features?.has("depth-clip-control") === true ? { unclippedDepth: true } : {}),
    },
    ...(ds !== undefined ? { depthStencil: ds } : {}),
    ...(multisample !== undefined ? { multisample } : {}),
  };
  return compileRenderPipeline(ctx.device, desc);
}

export class PreparedRenderObject {
  /**
   * Most recently resolved pipeline. Set by `update(token)`. Reading
   * this before `update` was ever called yields a sentinel object
   * suitable only for identity comparison; the actual pipeline is
   * resolved on the first `update`/`record` call.
   */
  pipeline: GPURenderPipeline;
  readonly groups: readonly GroupDesc[];

  // Per-PreparedRO pipeline cache keyed by snapshot string.
  private readonly _pipelineCache = new Map<string, GPURenderPipeline>();
  private _pipelineCtx: PipelineBuildContext;
  private _pipelineState: import("../core/index.js").PipelineState;

  // Per-group bind group cache.
  private readonly _bindGroupCache: { key: string | null; group: GPUBindGroup | null }[];

  constructor(
    private readonly device: GPUDevice,
    private readonly vertexBindings: readonly VertexBindingInfo[],
    private readonly vertexBuffers: ReadonlyMap<string, AdaptiveResource<GPUBuffer>>,
    private readonly vertexViews: ReadonlyMap<string, BufferView>,
    private readonly indexBuffer: AdaptiveResource<GPUBuffer> | undefined,
    private readonly indexFormat: GPUIndexFormat | undefined,
    private readonly indices: BufferView | undefined,
    groups: readonly GroupDesc[],
    private readonly drawCall: aval<import("../core/index.js").DrawCall>,
    pipelineCtx: PipelineBuildContext,
    pipelineState: import("../core/index.js").PipelineState,
    private readonly active: aval<boolean> | undefined = undefined,
    private readonly modeRules: import("../core/renderObject.js").RenderObject["modeRules"] = undefined,
    private readonly modeUniformReader: ((name: string, token: AdaptiveToken) => unknown) | undefined = undefined,
  ) {
    this.groups = groups;
    this._pipelineCtx = pipelineCtx;
    this._pipelineState = pipelineState;
    this._bindGroupCache = groups.map(() => ({ key: null, group: null }));
    // Sentinel pipeline — replaced on the first `update(token)`.
    this.pipeline = SENTINEL_PIPELINE;
  }

  /** Internal — exposed for tests. The PipelineState the RO is reading. */
  get pipelineState(): import("../core/index.js").PipelineState { return this._pipelineState; }

  /**
   * Override pipeline-axis values with CPU-evaluated derived-mode rules.
   * Each rule reads per-RO uniforms + the SG-declared default; evaluating
   * under `token` registers the dependency so a uniform/declared change
   * re-keys the pipeline (recompile via the snapshot cache). The heap path
   * does this on a GPU partition kernel — this is the legacy per-RO answer.
   */
  private applyModeRules(snap: PipelineSnap, token: AdaptiveToken): PipelineSnap {
    const mr = this.modeRules;
    const ru = this.modeUniformReader;
    if (mr === undefined || ru === undefined) return snap;
    const read = (name: string): unknown => ru(name, token);
    const ov: Record<string, unknown> = {};
    if (mr.cull            !== undefined) ov.cullMode        = evaluateModeRule(mr.cull, read, token);
    if (mr.frontFace       !== undefined) ov.frontFace       = evaluateModeRule(mr.frontFace, read, token);
    if (mr.topology        !== undefined) ov.topology        = evaluateModeRule(mr.topology, read, token);
    if (mr.depthWrite      !== undefined) ov.depthWrite      = evaluateModeRule(mr.depthWrite, read, token);
    if (mr.depthCompare    !== undefined) ov.depthCompare    = evaluateModeRule(mr.depthCompare, read, token);
    if (mr.alphaToCoverage !== undefined) ov.alphaToCoverage = evaluateModeRule(mr.alphaToCoverage, read, token);
    return { ...snap, ...ov };
  }

  acquire(): void {
    for (const r of this.vertexBuffers.values()) r.acquire();
    if (this.indexBuffer !== undefined) this.indexBuffer.acquire();
    for (const g of this.groups) for (const e of g.entries) e.resource.acquire();
  }

  release(): void {
    for (const r of this.vertexBuffers.values()) r.release();
    if (this.indexBuffer !== undefined) this.indexBuffer.release();
    for (const g of this.groups) for (const e of g.entries) e.resource.release();
  }

  /**
   * Resolve the pipeline for the current values of the
   * pipeline-influencing avals. Updates `this.pipeline` so that the
   * surrounding sort / record path can read it without forcing.
   */
  update(token: AdaptiveToken): void {
    const snap = this.applyModeRules(snapshotPipeline(this._pipelineState, token), token);
    const key = pipelineKeyOf(snap);
    let pipeline = this._pipelineCache.get(key);
    if (pipeline === undefined) {
      pipeline = buildPipelineForSnap(this._pipelineCtx, snap);
      this._pipelineCache.set(key, pipeline);
    }
    this.pipeline = pipeline;
  }

  record(pass: GPURenderPassEncoder, token: AdaptiveToken): void {
    // Active gate: a reactive `RenderObject.active` flipping to false
    // skips the draw entirely (legacy/standalone path's equivalent of
    // the heap path's indexCount→0). Subscribed via getValue so the
    // task re-records when it flips back. Without this, `<Sg Active=…>`
    // is a no-op on the non-heap path and gated subtrees keep drawing.
    if (this.active !== undefined && !this.active.getValue(token)) return;
    // Resolve current pipeline. If `update` was already called by the
    // walker this is a no-op cache hit; otherwise we still pick the
    // right pipeline for the token-evaluated values.
    this.update(token);
    pass.setPipeline(this.pipeline);

    // Per-frame state — does NOT influence the pipeline cache key.
    const ps = this._pipelineState;
    if (ps.blendConstant !== undefined) {
      const c = ps.blendConstant.getValue(token);
      pass.setBlendConstant(c);
    }
    if (ps.stencil !== undefined) {
      const ref = ps.stencil.reference.getValue(token);
      pass.setStencilReference(ref);
    }

    for (let gi = 0; gi < this.groups.length; gi++) {
      const g = this.groups[gi]!;
      let cacheKey = "";
      const resolved: { binding: number; resource: GPUBindingResource }[] = [];
      for (const e of g.entries) {
        switch (e.kind) {
          case "ubuf":
          case "sbuf": {
            const buf = e.resource.getValue(token);
            cacheKey += `${e.binding}:b${handleId(buf)};`;
            resolved.push({ binding: e.binding, resource: { buffer: buf } });
            break;
          }
          case "tex": {
            const tex = e.resource.getValue(token);
            cacheKey += `${e.binding}:t${handleId(tex)};`;
            resolved.push({ binding: e.binding, resource: tex.createView(e.viewDimension ? { dimension: e.viewDimension } : undefined) });
            break;
          }
          case "sampler": {
            const samp = e.resource.getValue(token);
            cacheKey += `${e.binding}:s${handleId(samp)};`;
            resolved.push({ binding: e.binding, resource: samp });
            break;
          }
        }
      }
      const slot = this._bindGroupCache[gi]!;
      let bg: GPUBindGroup;
      if (slot.key === cacheKey && slot.group !== null) {
        bg = slot.group;
      } else {
        bg = this.device.createBindGroup({ layout: g.layout, entries: resolved });
        slot.key = cacheKey;
        slot.group = bg;
      }
      pass.setBindGroup(g.group, bg);
    }

    for (const vb of this.vertexBindings) {
      const res = this.vertexBuffers.get(vb.name);
      if (res === undefined) throw new Error(`PreparedRenderObject.record: missing vertex buffer for "${vb.name}"`);
      const view = this.vertexViews.get(vb.name);
      const buf = res.getValue(token);
      const offset = vb.baseOffset ?? (view !== undefined ? BufferView.offsetOf(view) : 0);
      if (offset > 0) {
        // size omitted → WebGPU uses (buffer.size − offset).
        pass.setVertexBuffer(vb.slot, buf, offset);
      } else {
        pass.setVertexBuffer(vb.slot, buf);
      }
    }

    if (this.indexBuffer !== undefined && this.indices !== undefined && this.indexFormat !== undefined) {
      const buf = this.indexBuffer.getValue(token);
      // size omitted → WebGPU uses (buffer.size − offset).
      pass.setIndexBuffer(buf, this.indexFormat, BufferView.offsetOf(this.indices));
    }

    const dc = this.drawCall.getValue(token);
    if (dc.kind === "indexed") {
      pass.drawIndexed(dc.indexCount, dc.instanceCount, dc.firstIndex, dc.baseVertex, dc.firstInstance);
    } else {
      pass.draw(dc.vertexCount, dc.instanceCount, dc.firstVertex, dc.firstInstance);
    }
  }
}

// ---------------------------------------------------------------------------
// prepareRenderObject
// ---------------------------------------------------------------------------

export interface PrepareRenderObjectOptions {
  readonly label?: string;
  /**
   * Stable identity of the upstream effect — wombat.shader's
   * `Effect.id`. Threaded into the pipeline cache key so that
   * pipelines compiled from the same effect against the same
   * signature dedupe correctly.
   */
  readonly effectId?: string;
}

export function prepareRenderObject(
  device: GPUDevice,
  obj: RenderObject,
  effect: CompiledEffect,
  signature: FramebufferSignature,
  opts: PrepareRenderObjectOptions = {},
): PreparedRenderObject {
  const iface = effect.interface;
  let vertexBindings = vertexBindingsFor(iface);

  // The set of attribute names is fixed structurally; only the
  // per-attribute BufferView avals are reactive. We resolve names →
  // step-mode now (vertex vs instance) from the maps directly.
  const vertexMap = asAttributeProvider(obj.vertexAttributes);
  const instanceMap = obj.instanceAttributes !== undefined
    ? asAttributeProvider(obj.instanceAttributes)
    : AttributeProvider.empty;

  // Per-attribute resolution + grouping. Multiple attributes can
  // share one underlying GPUBuffer slot when they all point at the
  // same `aval<IBuffer>` (by reference identity) with the same
  // stride + stepMode (the auto-instancing rewrite emits 4 vec4
  // column attributes per M44 instance trafo — without packing
  // we'd hit `maxVertexBuffers` (8) for any moderately rich
  // instancing scope). Each attribute's `view.offset` becomes its
  // shader-location offset within the shared layout.
  //
  // BufferView is now structural-eager (elementType/offset/stride),
  // so no `force()` is needed to discover layout — the attribute
  // grouping reads the plain fields directly.
  interface ResolvedBinding {
    readonly name: string;
    readonly shaderLocation: number;
    readonly stepMode: GPUVertexStepMode;
    readonly stride: number;
    readonly offset: number;
    /** Tight byte size of one element (for the slot-fit rule). */
    readonly byteSizeOf: number;
    readonly format: GPUVertexFormat;
    readonly view: BufferView;
  }
  const resolved: ResolvedBinding[] = [];
  for (const vb of vertexBindings) {
    const fromVertex = vertexMap.tryGet(vb.name);
    const fromInstance = instanceMap.tryGet(vb.name);
    if (fromVertex === undefined && fromInstance === undefined) {
      const has = [...new Set([...vertexMap.names(), ...instanceMap.names()])];
      throw new Error(
        `prepareRenderObject: ${obj.debugName ?? `a draw (effect ${obj.effect.id})`}: missing vertex attribute "${vb.name}" ` +
        `(it has ${has.length === 0 ? "none" : has.join(", ")})`,
      );
    }
    const isInstance = fromVertex === undefined && fromInstance !== undefined;
    const stepMode: GPUVertexStepMode = isInstance ? "instance" : "vertex";

    const view = (fromVertex ?? fromInstance)!;
    const format = ElementType.toVertexFormat(view.elementType);
    // Single-value broadcast — `BufferView.ofValue(...)` allocates a
    // tight one-element buffer and asks every vertex/instance to read
    // it. WebGPU reads the same element when arrayStride is 0
    // (regardless of stepMode), so override the default tight stride
    // here. Without this the second vertex would read past the end
    // of the 16-byte buffer and pick up zeros — colorAval would tint
    // only the first vertex of each draw.
    const isBroadcast = view.singleValue !== undefined;
    const stride = isBroadcast ? 0 : BufferView.strideOf(view);
    const offset = BufferView.offsetOf(view);
    resolved.push({
      name: vb.name,
      shaderLocation: vb.slot,
      stepMode, stride, offset,
      byteSizeOf: view.elementType.byteSize,
      format, view,
    });
  }

  // Group resolved bindings by (IBuffer-aval identity, stride, stepMode).
  // The aval reference is the natural identity now that BufferView
  // owns its `aval<IBuffer>` directly.
  type GroupKey = string;
  interface BindingGroup {
    readonly key: GroupKey;
    readonly slot: number;             // GPU vertex-buffer slot index
    readonly stride: number;
    readonly stepMode: GPUVertexStepMode;
    readonly view: BufferView;
    /** Byte offset the slot is BOUND at (setVertexBuffer). */
    readonly base: number;
    readonly bufferRes: AdaptiveResource<GPUBuffer>;
    readonly members: ResolvedBinding[];
  }
  const bufferIds = new WeakMap<object, number>();
  let nextBufId = 0;
  const idOf = (b: object): number => {
    let n = bufferIds.get(b);
    if (n === undefined) { n = nextBufId++; bufferIds.set(b, n); }
    return n;
  };
  const vbGroups = new Map<GroupKey, BindingGroup>();
  let nextSlot = 0;
  const vertexBuffers = new Map<string, AdaptiveResource<GPUBuffer>>();
  const vertexViews = new Map<string, BufferView>();
  // WebGPU validates `attribute.offset + formatSize <= arrayStride`
  // (stride > 0), so a view whose offset does not fit RELATIVE to the
  // group's base must live in its OWN slot, bound with a buffer
  // offset at `setVertexBuffer` time — the strided-views idiom
  // (SegA = P[i] at offset 0, SegB = P[i+1] at offset 12, stride 12)
  // depends on this. Group key therefore includes the byte offset the
  // slot is BOUND at (`base`); attributes whose offset equals the
  // base share the slot with relative offset 0, interleaved layouts
  // (offsets 0/16/32/48 within stride 64) join the base-0 group as
  // before via the fit rule below.
  const addToGroup = (r: ResolvedBinding, base: number): void => {
    const bufId = idOf(r.view.buffer as unknown as object);
    const key = `${bufId}|${r.stride}|${r.stepMode}|${base}`;
    let group = vbGroups.get(key);
    if (!group) {
      const bufferRes = prepareAdaptiveBuffer(device, r.view.buffer, {
        usage: BufferUsage.VERTEX,
        ...(opts.label !== undefined ? { label: `${opts.label}.${r.name}` } : {}),
      });
      group = {
        key, slot: nextSlot++, stride: r.stride, stepMode: r.stepMode,
        view: r.view, base, bufferRes, members: [],
      };
      vbGroups.set(key, group);
    }
    group.members.push(r);
    vertexBuffers.set(r.name, group.bufferRes);
    vertexViews.set(r.name, r.view);
  };
  const fitsAt = (r: ResolvedBinding, base: number): boolean =>
    r.stride === 0
      ? r.offset === base
      : r.offset >= base && r.offset - base + r.byteSizeOf <= r.stride;
  for (const r of resolved) {
    // Prefer an existing group of this (buffer, stride, stepMode)
    // whose base the attribute's offset fits relative to; else open a
    // group based at the attribute's own offset (relative offset 0 —
    // always valid).
    const bufId = idOf(r.view.buffer as unknown as object);
    let placed = false;
    for (const g of vbGroups.values()) {
      if (g.key.startsWith(`${bufId}|${r.stride}|${r.stepMode}|`) && fitsAt(r, g.base)) {
        addToGroup(r, g.base);
        placed = true;
        break;
      }
    }
    if (!placed) addToGroup(r, r.offset);
  }
  const vertexLayouts: GPUVertexBufferLayout[] = [];
  for (const g of vbGroups.values()) {
    vertexLayouts[g.slot] = {
      arrayStride: g.stride,
      stepMode: g.stepMode,
      attributes: g.members.map((m) => ({
        shaderLocation: m.shaderLocation,
        offset: m.offset - g.base,
        format: m.format,
      })),
    };
  }
  // The IR-side `vertexBindings.slot` was the per-attribute shader
  // location. The runtime needs the GPU buffer-slot index. Build a
  // parallel array keyed by binding name so the per-frame
  // `setVertexBuffer` loop calls the right slot once per group.
  const groupSlotByBindingName = new Map<string, number>();
  for (const g of vbGroups.values()) {
    for (const m of g.members) groupSlotByBindingName.set(m.name, g.slot);
  }
  // Build the unique-per-slot binding list the prepared object uses
  // at draw time. Pick the first member of each group to represent
  // the buffer; per-attribute view offsets live in the layout.
  const drawTimeBindings: VertexBindingInfo[] = [];
  for (const g of vbGroups.values()) {
    const head = g.members[0]!;
    drawTimeBindings.push({
      name: head.name,
      slot: g.slot,
      format: head.format,
      byteSize: 0,
      baseOffset: g.base,
    });
  }
  vertexBindings = drawTimeBindings;

  // Index buffer — `elementType` (u16 / u32) determines `GPUIndexFormat`.
  // Structural fields are eager on BufferView, so no force needed.
  let indexBuffer: AdaptiveResource<GPUBuffer> | undefined;
  let indexFormat: GPUIndexFormat | undefined;
  if (obj.indices !== undefined) {
    indexBuffer = prepareAdaptiveBuffer(device, obj.indices.buffer, {
      usage: BufferUsage.INDEX,
      ...(opts.label !== undefined ? { label: `${opts.label}.indices` } : {}),
    });
    indexFormat = ElementType.toIndexFormat(obj.indices.elementType);
  }

  const gl = isGL(device);
  const slotOf = (e: { group: number; slot: number }) => e.slot;
  const groupOf = (e: { group: number }) => e.group;
  const maxGroup = Math.max(
    -1,
    ...iface.uniformBlocks.map(groupOf),
    ...iface.samplers.map(groupOf),
    ...iface.textures.map(groupOf),
    ...iface.storageBuffers.map(groupOf),
  );
  const perGroup: EntryDesc[][] = [];
  for (let g = 0; g <= maxGroup; g++) perGroup.push([]);

  // First-class `RenderObject.pickId` → synthesized `PickId` uniform on
  // the classic path (the heap path writes it inline into the
  // drawHeader instead — see INLINE_HEADER_UNIFORMS). Classic scenes
  // are small, so a per-RO constant aval is fine here.
  const uniformSource: IUniformProvider = obj.pickId !== undefined
    ? withPickId(obj.pickId, asUniformProvider(obj.uniforms))
    : asUniformProvider(obj.uniforms);

  for (const ub of iface.uniformBlocks) {
    const merged = mergeUniformInputs(uniformSource, effect.avalBindings, ub);
    const block = ubAsBlock(ub);
    const res = prepareUniformBuffer(device, block, merged, {
      ...(opts.label !== undefined ? { label: `${opts.label}.${ub.name}` } : {}),
    });
    perGroup[ub.group]!.push({ kind: "ubuf", binding: slotOf(ub), resource: res });
  }

  for (const t of iface.textures) {
    const supplied = obj.textures.tryFind(t.name);
    if (supplied === undefined) throw new Error(`prepareRenderObject: missing texture "${t.name}"`);
    // (kept in the format the effect declares for this texture, if it does: core/textureFormats)
    const av = textureInFormat(supplied, textureFormatOf(obj.effect, t.name));
    const res = prepareAdaptiveTexture(device, av, {
      ...(opts.label !== undefined ? { label: `${opts.label}.${t.name}` } : {}),
    });
    const vd = viewDimensionFor(t.type);
    perGroup[t.group]!.push({ kind: "tex", binding: slotOf(t), resource: res, sampleType: sampleTypeFor(t.type), multisampled: isMultisampled(t.type), ...(vd !== undefined ? { viewDimension: vd } : {}) });
  }

  // GLSL ES has no separate textures: a sampler uniform IS the texture.
  // Each one gets the texture at its slot and (when filtered) a sampler
  // at a slot of its own above the interface's; the pragmas appended to
  // the stage sources below tell the device which pair a uniform reads.
  const glPairs: { name: string; group: number; texture: number; sampler: number | undefined }[] = [];
  if (gl) {
    let free = 1 + Math.max(-1,
      ...iface.uniformBlocks.map(slotOf), ...iface.samplers.map(slotOf),
      ...iface.textures.map(slotOf), ...iface.storageBuffers.map(slotOf));
    for (const s of iface.samplers) {
      const supplied = obj.textures.tryFind(s.name) ?? obj.textures.tryFind(`${s.name}_view`);
      if (supplied === undefined) throw new Error(`prepareRenderObject: missing texture "${s.name}"`);
      const av = textureInFormat(supplied, textureFormatOf(obj.effect, s.name));
      const res = prepareAdaptiveTexture(device, av, {
        ...(opts.label !== undefined ? { label: `${opts.label}.${s.name}` } : {}),
      });
      const st = s.type as Type & { kind: "Sampler" };
      const vd = viewDimensionFor({ ...st, kind: "Texture", arrayed: st.target === "2DArray" || st.target === "CubeArray", multisampled: false } as unknown as Type);
      perGroup[s.group]!.push({ kind: "tex", binding: slotOf(s), resource: res, sampleType: sampleTypeFor(s.type), multisampled: false, ...(vd !== undefined ? { viewDimension: vd } : {}) });
      const sav = s.state !== undefined
        ? AVal.constant(ISampler.fromDescriptor(samplerDescriptorFromState(s.state)))
        : obj.samplers.tryFind(s.name);
      let samplerSlot: number | undefined;
      if (sav !== undefined) {
        samplerSlot = free++;
        perGroup[s.group]!.push({ kind: "sampler", binding: samplerSlot, resource: prepareAdaptiveSampler(device, sav) });
      }
      glPairs.push({ name: s.name, group: s.group, texture: slotOf(s), sampler: samplerSlot });
    }
  }

  for (const s of gl ? [] : iface.samplers) {
    // Shader-defined sampler state (from an FShade-style `sampler2d { filter …;
    // addressU … }` builder, carried through the IR) overrides the scene's
    // default sampler — so filter/address declared in the shader reach the GPU.
    let av =
      s.state !== undefined
        ? AVal.constant(ISampler.fromDescriptor(samplerDescriptorFromState(s.state)))
        : obj.samplers.tryFind(s.name);
    if (av === undefined) throw new Error(`prepareRenderObject: missing sampler "${s.name}"`);
    const res = prepareAdaptiveSampler(device, av);
    perGroup[s.group]!.push({ kind: "sampler", binding: slotOf(s), resource: res });
  }

  for (const sb of iface.storageBuffers) {
    const av = obj.storageBuffers?.tryFind(sb.name) ?? obj.injectedStorage?.tryFind(sb.name);
    if (av === undefined) throw new Error(`prepareRenderObject: missing storage buffer "${sb.name}"`);
    const usage = BufferUsage.STORAGE
      | (sb.access === "read_write" ? BufferUsage.COPY_DST : 0);
    const res = prepareAdaptiveBuffer(device, av, {
      usage,
      ...(opts.label !== undefined ? { label: `${opts.label}.${sb.name}` } : {}),
    });
    perGroup[sb.group]!.push({ kind: "sbuf", binding: slotOf(sb), resource: res, access: sb.access });
  }

  const groups = buildGroups(device, perGroup);

  // Pipeline — set up the build context and produce the initial
  // GPURenderPipeline. We snapshot via AdaptiveToken.top here; that's
  // a one-time construction-boundary read, NOT inside an adaptive
  // computation. Subsequent recompiles happen inside `update(token)`.
  const vsStage = effect.stages.find(st => st.stage === "vertex");
  const fsStage = effect.stages.find(st => st.stage === "fragment");
  if (vsStage === undefined) throw new Error("prepareRenderObject: CompiledEffect has no vertex stage");
  if (fsStage === undefined) throw new Error("prepareRenderObject: CompiledEffect has no fragment stage");

  const glPragmas = (stage: "vertex" | "fragment"): string => pragmaLines({
    stage,
    ubos: iface.uniformBlocks.map(ub => ({ group: ub.group, binding: ub.slot, name: glslBlockName(ub.name) })),
    textures: glPairs.map(p => ({ group: p.group, binding: p.texture, name: p.name, samplerGroup: p.sampler !== undefined ? p.group : undefined, samplerBinding: p.sampler })),
    // (the GLSL reads a read-only storage buffer as a texture of the buffer's name)
    storages: iface.storageBuffers.filter(sb => sb.access === "read").map(sb => ({ group: sb.group, binding: sb.slot, name: sb.name })),
  });
  // The emitted loaders assume storage textures 4096 wide; a device with narrower ones says so.
  const glSource = (src: string, stage: "vertex" | "fragment"): string => {
    const shift = storageWidthLog2Of(device);
    const code = shift === 12 || iface.storageBuffers.length === 0
      ? src
      : src.replace(/^(#version[^\n]*\n)/, `$1#define WGL_SHIFT ${shift}u\n#define WGL_MASK ${(1 << shift) - 1}u\n`);
    return code + glPragmas(stage);
  };

  const pipelineCtx: PipelineBuildContext = {
    device,
    iface,
    signature,
    vertexLayouts,
    bindGroupLayouts: groups.map(g => g.layout),
    vsSource: gl ? glSource(vsStage.source, "vertex") : vsStage.source,
    fsSource: gl ? glSource(fsStage.source, "fragment") : fsStage.source,
    vsEntry: vsStage.entryName,
    fsEntry: fsStage.entryName,
    vsSourceMap: vsStage.sourceMap,
    fsSourceMap: fsStage.sourceMap,
    ...(opts.label !== undefined ? { label: opts.label } : {}),
    ...(opts.effectId !== undefined ? { effectId: opts.effectId } : {}),
  };

  // Derived-mode rules (cull/frontFace/… as a function of per-RO uniforms)
  // are evaluated CPU-side in the legacy path. Build a uniform reader over
  // the RO's provider (resolving nested derived-uniform rules too).
  let modeUniformReader: ((name: string, token: AdaptiveToken) => unknown) | undefined;
  if (obj.modeRules !== undefined) {
    const uniProv = obj.pickId !== undefined
      ? withPickId(obj.pickId, asUniformProvider(obj.uniforms))
      : asUniformProvider(obj.uniforms);
    modeUniformReader = (name: string, token: AdaptiveToken): unknown => {
      const v = uniProv.tryGet(name);
      if (v === undefined) return undefined;
      if (isDerivedRule(v)) return interpretExpr(v.ir, (n) => readLeaf(n, uniProv, effect.avalBindings, token));
      return (v as aval<unknown>).getValue(token);
    };
  }

  return new PreparedRenderObject(
    device,
    vertexBindings, vertexBuffers, vertexViews,
    indexBuffer, indexFormat, obj.indices,
    groups,
    obj.drawCall,
    pipelineCtx,
    obj.pipelineState,
    obj.active,
    obj.modeRules,
    modeUniformReader,
  );
}

/**
 * Sentinel pipeline placeholder. PreparedRenderObject's `pipeline`
 * field is non-null for ergonomic typing; before the first
 * `update(token)` it points at this sentinel which is only used as
 * a sort-rank identity (never bound to a render pass — `record`
 * always calls `update` first).
 */
const SENTINEL_PIPELINE = { __sentinel: "PreparedRenderObject.pipeline" } as unknown as GPURenderPipeline;

// ---------------------------------------------------------------------------
/** Overlay provider: `PickId` first (constant), then `base`. */
function withPickId(pickId: number, base: IUniformProvider): IUniformProvider {
  const pick = AVal.constant<number>(pickId);
  return {
    tryGet(name: string) { return name === "PickId" ? (pick as aval<unknown>) : base.tryGet(name); },
    *names() { yield "PickId"; yield* base.names(); },
  };
}

// Uniform input merging — `obj.uniforms` wins; `avalBindings` is fallback.
// ---------------------------------------------------------------------------

function mergeUniformInputs(
  user: import("../core/index.js").IUniformProvider,
  bindings: Readonly<Record<string, () => unknown>> | undefined,
  block: import("../core/index.js").UniformBlockInfo,
): HashMap<string, aval<unknown>> {
  // Shader-driven: walk the block's declared fields and pull each from
  // the user provider (lazy providers materialise only the names a
  // shader actually declares), falling back to the effect's
  // closure-captured `avalBindings` default. Uniforms the user provides
  // but the shader doesn't declare are correctly dropped.
  let merged = HashMap.empty<string, aval<unknown>>();
  for (const f of block.fields) {
    const u = user.tryGet(f.name);
    if (u !== undefined) { merged = merged.add(f.name, resolveUniform(u, user, bindings)); continue; }
    const getter = bindings?.[f.name];
    if (getter !== undefined) { merged = merged.add(f.name, resolveUniform(getter(), user, bindings)); continue; }
    // Standard derived recipe by name (ModelViewTrafo, …) — derive it CPU-side
    // here just as the heap path derives it on the GPU, so the legacy path
    // serves the same declared uniforms.
    const recipe = STANDARD_DERIVED_RULES.get(f.name);
    if (recipe !== undefined) { merged = merged.add(f.name, ruleToAval(recipe, user, bindings)); continue; }
    // An unresolved field stays ZERO in the uniform buffer — silent garbage
    // transforms/values downstream. Say so once per (block, field).
    console.warn(`prepareRenderObject: uniform block field "${f.name}" resolves to undefined (buffer stays zero)`);
  }
  return merged;
}

function isAval(v: unknown): boolean {
  return typeof v === "object" && v !== null && typeof (v as { getValue?: unknown }).getValue === "function";
}

// A uniform binding value is either an aval/constant or a derivedUniform RULE.
// Rules are evaluated on CPU (cpuEval) in double precision and exposed as a
// derived aval — the legacy per-RO path's answer to the heap's §7 compute pass.
type UProvider = import("../core/index.js").IUniformProvider;
type Bindings = Readonly<Record<string, () => unknown>> | undefined;

function resolveUniform(v: unknown, user: UProvider, bindings: Bindings): aval<unknown> {
  if (isDerivedRule(v)) return ruleToAval(v, user, bindings);
  return isAval(v) ? (v as aval<unknown>) : cval(v);
}

function ruleToAval(rule: import("../runtime/derivedUniforms/rule.js").DerivedRule, user: UProvider, bindings: Bindings): aval<unknown> {
  return AVal.custom((token: AdaptiveToken) =>
    interpretExpr(rule.ir, (leaf) => readLeaf(leaf, user, bindings, token)),
  ) as aval<unknown>;
}

// Resolve a `u.<name>` leaf to its current value, recursing through nested
// rules / standard recipes. Reading the leaf aval's value under `token`
// registers the dependency, so the derived aval re-evaluates reactively.
function readLeaf(name: string, user: UProvider, bindings: Bindings, token: AdaptiveToken): unknown {
  const evalRule = (r: unknown): unknown =>
    interpretExpr((r as import("../runtime/derivedUniforms/rule.js").DerivedRule).ir, (n) => readLeaf(n, user, bindings, token));
  const lookup = (n: string): unknown => {
    const u = user.tryGet(n);
    if (u !== undefined) return isDerivedRule(u) ? evalRule(u) : isAval(u) ? (u as aval<unknown>).getValue(token) : u;
    const getter = bindings?.[n];
    if (getter !== undefined) { const v = getter(); return isDerivedRule(v) ? evalRule(v) : isAval(v) ? (v as aval<unknown>).getValue(token) : v; }
    const recipe = STANDARD_DERIVED_RULES.get(n);
    if (recipe !== undefined) return evalRule(recipe);
    return undefined;
  };
  const direct = lookup(name);
  if (direct !== undefined) return direct;
  // Standard recipes read short trafo leaves (Model / View / Proj) that the RO
  // binds under ModelTrafo / ViewTrafo / ProjTrafo — alias them like the heap.
  const alias = STANDARD_TRAFO_LEAVES.get(name);
  return alias !== undefined ? lookup(alias) : undefined;
}

function ubAsBlock(ub: import("../core/index.js").UniformBlockInfo): import("../core/index.js").UniformBlockInfo {
  return ub;
}
