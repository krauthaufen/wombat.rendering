// Compute pipelines and compute passes of the WebGL2 device.
//
// WebGL2 has no compute stage. A compute shader (WGSL, parsed by
// wombat.shader's front end) is run as draws of points: wombat.shader's
// `computeAsPoints` pass turns it, on the IR, into a vertex + fragment
// module for every place it writes ("site"); a vertex is an invocation,
// the vertex stage runs the body and puts the point on the texel that
// holds the word (or the storage texture's texel) written there, the
// fragment stage stores the value. A storage buffer is a texture of words
// on this device, so that is all a write is.
//
// What a dispatch reads and also writes is read from a copy taken before
// it: an invocation sees the buffers as they were, plus its own writes
// (kept in a log in the shader, see the pass). Atomics do not exist.
//
// A buffer that is written inside functions of the shader (not only in its
// entry) is DEFERRED: the kernel runs as a fragment pass over scratch
// textures and leaves its writes there, address and word; a draw of points
// then puts them into the buffer. Nothing is copied for such a buffer, and
// it may have four words a texel: then a log entry is a texel, drawn whole
// where the invocation wrote all four words and a component a draw where
// it did not. How many entries an invocation may write is the descriptor's
// extra member `deferredWrites` (a number, or one a buffer; 0: not written
// by this pipeline's dispatches).

import { compileModule } from "@aardworx/wombat.shader";
import { computeAsPoints, COMPUTE_POINTS, deferredLayout, type ComputePoints, type ComputePointSite, type DeferredTarget } from "@aardworx/wombat.shader/passes";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import type { Type } from "@aardworx/wombat.shader/ir";
import {
  GLCommandEncoder,
  type GLBindGroup, autoBindGroupLayout, type GLBindGroupLayout, type GLBuffer, type GLDevice, type GLPipelineLayout,
  type GLRenderPipeline, type GLSampler, type GLTexture, type GLTextureView,
} from "./device.js";
import { bindingsOf, isWgsl, pragmasFor, storageDefines, type Constants, type WgslBindings } from "./wgsl.js";

const fail = (msg: string): never => { throw new Error(`webgl2: ${msg}`); };

interface Field { readonly name: string; readonly offset: number; readonly type: Type }
interface SiteProgram {
  readonly site: ComputePointSite;
  readonly pipeline: GLRenderPipeline;
  readonly layout: GLBindGroupLayout;
  /** Uniform blocks: the pass's own (`CsParams`) and the shader's, at the bindings of `layout`. */
  readonly blocks: readonly { binding: number; name: string; size: number; fields: readonly Field[] }[];
  readonly storages: readonly { binding: number; name: string }[];
  readonly textures: readonly { binding: number; name: string; storage: boolean; sampler: number | undefined }[];
}

type Slot = { readonly group: number; readonly binding: number };
interface ScatterProgram {
  readonly layout: GLBindGroupLayout; readonly block: SiteProgram["blocks"][number];
  /** Four words a texel: [whole texels, component 0..3]. Else the one. */
  readonly pipelines: readonly GLRenderPipeline[];
}
/** Scratch textures of a deferred site are this wide. */
const SCRATCH_WIDTH = 2048;

/** The log's size is in the shader: programs by size. */
const MIN_LOG = 16, MAX_LOG = 4096;

export class GLComputePipeline {
  readonly __wgl = "compute-pipeline";
  label: string;
  readonly _layout: GLPipelineLayout | null;
  private readonly _points: ComputePoints;
  private readonly _bindings: WgslBindings;
  /** Programs by the log's size and the buffers read that have four words a texel. */
  private readonly _bySize = new Map<string, SiteProgram[]>();
  private readonly _written: Set<string>;
  private readonly _bufferCopies = new WeakMap<GLBuffer, GLBuffer>();
  private readonly _textureCopies = new WeakMap<GLTexture, GLTexture>();
  private _params: GLBuffer | null = null;
  /** Colour outputs of a log pass. */
  private readonly _attachments: number;
  private readonly _scatter = new Map<number, ScatterProgram>();
  private _scratch: GLTexture[] = [];
  private _nearest: GLSampler | null = null;

  constructor(readonly _dev: GLDevice, desc: GPUComputePipelineDescriptor) {
    this.label = desc.label ?? "";
    this._layout = desc.layout === "auto" ? null : desc.layout as unknown as GLPipelineLayout;
    const module = desc.compute.module as unknown as { code: string; label: string };
    if (!isWgsl(module.code)) fail(`compute pipeline "${this.label}": its module is not WGSL`);
    const label = this.label || module.label || "compute";
    let entry = desc.compute.entryPoint;
    if (entry === undefined) {
      const m = /@compute\b[^{]*?\bfn\s+(\w+)/.exec(module.code);
      if (m === null) fail(`compute pipeline "${label}": the module has no @compute entry`);
      entry = m![1]!;
    }
    const ir = parseWgsl(module.code, {
      overrides: { ...(desc.compute.constants as Constants ?? {}) }, label, entryPoints: [entry],
    });
    this._bindings = bindingsOf(ir);
    if ((globalThis as { __WGL_DEBUG?: boolean }).__WGL_DEBUG) console.log(`[wgl-compute ${label}] WGSL:\n${module.code}`);
    // (`maxLoopWrites`: not WebGPU's; how often a write inside a loop may run where the loop's bounds do not say)
    // (`deferredWrites`: the log entries an invocation may write to a buffer written inside functions; 64 where not given)
    const maxLoopWrites = (desc as { maxLoopWrites?: number }).maxLoopWrites;
    const deferredWrites = (desc as { deferredWrites?: number | Record<string, number> }).deferredWrites ?? 64;
    this._points = computeAsPoints(ir, {
      widthLog2: _dev.storageWidthLog2, label, deferredWrites,
      ...(maxLoopWrites !== undefined ? { maxLoopWrites } : {}),
    });
    this._attachments = Math.max(2, Math.min(8, _dev.limits.maxColorAttachments ?? 4));
    // (a deferred buffer is read as it is: its log pass draws into scratch textures)
    this._written = new Set(this._points.sites.filter((s) => s.deferred !== true).map((s) => s.target));
    // the smallest programs now, so that a shader that does not compile says so here
    this._programs(this._points.logged.length === 0 ? 0 : MIN_LOG, []);
  }

  private readonly _auto = new Map<number, GLBindGroupLayout>();

  getBindGroupLayout(index: number): GLBindGroupLayout {
    if (this._layout !== null) {
      const l = this._layout.bindGroupLayouts[index];
      if (l === undefined) fail(`pipeline "${this.label}": its layout has no group ${index}`);
      return l!;
    }
    let l = this._auto.get(index);
    if (l === undefined) {
      const b = this._bindings;
      l = autoBindGroupLayout(index, GPUShaderStage.COMPUTE, {
        ubos: b.ubos, storages: b.storages, textures: b.textures,
        samplers: [...b.samplers.values()].map((s) => ({ group: s.group, binding: s.binding })),
      });
      this._auto.set(index, l);
    }
    return l;
  }

  private _programs(cap: number, wide: readonly string[]): SiteProgram[] {
    const key = `${cap}|${wide.join(",")}`;
    const hit = this._bySize.get(key);
    if (hit !== undefined) return hit;
    const dev = this._dev, name = this.label || "compute";
    const programs = this._points.sites.map((site, k): SiteProgram => {
      const target: DeferredTarget = { attachments: this._attachments, wide: wide.includes(site.target) };
      const lay = deferredLayout(target);
      const module = this._points.module(k, cap, target);
      const compiled = compileModule(module, { target: "glsl" });
      const vs = compiled.stages.find((s) => s.stage === "vertex"), fs = compiled.stages.find((s) => s.stage === "fragment");
      if (vs === undefined || fs === undefined) return fail(`${name}: site ${k} did not compile to a vertex and a fragment stage`);
      const source = vs.source + fs.source;
      if ((globalThis as { __WGL_DEBUG?: boolean }).__WGL_DEBUG) console.log(`[wgl-compute ${name} site ${k}] VS:\n${vs.source}`);
      if ((globalThis as { __WGL_DEBUG?: boolean }).__WGL_DEBUG) console.log(`[wgl-compute iface] ${JSON.stringify(compiled.interface.uniformBlocks.map((b) => [b.name, b.group, b.slot, b.fields.map((f) => f.name)]))} ubos ${JSON.stringify(this._bindings.ubos)}`);
      const used = (n: string): boolean => new RegExp(`\\b${n}\\b`).test(source);
      // The draw's own bind group: the resources its two stages name, numbered here.
      let binding = 0;
      const blocks = compiled.interface.uniformBlocks.filter((b) => used(b.name))
        .map((b) => ({ binding: binding++, name: b.name, size: b.size, fields: b.fields as readonly Field[] }));
      const storages = this._bindings.storages.filter((s) => used(s.name)).map((s) => ({ binding: binding++, name: s.name }));
      const textures = this._bindings.textures.filter((t) => used(t.name)).map((t) => {
        const b = binding++;
        return { binding: b, name: t.name, storage: t.storage, sampler: t.storage ? undefined : binding++ };
      });
      const lines = (stage: "vertex" | "fragment"): string => pragmasFor(stage, source, {
        ubos: blocks.map((b) => ({ group: 0, binding: b.binding, name: b.name })),
        storages: storages.map((s) => ({ group: 0, binding: s.binding, name: s.name })),
        textures: textures.map((t) => ({
          group: 0, binding: t.binding, name: t.name, storage: t.storage,
          samplerGroup: t.sampler !== undefined ? 0 : undefined, samplerBinding: t.sampler,
        })),
        samplers: new Map(),
      });
      const V = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
      const layout = dev.createBindGroupLayout({
        label: `${name}/site${k}/bgl`,
        entries: [
          ...blocks.map((b): GPUBindGroupLayoutEntry => ({ binding: b.binding, visibility: V, buffer: { type: "uniform" } })),
          ...storages.map((s): GPUBindGroupLayoutEntry => ({ binding: s.binding, visibility: V, buffer: { type: "read-only-storage" } })),
          ...textures.flatMap((t): GPUBindGroupLayoutEntry[] => [
            { binding: t.binding, visibility: V, texture: { sampleType: "unfilterable-float" } },
            ...(t.sampler !== undefined ? [{ binding: t.sampler, visibility: V, sampler: { type: "filtering" as const } }] : []),
          ]),
        ],
      });
      const format = (site.kind === "texture" ? site.format : "r32uint") as GPUTextureFormat;
      const targets: GPUColorTargetState[] = site.deferred === true
        ? Array.from({ length: lay.headers + lay.values }, () => ({ format: "rgba32uint" as const }))
        : [{ format }];
      const pipeline = dev.createRenderPipeline({
        label: `${name}/site${k}`,
        layout: dev.createPipelineLayout({ bindGroupLayouts: [layout as unknown as GPUBindGroupLayout] }) as unknown as GPUPipelineLayout,
        vertex: { module: dev.createShaderModule({ code: storageDefines(vs.source, dev.storageWidthLog2, wide) + lines("vertex"), label: `${name}/site${k}/vs` }) as unknown as GPUShaderModule, entryPoint: "main", buffers: [] },
        fragment: { module: dev.createShaderModule({ code: storageDefines(fs.source, dev.storageWidthLog2, wide) + lines("fragment"), label: `${name}/site${k}/fs` }) as unknown as GPUShaderModule, entryPoint: "main", targets },
        primitive: { topology: site.deferred === true ? "triangle-list" : "point-list" },
      });
      return { site, pipeline, layout, blocks, storages, textures };
    });
    this._bySize.set(key, programs);
    return programs;
  }

  /** The scatter pass of deferred sites, for a buffer of `texel` words a texel. */
  private _scatterOf(texel: number): ScatterProgram {
    const hit = this._scatter.get(texel);
    if (hit !== undefined) return hit;
    const dev = this._dev, name = `${this.label || "compute"}/scatter${texel}`;
    const target: DeferredTarget = { attachments: this._attachments, wide: texel === 4 };
    const lay = deferredLayout(target);
    const compiled = compileModule(this._points.scatter(target), { target: "glsl" });
    const vs = compiled.stages.find((s) => s.stage === "vertex")!, fs = compiled.stages.find((s) => s.stage === "fragment")!;
    const b = compiled.interface.uniformBlocks.find((x) => x.name === COMPUTE_POINTS.block)!;
    const block = { binding: 0, name: b.name, size: b.size, fields: b.fields as readonly Field[] };
    // the log pass's outputs, in their order, at bindings 1…
    const names = target.wide
      ? [...Array.from({ length: lay.headers }, (_, i) => `_cs_h${i}`), ...Array.from({ length: lay.values }, (_, i) => `_cs_v${i}`)]
      : [COMPUTE_POINTS.scatterAddr, COMPUTE_POINTS.scatterVal];
    const lines = (stage: "vertex" | "fragment"): string => pragmasFor(stage, vs.source + fs.source, {
      ubos: [{ group: 0, binding: 0, name: b.name }], storages: [],
      textures: names.map((n, i) => ({ group: 0, binding: 1 + i, name: n, storage: true, samplerGroup: undefined, samplerBinding: undefined })),
      samplers: new Map(),
    });
    const V = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const layout = dev.createBindGroupLayout({
      label: `${name}/bgl`,
      entries: [
        { binding: 0, visibility: V, buffer: { type: "uniform" } },
        ...names.map((_, i): GPUBindGroupLayoutEntry => ({ binding: 1 + i, visibility: V, texture: { sampleType: "uint" } })),
      ],
    });
    const module = (stage: "vertex" | "fragment", source: string) =>
      dev.createShaderModule({ code: source + lines(stage), label: `${name}/${stage}` }) as unknown as GPUShaderModule;
    const vsm = module("vertex", vs.source), fsm = module("fragment", fs.source);
    // four words a texel: whole texels, then a draw a component with only that one written
    const masks = texel === 4 ? [0xf, 1, 2, 4, 8] : [0xf];
    const pipelines = masks.map((writeMask) => dev.createRenderPipeline({
      label: name,
      layout: dev.createPipelineLayout({ bindGroupLayouts: [layout as unknown as GPUBindGroupLayout] }) as unknown as GPUPipelineLayout,
      vertex: { module: vsm, entryPoint: "main", buffers: [] },
      fragment: { module: fsm, entryPoint: "main", targets: [{ format: texel === 4 ? "rgba32uint" : "r32uint", writeMask }] },
      primitive: { topology: "point-list" },
    }));
    const made = { layout, block, pipelines };
    this._scatter.set(texel, made);
    return made;
  }

  /** Run `groups` workgroups with the pass's bind groups: called when the pass's commands are run. */
  _dispatch(groups: readonly (GLBindGroup | undefined)[], gx: number, gy: number, gz: number): void {
    const dev = this._dev, name = this.label || "compute", points = this._points;
    const [wx, wy, wz] = points.workgroupSize;
    const dims = [gx * wx, gy * wy, gz * wz];
    const count = dims[0]! * dims[1]! * dims[2]!;
    if (count <= 0) return;

    const bound = (what: string, slot: Slot | undefined, n: string) => {
      const e = slot === undefined ? undefined : groups[slot.group]?.entries.get(slot.binding);
      return e ?? fail(`${name}: nothing is bound for ${what} "${n}"`);
    };
    const bufferOf = (n: string) => {
      const e = bound("storage buffer", this._bindings.storages.find((s) => s.name === n), n)!;
      if (e.kind !== "buffer") return fail(`${name}: "${n}" is bound to something that is not a buffer`);
      return e;
    };
    const viewOf = (n: string): GLTextureView => {
      const e = bound("texture", this._bindings.textures.find((t) => t.name === n), n)!;
      if (e.kind !== "view") return fail(`${name}: "${n}" is bound to something that is not a texture`);
      return e.view;
    };

    // A uniform's value, for the bounds of loops that write: read from the CPU copy of the bound buffer.
    const first = this._bySize.values().next().value as SiteProgram[];
    const uniformValue = (n: string): unknown => {
      for (const p of first) for (const b of p.blocks) {
        const f = b.fields.find((x) => x.name === n);
        if (f === undefined || b.name === COMPUTE_POINTS.block) continue;
        const e = bound("uniform buffer", this._bindings.ubos.find((u) => u.name === b.name), b.name)!;
        if (e.kind !== "buffer" || e.buffer._mirror === null) return undefined;
        const view = new DataView(e.buffer._mirror.buffer, e.buffer._mirror.byteOffset + e.offset + f.offset);
        if (f.type.kind === "Float") return view.getFloat32(0, true);
        if (f.type.kind === "Int") return f.type.signed ? view.getInt32(0, true) : view.getUint32(0, true);
        if (f.type.kind === "Bool") return view.getUint32(0, true) !== 0;
        return undefined;
      }
      return undefined;
    };
    const runs = points.sites.map((s) => Math.max(0, s.runs(uniformValue)));

    // the storage buffers read that have four words a texel (the heap's arena)
    const wide = this._bindings.storages.map((s) => s.name)
      .filter((n) => { const e = groups[this._bindings.storages.find((s) => s.name === n)!.group]?.entries.get(this._bindings.storages.find((s) => s.name === n)!.binding); return e?.kind === "buffer" && e.buffer._texelU32 === 4; })
      .sort();
    /** Log entries a fragment of the log pass of `site` puts out. */
    const perPage = (site: ComputePointSite): number => deferredLayout({ attachments: this._attachments, wide: wide.includes(site.target) }).entries;
    let cap = points.logged.length === 0 ? 0 : MIN_LOG;
    if (points.logged.length > 0) {
      // words one invocation may write to a logged buffer
      const need = new Map<string, number>();
      // (a deferred buffer's log is put out in whole pages)
      points.sites.forEach((s, i) => { if (s.logged) need.set(s.target, (need.get(s.target) ?? 0) + (s.deferred === true ? Math.ceil(runs[i]! / perPage(s)) * perPage(s) : s.points * runs[i]!)); });
      const most = Math.max(0, ...need.values());
      if (most > MAX_LOG) fail(`${name}: an invocation writes up to ${most} words to a buffer it reads back; at most ${MAX_LOG} are kept`);
      while (cap < most) cap *= 2;
    }
    const programs = this._programs(cap, wide);

    // (the draws go through an encoder of their own, run at once: this is already inside a command)
    const enc = new GLCommandEncoder(dev);
    const flush = (): void => { for (const c of (enc.finish()._cmds as (() => void)[]).splice(0)) c(); };

    // what is read as it was before the dispatch
    const readBuffer = new Map<string, GPUBindingResource>();
    const readTexture = new Map<string, GLTextureView>();
    for (const p of programs) {
      for (const s of p.storages) {
        if (readBuffer.has(s.name)) continue;
        const e = bufferOf(s.name);
        if (!this._written.has(s.name)) { readBuffer.set(s.name, { buffer: e.buffer, offset: e.offset, ...(e.size !== undefined ? { size: e.size } : {}) } as unknown as GPUBindingResource); continue; }
        let copy = this._bufferCopies.get(e.buffer);
        if (copy === undefined || copy.size !== e.buffer.size) {
          copy?.destroy();
          copy = dev.createBuffer({
            label: `${name}/before(${s.name})`, size: e.buffer.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            ...(e.buffer._texelU32 === 4 ? { glTexel: "rgba" as const } : {}),
          });
          this._bufferCopies.set(e.buffer, copy);
        }
        enc.copyBufferToBuffer(e.buffer, 0, copy, 0, e.buffer.size);
        readBuffer.set(s.name, { buffer: copy, offset: e.offset } as unknown as GPUBindingResource);
      }
      for (const t of p.textures) {
        if (!t.storage || readTexture.has(t.name)) continue;
        const view = viewOf(t.name);
        if (!this._written.has(t.name)) { readTexture.set(t.name, view); continue; }
        const tex = view.texture;
        const w = Math.max(1, tex.width >> view.baseMipLevel), h = Math.max(1, tex.height >> view.baseMipLevel);
        let copy = this._textureCopies.get(tex);
        if (copy === undefined || copy.width !== w || copy.height !== h) {
          copy?.destroy();
          copy = dev.createTexture({
            label: `${name}/before(${t.name})`, size: [w, h, 1], format: tex.format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          });
          this._textureCopies.set(tex, copy);
        }
        enc.copyTextureToTexture(
          { texture: tex as unknown as GPUTexture, mipLevel: view.baseMipLevel, origin: [0, 0, view.baseArrayLayer] },
          { texture: copy as unknown as GPUTexture }, [w, h, 1]);
        readTexture.set(t.name, copy.createView());
      }
    }
    flush();

    const params = (block: SiteProgram["blocks"][number], tgt: readonly number[]): GPUBindingResource => {
      const size = Math.ceil(block.size / 16) * 16;
      if (this._params === null || this._params.size < size) {
        this._params?.destroy();
        this._params = dev.createBuffer({ label: `${name}/params`, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      }
      const data = new Uint32Array(size / 4);
      for (const f of block.fields) {
        if (f.name === COMPUTE_POINTS.dims) data.set([dims[0]!, dims[1]!, dims[2]!, 0], f.offset / 4);
        else if (f.name === COMPUTE_POINTS.target) data.set(tgt, f.offset / 4);
      }
      dev.queue.writeBuffer(this._params as unknown as GPUBuffer, 0, data);
      return { buffer: this._params } as unknown as GPUBindingResource;
    };
    /** The bind group of a site's draw. `tgt`: the pass's `_cs_tgt`. */
    const groupOf = (p: SiteProgram, tgt: readonly number[]): GLBindGroup => {
      const entries: GPUBindGroupEntry[] = [];
      for (const b of p.blocks) {
        if (b.name === COMPUTE_POINTS.block) { entries.push({ binding: b.binding, resource: params(b, tgt) }); continue; }
        const e = bound("uniform buffer", this._bindings.ubos.find((u) => u.name === b.name), b.name)!;
        if (e.kind !== "buffer") { fail(`${name}: "${b.name}" is bound to something that is not a buffer`); continue; }
        entries.push({ binding: b.binding, resource: { buffer: e.buffer, offset: e.offset, ...(e.size !== undefined ? { size: e.size } : {}) } as unknown as GPUBindingResource });
      }
      for (const s of p.storages) entries.push({ binding: s.binding, resource: readBuffer.get(s.name)! });
      for (const t of p.textures) {
        if (t.storage) { entries.push({ binding: t.binding, resource: readTexture.get(t.name)! as unknown as GPUBindingResource }); continue; }
        entries.push({ binding: t.binding, resource: viewOf(t.name) as unknown as GPUBindingResource });
        if (t.sampler !== undefined) {
          const of = this._bindings.textures.find((x) => x.name === t.name)!;
          const s = of.samplerGroup !== undefined ? groups[of.samplerGroup]?.entries.get(of.samplerBinding!) : undefined;
          const sampler = s?.kind === "sampler" ? s.sampler : (this._nearest ??= dev.createSampler({ label: `${name}/nearest` }));
          entries.push({ binding: t.sampler, resource: sampler as unknown as GPUBindingResource });
        }
      }
      return dev.createBindGroup({ layout: p.layout as unknown as GPUBindGroupLayout, entries });
    };

    programs.forEach((p, k) => {
      if (runs[k]! <= 0) return;
      if (p.site.deferred === true) {
        const e = bufferOf(p.site.target);
        if (e.offset !== 0) fail(`${name}: storage buffer "${p.site.target}" is written and bound at an offset`);
        // the log pass: fragment f is page f % pages of invocation f / pages
        const texel = e.buffer._texelU32;
        const lay = deferredLayout({ attachments: this._attachments, wide: texel === 4 });
        const outputs = lay.headers + lay.values;
        const pages = Math.ceil(runs[k]! / lay.entries), fragments = count * pages;
        const sw = Math.min(SCRATCH_WIDTH, fragments), sh = Math.ceil(fragments / sw);
        if (this._scratch.length < outputs || this._scratch[0]!.width !== sw || this._scratch[0]!.height !== sh) {
          for (const t of this._scratch) t.destroy();
          this._scratch = Array.from({ length: this._attachments }, (_, i) => dev.createTexture({
            label: `${name}/log${i}`, size: [sw, sh, 1], format: "rgba32uint",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
          }));
        }
        const views = this._scratch.slice(0, outputs).map((t) => t.createView());
        const log = enc.beginRenderPass({
          label: `${name}/log(${p.site.target})`,
          colorAttachments: views.map((view) => ({ view: view as unknown as GPUTextureView, loadOp: "load" as const, storeOp: "store" as const })),
        });
        log.setPipeline(p.pipeline);
        log.setBindGroup(0, groupOf(p, [sw, sh, pages, 0]));
        log.draw(3);
        log.end();
        flush();
        // the scatter pass
        const target = e.buffer._storageTexture();
        const sc = this._scatterOf(texel);
        const draw = (pipeline: GLRenderPipeline, tgt: readonly number[], textures: readonly GLTextureView[], vertices: number, instances: number): void => {
          const pass = enc.beginRenderPass({
            label: `${name}/scatter(${p.site.target})`,
            colorAttachments: [{ view: target.createView() as unknown as GPUTextureView, loadOp: "load", storeOp: "store" }],
          });
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, dev.createBindGroup({
            layout: sc.layout as unknown as GPUBindGroupLayout,
            entries: [
              { binding: 0, resource: params(sc.block, tgt) },
              ...textures.map((view, i) => ({ binding: 1 + i, resource: view as unknown as GPUBindingResource })),
            ],
          }));
          pass.draw(vertices, instances);
          pass.end();
          flush();
        };
        if (texel === 4) {
          // a vertex a fragment, an instance an entry: whole texels, then the components of the others
          const entries = pages > 1 ? lay.entries : Math.min(lay.entries, runs[k]!);
          sc.pipelines.forEach((pipeline, i) => draw(pipeline, [target.width, target.height, 4, i === 0 ? 4 : i - 1], views, fragments, entries));
        } else {
          // a point a logged word, a draw a pair of outputs
          for (let i = 0; i < lay.headers; i++) draw(sc.pipelines[0]!, [target.width, target.height, 1, 0], [views[2 * i]!, views[2 * i + 1]!], fragments * 4, 1);
        }
        return;
      }
      let view: GLTextureView, tw: number, th: number;
      if (p.site.kind === "buffer") {
        const e = bufferOf(p.site.target);
        if (e.offset !== 0) fail(`${name}: storage buffer "${p.site.target}" is written and bound at an offset`);
        if (e.buffer._texelU32 !== 1) fail(`${name}: storage buffer "${p.site.target}" has four words a texel and is written in the shader's entry; write it inside a function`);
        const target = e.buffer._storageTexture();
        view = target.createView(); tw = target.width; th = target.height;
      } else {
        view = viewOf(p.site.target);
        tw = Math.max(1, view.texture.width >> view.baseMipLevel); th = Math.max(1, view.texture.height >> view.baseMipLevel);
      }
      const pass = enc.beginRenderPass({
        label: `${name}/site${k}`,
        colorAttachments: [{ view: view as unknown as GPUTextureView, loadOp: "load", storeOp: "store" }],
      });
      pass.setPipeline(p.pipeline);
      pass.setBindGroup(0, groupOf(p, [tw, th, 0, 0]));
      pass.draw(count, p.site.points * runs[k]!);
      pass.end();
      flush();
    });
  }
}

/** A compute pass: its dispatches become commands of the encoder that began it. */
export class GLComputePass {
  readonly __wgl = "compute-pass";
  private _pipeline: GLComputePipeline | null = null;
  private readonly _groups: (GLBindGroup | undefined)[] = [];
  private _ended = false;

  constructor(readonly _dev: GLDevice, public label: string, private readonly _push: (cmd: () => void) => void) {}

  setPipeline(p: GLComputePipeline): void { this._pipeline = p; }
  setBindGroup(index: number, group: GLBindGroup | null, offsets?: Iterable<number>): void {
    if (offsets !== undefined && [...offsets].length > 0) fail(`compute pass "${this.label}": dynamic offsets are not there`);
    this._groups[index] = group ?? undefined;
  }
  dispatchWorkgroups(x: number, y = 1, z = 1): void {
    if (this._ended) fail(`compute pass "${this.label}" has ended`);
    const pipeline = this._pipeline ?? fail(`compute pass "${this.label}": dispatch without a pipeline`);
    const groups = [...this._groups];
    this._push(() => pipeline!._dispatch(groups, x, y, z));
  }
  dispatchWorkgroupsIndirect(buffer: GLBuffer, offset: number): void {
    if (this._ended) fail(`compute pass "${this.label}" has ended`);
    const pipeline = this._pipeline ?? fail(`compute pass "${this.label}": dispatch without a pipeline`);
    const groups = [...this._groups];
    this._push(() => {
      if (buffer._mirror === null) fail(`dispatchWorkgroupsIndirect: buffer "${buffer.label}" has no INDIRECT usage`);
      const a = new Uint32Array(buffer._mirror!.buffer, buffer._mirror!.byteOffset + offset, 3);
      pipeline!._dispatch(groups, a[0]!, a[1]!, a[2]!);
    });
  }
  end(): void { this._ended = true; }
  pushDebugGroup(): void { /* nothing */ }
  popDebugGroup(): void { /* nothing */ }
  insertDebugMarker(): void { /* nothing */ }
}
