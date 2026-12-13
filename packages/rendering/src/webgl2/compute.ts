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

import { compileModule } from "@aardworx/wombat.shader";
import { computeAsPoints, COMPUTE_POINTS, type ComputePoints, type ComputePointSite } from "@aardworx/wombat.shader/passes";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import type { Type } from "@aardworx/wombat.shader/ir";
import {
  GLCommandEncoder,
  type GLBindGroup, type GLBindGroupLayout, type GLBuffer, type GLDevice, type GLPipelineLayout,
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
    const maxLoopWrites = (desc as { maxLoopWrites?: number }).maxLoopWrites;
    this._points = computeAsPoints(ir, {
      widthLog2: _dev.storageWidthLog2, label,
      ...(maxLoopWrites !== undefined ? { maxLoopWrites } : {}),
    });
    this._written = new Set(this._points.sites.map((s) => s.target));
    // the smallest programs now, so that a shader that does not compile says so here
    this._programs(this._points.logged.length === 0 ? 0 : MIN_LOG, []);
  }

  getBindGroupLayout(index: number): GLBindGroupLayout {
    const l = this._layout?.bindGroupLayouts[index];
    if (l === undefined) fail(`pipeline "${this.label}": getBindGroupLayout(${index}) needs an explicit layout on this device`);
    return l!;
  }

  private _programs(cap: number, wide: readonly string[]): SiteProgram[] {
    const key = `${cap}|${wide.join(",")}`;
    const hit = this._bySize.get(key);
    if (hit !== undefined) return hit;
    const dev = this._dev, name = this.label || "compute";
    const programs = this._points.sites.map((site, k): SiteProgram => {
      const module = this._points.module(k, cap);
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
      const pipeline = dev.createRenderPipeline({
        label: `${name}/site${k}`,
        layout: dev.createPipelineLayout({ bindGroupLayouts: [layout as unknown as GPUBindGroupLayout] }) as unknown as GPUPipelineLayout,
        vertex: { module: dev.createShaderModule({ code: storageDefines(vs.source, dev.storageWidthLog2, wide) + lines("vertex"), label: `${name}/site${k}/vs` }) as unknown as GPUShaderModule, entryPoint: "main", buffers: [] },
        fragment: { module: dev.createShaderModule({ code: storageDefines(fs.source, dev.storageWidthLog2, wide) + lines("fragment"), label: `${name}/site${k}/fs` }) as unknown as GPUShaderModule, entryPoint: "main", targets: [{ format }] },
        primitive: { topology: "point-list" },
      });
      return { site, pipeline, layout, blocks, storages, textures };
    });
    this._bySize.set(key, programs);
    return programs;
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
    let cap = points.logged.length === 0 ? 0 : MIN_LOG;
    if (points.logged.length > 0) {
      // words one invocation may write to a logged buffer
      const need = new Map<string, number>();
      points.sites.forEach((s, i) => { if (s.logged) need.set(s.target, (need.get(s.target) ?? 0) + s.points * runs[i]!); });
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

    programs.forEach((p, k) => {
      if (runs[k]! <= 0) return;
      let view: GLTextureView, tw: number, th: number;
      if (p.site.kind === "buffer") {
        const e = bufferOf(p.site.target);
        if (e.offset !== 0) fail(`${name}: storage buffer "${p.site.target}" is written and bound at an offset`);
        if (e.buffer._texelU32 !== 1) fail(`${name}: storage buffer "${p.site.target}" is written and has four words a texel`);
        const target = e.buffer._storageTexture();
        view = target.createView(); tw = target.width; th = target.height;
      } else {
        view = viewOf(p.site.target);
        tw = Math.max(1, view.texture.width >> view.baseMipLevel); th = Math.max(1, view.texture.height >> view.baseMipLevel);
      }
      const entries: GPUBindGroupEntry[] = [];
      for (const b of p.blocks) {
        if (b.name !== COMPUTE_POINTS.block) {
          const e = bound("uniform buffer", this._bindings.ubos.find((u) => u.name === b.name), b.name)!;
          if (e.kind !== "buffer") { fail(`${name}: "${b.name}" is bound to something that is not a buffer`); continue; }
          entries.push({ binding: b.binding, resource: { buffer: e.buffer, offset: e.offset, ...(e.size !== undefined ? { size: e.size } : {}) } as unknown as GPUBindingResource });
          continue;
        }
        // the pass's own uniforms
        const size = Math.ceil(b.size / 16) * 16;
        if (this._params === null || this._params.size < size) {
          this._params?.destroy();
          this._params = dev.createBuffer({ label: `${name}/params`, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        }
        const data = new Uint32Array(size / 4);
        for (const f of b.fields) {
          if (f.name === COMPUTE_POINTS.dims) data.set([dims[0]!, dims[1]!, dims[2]!, 0], f.offset / 4);
          else if (f.name === COMPUTE_POINTS.target) data.set([tw, th, 0, 0], f.offset / 4);
        }
        dev.queue.writeBuffer(this._params as unknown as GPUBuffer, 0, data);
        entries.push({ binding: b.binding, resource: { buffer: this._params } as unknown as GPUBindingResource });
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
      const pass = enc.beginRenderPass({
        label: `${name}/site${k}`,
        colorAttachments: [{ view: view as unknown as GPUTextureView, loadOp: "load", storeOp: "store" }],
      });
      pass.setPipeline(p.pipeline);
      pass.setBindGroup(0, dev.createBindGroup({ layout: p.layout as unknown as GPUBindGroupLayout, entries }));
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
