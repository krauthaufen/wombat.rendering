// A WebGPU device that survives its loss.
//
// `requestDurableDevice` hands out an object with the interface of a
// GPUDevice. Everything created from it (buffers, textures, views,
// samplers, layouts, bind groups, shader modules, pipelines, query sets,
// bundles) is a handle that stays valid for as long as its holder keeps
// it. Underneath sits a real device. When the browser takes that away,
// the next one is requested, every handle gets its GPU object again and
// buffers and textures get their contents back; whoever draws with the
// handles sees nothing but a few frames that took longer.
//
// How contents come back. The store (store.ts) holds a consistent image of
// every buffer and texture as of a checkpoint. Everything asked of the
// queue since then (writes, submitted command buffers, copies from
// images) is kept in order in a log. After a loss the resources are
// filled from the store and the log is done again, in order, on the next
// device: the same writes, the same commands.
//
// A checkpoint reads back what the GPU wrote since the last one (render
// attachments, copy destinations, what compute and fragment shaders
// wrote), waits until the device has answered, moves the log's writes up
// to that point into the store with what was read back, and drops the
// log up to there. Checkpoints that read nothing are cheap and run all
// the time; ones that read are spaced by how much they read
// (`checkpointBytesPerSecond`). The log is bounded (`logLimitBytes`):
// past that its oldest part is dropped, and what its commands wrote on the
// GPU is then only as good as the last checkpoint until the next one;
// `restored` names such resources if a loss comes in between.
//
// While there is no device, everything asked for goes to the log only.
// `restored` (an event on the device, and `durableOf(device).onRestored`)
// says when to draw again.

import { aspectOf, aspectsOf, blockInfo, canReadBack, canWrite, levelSize, type Aspect } from "./formats.js";
import { FileStore, MemoryStore, fileStoreAvailable, type ContentStore, type Region } from "./store.js";

/* eslint-disable @typescript-eslint/no-explicit-any */

export interface DurableOptions {
  /** What the adapter is asked for, for the first device and each next one. */
  readonly adapterOptions?: GPURequestAdapterOptions;
  /** What each device is asked with: a descriptor, or one made from the adapter. */
  readonly deviceDescriptor?: GPUDeviceDescriptor | ((adapter: GPUAdapter) => GPUDeviceDescriptor);
  /** Asks for a device in place of the two above. */
  readonly acquire?: () => Promise<GPUDevice>;
  /** Where contents are kept. Default: the origin private file system where there is one, else memory. */
  readonly store?: ContentStore;
  /** How much checkpoints may read back from the GPU, in bytes a second (default 64 MiB). Infinity: a checkpoint after every submit. */
  readonly checkpointBytesPerSecond?: number;
  /**
   * A render target that is drawn to again and again is not read back while that goes on: only once it has stayed
   * unwritten for this long (ms, default 250). A loss before that leaves it empty until it is drawn again
   * (`restored` names it). 0: every render target is read back by the next checkpoint.
   */
  readonly targetRestMs?: number;
  /**
   * Read everything back, whatever was marked `transient` or `recomputed`, and render targets at once: for
   * testing that contents come back exactly without the application drawing again.
   */
  readonly readBackAll?: boolean;
  /** false: no warning when a resource is read back again and again. */
  readonly warn?: boolean;
  /** How much the log may hold before its oldest part is dropped (bytes, default 64 MiB). */
  readonly logLimitBytes?: number;
  /** How often a device is asked for after a loss before the device counts as lost for good (default 5). */
  readonly attempts?: number;
}

/** What a restore reports. */
export interface RestoreInfo {
  /** The reason the device before was lost. */
  readonly reason: string;
  /** Buffers and textures whose GPU-written contents could not be brought back (their commands had left the log before a checkpoint). */
  readonly lost: readonly object[];
  /** Command buffers encoded and submitted again. */
  readonly resubmitted: number;
  /** Milliseconds from the loss to the restored device. */
  readonly ms: number;
}

type Op = [name: string, args: any[]] | [name: string, args: any[], pass: Op[]];

const MAP_READ = 0x0001, MAP_WRITE = 0x0002, COPY_SRC = 0x0004, COPY_DST = 0x0008, STORAGE = 0x0080;
const TEX_COPY_SRC = 0x01, TEX_COPY_DST = 0x02, TEX_STORAGE = 0x08;

// ── handles ─────────────────────────────────────────────────────────────

abstract class Handle<T> {
  _real: T | null = null;
  _epoch = -1;
  label = "";
  constructor(readonly _m: Durable) {}
  protected abstract _make(real: GPUDevice): T;
  /** The GPU object on the current device. */
  _r(): T {
    if (this._epoch === this._m.epoch && this._real !== null) return this._real;
    const device = this._m.real;
    if (device === null) throw new Error("durable: no device");
    const made = this._make(device);
    this._real = made;
    this._epoch = this._m.epoch;
    return made;
  }
  protected _set(real: T): void { this._real = real; this._epoch = this._m.epoch; }
}

/** Handles replaced by their GPU objects, through arrays and plain objects. */
function resolve(x: any): any {
  if (x === null || typeof x !== "object") return x;
  if (x instanceof Handle) return x._r();
  if (Array.isArray(x)) { const out = new Array(x.length); for (let i = 0; i < x.length; i++) out[i] = resolve(x[i]); return out; }
  const proto = Object.getPrototypeOf(x);
  if (proto === Object.prototype || proto === null) { const out: any = {}; for (const key in x) out[key] = resolve(x[key]); return out; }
  return x;
}

/** A copy to keep: arrays and plain objects copied, handles and everything else as they are. */
function keep(x: any): any {
  if (x === null || typeof x !== "object") return x;
  if (x instanceof Handle) return x;
  if (Array.isArray(x)) { const out = new Array(x.length); for (let i = 0; i < x.length; i++) out[i] = keep(x[i]); return out; }
  const proto = Object.getPrototypeOf(x);
  if (proto === Object.prototype || proto === null) { const out: any = {}; for (const key in x) out[key] = keep(x[key]); return out; }
  return x;
}

function bytesOf(data: BufferSource | SharedArrayBuffer, offset: number | undefined, size: number | undefined): Uint8Array {
  if (ArrayBuffer.isView(data)) {
    const element = (data as any).BYTES_PER_ELEMENT ?? 1;
    const start = (offset ?? 0) * element;
    const length = size === undefined ? data.byteLength - start : size * element;
    return new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset + start, length);
  }
  const start = offset ?? 0;
  return new Uint8Array(data as ArrayBuffer, start, size === undefined ? (data as ArrayBuffer).byteLength - start : size);
}

class BufferH extends Handle<GPUBuffer> {
  readonly id: number;
  readonly key: string;
  readonly size: number;
  readonly usage: number;
  readonly _realUsage: number;
  _destroyed = false;
  /** Destroyed, but commands that are not confirmed yet used it: it is brought back with them. */
  _zombie = false;
  _stored = false;
  /** Contents not on the GPU yet (mapped while there was no device). */
  _init: Uint8Array | null = null;
  _mapped: { mode: "creation" | "write" | "read"; plain: boolean; epoch: number; ranges: { offset: number; data: ArrayBuffer }[] } | null = null;
  /** Commands that wrote it left the log before a checkpoint read it. */
  _stale = false;
  _snapshotable: boolean;
  _transient: boolean;
  _recomputed = false;
  _reads = 0;
  _readsFrom = 0;
  readonly _keys: string[];

  constructor(m: Durable, desc: GPUBufferDescriptor) {
    super(m);
    this.id = m.nextId++;
    this.key = `b${this.id}`;
    this._keys = [this.key];
    this.size = desc.size;
    this.usage = desc.usage;
    this.label = desc.label ?? "";
    const mappable = (desc.usage & (MAP_READ | MAP_WRITE)) !== 0;
    this._realUsage = mappable ? desc.usage : desc.usage | COPY_SRC | COPY_DST;
    // a buffer mapped for reading is where copies land to be read: it is filled again each time
    this._transient = (desc.usage & MAP_READ) !== 0;
    this._snapshotable = (this._realUsage & COPY_SRC) !== 0 && this.size >= 4;
    m.register(this);
    if (desc.mappedAtCreation === true) {
      const device = m.real;
      if (device !== null) {
        this._set(device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label, mappedAtCreation: true }));
        this._mapped = { mode: "creation", plain: false, epoch: m.epoch, ranges: [] };
      } else {
        this._mapped = { mode: "creation", plain: true, epoch: m.epoch, ranges: [] };
      }
    } else if (m.real !== null) {
      this._set(m.real.createBuffer({ size: this.size, usage: this._realUsage, label: this.label }));
    }
  }

  protected _make(device: GPUDevice): GPUBuffer {
    if (this._destroyed && !this._zombie) { const dead = device.createBuffer({ size: this.size, usage: this._realUsage }); dead.destroy(); return dead; }
    const init = this._init;
    if (init !== null && this.size % 4 === 0) {
      this._init = null;
      const real = device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label, mappedAtCreation: true });
      new Uint8Array(real.getMappedRange()).set(init);
      real.unmap();
      return real;
    }
    return device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label });
  }

  /** A GPU buffer with these contents, as the buffer on the current device. */
  _fill(device: GPUDevice, data: Uint8Array | undefined): void {
    if (this._destroyed && !this._zombie) return;
    this._init = null;
    let real: GPUBuffer;
    if (data === undefined) real = device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label });
    else if (this.size % 4 === 0) {
      real = device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label, mappedAtCreation: true });
      new Uint8Array(real.getMappedRange()).set(data.subarray(0, this.size));
      real.unmap();
    } else {
      real = device.createBuffer({ size: this.size, usage: this._realUsage, label: this.label });
      const whole = this.size - (this.size % 4);
      if (whole > 0 && (this._realUsage & COPY_DST) !== 0) device.queue.writeBuffer(real, 0, data as any, 0, whole);
    }
    this._set(real);
  }

  get mapState(): GPUBufferMapState { return this._mapped !== null ? "mapped" : "unmapped"; }

  async mapAsync(mode: number, offset?: number, size?: number): Promise<void> {
    const m = this._m;
    if (!m.live) await m.whenLive();
    const epoch = m.epoch;
    await this._r().mapAsync(mode, offset, size);
    this._mapped = { mode: (mode & MAP_WRITE) !== 0 ? "write" : "read", plain: false, epoch, ranges: [] };
  }

  getMappedRange(offset?: number, size?: number): ArrayBuffer {
    const mapped = this._mapped;
    if (mapped === null) throw new DOMException("buffer is not mapped", "OperationError");
    const start = offset ?? 0;
    const data = mapped.plain ? new ArrayBuffer(size ?? this.size - start) : this._real!.getMappedRange(offset, size);
    if (mapped.mode !== "read") mapped.ranges.push({ offset: start, data });
    return data;
  }

  unmap(): void {
    const mapped = this._mapped;
    if (mapped === null) return;
    this._mapped = null;
    const m = this._m;
    const onDevice = !mapped.plain && mapped.epoch === m.epoch && m.real !== null;
    if (mapped.mode !== "read") {
      // a buffer the queue can write is written through the log, like any write
      const viaQueue = (this._realUsage & COPY_DST) !== 0;
      for (const range of mapped.ranges) {
        if (range.data.byteLength === 0) continue;   // taken away with its device
        const bytes = new Uint8Array(range.data);
        if (viaQueue) {
          if (!onDevice && m.real !== null) m.real.queue.writeBuffer(this._r(), range.offset, bytes);
          m.logWrite(this, range.offset, bytes);
        } else { m.store.write(this.key, this.size, range.offset, bytes); this._stored = true; }
      }
      if (!onDevice && !viaQueue) {
        if (this._real === null && !this._destroyed) {
          // made while there was no device: these ranges are all it holds
          const init = this._init ?? new Uint8Array(this.size);
          for (const range of mapped.ranges) if (range.data.byteLength > 0) init.set(new Uint8Array(range.data), range.offset);
          this._init = init;
        } else m.reload.add(this);
      }
    }
    if (onDevice) this._real!.unmap();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._mapped = null;
    if (this._real !== null) { try { this._real.destroy(); } catch { /* its device is gone */ } }
    this._m.retire(this);
  }
}

class TextureH extends Handle<GPUTexture> {
  readonly id: number;
  readonly _desc: GPUTextureDescriptor;
  readonly width: number;
  readonly height: number;
  readonly depthOrArrayLayers: number;
  readonly mipLevelCount: number;
  readonly sampleCount: number;
  readonly dimension: GPUTextureDimension;
  readonly format: GPUTextureFormat;
  readonly usage: number;
  readonly _realUsage: number;
  _destroyed = false;
  _zombie = false;
  /** The level images in the store: key → [level, aspect]. */
  readonly _storedLevels = new Map<string, [number, Aspect]>();
  readonly _keys: string[] = [];
  _stale = false;
  /** When the GPU last wrote it, and the time before. */
  _wroteAt = 0;
  _wrotePrev = -Infinity;
  _wroteBy = 0;
  /** How much longer than `targetRestMs` it must rest before it is read: grows each time it was read and then drawn again. */
  _restFactor = 1;
  _readAtRest = false;
  _transient = false;
  _recomputed = false;
  _reads = 0;
  _readsFrom = 0;
  _snapshotable: boolean;

  constructor(m: Durable, desc: GPUTextureDescriptor, canvas = false) {
    super(m);
    this.id = m.nextId++;
    const size: any = desc.size;
    const [w, h, d] = Array.isArray(size) || typeof size[Symbol.iterator] === "function" ? [...size] : [size.width, size.height, size.depthOrArrayLayers];
    this.width = w; this.height = h ?? 1; this.depthOrArrayLayers = d ?? 1;
    this.mipLevelCount = desc.mipLevelCount ?? 1;
    this.sampleCount = desc.sampleCount ?? 1;
    this.dimension = desc.dimension ?? "2d";
    this.format = desc.format;
    this.usage = desc.usage;
    this.label = desc.label ?? "";
    this._realUsage = this.sampleCount === 1 && !canvas ? desc.usage | TEX_COPY_SRC | TEX_COPY_DST : desc.usage;
    this._desc = { ...keep(desc), usage: this._realUsage };
    this._snapshotable = !canvas && this.sampleCount === 1 && aspectsOf(this.format).every((aspect) => canReadBack(this.format, aspect) && canWrite(this.format, aspect));
    if (canvas) { this._transient = true; return; }
    m.register(this);
    if (m.real !== null) this._set(m.real.createTexture(this._desc));
  }

  protected _make(device: GPUDevice): GPUTexture {
    const real = device.createTexture(this._desc);
    if (this._destroyed && !this._zombie) real.destroy();
    return real;
  }

  _key(level: number, aspect: Aspect): string {
    const key = `t${this.id}_${level}_${aspect === "stencil-only" ? "s" : aspect === "depth-only" ? "d" : "c"}`;
    if (!this._storedLevels.has(key)) { this._storedLevels.set(key, [level, aspect]); this._keys.push(key); }
    return key;
  }

  /** The level's size in blocks of `aspect`, its layers, and the byte size of its image. */
  _level(level: number, aspect: Aspect): { wb: number; hb: number; d: number; bytes: number; size: number; bw: number; bh: number } | undefined {
    const info = blockInfo(this.format, aspect);
    if (info === undefined) return undefined;
    const [w, h, d] = levelSize(this.width, this.height, this.depthOrArrayLayers, this.dimension, level);
    const wb = Math.ceil(w / info.width), hb = Math.ceil(h / info.height);
    return { wb, hb, d, bytes: info.bytes, size: wb * hb * d * info.bytes, bw: info.width, bh: info.height };
  }

  createView(desc?: GPUTextureViewDescriptor): TextureViewH { return new TextureViewH(this._m, this, desc); }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    if (this._real !== null) { try { this._real.destroy(); } catch { /* its device is gone */ } }
    this._m.retire(this);
  }
}

/** The texture a canvas hands out for a frame. On another device it is the canvas's texture of that moment. */
class CanvasTextureH extends TextureH {
  constructor(m: Durable, readonly _context: GPUCanvasContext, config: GPUCanvasConfiguration, real: GPUTexture | null) {
    const canvas = _context.canvas as { width: number; height: number };
    super(m, { size: [canvas.width, canvas.height, 1], format: config.format, usage: config.usage ?? 0x10, ...(config.viewFormats !== undefined ? { viewFormats: config.viewFormats } : {}) }, true);
    if (real !== null) this._set(real);
  }
  protected override _make(): GPUTexture { return canvasGetCurrentTexture!.call(this._context); }
  override destroy(): void { /* the canvas owns it */ }
}

class TextureViewH extends Handle<GPUTextureView> {
  readonly _desc: GPUTextureViewDescriptor | undefined;
  constructor(m: Durable, readonly _texture: TextureH, desc: GPUTextureViewDescriptor | undefined) {
    super(m);
    this._desc = desc === undefined ? undefined : keep(desc);
    this.label = desc?.label ?? "";
    if (m.real !== null && _texture._real !== null && _texture._epoch === m.epoch) this._set(_texture._real.createView(this._desc));
  }
  protected _make(): GPUTextureView { return this._texture._r().createView(this._desc); }
  get _baseLevel(): number { return this._desc?.baseMipLevel ?? 0; }
}

class Simple<T> extends Handle<T> {
  constructor(m: Durable, private readonly _create: (device: GPUDevice) => T, label: string | undefined, now = true) {
    super(m);
    this.label = label ?? "";
    if (now && m.real !== null) this._set(_create(m.real));
  }
  protected _make(device: GPUDevice): T { return this._create(device); }
}

class SamplerH extends Simple<GPUSampler> {}
class PipelineLayoutH extends Simple<GPUPipelineLayout> {}
class ExternalTextureH extends Simple<GPUExternalTexture> {}

class BindGroupLayoutH extends Simple<GPUBindGroupLayout> {
  /** Bindings a shader may write through; null where that is not known. */
  _writable: Set<number> | null = null;
}

class ShaderModuleH extends Simple<GPUShaderModule> {
  _code = "";
  async getCompilationInfo(): Promise<GPUCompilationInfo> {
    if (!this._m.live) await this._m.whenLive();
    return this._r().getCompilationInfo();
  }
}

// `@group(g) @binding(b) var<storage, read_write> …` and write-access storage textures, per group.
const WRITABLE = /((?:@\w+\s*\([^)]*\)\s*)+)var\s*(?:<\s*storage\s*,\s*read_write\s*>\s*\w+|\w+\s*:\s*texture_storage_\w+\s*<[^>]*,\s*(?:write|read_write)\s*>)/g;
function writableBindings(code: string, into: Map<number, Set<number>>): boolean {
  let exact = true;
  for (const match of code.matchAll(WRITABLE)) {
    const group = /@group\s*\(\s*(\d+)\s*\)/.exec(match[1]!);
    const binding = /@binding\s*\(\s*(\d+)\s*\)/.exec(match[1]!);
    if (group === null || binding === null) { exact = false; continue; }
    let set = into.get(Number(group[1]));
    if (set === undefined) { set = new Set(); into.set(Number(group[1]), set); }
    set.add(Number(binding[1]));
  }
  return exact;
}

class PipelineH<T extends GPURenderPipeline | GPUComputePipeline> extends Simple<T> {
  _modules: ShaderModuleH[] = [];
  private _writes: Map<number, Set<number>> | null | undefined;
  getBindGroupLayout(index: number): BindGroupLayoutH {
    const layout = new BindGroupLayoutH(this._m, () => (this._r() as GPURenderPipeline).getBindGroupLayout(index), undefined);
    if (this._writes === undefined) {
      const found = new Map<number, Set<number>>();
      let exact = true;
      for (const module of this._modules) exact = writableBindings(module._code, found) && exact;
      this._writes = exact ? found : null;
    }
    layout._writable = this._writes === null ? null : this._writes.get(index) ?? new Set();
    return layout;
  }
}

class BindGroupH extends Simple<GPUBindGroup> {
  /** Buffers and texture views a pass with this group may write. */
  _writes: (BufferH | TextureViewH | TextureH)[] = [];
}

class QuerySetH extends Simple<GPUQuerySet> {
  type: GPUQueryType = "occlusion";
  count = 0;
  destroy(): void { if (this._real !== null) { try { this._real.destroy(); } catch { /* gone */ } } }
}

function runOps(target: any, ops: Op[]): void {
  for (const op of ops) {
    const args = op[1];
    if (op.length === 3) runOps(target[op[0]](...resolveArgs(args)), op[2]);
    else target[op[0]](...resolveArgs(args));
  }
}
function resolveArgs(args: any[]): any[] {
  const out = new Array(args.length);
  for (let i = 0; i < args.length; i++) out[i] = resolve(args[i]);
  return out;
}
function keepArgs(args: any[]): any[] {
  for (let i = 0; i < args.length; i++) { const a = args[i]; if (a !== null && typeof a === "object") args[i] = keep(a); }
  return args;
}

class RenderBundleH extends Handle<GPURenderBundle> {
  constructor(m: Durable, private readonly _encoderDesc: any, private readonly _ops: Op[], private readonly _desc: any, readonly _groups: Set<BindGroupH>) { super(m); this.label = _desc?.label ?? ""; }
  protected _make(device: GPUDevice): GPURenderBundle {
    const encoder = device.createRenderBundleEncoder(resolve(this._encoderDesc));
    runOps(encoder, this._ops);
    return encoder.finish(this._desc);
  }
}

/** What an encoder's commands may write, gathered while they are encoded. */
class Writes {
  readonly groups = new Set<BindGroupH>();
  readonly targets: (BufferH | TextureH | TextureViewH)[] = [];
  group(g: BindGroupH | null | undefined): void { if (g != null && g._writes.length > 0) this.groups.add(g); }
  target(t: any): void { if (t instanceof BufferH || t instanceof TextureH || t instanceof TextureViewH) this.targets.push(t); }
}

/** Common to encoders and passes: every command is kept, and done on the GPU encoder while that is of the current device. */
abstract class Recorder {
  abstract readonly _m: Durable;
  abstract readonly _ops: Op[];
  abstract readonly _writes: Writes;
  abstract _live(): any;
  label = "";
  _do(name: string, args: any[]): void {
    this._ops.push([name, keepArgs(args)]);
    const real = this._live();
    if (real !== null) real[name](...resolveArgs(args));
  }
  setBindGroup(index: number, group: BindGroupH | null, offsets?: any, start?: number, length?: number): void {
    this._writes.group(group);
    if (offsets !== undefined && start !== undefined) {
      const real = this._live();
      if (real !== null) real.setBindGroup(index, group === null ? null : group._r(), offsets, start, length);
      this._ops.push(["setBindGroup", [index, group, offsets.slice(start, start + length!), 0, length]]);
      return;
    }
    this._do("setBindGroup", offsets === undefined ? [index, group] : [index, group, offsets]);
  }
}
function forward(proto: any, names: readonly string[]): void {
  for (const name of names) proto[name] = function (this: Recorder, ...args: any[]) { this._do(name, args); };
}
const DEBUG = ["pushDebugGroup", "popDebugGroup", "insertDebugMarker"] as const;
const DRAW = ["setPipeline", "setIndexBuffer", "setVertexBuffer", "draw", "drawIndexed", "drawIndirect", "drawIndexedIndirect", "multiDrawIndirect", "multiDrawIndexedIndirect"] as const;

class PassH extends Recorder {
  constructor(readonly _m: Durable, readonly _encoder: CommandEncoderH, readonly _ops: Op[], readonly _real: any) { super(); }
  get _writes(): Writes { return this._encoder._writes; }
  _live(): any { return this._real !== null && this._encoder._epoch === this._m.epoch ? this._real : null; }
  executeBundles(bundles: Iterable<RenderBundleH>): void {
    const list = [...bundles];
    for (const bundle of list) for (const group of bundle._groups) this._writes.group(group);
    this._do("executeBundles", [list]);
  }
}
forward(PassH.prototype, [...DEBUG, ...DRAW, "setViewport", "setScissorRect", "setBlendConstant", "setStencilReference", "beginOcclusionQuery", "endOcclusionQuery", "dispatchWorkgroups", "dispatchWorkgroupsIndirect", "end"]);

class RenderBundleEncoderH extends Recorder {
  readonly _ops: Op[] = [];
  readonly _writes = new Writes();
  constructor(readonly _m: Durable, private readonly _desc: any) { super(); this.label = _desc?.label ?? ""; }
  _live(): any { return null; }
  finish(desc?: GPURenderBundleDescriptor): RenderBundleH { return new RenderBundleH(this._m, this._desc, this._ops, desc, this._writes.groups); }
}
forward(RenderBundleEncoderH.prototype, [...DEBUG, ...DRAW]);

class CommandBufferH {
  label = "";
  constructor(readonly _desc: any, readonly _ops: Op[], readonly _writes: Writes, public _real: GPUCommandBuffer | null, readonly _epoch: number) {}
}

class CommandEncoderH extends Recorder {
  readonly _ops: Op[] = [];
  readonly _writes = new Writes();
  readonly _real: GPUCommandEncoder | null;
  readonly _epoch: number;
  private readonly _desc: any;
  constructor(readonly _m: Durable, desc: GPUCommandEncoderDescriptor | undefined) {
    super();
    this._desc = desc === undefined ? undefined : keep(desc);
    this.label = desc?.label ?? "";
    this._epoch = _m.epoch;
    this._real = _m.real === null ? null : _m.real.createCommandEncoder(desc);
  }
  _live(): any { return this._real !== null && this._epoch === this._m.epoch ? this._real : null; }
  private _pass(name: string, desc: any): PassH {
    const ops: Op[] = [];
    const kept = desc === undefined ? [] : [keep(desc)];
    this._ops.push([name, kept, ops]);
    const real = this._live();
    return new PassH(this._m, this, ops, real === null ? null : real[name](...resolveArgs(kept)));
  }
  beginRenderPass(desc: GPURenderPassDescriptor): PassH {
    for (const attachment of desc.colorAttachments) {
      if (attachment == null) continue;
      this._writes.target(attachment.view);
      this._writes.target(attachment.resolveTarget);
    }
    this._writes.target(desc.depthStencilAttachment?.view);
    return this._pass("beginRenderPass", desc);
  }
  beginComputePass(desc?: GPUComputePassDescriptor): PassH { return this._pass("beginComputePass", desc); }
  copyBufferToBuffer(...args: any[]): void { this._writes.target(args[1] instanceof BufferH ? args[1] : args[2]); this._do("copyBufferToBuffer", args); }
  copyBufferToTexture(source: any, destination: any, size: any): void { this._writes.targets.push(new LevelOf(destination.texture, destination.mipLevel ?? 0, boxOf(destination, size)) as any); this._do("copyBufferToTexture", [source, destination, size]); }
  copyTextureToBuffer(source: any, destination: any, size: any): void { this._writes.target(destination.buffer); this._do("copyTextureToBuffer", [source, destination, size]); }
  copyTextureToTexture(source: any, destination: any, size: any): void { this._writes.targets.push(new LevelOf(destination.texture, destination.mipLevel ?? 0, boxOf(destination, size)) as any); this._do("copyTextureToTexture", [source, destination, size]); }
  clearBuffer(buffer: BufferH, offset?: number, size?: number): void { this._writes.target(buffer); this._do("clearBuffer", size === undefined ? (offset === undefined ? [buffer] : [buffer, offset]) : [buffer, offset, size]); }
  resolveQuerySet(set: any, first: number, count: number, destination: BufferH, offset: number): void { this._writes.target(destination); this._do("resolveQuerySet", [set, first, count, destination, offset]); }
  finish(desc?: GPUCommandBufferDescriptor): CommandBufferH {
    const real = this._live();
    const buffer = new CommandBufferH(this._desc, this._ops, this._writes, real === null ? null : real.finish(desc), this._epoch);
    buffer.label = desc?.label ?? "";
    return buffer;
  }
}
forward(CommandEncoderH.prototype, DEBUG);

/** A level of a texture, as something a command writes. */
class LevelOf { constructor(readonly texture: TextureH, readonly level: number, readonly box: Box | null = null) {} }

// ── the canvas ──────────────────────────────────────────────────────────

interface CanvasState { m: Durable; config: GPUCanvasConfiguration; device: DurableDevice; lastReal: GPUTexture | null; lastHandle: CanvasTextureH | null }
const canvasStates = new WeakMap<GPUCanvasContext, CanvasState>();
let canvasConfigure: ((this: GPUCanvasContext, config: GPUCanvasConfiguration) => void) | null = null;
let canvasGetCurrentTexture: ((this: GPUCanvasContext) => GPUTexture) | null = null;

/** A canvas configured with a durable device is configured with the device underneath, and again with each next one. */
function patchCanvas(): void {
  if (canvasConfigure !== null || typeof GPUCanvasContext === "undefined") return;
  const proto = GPUCanvasContext.prototype as any;
  const configure = proto.configure, unconfigure = proto.unconfigure, getCurrentTexture = proto.getCurrentTexture, getConfiguration = proto.getConfiguration;
  canvasConfigure = configure;
  canvasGetCurrentTexture = getCurrentTexture;
  proto.configure = function (this: GPUCanvasContext, config: GPUCanvasConfiguration): void {
    const device = config.device as unknown;
    if (!(device instanceof DurableDevice)) { canvasStates.delete(this); configure.call(this, config); return; }
    const m = device._m;
    const state: CanvasState = { m, config: { ...config }, device, lastReal: null, lastHandle: null };
    canvasStates.set(this, state);
    m.addCanvas(this);
    if (m.real !== null) configure.call(this, { ...config, device: m.real });
  };
  proto.unconfigure = function (this: GPUCanvasContext): void { canvasStates.delete(this); unconfigure.call(this); };
  proto.getCurrentTexture = function (this: GPUCanvasContext): GPUTexture {
    const state = canvasStates.get(this);
    if (state === undefined) return getCurrentTexture.call(this);
    const m = state.m;
    if (m.real === null) return new CanvasTextureH(m, this, state.config, null) as unknown as GPUTexture;
    const real = getCurrentTexture.call(this) as GPUTexture;
    if (state.lastReal !== real || state.lastHandle === null) { state.lastReal = real; state.lastHandle = new CanvasTextureH(m, this, state.config, real); }
    return state.lastHandle as unknown as GPUTexture;
  };
  if (typeof getConfiguration === "function") {
    proto.getConfiguration = function (this: GPUCanvasContext): GPUCanvasConfiguration | null {
      const state = canvasStates.get(this);
      return state === undefined ? getConfiguration.call(this) : state.config;
    };
  }
}

// ── the queue ───────────────────────────────────────────────────────────

class QueueH {
  label = "";
  constructor(private readonly _m: Durable) {}

  submit(buffers: Iterable<CommandBufferH>): void { this._m.submit([...buffers]); }

  writeBuffer(buffer: BufferH, offset: number, data: BufferSource | SharedArrayBuffer, dataOffset?: number, size?: number): void {
    const m = this._m;
    if (m.real !== null) m.real.queue.writeBuffer(buffer._r(), offset, data as BufferSource, dataOffset, size);
    m.logWrite(buffer, offset, bytesOf(data, dataOffset, size));
  }

  writeTexture(destination: GPUTexelCopyTextureInfo, data: BufferSource | SharedArrayBuffer, layout: GPUTexelCopyBufferLayout, size: GPUExtent3D): void {
    const m = this._m;
    const texture = destination.texture as unknown as TextureH;
    if (m.real !== null) m.real.queue.writeTexture(resolve(destination), data as BufferSource, layout, size);
    const level = destination.mipLevel ?? 0;
    const aspect = aspectOf(texture.format, destination.aspect);
    const info = texture._level(level, aspect);
    const s: any = size;
    const [w, h, d] = Array.isArray(s) || typeof s[Symbol.iterator] === "function" ? [s[0], s[1] ?? 1, s[2] ?? 1] : [s.width, s.height ?? 1, s.depthOrArrayLayers ?? 1];
    if (info === undefined || !(w > 0 && h > 0 && d > 0)) return;
    const wb = Math.ceil(w / info.bw), hb = Math.ceil(h / info.bh);
    const row = wb * info.bytes;
    const bytesPerRow = layout.bytesPerRow ?? row, rowsPerImage = layout.rowsPerImage ?? hb;
    const source = bytesOf(data, undefined, undefined);
    const base = layout.offset ?? 0;
    let packed: Uint8Array;
    if (bytesPerRow === row && rowsPerImage === hb) packed = source.subarray(base, base + row * hb * d);
    else {
      packed = new Uint8Array(row * hb * d);
      let at = 0;
      for (let z = 0; z < d; z++) for (let y = 0; y < hb; y++) {
        const from = base + (z * rowsPerImage + y) * bytesPerRow;
        packed.set(source.subarray(from, from + row), at);
        at += row;
      }
    }
    const o: any = destination.origin ?? [0, 0, 0];
    const [ox, oy, oz] = Array.isArray(o) || typeof o[Symbol.iterator] === "function" ? [o[0] ?? 0, o[1] ?? 0, o[2] ?? 0] : [o.x ?? 0, o.y ?? 0, o.z ?? 0];
    const region: Region = { x: Math.floor(ox / info.bw), y: Math.floor(oy / info.bh), z: oz, width: wb, height: hb, depth: d, levelWidth: info.wb, levelHeight: info.hb, blockBytes: info.bytes };
    m.logTextureWrite(texture, level, aspect, info.size, region, packed, keep(destination), [wb * info.bw, hb * info.bh, d], { bytesPerRow: row, rowsPerImage: hb });
  }

  copyExternalImageToTexture(source: GPUCopyExternalImageSourceInfo, destination: GPUCopyExternalImageDestInfo, size: GPUExtent3D): void {
    const texture = destination.texture as unknown as TextureH;
    const kept = keep(destination), keptSource = { ...source }, keptSize = keep(size);
    // The image itself is kept until a checkpoint has read the texture back. One that changes meanwhile
    // (a canvas, a video) would be copied as it then is.
    this._m.gpu((device) => { if (!texture._destroyed || texture._zombie) device.queue.copyExternalImageToTexture(keptSource, resolve(kept), keptSize); }, 256,
      () => [[texture, destination.mipLevel ?? 0]]);
  }

  async onSubmittedWorkDone(): Promise<void> {
    const m = this._m;
    if (!m.live) await m.whenLive();
    return m.real!.queue.onSubmittedWorkDone();
  }
}

// ── the device ──────────────────────────────────────────────────────────

/** A GPUDevice that survives its loss. Use it as a GPUDevice; `durableOf` gives what is behind it. */
export class DurableDevice extends EventTarget {
  readonly queue: QueueH;
  label = "";
  readonly lost: Promise<GPUDeviceLostInfo>;
  private _onuncaptured: ((event: Event) => void) | null = null;
  private readonly _scopes: number[] = [];

  /** @internal */
  constructor(readonly _m: Durable) {
    super();
    Object.defineProperty(this, Symbol.for("@aardworx/wombat.rendering/durable"), { value: _m });
    this.queue = new QueueH(_m);
    this.lost = _m.gone;
  }

  get features(): GPUSupportedFeatures { return this._m.last.features; }
  get limits(): GPUSupportedLimits { return this._m.last.limits; }
  get adapterInfo(): GPUAdapterInfo { return (this._m.last as any).adapterInfo; }
  get onuncapturederror(): ((event: Event) => void) | null { return this._onuncaptured; }
  set onuncapturederror(handler: ((event: Event) => void) | null) {
    if (this._onuncaptured !== null) this.removeEventListener("uncapturederror", this._onuncaptured);
    this._onuncaptured = handler;
    if (handler !== null) this.addEventListener("uncapturederror", handler);
  }

  destroy(): void { this._m.destroy(); }

  createBuffer(desc: GPUBufferDescriptor): BufferH { return new BufferH(this._m, desc); }
  createTexture(desc: GPUTextureDescriptor): TextureH { return new TextureH(this._m, desc); }
  createSampler(desc?: GPUSamplerDescriptor): SamplerH {
    const kept = desc === undefined ? undefined : { ...desc };
    return new SamplerH(this._m, (device) => device.createSampler(kept), desc?.label);
  }
  importExternalTexture(desc: GPUExternalTextureDescriptor): ExternalTextureH {
    const kept = { ...desc };
    return new ExternalTextureH(this._m, (device) => device.importExternalTexture(kept), desc.label);
  }
  createBindGroupLayout(desc: GPUBindGroupLayoutDescriptor): BindGroupLayoutH {
    const kept = keep(desc);
    const layout = new BindGroupLayoutH(this._m, (device) => device.createBindGroupLayout(kept), desc.label);
    const writable = new Set<number>();
    for (const entry of kept.entries as GPUBindGroupLayoutEntry[]) {
      if (entry.buffer?.type === "storage") writable.add(entry.binding);
      if (entry.storageTexture !== undefined && entry.storageTexture.access !== "read-only") writable.add(entry.binding);
    }
    layout._writable = writable;
    return layout;
  }
  createPipelineLayout(desc: GPUPipelineLayoutDescriptor): PipelineLayoutH {
    const kept = keep(desc);
    return new PipelineLayoutH(this._m, (device) => device.createPipelineLayout(resolve(kept)), desc.label);
  }
  createBindGroup(desc: GPUBindGroupDescriptor): BindGroupH {
    const kept = keep(desc);
    const group = new BindGroupH(this._m, (device) => device.createBindGroup(resolve(kept)), desc.label);
    const writable = (kept.layout as BindGroupLayoutH)._writable;
    for (const entry of kept.entries as any[]) {
      const resource = entry.resource;
      const buffer = resource instanceof BufferH ? resource : resource?.buffer instanceof BufferH ? resource.buffer as BufferH : null;
      if (buffer !== null) {
        if (writable === null ? (buffer.usage & STORAGE) !== 0 : writable.has(entry.binding)) group._writes.push(buffer);
      } else if (resource instanceof TextureViewH || resource instanceof TextureH) {
        const texture = resource instanceof TextureH ? resource : resource._texture;
        if (writable === null ? (texture.usage & TEX_STORAGE) !== 0 : writable.has(entry.binding)) group._writes.push(resource);
      }
    }
    return group;
  }
  createShaderModule(desc: GPUShaderModuleDescriptor): ShaderModuleH {
    const kept = { ...desc };
    const module = new ShaderModuleH(this._m, (device) => device.createShaderModule(kept), desc.label);
    module._code = desc.code;
    return module;
  }
  private _pipeline<T extends GPURenderPipeline | GPUComputePipeline>(desc: any, create: (device: GPUDevice, d: any) => T, now: boolean): PipelineH<T> {
    const kept = keep(desc);
    const pipeline = new PipelineH<T>(this._m, (device) => create(device, resolve(kept)), desc.label, now);
    for (const stage of [kept.vertex, kept.fragment, kept.compute]) if (stage?.module instanceof ShaderModuleH) pipeline._modules.push(stage.module);
    return pipeline;
  }
  createRenderPipeline(desc: GPURenderPipelineDescriptor): PipelineH<GPURenderPipeline> {
    return this._pipeline(desc, (device, d) => device.createRenderPipeline(d), true);
  }
  createComputePipeline(desc: GPUComputePipelineDescriptor): PipelineH<GPUComputePipeline> {
    return this._pipeline(desc, (device, d) => device.createComputePipeline(d), true);
  }
  private async _pipelineAsync<T extends GPURenderPipeline | GPUComputePipeline>(desc: any, sync: (device: GPUDevice, d: any) => T, create: (device: GPUDevice, d: any) => Promise<T>): Promise<PipelineH<T>> {
    const m = this._m;
    const pipeline = this._pipeline(desc, sync, false);
    const device = m.real;
    if (device === null) return pipeline;
    const epoch = m.epoch;
    const real = await create(device, resolve(keep(desc)));
    if (m.epoch === epoch) { pipeline._real = real; pipeline._epoch = epoch; }
    return pipeline;
  }
  createRenderPipelineAsync(desc: GPURenderPipelineDescriptor): Promise<PipelineH<GPURenderPipeline>> {
    return this._pipelineAsync(desc, (device, d) => device.createRenderPipeline(d), (device, d) => device.createRenderPipelineAsync(d));
  }
  createComputePipelineAsync(desc: GPUComputePipelineDescriptor): Promise<PipelineH<GPUComputePipeline>> {
    return this._pipelineAsync(desc, (device, d) => device.createComputePipeline(d), (device, d) => device.createComputePipelineAsync(d));
  }
  createCommandEncoder(desc?: GPUCommandEncoderDescriptor): CommandEncoderH { return new CommandEncoderH(this._m, desc); }
  createRenderBundleEncoder(desc: GPURenderBundleEncoderDescriptor): RenderBundleEncoderH { return new RenderBundleEncoderH(this._m, keep(desc)); }
  createQuerySet(desc: GPUQuerySetDescriptor): QuerySetH {
    const kept = { ...desc };
    const set = new QuerySetH(this._m, (device) => device.createQuerySet(kept), desc.label);
    set.type = desc.type; set.count = desc.count;
    return set;
  }
  // An error scope belongs to the device it was pushed on. One pushed on a device that is gone by the time it is
  // popped (or pushed while there was none) has nothing to report.
  pushErrorScope(filter: GPUErrorFilter): void {
    const real = this._m.real;
    if (real !== null) real.pushErrorScope(filter);
    this._scopes.push(real === null ? -1 : this._m.epoch);
  }
  popErrorScope(): Promise<GPUError | null> {
    const epoch = this._scopes.pop();
    if (epoch === undefined) return Promise.reject(new DOMException("no error scope", "OperationError"));
    const real = this._m.real;
    if (real === null || epoch !== this._m.epoch) return Promise.resolve(null);
    return real.popErrorScope().catch((error) => { if (this._m.real !== real) return null; throw error; });
  }
}

type Stored = BufferH | TextureH;
type Target = [resource: Stored, level: number, drawn?: boolean, shader?: boolean, box?: Box | null];
/** A box of a texture level in texels, [x0, y0, z0, x1, y1, z1): what a copy wrote. */
type Box = [number, number, number, number, number, number];
/** What of a texture the GPU wrote: by level, the box (null: all of the level). */
type Levels = Map<number, Box | null>;

function addLevel(levels: Levels, level: number, box: Box | null | undefined): void {
  const have = levels.get(level);
  if (box == null || have === null) { levels.set(level, null); return; }
  if (have === undefined) { levels.set(level, [...box]); return; }
  have[0] = Math.min(have[0], box[0]); have[1] = Math.min(have[1], box[1]); have[2] = Math.min(have[2], box[2]);
  have[3] = Math.max(have[3], box[3]); have[4] = Math.max(have[4], box[4]); have[5] = Math.max(have[5], box[5]);
}

function three(value: any, names: [string, string, string], missing: number): [number, number, number] {
  if (value == null) return [missing, missing, missing];
  if (Array.isArray(value) || typeof value[Symbol.iterator] === "function") { const v = [...value]; return [v[0] ?? missing, v[1] ?? missing, v[2] ?? missing]; }
  return [value[names[0]] ?? missing, value[names[1]] ?? missing, value[names[2]] ?? missing];
}
/** The box a copy to `destination` of `size` writes. */
function boxOf(destination: any, size: any): Box {
  const [x, y, z] = three(destination.origin, ["x", "y", "z"], 0);
  const [w, h, d] = three(size, ["width", "height", "depthOrArrayLayers"], 1);
  return [x, y, z, x + w, y + h, z + d];
}


/** One thing asked of the queue: a write (it has `toStore`) or work for the GPU (it has `targets`). */
interface Entry {
  readonly id: number;
  readonly bytes: number;
  /** A write: put it into the store. */
  readonly toStore: (() => void) | null;
  /** Do it on a device. */
  readonly replay: (real: GPUDevice) => void;
  /** GPU work: what it wrote, as far as that can be read back. */
  targets: Target[] | null;
}

/** What is behind a durable device: its state, and the calls that are not a GPUDevice's. */
export class Durable {
  /** The device underneath; null while there is none. */
  real: GPUDevice | null = null;
  /** The last device there was (for limits and features while there is none). */
  last!: GPUDevice;
  /** Counts the devices; a handle's GPU object belongs to one. */
  epoch = 0;
  /** True while calls reach a device as they are made. */
  live = false;
  nextId = 1;
  readonly store: ContentStore;
  readonly device: DurableDevice;
  readonly gone: Promise<GPUDeviceLostInfo>;
  /** Buffers whose mapped ranges were written while their device was gone. */
  readonly reload = new Set<BufferH>();
  /** Numbers of what happened, for tests and diagnostics. */
  readonly stats = { losses: 0, restores: 0, checkpoints: 0, readBack: 0, resubmitted: 0, dropped: 0, logDropped: 0, replayErrors: 0 };

  private readonly options: DurableOptions;
  private readonly registry = new Map<number, WeakRef<Stored>>();
  private readonly finalizer: FinalizationRegistry<{ id: number; keys: string[] }>;
  private readonly canvases = new Set<WeakRef<GPUCanvasContext>>();
  /** Everything asked of the queue since the last checkpoint, in order. */
  /** Bytes read back from the GPU so far, by the label of the buffer or texture: what checkpoints cost, and for what. */
  readonly readBackBy = new Map<string, number>();
  private log: Entry[] = [];
  private logBytes = 0;
  private seq = 0;
  /** What the GPU wrote since the last checkpoint: textures by level. */
  private readonly dirty = new Map<Stored, Levels | null>();
  /** Render targets that are being drawn to again and again: read once they rest (see `targetRestMs`). */
  private readonly resting = new Map<TextureH, Levels>();
  private checkpointing: Promise<void> | null = null;
  private checkpointTimer: ReturnType<typeof setTimeout> | null = null;
  private lastReadBack = 0;
  private canary: { source: GPUBuffer; staging: GPUBuffer } | null = null;
  private zombies: { resource: Stored; upTo: number }[] = [];
  private waiters: (() => void)[] = [];
  private resolveGone!: (info: GPUDeviceLostInfo) => void;
  private destroyed = false;
  private recovering: Promise<void> | null = null;
  private readonly restoredCallbacks = new Set<(info: RestoreInfo) => void>();
  private readonly lostCallbacks = new Set<(reason: string) => void>();

  /** @internal */
  constructor(options: DurableOptions) {
    this.options = options;
    this.store = options.store ?? (fileStoreAvailable() ? new FileStore() : new MemoryStore());
    this.gone = new Promise((resolve) => { this.resolveGone = resolve; });
    this.finalizer = new FinalizationRegistry((held) => {
      this.registry.delete(held.id);
      for (const key of held.keys) this.store.delete(key);
    });
    this.device = new DurableDevice(this);
    patchCanvas();
  }

  /** @internal */
  async acquire(): Promise<GPUDevice> {
    if (this.options.acquire !== undefined) return this.options.acquire();
    const adapter = await navigator.gpu.requestAdapter(this.options.adapterOptions);
    if (adapter === null) throw new Error("durable: no WebGPU adapter");
    const descriptor = this.options.deviceDescriptor;
    return adapter.requestDevice(typeof descriptor === "function" ? descriptor(adapter) : descriptor);
  }

  /** @internal */
  install(real: GPUDevice): void {
    this.real = real;
    this.last = real;
    this.epoch++;
    this.canary = {
      source: real.createBuffer({ size: 4, usage: COPY_SRC, label: "durable/canary" }),
      staging: real.createBuffer({ size: 4, usage: MAP_READ | COPY_DST, label: "durable/canary-read" }),
    };
    real.addEventListener("uncapturederror", (event) => {
      const forwarded = new Event("uncapturederror", { cancelable: true }) as any;
      forwarded.error = (event as GPUUncapturedErrorEvent).error;
      if (!this.device.dispatchEvent(forwarded)) event.preventDefault();
    });
    void real.lost.then((info) => this.onLost(real, info));
  }

  /** @internal */
  register(resource: Stored): void {
    this.registry.set(resource.id, new WeakRef(resource));
    this.finalizer.register(resource, { id: resource.id, keys: resource._keys }, resource);
  }
  private unregister(resource: Stored): void {
    this.registry.delete(resource.id);
    this.finalizer.unregister(resource);
    this.dirty.delete(resource);
    for (const key of resource._keys) this.store.delete(key);
  }
  /**
   * @internal A destroyed buffer or texture. While the log holds work that used it, that work may be done again
   * and needs it once more: it is kept until the log has moved past its destruction.
   */
  retire(resource: Stored): void {
    this.dirty.delete(resource);
    if (resource instanceof TextureH) this.resting.delete(resource);
    if (resource instanceof BufferH) this.reload.delete(resource);
    if (this.live && this.log.length === 0) { this.unregister(resource); return; }
    resource._zombie = true;
    this.zombies.push({ resource, upTo: this.seq });
  }
  private release(): void {
    if (this.zombies.length === 0) return;
    const head = this.log.length === 0 ? Infinity : this.log[0]!.id;
    const kept: typeof this.zombies = [];
    for (const zombie of this.zombies) {
      if (zombie.upTo >= head) { kept.push(zombie); continue; }
      const resource = zombie.resource;
      resource._zombie = false;
      if (resource._real !== null && resource._epoch === this.epoch) { try { resource._real.destroy(); } catch { /* gone */ } }
      this.unregister(resource);
    }
    this.zombies = kept;
  }
  /** @internal */
  addCanvas(context: GPUCanvasContext): void {
    for (const ref of this.canvases) if (ref.deref() === context) return;
    this.canvases.add(new WeakRef(context));
  }

  /** What the device holds on to now, for tests of leaks and for diagnostics. */
  usage(): { resources: number; logEntries: number; logBytes: number; zombies: number; unread: number; reload: number } {
    return { resources: this.registry.size, logEntries: this.log.length, logBytes: this.logBytes, zombies: this.zombies.length, unread: this.dirty.size + this.resting.size, reload: this.reload.size };
  }

  /** Resolves once calls reach a device again. */
  whenLive(): Promise<void> {
    if (this.live) return Promise.resolve();
    return new Promise((resolve) => this.waiters.push(resolve));
  }

  /** Called after each restore: draw again. */
  onRestored(callback: (info: RestoreInfo) => void): () => void {
    this.restoredCallbacks.add(callback);
    return () => this.restoredCallbacks.delete(callback);
  }
  /** Called when the device underneath is lost, before the next one is asked for. */
  onLost(callback: (reason: string) => void): () => void;
  /** @internal */
  onLost(real: GPUDevice, info: GPUDeviceLostInfo): void;
  onLost(a: any, info?: GPUDeviceLostInfo): any {
    if (typeof a === "function") { this.lostCallbacks.add(a); return () => this.lostCallbacks.delete(a); }
    if (this.destroyed) return;
    if (a !== this.real) return;   // a device already given up
    this.lose(info?.reason ?? "unknown", info?.message ?? "");
  }

  /** The resource is filled anew by every frame that uses it: what the GPU writes to it is never read back or reported. */
  transient(resource: object): void {
    const r = resource as Stored;
    if (!(r instanceof BufferH) && !(r instanceof TextureH)) return;
    if (this.options.readBackAll === true) return;
    r._transient = true;
    r._stale = false;
    this.dirty.delete(r);
    if (r instanceof TextureH) this.resting.delete(r);
  }

  /**
   * What shaders write to the resource (a compute pass's storage binding, a render pass's attachment) is written
   * again by every frame that uses it: that is never read back. What the CPU writes and what copies put there is
   * kept as for any resource.
   */
  recomputed(resource: object): void {
    const r = resource as Stored;
    if (!(r instanceof BufferH) && !(r instanceof TextureH)) return;
    if (this.options.readBackAll === true) return;
    r._recomputed = true;
  }

  /**
   * Take the device away, as the browser does. With `immediate` the loss is
   * known at once; without, it is found out as a real one is, a little later.
   */
  simulateLoss(immediate = false): void {
    const real = this.real;
    if (real === null) return;
    if (immediate) this.lose("destroyed", "simulated");
    real.destroy();
  }

  // ── the log ───────────────────────────────────────────────────────────

  private push(entry: Entry): void {
    this.log.push(entry);
    this.logBytes += entry.bytes;
    const limit = this.options.logLimitBytes ?? 64 * 1024 * 1024;
    // Past its limit the log loses its oldest part: writes go to the store, and what GPU work wrote is from then
    // on only as good as the next checkpoint.
    while (this.live && this.logBytes > limit && this.log.length > 1) {
      const head = this.log.shift()!;
      this.logBytes -= head.bytes;
      this.stats.logDropped++;
      if (head.toStore !== null) head.toStore();
      else if (head.targets !== null) for (const [resource] of head.targets) if (!resource._destroyed) resource._stale = true;
    }
  }

  /** @internal A write to a buffer happened: to the store, or to the log while that holds work before it. */
  logWrite(buffer: BufferH, offset: number, bytes: Uint8Array): void {
    if (this.live && this.log.length === 0) { this.store.write(buffer.key, buffer.size, offset, bytes); buffer._stored = true; return; }
    const copy = bytes.slice();
    this.push({
      id: ++this.seq, bytes: copy.byteLength + 64, targets: null,
      toStore: () => { if (!buffer._destroyed || buffer._zombie) { this.store.write(buffer.key, buffer.size, offset, copy); buffer._stored = true; } },
      replay: (real) => { if (!buffer._destroyed || buffer._zombie) real.queue.writeBuffer(buffer._r(), offset, copy as any); },
    });
  }

  /** @internal A write to a texture happened. */
  logTextureWrite(texture: TextureH, level: number, aspect: Aspect, size: number, region: Region, packed: Uint8Array, destination: any, extent: number[], layout: GPUTexelCopyBufferLayout): void {
    if (this.live && this.log.length === 0) { this.store.writeRegion(texture._key(level, aspect), size, region, packed); return; }
    const copy = packed.slice();
    this.push({
      id: ++this.seq, bytes: copy.byteLength + 128, targets: null,
      toStore: () => { if (!texture._destroyed || texture._zombie) this.store.writeRegion(texture._key(level, aspect), size, region, copy); },
      replay: (real) => { if (!texture._destroyed || texture._zombie) real.queue.writeTexture(resolve(destination), copy as any, layout, extent); },
    });
  }

  /** @internal Work for the GPU: logged, and done now if there is a device. `targets` says what it wrote. */
  gpu(run: (real: GPUDevice) => void, bytes: number, targets: () => Target[]): void {
    const entry: Entry = {
      id: ++this.seq, bytes, toStore: null, targets: [],
      replay: (real) => { run(real); this.wrote(entry, targets()); },
    };
    this.push(entry);
    if (this.real !== null) { entry.replay(this.real); this.maybeCheckpoint(); }
  }

  /** @internal Submit command buffers: logged, and submitted now if there is a device. */
  submit(list: CommandBufferH[]): void {
    let ops = 0;
    for (const buffer of list) ops += countOps(buffer._ops);
    let first = true;
    this.gpu((real) => {
      const buffers: GPUCommandBuffer[] = [];
      for (const buffer of list) {
        let gpu = buffer._real;
        buffer._real = null;
        if (gpu === null || buffer._epoch !== this.epoch || !first) {
          try {
            const encoder = real.createCommandEncoder(buffer._desc);
            runOps(encoder, buffer._ops);
            gpu = encoder.finish();
            this.stats.resubmitted++;
          } catch (error) {
            this.stats.dropped++;
            console.warn("[durable] a command buffer could not be encoded again:", error);
            continue;
          }
        }
        buffers.push(gpu);
      }
      first = false;
      if (buffers.length > 0) real.queue.submit(buffers);
    }, 64 + ops * 48, () => {
      const targets: Target[] = [];
      for (const buffer of list) {
        for (const target of buffer._writes.targets) addTarget(targets, target, true);
        for (const group of buffer._writes.groups) for (const target of group._writes) addTarget(targets, target);
      }
      return targets;
    });
  }

  private wrote(entry: Entry, targets: Target[]): void {
    const kept: Target[] = [];
    for (const target of targets) {
      const [resource, level] = target;
      if (resource._transient || !resource._snapshotable || (resource._destroyed && !resource._zombie)) continue;
      if (resource._recomputed && target[3] === true) continue;
      kept.push(target);
      if (resource instanceof BufferH) this.dirty.set(resource, null);
      else {
        let levels = this.dirty.get(resource);
        if (levels == null) { levels = new Map(); this.dirty.set(resource, levels); }
        addLevel(levels, level, target[4]);
        // only what is drawn to as a render attachment counts as being redrawn; a copy or a shader's write does not
        if (target[2] !== true) { resource._wrotePrev = -Infinity; resource._wroteBy = entry.id; }
        else if (entry.id !== resource._wroteBy) {
          resource._wroteBy = entry.id; resource._wrotePrev = resource._wroteAt; resource._wroteAt = performance.now();
          // read while it rested, and now drawn again: the read was for nothing, so the next one waits longer
          if (resource._readAtRest) { resource._readAtRest = false; resource._restFactor = Math.min(resource._restFactor * 4, 256); }
        }
      }
    }
    entry.targets = kept;
  }

  // ── checkpoints ───────────────────────────────────────────────────────

  private maybeCheckpoint(force = false): void {
    const real = this.real;
    if (this.checkpointing !== null || !this.live || real === null) return;
    this.wake(force);
    if (this.log.length === 0 && this.dirty.size === 0) return;
    let cost = 0;
    for (const [resource, levels] of this.dirty) {
      if (resource instanceof BufferH) cost += resource.size;
      else for (const [level, box] of levels!) for (const aspect of aspectsOf(resource.format)) {
        const info = resource._level(level, aspect);
        if (info === undefined) continue;
        cost += box === null ? info.size : Math.min(info.size, Math.ceil(((box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2])) / (info.bw * info.bh)) * info.bytes);
      }
    }
    if (!force && cost > 0) {
      const budget = this.options.checkpointBytesPerSecond ?? 64 * 1024 * 1024;
      const wait = this.lastReadBack + (cost / budget) * 1000 - performance.now();
      if (wait > 0) {
        if (this.checkpointTimer === null && Number.isFinite(wait)) this.checkpointTimer = setTimeout(() => { this.checkpointTimer = null; this.maybeCheckpoint(); }, Math.min(wait, 0x7fffffff));
        return;
      }
    }
    const work = this.checkpoint(real, force);
    this.checkpointing = work;
    void work.finally(() => { this.checkpointing = null; this.maybeCheckpoint(); });
  }

  /** Render targets that have come to rest (or all, with `force`) are to be read. */
  private wake(force: boolean): void {
    if (this.resting.size === 0) return;
    const rest = this.options.readBackAll === true ? 0 : this.options.targetRestMs ?? 250, now = performance.now();
    let next = Infinity;
    for (const [texture, levels] of this.resting) {
      const left = texture._wroteAt + rest * texture._restFactor - now;
      if (texture._destroyed || texture._transient) { this.resting.delete(texture); continue; }
      if (!force && left > 0) { next = Math.min(next, left); continue; }
      this.resting.delete(texture);
      const dirty = this.dirty.get(texture);
      if (dirty == null) this.dirty.set(texture, levels); else for (const [level, box] of levels) addLevel(dirty, level, box);
    }
    if (next < Infinity && this.restTimer === null) this.restTimer = setTimeout(() => { this.restTimer = null; this.maybeCheckpoint(); }, next + 1);
  }
  private restTimer: ReturnType<typeof setTimeout> | null = null;

  private async checkpoint(real: GPUDevice, force: boolean): Promise<void> {
    const rest = this.options.readBackAll === true ? 0 : this.options.targetRestMs ?? 250, now = performance.now();
    const at = this.seq;
    const epoch = this.epoch;
    const dirty = [...this.dirty];
    this.dirty.clear();
    // Each resource is read by a command buffer of its own, inside an error scope: one that cannot be read (an
    // invalid texture, as a refused allocation leaves) must not take the others' contents with it.
    type Read = { staging: GPUBuffer; apply: (data: Uint8Array) => void; resource: Stored; failed: boolean };
    const scopes: Promise<void>[] = [];
    const commands: GPUCommandBuffer[] = [];
    const guarded = (resource: Stored, from: number, encode: (encoder: GPUCommandEncoder) => void): void => {
      real.pushErrorScope("validation");
      const encoder = real.createCommandEncoder({ label: "durable/checkpoint" });
      encode(encoder);
      const command = encoder.finish();
      const mine = reads.slice(from);
      scopes.push(real.popErrorScope().then((error) => { if (error !== null) for (const read of mine) read.failed = true; }, () => { /* the device went */ }));
      commands.push(command);
    };
    const reads: Read[] = [];
    const again: [Stored, Levels | null][] = [];
    const canary = this.canary!;
    let ok = true;
    try {
      for (const [resource, levels] of dirty) {
        if (resource._destroyed || resource._transient) continue;
        if (!force && rest > 0 && resource instanceof TextureH && (resource.usage & 0x10) !== 0 && (now - resource._wrotePrev < rest || (resource._restFactor > 1 && now - resource._wroteAt < rest * resource._restFactor))) {
          // drawn to twice within the time of rest: it is being redrawn, and is read when that stops
          resource._stale = true;
          const waiting = this.resting.get(resource);
          if (waiting === undefined) this.resting.set(resource, new Map(levels!)); else for (const [level, box] of levels!) addLevel(waiting, level, box);
          continue;
        }
        if (resource instanceof BufferH) {
          const size = resource.size - (resource.size % 4);
          if (resource._mapped !== null) { again.push([resource, null]); continue; }
          const staging = real.createBuffer({ size, usage: MAP_READ | COPY_DST });
          const from = reads.length;
          reads.push({ staging, resource, failed: false, apply: (data) => { this.store.write(resource.key, resource.size, 0, data.subarray(0, size)); resource._stored = true; resource._stale = false; } });
          guarded(resource, from, (encoder) => encoder.copyBufferToBuffer(resource._r(), 0, staging, 0, size));
        } else {
          const from = reads.length;
          const copies: ((encoder: GPUCommandEncoder) => void)[] = [];
          const whole = aspectsOf(resource.format).length > 1;
          if ((resource.usage & 0x10) !== 0 && resource._wroteAt > 0) resource._readAtRest = true;
          for (const [level, box] of levels!) for (const aspect of aspectsOf(resource.format)) {
            const info = resource._level(level, aspect);
            if (info === undefined) continue;
            // the part of the level that was written, in blocks
            let x = 0, y = 0, z = 0, wb = info.wb, hb = info.hb, d = info.d;
            if (box !== null && !whole) {
              x = Math.max(0, Math.floor(box[0] / info.bw)); y = Math.max(0, Math.floor(box[1] / info.bh)); z = Math.max(0, box[2]);
              wb = Math.min(info.wb, Math.ceil(box[3] / info.bw)) - x; hb = Math.min(info.hb, Math.ceil(box[4] / info.bh)) - y; d = Math.min(info.d, box[5]) - z;
              if (wb <= 0 || hb <= 0 || d <= 0) continue;
            }
            const row = wb * info.bytes;
            const stride = Math.ceil(row / 256) * 256;
            const staging = real.createBuffer({ size: Math.max(4, stride * hb * d), usage: MAP_READ | COPY_DST });
            copies.push((encoder) => encoder.copyTextureToBuffer({ texture: resource._r(), mipLevel: level, aspect, origin: [x * info.bw, y * info.bh, z] }, { buffer: staging, bytesPerRow: stride, rowsPerImage: hb }, [wb * info.bw, hb * info.bh, d]));
            reads.push({ staging, resource, failed: false, apply: (padded) => {
              let packed = padded;
              if (stride !== row) {
                packed = new Uint8Array(row * hb * d);
                for (let i = 0, rows = hb * d; i < rows; i++) packed.set(padded.subarray(i * stride, i * stride + row), i * row);
              }
              const region: Region = { x, y, z, width: wb, height: hb, depth: d, levelWidth: info.wb, levelHeight: info.hb, blockBytes: info.bytes };
              this.store.writeRegion(resource._key(level, aspect), info.size, region, packed.subarray(0, row * hb * d));
              resource._stale = false;
            } });
          }
          if (copies.length > 0) guarded(resource, from, (encoder) => { for (const copy of copies) copy(encoder); });
        }
      }
      const encoder = real.createCommandEncoder({ label: "durable/checkpoint" });
      // the canary is read last: when it answers, the device has done everything before it
      encoder.copyBufferToBuffer(canary.source, 0, canary.staging, 0, 4);
      commands.push(encoder.finish());
      real.queue.submit(commands);
      await Promise.all([...scopes, ...reads.map((read) => read.staging.mapAsync(MAP_READ)), canary.staging.mapAsync(MAP_READ)]);
      canary.staging.unmap();
    } catch { ok = false; }
    if (!ok || this.epoch !== epoch || this.real !== real) {
      // lost meanwhile: the log still holds everything, and doing it again marks what it writes
      for (const read of reads) { try { read.staging.destroy(); } catch { /* gone */ } }
      return;
    }
    // the store moves to this point: the log's writes up to it, then what the GPU held
    while (this.log.length > 0 && this.log[0]!.id <= at) {
      const entry = this.log.shift()!;
      this.logBytes -= entry.bytes;
      if (entry.toStore !== null) entry.toStore();
    }
    let bytes = 0;
    for (const read of reads) {
      if (read.failed) {
        // it cannot be read: from now on it is as a resource whose contents are not kept
        read.resource._snapshotable = false;
        read.staging.destroy();
        continue;
      }
      const data = new Uint8Array(read.staging.getMappedRange());
      bytes += data.byteLength;
      const label = (read.resource as { label?: string }).label || (read.resource instanceof BufferH ? "(buffer)" : "(texture)");
      this.readBackBy.set(label, (this.readBackBy.get(label) ?? 0) + data.byteLength);
      read.apply(data);
      read.staging.destroy();
      this.often(read.resource, label, data.byteLength);
    }
    for (const [resource, levels] of again) if (!resource._destroyed && !this.dirty.has(resource)) this.dirty.set(resource, levels);
    this.stats.checkpoints++;
    this.stats.readBack += bytes;
    if (bytes > 0) this.lastReadBack = performance.now();
    this.release();
  }

  /** Says so once when a resource is read back again and again: that costs GPU time, and can usually be avoided. */
  private often(resource: Stored, label: string, bytes: number): void {
    if (this.options.warn === false || resource._reads < 0) return;
    const now = performance.now();
    if (now - resource._readsFrom > 10000) { resource._readsFrom = now; resource._reads = 0; }
    if (++resource._reads < 20) return;
    resource._reads = -1;
    console.warn(`[durable] ${resource instanceof BufferH ? "buffer" : "texture"} "${label}" (${(bytes / 1024).toFixed(0)} KiB) was read back from the GPU 20 times in ${((now - resource._readsFrom) / 1000).toFixed(1)} s, ` +
      `because the GPU keeps writing to it. If every frame that uses it writes it anew, say so and it is not read back: recomputed(resource) for what shaders write, transient(resource) for all of it ` +
      `(both from "@aardworx/wombat.rendering/durable").`);
  }

  /** Resolves when the store holds everything asked for so far, with what the GPU wrote. */
  async settle(): Promise<void> {
    for (let round = 0; round < 1000; round++) {
      await this.whenLive();
      if (this.checkpointing !== null) { await this.checkpointing; continue; }
      if (this.log.length === 0 && this.dirty.size === 0 && this.resting.size === 0) break;
      this.maybeCheckpoint(true);
      if (this.checkpointing === null) await new Promise((resolve) => setTimeout(resolve, 1));
    }
    await this.store.flush();
  }

  // ── loss and restore ──────────────────────────────────────────────────

  private lose(reason: string, message: string): void {
    if (this.real === null && this.recovering !== null) return;
    this.stats.losses++;
    const began = performance.now();
    this.real = null;
    this.canary = null;
    this.live = false;
    this.epoch++;
    this.dirty.clear();
    this.resting.clear();
    if (this.restTimer !== null) { clearTimeout(this.restTimer); this.restTimer = null; }
    if (this.checkpointTimer !== null) { clearTimeout(this.checkpointTimer); this.checkpointTimer = null; }
    for (const callback of this.lostCallbacks) { try { callback(reason); } catch (error) { console.error(error); } }
    this.device.dispatchEvent(Object.assign(new Event("lost"), { reason, message }));
    this.recovering = this.recover(reason, message, began).finally(() => { this.recovering = null; });
  }

  private async recover(reason: string, message: string, began: number): Promise<void> {
    const attempts = this.options.attempts ?? 5;
    for (let attempt = 0; ; attempt++) {
      if (this.destroyed) return;
      let real: GPUDevice;
      try { real = await this.acquire(); }
      catch (error) {
        if (attempt + 1 >= attempts) {
          console.error("[durable] no device after a loss:", error);
          this.destroyed = true;
          this.resolveGone({ reason: "unknown", message: `no device after a loss (${reason}): ${String(error)}` } as GPUDeviceLostInfo);
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 100 * (attempt + 1)));
        continue;
      }
      if (this.destroyed) { real.destroy(); return; }
      let failed = false;
      void real.lost.then(() => { failed = true; });
      try {
        // a checkpoint that was under way has ended by now, one way or the other
        if (this.checkpointing !== null) await this.checkpointing;
        await this.store.flush();
        const resources: Stored[] = [];
        for (const ref of this.registry.values()) { const r = ref.deref(); if (r !== undefined && (!r._destroyed || r._zombie)) resources.push(r); }
        resources.sort((a, b) => a.id - b.id);
        const lost: object[] = [];
        // contents are read while the handles still belong to no device
        const filled: (() => void)[] = [];
        for (const resource of resources) {
          if (resource._stale && !resource._destroyed) lost.push(resource);
          resource._stale = false;
          if (resource instanceof BufferH) {
            const data = resource._stored ? await this.store.read(resource.key) : undefined;
            filled.push(() => resource._fill(real, data));
          } else {
            const levels: { level: number; aspect: Aspect; data: Uint8Array }[] = [];
            for (const [key, [level, aspect]] of resource._storedLevels) {
              const data = await this.store.read(key);
              if (data !== undefined) levels.push({ level, aspect, data });
            }
            filled.push(() => this.fillTexture(real, resource, levels));
          }
        }
        if (failed || this.destroyed) { if (this.destroyed) { real.destroy(); return; } continue; }
        // from here to the end nothing waits: the device is installed, filled, and the log is done again
        this.install(real);
        // Errors that making the resources again and doing the log again raise were raised, and reported, the
        // first time: not again.
        real.pushErrorScope("validation");
        for (const fill of filled) fill();
        for (const buffer of this.reload) if (!buffer._destroyed && buffer._stored) void this.store.read(buffer.key).then((data) => { if (data !== undefined && this.real === real && !buffer._destroyed && (buffer._realUsage & COPY_DST) !== 0) real.queue.writeBuffer(buffer._r(), 0, data as any, 0, buffer.size - (buffer.size % 4)); });
        this.reload.clear();
        // The fills are queued writes. Chromium (Vulkan) has been seen to run the first submitted command buffer of
        // a new device ahead of them when two textures were written (a copy out of a just filled buffer read
        // zeros, once); an empty submit puts them through first.
        real.queue.submit([]);
        for (const ref of this.canvases) {
          const context = ref.deref();
          if (context === undefined) { this.canvases.delete(ref); continue; }
          const state = canvasStates.get(context);
          if (state === undefined || state.m !== this) { this.canvases.delete(ref); continue; }
          state.lastReal = null; state.lastHandle = null;
          canvasConfigure!.call(context, { ...state.config, device: real });
        }
        this.live = true;
        const before = this.stats.resubmitted;
        for (const entry of [...this.log]) { try { entry.replay(real); } catch (error) { this.stats.dropped++; console.warn("[durable] could not repeat a call after a loss:", error); } }
        void real.popErrorScope().then((error) => { if (error !== null) this.stats.replayErrors++; }, () => { /* the device went */ });
        this.stats.restores++;
        const waiters = this.waiters;
        this.waiters = [];
        for (const waiter of waiters) waiter();
        const info: RestoreInfo = { reason, lost, resubmitted: this.stats.resubmitted - before, ms: performance.now() - began };
        for (const callback of this.restoredCallbacks) { try { callback(info); } catch (error) { console.error(error); } }
        this.device.dispatchEvent(Object.assign(new Event("restored"), info));
        this.maybeCheckpoint();
        return;
      } catch (error) {
        console.error("[durable] restoring after a loss failed:", error);
        if (this.real === real) { this.real = null; this.live = false; this.epoch++; }
        if (attempt + 1 >= attempts) {
          this.destroyed = true;
          this.resolveGone({ reason: "unknown", message: `restoring after a loss (${reason}, ${message}) failed: ${String(error)}` } as GPUDeviceLostInfo);
          return;
        }
      }
    }
  }

  private fillTexture(real: GPUDevice, texture: TextureH, levels: { level: number; aspect: Aspect; data: Uint8Array }[]): void {
    if (texture._destroyed && !texture._zombie) return;
    const gpu = texture._r();
    for (const { level, aspect, data } of levels) {
      const info = texture._level(level, aspect);
      if (info === undefined || !canWrite(texture.format, aspect) || texture.sampleCount !== 1) continue;
      real.queue.writeTexture({ texture: gpu, mipLevel: level, aspect }, data as any, { bytesPerRow: info.wb * info.bytes, rowsPerImage: info.hb }, [info.wb * info.bw, info.hb * info.bh, info.d]);
    }
  }

  /** @internal */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.live = false;
    if (this.checkpointTimer !== null) clearTimeout(this.checkpointTimer);
    if (this.restTimer !== null) clearTimeout(this.restTimer);
    const real = this.real;
    this.real = null;
    if (real !== null) real.destroy();
    this.store.dispose();
    this.resolveGone({ reason: "destroyed", message: "" } as GPUDeviceLostInfo);
  }
}

function countOps(ops: Op[]): number {
  let n = ops.length;
  for (const op of ops) if (op.length === 3) n += countOps(op[2]);
  return n;
}

/** `pass`: the target is of a pass itself (a view then is a render attachment), not of a bind group. */
function addTarget(into: Target[], target: unknown, pass = false): void {
  // what a bind group names, and a pass's attachments, are written by shaders; the rest by copies and clears
  if (target instanceof BufferH) into.push([target, 0, false, !pass]);
  else if (target instanceof TextureViewH) into.push([target._texture, target._baseLevel, pass, true]);
  else if (target instanceof TextureH) into.push([target, 0]);
  else if (target instanceof LevelOf) into.push([target.texture, target.level, false, false, target.box]);
}

/** A device that survives its loss. It is used as a GPUDevice. */
export async function requestDurableDevice(options: DurableOptions = {}): Promise<GPUDevice> {
  const durable = new Durable(options);
  durable.install(await durable.acquire());
  durable.live = true;
  return durable.device as unknown as GPUDevice;
}

/** What is behind a durable device; undefined for any other device. */
// Found by a registered symbol, not by class: two copies of this module in one page (a duplicated package) must
// still know each other's devices.
const MANAGER = Symbol.for("@aardworx/wombat.rendering/durable");

/**
 * `resource` (a buffer or texture) is filled anew by every frame that uses it: nothing the GPU writes to it is
 * read back. On a device that is not durable this does nothing, so a library can call it without asking.
 */
export function transient<T extends GPUBuffer | GPUTexture>(resource: T): T {
  (resource as unknown as { _m?: Durable })._m?.transient?.(resource);
  return resource;
}

/**
 * What shaders write to `resource` is written again by every frame that uses it, and is not read back; what the
 * CPU writes and what copies put there is kept. On a device that is not durable this does nothing.
 */
export function recomputed<T extends GPUBuffer | GPUTexture>(resource: T): T {
  (resource as unknown as { _m?: Durable })._m?.recomputed?.(resource);
  return resource;
}

export function durableOf(device: GPUDevice): Durable | undefined {
  return (device as unknown as Record<symbol, Durable | undefined>)[MANAGER];
}
