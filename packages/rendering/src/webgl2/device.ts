// A WebGL2 context behind the part of the GPUDevice interface this package
// uses, so that Runtime, the heap scene and user code run on it unchanged.
//
// What differs from WebGPU, and what the code above this file does about it:
//
//  - Shader modules take GLSL ES 3.00, one stage each, with the binding
//    pragmas of ./shader.ts. (wombat.shader emits it: target "glsl".)
//  - There is no compute stage. A compute pass is drawn (./compute.ts); the heap's kernels have
//    render-pass forms (a storage buffer can be a render target, see
//    `storageTexture`).
//  - A STORAGE buffer is an unsigned-integer 2D texture, `storageWidth`
//    texels wide: R32UI (one u32 per texel) or, asked for with
//    `glTexel: "rgba"` in its descriptor, RGBA32UI (four u32 per texel,
//    writes then in multiples of 16 bytes). A shader reads it with
//    texelFetch through a `//#wgl storage` uniform.
//  - Command encoders record; everything runs at `queue.submit`.
//  - Render targets hold row 0 at the top and clip depth is 0..1, as in
//    WebGPU (the vertex shader is patched, see ./shader.ts).
//  - A GL texture is of one kind (2D, array, cube) for good. What kind a
//    texture is follows its `textureBindingViewDimension`, else its size.
//    A view of another dimension, or of a part of the layers, is sampled
//    from a copy of those layers in that shape (GLDevice._shape), brought
//    up to date when the texture has changed.

import { glFormat, glVertexFormat, hasStencil, isDepthFormat, typedArrayOf, type GLFormat } from "./formats.js";
import { parsePragmas, patchVertexShader, type ShaderPragmas } from "./shader.js";
import { isWgsl, translateRender, type Constants } from "./wgsl.js";
import { GLComputePass, GLComputePipeline } from "./compute.js";

type GL = WebGL2RenderingContext;

const BU = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100 } as const;

let nextId = 1;

function fail(message: string): never { throw new Error(`webgl2: ${message}`); }

// ─── Buffers ──────────────────────────────────────────────────────────

export class GLBuffer {
  readonly __wgl = "buffer";
  readonly id = nextId++;
  label: string;
  readonly size: number;
  readonly usage: number;
  mapState: "unmapped" | "pending" | "mapped" = "unmapped";
  /** The GL buffer (every usage but STORAGE; also a STORAGE buffer's that is VERTEX or UNIFORM too). */
  _gl: WebGLBuffer | null = null;
  /**
   * A STORAGE buffer that is VERTEX or UNIFORM too has its texture and a GL buffer. The texture holds its
   * contents; the GL buffer is taken from it (GLDevice._refreshGl) when the GPU has written the texture since.
   */
  _glStale = false;
  /** The texture of a STORAGE buffer. */
  _tex: WebGLTexture | null = null;
  /** u32 per texel of `_tex`: 1 (R32UI) or 4 (RGBA32UI). */
  readonly _texelU32: 1 | 4;
  _rows = 0;
  /** CPU copy of an INDIRECT or UNIFORM buffer's bytes: there is no indirect draw, the arguments are read here; a compute pass reads the bounds of its loops from its uniforms. */
  _mirror: Uint8Array | null = null;
  private _mapped: ArrayBuffer | null = null;
  private _ranges: { offset: number; data: ArrayBuffer }[] = [];
  private _mapMode = 0;
  private _view: GLTexture | null = null;
  _destroyed = false;

  constructor(readonly _dev: GLDevice, desc: GPUBufferDescriptor & { glTexel?: "r" | "rgba" }) {
    this.label = desc.label ?? "";
    this.size = desc.size;
    this.usage = desc.usage;
    this._texelU32 = desc.glTexel === "rgba" ? 4 : 1;
    const gl = _dev.gl;
    if ((this.usage & BU.STORAGE) !== 0) {
      if ((this.usage & BU.INDEX) !== 0) fail(`buffer "${this.label}": STORAGE cannot be combined with INDEX`);
      const texels = Math.ceil(this.size / (4 * this._texelU32));
      if ((this.usage & (BU.VERTEX | BU.UNIFORM)) !== 0) {
        // (room for whole texels, as the GL buffer is filled from them, and for a uniform block's 16-byte multiple)
        this._gl = gl.createBuffer();
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, this._gl);
        gl.bufferData(gl.COPY_WRITE_BUFFER, Math.ceil(Math.max(16, texels * 4 * this._texelU32) / 16) * 16, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
      }
      this._rows = Math.max(1, Math.ceil(texels / _dev.storageWidth));
      if (this._rows > _dev.maxTextureSize) fail(`storage buffer "${this.label}" of ${this.size} bytes is larger than this device holds (${_dev.limits.maxStorageBufferBindingSize})`);
      this._tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + _dev.scratchUnit);
      gl.bindTexture(gl.TEXTURE_2D, this._tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, this._texelU32 === 4 ? gl.RGBA32UI : gl.R32UI, _dev.storageWidth, this._rows);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      if ((this.usage & (BU.INDIRECT | BU.UNIFORM)) !== 0) this._mirror = new Uint8Array(this.size);
    } else {
      this._gl = gl.createBuffer();
      // A buffer first bound as an element array can never be bound as anything else, and the reverse.
      const target = (this.usage & BU.INDEX) !== 0 ? gl.ELEMENT_ARRAY_BUFFER : gl.COPY_WRITE_BUFFER;
      if (target === gl.ELEMENT_ARRAY_BUFFER) gl.bindVertexArray(null);
      gl.bindBuffer(target, this._gl);
      const hint = (this.usage & BU.MAP_READ) !== 0 ? gl.STREAM_READ : (this.usage & BU.UNIFORM) !== 0 ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW;
      // (a uniform block is a multiple of 16 bytes in GLSL, where WGSL's struct may end earlier: room for the rest)
      gl.bufferData(target, (this.usage & BU.UNIFORM) !== 0 ? Math.ceil(Math.max(4, this.size) / 16) * 16 : Math.max(4, this.size), hint);
      gl.bindBuffer(target, null);
      if ((this.usage & (BU.INDIRECT | BU.UNIFORM)) !== 0) this._mirror = new Uint8Array(this.size);
    }
    if (desc.mappedAtCreation === true) {
      this._mapped = new ArrayBuffer(this.size);
      this._mapMode = 2;
      this.mapState = "mapped";
    }
  }

  get _isElement(): boolean { return (this.usage & BU.INDEX) !== 0; }
  get _texelBytes(): number { return 4 * this._texelU32; }

  async mapAsync(mode: number, offset = 0, size?: number): Promise<void> {
    if (this.mapState !== "unmapped") fail(`buffer "${this.label}" is already mapped`);
    this.mapState = "pending";
    this._mapMode = mode;
    if ((mode & 1) !== 0) {
      await this._dev._settle();
      const gl = this._dev.gl;
      const out = new Uint8Array(this.size);
      if (this._gl !== null) {
        gl.bindBuffer(gl.COPY_READ_BUFFER, this._gl);
        gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, out);
        gl.bindBuffer(gl.COPY_READ_BUFFER, null);
      } else {
        this._dev._readStorage(this, 0, out, 0, Math.ceil(this.size / this._texelBytes) * this._texelBytes > out.byteLength ? this.size - (this.size % this._texelBytes) : this.size);
      }
      this._mapped = out.buffer;
    } else {
      this._mapped = new ArrayBuffer(this.size);
    }
    void offset; void size;
    this.mapState = "mapped";
  }

  getMappedRange(offset = 0, size?: number): ArrayBuffer {
    if (this._mapped === null) fail(`buffer "${this.label}" is not mapped`);
    const length = size ?? this.size - offset;
    if (offset === 0 && length === this.size) return this._mapped;
    const data = this._mapped.slice(offset, offset + length);
    this._ranges.push({ offset, data });
    return data;
  }

  unmap(): void {
    if (this._mapped === null) return;
    if ((this._mapMode & 2) !== 0) {
      const whole = new Uint8Array(this._mapped);
      for (const r of this._ranges) whole.set(new Uint8Array(r.data), r.offset);
      this._dev.queue.writeBuffer(this as unknown as GPUBuffer, 0, whole.buffer, 0, this.size - (this.size % 4));
    }
    this._mapped = null;
    this._ranges = [];
    this.mapState = "unmapped";
  }

  /** The storage buffer's texture as a texture, to render into (a kernel's output). */
  _storageTexture(): GLTexture {
    if (this._tex === null) fail(`buffer "${this.label}" is not a storage buffer`);
    if (this._view === null) {
      this._view = GLTexture._wrap(this._dev, this._tex, this._dev.storageWidth, this._rows, this._texelU32 === 4 ? "rgba32uint" : "r32uint", `${this.label}/texture`);
      this._view._buffer = this;
    }
    return this._view;
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    const gl = this._dev.gl;
    if (this._gl !== null) gl.deleteBuffer(this._gl);
    if (this._tex !== null) {
      if (this._view !== null) this._dev._forgetTexture(this._view);
      gl.deleteTexture(this._tex);
    }
    this._gl = null;
    this._tex = null;
  }
}

// ─── Textures ─────────────────────────────────────────────────────────

/** Formats that differ only in the sRGB encoding of what they store. */
const SRGB_TWIN: Record<string, string | undefined> = {
  "rgba8unorm": "rgba8unorm-srgb", "rgba8unorm-srgb": "rgba8unorm",
  "bgra8unorm": "bgra8unorm-srgb", "bgra8unorm-srgb": "bgra8unorm",
};

function sizeOf(size: GPUExtent3D): [number, number, number] {
  if (Array.isArray(size) || Symbol.iterator in (size as object)) {
    const a = [...(size as Iterable<number>)];
    return [a[0] ?? 1, a[1] ?? 1, a[2] ?? 1];
  }
  const d = size as GPUExtent3DDict;
  return [d.width, d.height ?? 1, d.depthOrArrayLayers ?? 1];
}

export class GLTexture {
  readonly __wgl = "texture";
  /** The storage buffer this texture is the texture of (GLBuffer._storageTexture). */
  _buffer: GLBuffer | null = null;
  readonly id = nextId++;
  label: string;
  readonly width: number;
  readonly height: number;
  readonly depthOrArrayLayers: number;
  readonly mipLevelCount: number;
  readonly sampleCount: number;
  readonly dimension: GPUTextureDimension;
  readonly format: GPUTextureFormat;
  readonly usage: number;
  /** Of the storage `_tex` / `_rb` is now (see `_other`). */
  _fmt: GLFormat;
  readonly _target: number;
  _tex: WebGLTexture | null = null;
  /**
   * A texture with an sRGB twin among its view formats (or the reverse) has a second storage, in that
   * format: WebGL2 cannot look at one storage in two encodings. `_tex` / `_rb` / `_fmt` are the storage in
   * `_stored`, the one last asked for (GLDevice._encoding), and this is the other one. `current`: it holds the
   * same image.
   */
  _other: { format: GPUTextureFormat; fmt: GLFormat; tex: WebGLTexture | null; rb: WebGLRenderbuffer | null; made: boolean; current: boolean } | null = null;
  _stored: GPUTextureFormat;
  /** Copies of layers in another shape, for views that are sampled (GLDevice._shape); by the view's key. */
  _shapes: Map<string, { tex: WebGLTexture; target: number; stored: GPUTextureFormat; version: number }> | null = null;
  /** Counts the changes of the contents. */
  _version = 0;
  /** A multisampled texture is a renderbuffer: it is only ever rendered to and resolved. */
  _rb: WebGLRenderbuffer | null = null;
  _canvas: GLCanvasContext | null = null;
  private _owned = true;
  _destroyed = false;

  /** Could not be made (see the constructor): everything that uses it is skipped. */
  _invalid = false;
  constructor(readonly _dev: GLDevice, desc: GPUTextureDescriptor, wrap?: WebGLTexture) {
    const gl = _dev.gl;
    const [w, h, d] = sizeOf(desc.size);
    this.label = desc.label ?? "";
    this.width = w; this.height = h; this.depthOrArrayLayers = d;
    this.mipLevelCount = desc.mipLevelCount ?? 1;
    this.sampleCount = desc.sampleCount ?? 1;
    this.dimension = desc.dimension ?? "2d";
    this.format = desc.format;
    this.usage = desc.usage;
    this._fmt = glFormat(desc.format);
    this._stored = desc.format;
    for (const vf of desc.viewFormats ?? []) {
      if (vf === desc.format) continue;
      if (SRGB_TWIN[desc.format] !== vf || this.dimension !== "2d" || d !== 1) fail(`texture "${this.label}": a view in another format (${vf} of ${desc.format}) is not possible (only the sRGB twin of a 2D texture's format)`);
      this._other = { format: vf, fmt: glFormat(vf), tex: null, rb: null, made: false, current: false };
    }
    const hint = (desc as { textureBindingViewDimension?: string }).textureBindingViewDimension;
    this._target = this.dimension === "3d" ? gl.TEXTURE_3D
      : hint === "cube" ? gl.TEXTURE_CUBE_MAP
      : d > 1 || hint === "2d-array" ? gl.TEXTURE_2D_ARRAY
      : gl.TEXTURE_2D;
    if (wrap !== undefined) { this._tex = wrap; this._owned = false; return; }
    // A texture the device cannot make is an INVALID texture, as on WebGPU:
    // the error goes to the error scope, and what uses the texture does nothing.
    const edge = this._target === gl.TEXTURE_3D ? gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number : _dev.maxTextureSize;
    if (w > edge || h > edge || w < 1 || h < 1 || (this._target === gl.TEXTURE_2D_ARRAY && d > (_dev.limits.maxTextureArrayLayers ?? 256))) {
      this._invalid = true;
      _dev._reportError("validation", `texture "${this.label}" of ${w}x${h}x${d} is larger than this device makes (${edge})`);
      return;
    }
    if (this.sampleCount > 1) {
      this._rb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, this._rb);
      const samples = Math.min(this.sampleCount, gl.getParameter(gl.MAX_SAMPLES) as number);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, this._fmt.internal, w, h);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      return;
    }
    this._tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + _dev.scratchUnit);
    gl.bindTexture(this._target, this._tex);
    if (this._target === gl.TEXTURE_3D || this._target === gl.TEXTURE_2D_ARRAY) gl.texStorage3D(this._target, this.mipLevelCount, this._fmt.internal, w, h, d);
    else gl.texStorage2D(this._target, this.mipLevelCount, this._fmt.internal, w, h);
    gl.texParameteri(this._target, gl.TEXTURE_MIN_FILTER, this.mipLevelCount > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST);
    gl.texParameteri(this._target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(this._target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(this._target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(this._target, null);
  }

  static _wrap(dev: GLDevice, tex: WebGLTexture, width: number, height: number, format: GPUTextureFormat, label: string): GLTexture {
    return new GLTexture(dev, { size: [width, height, 1], format, usage: 0x10 | 4, label }, tex);
  }

  createView(desc?: GPUTextureViewDescriptor): GLTextureView { return new GLTextureView(this, desc); }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._dev._forgetTexture(this);
    const gl = this._dev.gl;
    if (this._owned && this._tex !== null) gl.deleteTexture(this._tex);
    if (this._rb !== null) gl.deleteRenderbuffer(this._rb);
    if (this._other !== null) {
      if (this._other.tex !== null) gl.deleteTexture(this._other.tex);
      if (this._other.rb !== null) gl.deleteRenderbuffer(this._other.rb);
      this._other.tex = null; this._other.rb = null;
    }
    if (this._shapes !== null) { for (const sh of this._shapes.values()) gl.deleteTexture(sh.tex); this._shapes = null; }
    this._tex = null;
    this._rb = null;
  }
}

export class GLTextureView {
  readonly __wgl = "view";
  readonly id = nextId++;
  label: string;
  readonly baseMipLevel: number;
  readonly mipLevelCount: number;
  readonly baseArrayLayer: number;
  readonly arrayLayerCount: number;
  readonly dimension: string;
  readonly format: GPUTextureFormat;

  constructor(readonly texture: GLTexture, desc: GPUTextureViewDescriptor | undefined) {
    const gl = texture._dev.gl;
    this.label = desc?.label ?? texture.label;
    this.format = desc?.format ?? texture.format;
    if (this.format !== texture.format && this.format !== texture._other?.format && this.format !== texture._stored) fail(`texture "${texture.label}": a view in another format (${this.format} of ${texture.format}) is not possible (name it in the texture's viewFormats; only the sRGB twin)`);
    this.baseMipLevel = desc?.baseMipLevel ?? 0;
    this.mipLevelCount = desc?.mipLevelCount ?? texture.mipLevelCount - this.baseMipLevel;
    this.baseArrayLayer = desc?.baseArrayLayer ?? 0;
    const layers = texture.dimension === "3d" ? 1 : texture.depthOrArrayLayers;
    this.arrayLayerCount = desc?.arrayLayerCount ?? layers - this.baseArrayLayer;
    this.dimension = desc?.dimension ?? (texture._target === gl.TEXTURE_3D ? "3d" : texture._target === gl.TEXTURE_CUBE_MAP ? "cube" : texture._target === gl.TEXTURE_2D_ARRAY ? "2d-array" : "2d");
    const target = this.dimension === "3d" ? gl.TEXTURE_3D : this.dimension === "cube" ? gl.TEXTURE_CUBE_MAP : this.dimension === "2d-array" ? gl.TEXTURE_2D_ARRAY : this.dimension === "2d" ? gl.TEXTURE_2D : 0;
    const whole = this.baseArrayLayer === 0 && this.arrayLayerCount === layers;
    if (target !== texture._target || (!whole && target !== gl.TEXTURE_3D)) {
      this._shapeTarget = target;
      this._shapeKey = `${this.dimension}:${this.baseArrayLayer}:${this.arrayLayerCount}`;
    }
  }
  /** Set when the view is not the texture as GL has it: sampling it reads a copy in the view's shape. */
  _shapeKey: string | null = null;
  _shapeTarget = 0;

  get _width(): number { return Math.max(1, this.texture.width >> this.baseMipLevel); }
  get _height(): number { return Math.max(1, this.texture.height >> this.baseMipLevel); }
}

export class GLSampler {
  readonly __wgl = "sampler";
  label: string;
  readonly _s: WebGLSampler;
  readonly _filtering: boolean;

  constructor(dev: GLDevice, desc: GPUSamplerDescriptor = {}) {
    const gl = dev.gl;
    this.label = desc.label ?? "";
    this._s = gl.createSampler()!;
    const wrap = (m: GPUAddressMode | undefined): number => m === "repeat" ? gl.REPEAT : m === "mirror-repeat" ? gl.MIRRORED_REPEAT : gl.CLAMP_TO_EDGE;
    const mag = desc.magFilter === "linear" ? gl.LINEAR : gl.NEAREST;
    const min = desc.minFilter === "linear"
      ? (desc.mipmapFilter === "linear" ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR_MIPMAP_NEAREST)
      : (desc.mipmapFilter === "linear" ? gl.NEAREST_MIPMAP_LINEAR : gl.NEAREST_MIPMAP_NEAREST);
    this._filtering = desc.magFilter === "linear" || desc.minFilter === "linear" || desc.mipmapFilter === "linear";
    gl.samplerParameteri(this._s, gl.TEXTURE_WRAP_S, wrap(desc.addressModeU));
    gl.samplerParameteri(this._s, gl.TEXTURE_WRAP_T, wrap(desc.addressModeV));
    gl.samplerParameteri(this._s, gl.TEXTURE_WRAP_R, wrap(desc.addressModeW));
    gl.samplerParameteri(this._s, gl.TEXTURE_MAG_FILTER, mag);
    gl.samplerParameteri(this._s, gl.TEXTURE_MIN_FILTER, min);
    gl.samplerParameterf(this._s, gl.TEXTURE_MIN_LOD, desc.lodMinClamp ?? 0);
    gl.samplerParameterf(this._s, gl.TEXTURE_MAX_LOD, desc.lodMaxClamp ?? 32);
    if (desc.compare !== undefined) {
      gl.samplerParameteri(this._s, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.samplerParameteri(this._s, gl.TEXTURE_COMPARE_FUNC, compareFn(gl, desc.compare));
    }
    if ((desc.maxAnisotropy ?? 1) > 1 && dev._aniso !== null) {
      gl.samplerParameterf(this._s, dev._aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(desc.maxAnisotropy!, dev._maxAniso));
    }
  }
}

function compareFn(gl: GL, f: GPUCompareFunction): number {
  switch (f) {
    case "never": return gl.NEVER;
    case "less": return gl.LESS;
    case "equal": return gl.EQUAL;
    case "less-equal": return gl.LEQUAL;
    case "greater": return gl.GREATER;
    case "not-equal": return gl.NOTEQUAL;
    case "greater-equal": return gl.GEQUAL;
    case "always": return gl.ALWAYS;
  }
}

// ─── Layouts, bind groups, shader modules ─────────────────────────────

export class GLBindGroupLayout {
  readonly __wgl = "bgl";
  label: string;
  readonly entries: readonly GPUBindGroupLayoutEntry[];
  constructor(desc: GPUBindGroupLayoutDescriptor) {
    this.label = desc.label ?? "";
    this.entries = [...desc.entries];
  }
}

interface Slot { readonly group: number; readonly binding: number }

/**
 * What `layout: "auto"` gives for `group`: an entry a binding the shader declares there. Bindings are resolved by
 * group and binding on this device, so the entries only say what kind each one is.
 */
export function autoBindGroupLayout(
  group: number, visibility: number,
  of: { ubos: readonly Slot[]; storages: readonly Slot[]; textures: readonly (Slot & { storage?: boolean })[]; samplers: readonly Slot[] },
): GLBindGroupLayout {
  const entries = new Map<number, GPUBindGroupLayoutEntry>();
  const add = (slots: readonly Slot[], entry: (s: Slot) => Omit<GPUBindGroupLayoutEntry, "binding" | "visibility">) => {
    for (const s of slots) if (s.group === group && !entries.has(s.binding)) entries.set(s.binding, { binding: s.binding, visibility, ...entry(s) });
  };
  add(of.ubos, () => ({ buffer: { type: "uniform" } }));
  add(of.storages, () => ({ buffer: { type: "read-only-storage" } }));
  add(of.textures, (t) => (t as { storage?: boolean }).storage ? { storageTexture: { format: "rgba8unorm" } } : { texture: {} });
  add(of.samplers, () => ({ sampler: {} }));
  return new GLBindGroupLayout({ label: `auto(${group})`, entries: [...entries.values()].sort((a, b) => a.binding - b.binding) });
}

export class GLPipelineLayout {
  readonly __wgl = "layout";
  label: string;
  readonly bindGroupLayouts: readonly GLBindGroupLayout[];
  constructor(desc: GPUPipelineLayoutDescriptor) {
    this.label = desc.label ?? "";
    this.bindGroupLayouts = [...desc.bindGroupLayouts] as unknown as GLBindGroupLayout[];
  }
}

type Bound =
  | { readonly kind: "buffer"; readonly buffer: GLBuffer; readonly offset: number; readonly size: number | undefined }
  | { readonly kind: "view"; readonly view: GLTextureView }
  | { readonly kind: "sampler"; readonly sampler: GLSampler };

export class GLBindGroup {
  readonly __wgl = "bindgroup";
  readonly id = nextId++;
  label: string;
  readonly entries = new Map<number, Bound>();
  constructor(desc: GPUBindGroupDescriptor) {
    this.label = desc.label ?? "";
    for (const e of desc.entries) {
      const r = e.resource as unknown;
      if (r instanceof GLSampler) this.entries.set(e.binding, { kind: "sampler", sampler: r });
      else if (r instanceof GLTextureView) this.entries.set(e.binding, { kind: "view", view: r });
      else if (r instanceof GLTexture) this.entries.set(e.binding, { kind: "view", view: r.createView() });
      else if (r instanceof GLBuffer) this.entries.set(e.binding, { kind: "buffer", buffer: r, offset: 0, size: undefined });
      else {
        const b = r as { buffer?: unknown; offset?: number; size?: number };
        if (!(b.buffer instanceof GLBuffer)) fail(`bind group "${this.label}": binding ${e.binding} is not a resource of this device`);
        this.entries.set(e.binding, { kind: "buffer", buffer: b.buffer, offset: b.offset ?? 0, size: b.size });
      }
    }
  }
}

export class GLShaderModule {
  readonly __wgl = "module";
  label: string;
  readonly code: string;
  /** The code is WGSL, not this device's GLSL. */
  readonly wgsl: boolean;
  readonly pragmas: ShaderPragmas;
  _messages: GPUCompilationMessage[] = [];
  /** The module compiled for `getCompilationInfo`, until a program takes it. */
  _compiled: WebGLShader | null = null;
  _checked = false;
  constructor(desc: GPUShaderModuleDescriptor, private readonly _gl: WebGL2RenderingContext | null = null) {
    this.label = desc.label ?? "";
    this.code = desc.code;
    // WGSL: a pipeline made from it takes it through wombat.shader (./wgsl.ts)
    this.wgsl = isWgsl(desc.code);
    this.pragmas = this.wgsl ? { stage: undefined, ubos: [], textures: [], storages: [] } : parsePragmas(desc.code);
  }
  /**
   * Compile the module as its stage's shader; what the compiler says ends up in `_messages`, a message a
   * line of its log, with the line of the module's code it names. Null: it does not compile (or the
   * context is lost).
   */
  _compile(gl: WebGL2RenderingContext, stage: "vertex" | "fragment"): WebGLShader | null {
    const taken = this._compiled;
    if (taken !== null) { this._compiled = null; return taken; }
    this._checked = true;
    const sh = gl.createShader(stage === "vertex" ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER);
    if (sh === null) return null;
    // (the patch of a vertex shader appends lines and renames main: line numbers stay those of the code)
    gl.shaderSource(sh, stage === "vertex" ? patchVertexShader(this.code) : this.code);
    gl.compileShader(sh);
    const log = gl.getShaderInfoLog(sh) ?? "";
    const ok = gl.getShaderParameter(sh, gl.COMPILE_STATUS) === true;
    const starts: number[] = [0];
    for (let i = this.code.indexOf("\n"); i >= 0; i = this.code.indexOf("\n", i + 1)) starts.push(i + 1);
    this._messages = [];
    for (const line of log.split("\n")) {
      const text = line.trim();
      if (text.length === 0) continue;
      // "ERROR: 0:12: 'x' : undeclared identifier" (ANGLE, Mesa); "0(12) : error C1008: …" (NVIDIA)
      const m = /^(ERROR|WARNING):\s*\d+:(\d+):\s*(.*)$/i.exec(text) ?? /^\d+\((\d+)\)\s*:\s*(error|warning)\s*(.*)$/i.exec(text);
      let type = ok ? "warning" : "error", lineNum = 0, message = text;
      if (m !== null) {
        const nv = /^\d+$/.test(m[1]!);
        type = (nv ? m[2]! : m[1]!).toLowerCase() === "warning" ? "warning" : "error";
        lineNum = Number(nv ? m[1] : m[2]);
        message = m[3]!;
      }
      const offset = lineNum >= 1 && lineNum <= starts.length ? starts[lineNum - 1]! : 0;
      const end = lineNum >= 1 && lineNum < starts.length ? starts[lineNum]! - 1 : this.code.length;
      this._messages.push({ type, message, lineNum, linePos: lineNum > 0 ? 1 : 0, offset, length: lineNum > 0 ? end - offset : 0 } as unknown as GPUCompilationMessage);
    }
    if (!ok) {
      if (this._messages.length === 0) this._messages.push({ type: "error", message: "the shader does not compile", lineNum: 0, linePos: 0, offset: 0, length: 0 } as unknown as GPUCompilationMessage);
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }
  async getCompilationInfo(): Promise<GPUCompilationInfo> {
    // (a module that says which stage it is is compiled here; a program made later takes the result)
    if (!this._checked && this._gl !== null && this.pragmas.stage !== undefined && !this._gl.isContextLost()) {
      this._compiled = this._compile(this._gl, this.pragmas.stage);
    }
    return { messages: this._messages } as unknown as GPUCompilationInfo;
  }
}

// ─── Render pipelines ─────────────────────────────────────────────────

/** A render pipeline's WGSL as GLSL: its two stages, and the stages of each storage texture its fragment stage stores to. */
interface Translated {
  readonly vs: GLShaderModule;
  readonly fs: GLShaderModule;
  readonly stores: readonly { group: number; binding: number; name: string; vs: GLShaderModule; fs: GLShaderModule }[];
}

interface Program {
  readonly program: WebGLProgram;
  readonly ubos: { group: number; binding: number; point: number }[];
  readonly units: { unit: number; group: number; binding: number; storage: boolean; samplerGroup: number | undefined; samplerBinding: number | undefined; name: string }[];
}

interface Attr {
  readonly location: number; readonly slot: number; readonly offset: number; readonly stride: number;
  readonly instance: boolean; readonly size: number; readonly type: number; readonly normalized: boolean; readonly integer: boolean;
}

export class GLRenderPipeline {
  readonly __wgl = "pipeline";
  readonly id = nextId++;
  label: string;
  readonly _program: Program;
  readonly _attrs: Attr[] = [];
  readonly _vao: WebGLVertexArrayObject;
  readonly _topology: number;
  readonly _desc: GPURenderPipelineDescriptor;
  readonly _layout: GLPipelineLayout | null;
  /** The storage textures its fragment stage stores to: each drawn onto by a program of its own after a draw. */
  readonly _stores: { group: number; binding: number; program: Program }[] = [];

  constructor(readonly _dev: GLDevice, desc: GPURenderPipelineDescriptor) {
    const gl = _dev.gl;
    this.label = desc.label ?? "";
    this._desc = desc;
    this._layout = desc.layout === "auto" ? null : desc.layout as unknown as GLPipelineLayout;
    let vs = desc.vertex.module as unknown as GLShaderModule;
    let fs = desc.fragment?.module as unknown as GLShaderModule | undefined;
    if (fs === undefined) fail(`pipeline "${this.label}" has no fragment stage`);
    if (vs.wgsl !== fs.wgsl) fail(`pipeline "${this.label}": one stage is WGSL and the other GLSL`);
    // (`wideStorage`: not WebGPU's; the storage buffers the pipeline is given that have four words a texel, see ARENA_BUFFER)
    if (vs.wgsl) {
      const t = _dev._glslOf(vs, desc.vertex.entryPoint, desc.vertex.constants as Constants, fs, desc.fragment!.entryPoint, desc.fragment!.constants as Constants, (desc as { wideStorage?: readonly string[] }).wideStorage ?? []);
      [vs, fs] = [t.vs, t.fs];
      for (const x of t.stores) this._stores.push({ group: x.group, binding: x.binding, program: _dev._programFor(x.vs, x.fs, `${this.label}/store(${x.name})`) });
    }
    this._program = _dev._programFor(vs, fs, this.label);
    let slot = 0;
    for (const b of desc.vertex.buffers ?? []) {
      if (b !== null && b !== undefined) {
        for (const a of b.attributes) {
          const f = glVertexFormat(a.format);
          this._attrs.push({ location: a.shaderLocation, slot, offset: a.offset, stride: b.arrayStride, instance: b.stepMode === "instance", ...f });
        }
      }
      slot++;
    }
    this._vao = gl.createVertexArray()!;
    switch (desc.primitive?.topology ?? "triangle-list") {
      case "point-list": this._topology = gl.POINTS; break;
      case "line-list": this._topology = gl.LINES; break;
      case "line-strip": this._topology = gl.LINE_STRIP; break;
      case "triangle-strip": this._topology = gl.TRIANGLE_STRIP; break;
      default: this._topology = gl.TRIANGLES;
    }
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
      const p = this._program;
      l = autoBindGroupLayout(index, GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, {
        ubos: p.ubos,
        storages: p.units.filter((u) => u.storage),
        samplers: p.units.flatMap((u) => u.samplerGroup !== undefined ? [{ group: u.samplerGroup, binding: u.samplerBinding! }] : []),
        // (the stores' programs read what the main one reads)
        textures: [...p.units.filter((u) => !u.storage), ...this._stores.map((x) => ({ group: x.group, binding: x.binding, storage: true }))],
      });
      this._auto.set(index, l);
    }
    return l;
  }
}

function blendFactor(gl: GL, f: GPUBlendFactor | undefined, fallback: number): number {
  switch (f) {
    case undefined: return fallback;
    case "zero": return gl.ZERO;
    case "one": return gl.ONE;
    case "src": return gl.SRC_COLOR;
    case "one-minus-src": return gl.ONE_MINUS_SRC_COLOR;
    case "src-alpha": return gl.SRC_ALPHA;
    case "one-minus-src-alpha": return gl.ONE_MINUS_SRC_ALPHA;
    case "dst": return gl.DST_COLOR;
    case "one-minus-dst": return gl.ONE_MINUS_DST_COLOR;
    case "dst-alpha": return gl.DST_ALPHA;
    case "one-minus-dst-alpha": return gl.ONE_MINUS_DST_ALPHA;
    case "src-alpha-saturated": return gl.SRC_ALPHA_SATURATE;
    case "constant": return gl.CONSTANT_COLOR;
    case "one-minus-constant": return gl.ONE_MINUS_CONSTANT_COLOR;
    default: return fail(`blend factor "${f}" is not supported`);
  }
}

function blendOp(gl: GL, o: GPUBlendOperation | undefined): number {
  switch (o) {
    case "subtract": return gl.FUNC_SUBTRACT;
    case "reverse-subtract": return gl.FUNC_REVERSE_SUBTRACT;
    case "min": return gl.MIN;
    case "max": return gl.MAX;
    default: return gl.FUNC_ADD;
  }
}

function stencilOp(gl: GL, o: GPUStencilOperation | undefined): number {
  switch (o) {
    case "zero": return gl.ZERO;
    case "replace": return gl.REPLACE;
    case "invert": return gl.INVERT;
    case "increment-clamp": return gl.INCR;
    case "decrement-clamp": return gl.DECR;
    case "increment-wrap": return gl.INCR_WRAP;
    case "decrement-wrap": return gl.DECR_WRAP;
    default: return gl.KEEP;
  }
}

// ─── Passes and encoders ──────────────────────────────────────────────

interface PassState {
  pipeline: GLRenderPipeline | null;
  groups: (GLBindGroup | null)[];
  offsets: (readonly number[] | undefined)[];
  vertex: ({ buffer: GLBuffer; offset: number } | null)[];
  index: { buffer: GLBuffer; format: GPUIndexFormat; offset: number } | null;
  stencilRef: number;
  blend: readonly number[];
  applied: GLRenderPipeline | null;
  hasStencil: boolean;
  hasDepth: boolean;
  /** The pass's framebuffer and draw buffers (drawn to again after a draw onto storage textures). */
  fbo: WebGLFramebuffer;
  buffers: number[];
}

type PassCmd = (st: PassState) => void;

export class GLRenderPass {
  readonly __wgl = "pass";
  label: string;
  readonly _cmds: PassCmd[] = [];
  /** The bind groups the pass sets (their textures' encodings are settled before it starts). */
  readonly _groups = new Set<GLBindGroup>();
  _ended = false;

  constructor(readonly _dev: GLDevice, readonly _desc: GPURenderPassDescriptor) {
    this.label = _desc.label ?? "";
  }

  setPipeline(p: GLRenderPipeline): void { this._cmds.push((st) => { st.pipeline = p; }); }
  setBindGroup(index: number, group: GLBindGroup | null, offsets?: Iterable<number> | Uint32Array, start?: number, length?: number): void {
    let dyn: number[] | undefined;
    if (offsets !== undefined) {
      const all = [...offsets];
      dyn = start !== undefined ? all.slice(start, start + (length ?? all.length - start)) : all;
    }
    if (group !== null) this._groups.add(group);
    this._cmds.push((st) => { st.groups[index] = group; st.offsets[index] = dyn; });
  }
  setVertexBuffer(slot: number, buffer: GLBuffer | null, offset = 0): void {
    this._cmds.push((st) => { st.vertex[slot] = buffer === null ? null : { buffer, offset }; });
  }
  setIndexBuffer(buffer: GLBuffer, format: GPUIndexFormat, offset = 0): void {
    this._cmds.push((st) => { st.index = { buffer, format, offset }; });
  }
  setViewport(x: number, y: number, w: number, h: number, minDepth: number, maxDepth: number): void {
    const gl = this._dev.gl;
    this._cmds.push(() => { gl.viewport(x, y, w, h); gl.depthRange(minDepth, maxDepth); });
  }
  setScissorRect(x: number, y: number, w: number, h: number): void {
    const gl = this._dev.gl;
    this._cmds.push(() => { gl.enable(gl.SCISSOR_TEST); gl.scissor(x, y, w, h); });
  }
  setBlendConstant(c: GPUColor): void {
    const a = Array.isArray(c) || Symbol.iterator in (c as object) ? [...(c as Iterable<number>)] : [(c as GPUColorDict).r, (c as GPUColorDict).g, (c as GPUColorDict).b, (c as GPUColorDict).a];
    const gl = this._dev.gl;
    this._cmds.push(() => { gl.blendColor(a[0]!, a[1]!, a[2]!, a[3]!); });
  }
  setStencilReference(ref: number): void { this._cmds.push((st) => { st.stencilRef = ref; st.applied = null; }); }

  draw(vertexCount: number, instanceCount = 1, firstVertex = 0, firstInstance = 0): void {
    const dev = this._dev;
    this._cmds.push((st) => {
      if (vertexCount === 0 || instanceCount === 0) return;
      const p = dev._applyDraw(st, 0, firstInstance);
      if (p === null) return;
      const gl = dev.gl;
      const call = (): void => {
        if (instanceCount === 1 && !p._attrs.some((a) => a.instance)) gl.drawArrays(p._topology, firstVertex, vertexCount);
        else gl.drawArraysInstanced(p._topology, firstVertex, vertexCount, instanceCount);
      };
      call();
      if (p._stores.length > 0) dev._drawStores(st, p, call);
    });
  }
  drawIndexed(indexCount: number, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0): void {
    const dev = this._dev;
    this._cmds.push((st) => {
      if (indexCount === 0 || instanceCount === 0) return;
      const p = dev._applyDraw(st, baseVertex, firstInstance);
      if (p === null || st.index === null) return;
      const gl = dev.gl;
      const u32 = st.index.format === "uint32";
      const offset = st.index.offset + firstIndex * (u32 ? 4 : 2);
      const call = (): void => gl.drawElementsInstanced(p._topology, indexCount, u32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, offset, instanceCount);
      call();
      if (p._stores.length > 0) dev._drawStores(st, p, call);
    });
  }
  drawIndirect(buffer: GLBuffer, offset: number): void {
    const dev = this._dev;
    this._cmds.push((st) => {
      if (buffer._mirror === null) fail(`drawIndirect: buffer "${buffer.label}" has no INDIRECT usage`);
      const a = new Uint32Array(buffer._mirror.buffer, buffer._mirror.byteOffset + offset, 4);
      if (a[0] === 0 || a[1] === 0) return;
      const p = dev._applyDraw(st, 0, a[3]!);
      if (p === null) return;
      const call = (): void => dev.gl.drawArraysInstanced(p._topology, a[2]!, a[0]!, a[1]!);
      call();
      if (p._stores.length > 0) dev._drawStores(st, p, call);
    });
  }
  drawIndexedIndirect(buffer: GLBuffer, offset: number): void {
    const dev = this._dev;
    this._cmds.push((st) => {
      if (buffer._mirror === null) fail(`drawIndexedIndirect: buffer "${buffer.label}" has no INDIRECT usage`);
      const a = new Uint32Array(buffer._mirror.buffer, buffer._mirror.byteOffset + offset, 5);
      if (a[0] === 0 || a[1] === 0 || st.index === null) return;
      const p = dev._applyDraw(st, a[3]! | 0, a[4]!);
      if (p === null) return;
      const gl = dev.gl;
      const u32 = st.index.format === "uint32";
      const index = st.index;
      const call = (): void => gl.drawElementsInstanced(p._topology, a[0]!, u32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, index.offset + a[2]! * (u32 ? 4 : 2), a[1]!);
      call();
      if (p._stores.length > 0) dev._drawStores(st, p, call);
    });
  }
  pushDebugGroup(): void { /* nothing */ }
  popDebugGroup(): void { /* nothing */ }
  insertDebugMarker(): void { /* nothing */ }
  end(): void { this._ended = true; }
}

type EncoderCmd = () => void;

export class GLCommandBuffer {
  readonly __wgl = "commands";
  constructor(readonly _cmds: readonly EncoderCmd[], readonly label: string) {}
}

export class GLCommandEncoder {
  readonly __wgl = "encoder";
  label: string;
  private readonly _cmds: EncoderCmd[] = [];

  constructor(readonly _dev: GLDevice, desc?: GPUCommandEncoderDescriptor) { this.label = desc?.label ?? ""; }

  beginRenderPass(desc: GPURenderPassDescriptor): GLRenderPass {
    const pass = new GLRenderPass(this._dev, desc);
    this._cmds.push(() => this._dev._runPass(pass));
    return pass;
  }
  beginComputePass(desc?: GPUComputePassDescriptor): GLComputePass {
    // (a compute pass is drawn: see ./compute.ts)
    return new GLComputePass(this._dev, desc?.label ?? "", (cmd) => this._cmds.push(cmd));
  }
  copyBufferToBuffer(src: GLBuffer, a: number | GLBuffer, b?: GLBuffer | number, c?: number, d?: number): void {
    // (source, sourceOffset, destination, destinationOffset, size) or (source, destination, size?)
    let srcOffset = 0, dst: GLBuffer, dstOffset = 0, size: number;
    if (typeof a === "number") { srcOffset = a; dst = b as GLBuffer; dstOffset = c ?? 0; size = d ?? src.size - srcOffset; }
    else { dst = a; size = (b as number | undefined) ?? src.size; }
    this._cmds.push(() => this._dev._copyBufferToBuffer(src, srcOffset, dst, dstOffset, size));
  }
  copyTextureToTexture(src: GPUTexelCopyTextureInfo, dst: GPUTexelCopyTextureInfo, size: GPUExtent3D): void {
    this._cmds.push(() => this._dev._copyTextureToTexture(src, dst, sizeOf(size)));
  }
  copyTextureToBuffer(src: GPUTexelCopyTextureInfo, dst: GPUTexelCopyBufferInfo, size: GPUExtent3D): void {
    this._cmds.push(() => this._dev._copyTextureToBuffer(src, dst, sizeOf(size)));
  }
  copyBufferToTexture(src: GPUTexelCopyBufferInfo, dst: GPUTexelCopyTextureInfo, size: GPUExtent3D): void {
    this._cmds.push(() => this._dev._copyBufferToTexture(src, dst, sizeOf(size)));
  }
  clearBuffer(buffer: GLBuffer, offset = 0, size?: number): void {
    this._cmds.push(() => {
      const n = size ?? buffer.size - offset;
      this._dev.queue.writeBuffer(buffer as unknown as GPUBuffer, offset, new Uint8Array(n).buffer, 0, n);
    });
  }
  pushDebugGroup(): void { /* nothing */ }
  popDebugGroup(): void { /* nothing */ }
  insertDebugMarker(): void { /* nothing */ }
  finish(desc?: GPUCommandBufferDescriptor): GLCommandBuffer { return new GLCommandBuffer(this._cmds, desc?.label ?? this.label); }
}

// ─── Queue ────────────────────────────────────────────────────────────

function bytesOf(data: BufferSource | SharedArrayBuffer, dataOffset: number | undefined, size: number | undefined): { buffer: ArrayBufferLike; offset: number; length: number } {
  if (ArrayBuffer.isView(data)) {
    const bpe = (data as { BYTES_PER_ELEMENT?: number }).BYTES_PER_ELEMENT ?? 1;
    const offset = data.byteOffset + (dataOffset ?? 0) * bpe;
    const length = size !== undefined ? size * bpe : data.byteLength - (dataOffset ?? 0) * bpe;
    return { buffer: data.buffer, offset, length };
  }
  const offset = dataOffset ?? 0;
  return { buffer: data as ArrayBufferLike, offset, length: size ?? (data as ArrayBuffer).byteLength - offset };
}

export class GLQueue {
  readonly __wgl = "queue";
  label = "";
  constructor(readonly _dev: GLDevice) {}

  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource | SharedArrayBuffer, dataOffset?: number, size?: number): void {
    const b = buffer as unknown as GLBuffer;
    const src = bytesOf(data, dataOffset, size);
    if (src.length === 0) return;
    const gl = this._dev.gl;
    if (b._mirror !== null) b._mirror.set(new Uint8Array(src.buffer, src.offset, src.length), bufferOffset);
    if (b._gl !== null) {
      const target = b._isElement ? gl.ELEMENT_ARRAY_BUFFER : gl.COPY_WRITE_BUFFER;
      if (b._isElement) gl.bindVertexArray(null);
      gl.bindBuffer(target, b._gl);
      gl.bufferSubData(target, bufferOffset, new Uint8Array(src.buffer, src.offset, src.length));
      gl.bindBuffer(target, null);
      if (b._tex === null) return;
    }
    this._dev._writeStorage(b, bufferOffset, src.buffer, src.offset, src.length);
  }

  writeTexture(dst: GPUTexelCopyTextureInfo, data: BufferSource | SharedArrayBuffer, layout: GPUTexelCopyBufferLayout, size: GPUExtent3D): void {
    const src = bytesOf(data, undefined, undefined);
    const [w, h, d] = sizeOf(size);
    this._dev._upload(dst, w, h, d, layout, (fmt, off, len) => typedArrayOf(fmt.array, src.buffer, src.offset + off, len), null);
  }

  copyExternalImageToTexture(source: GPUCopyExternalImageSourceInfo, dst: GPUCopyExternalImageDestInfo, size: GPUExtent3D): void {
    const dev = this._dev;
    const gl = dev.gl;
    const [w, h] = sizeOf(size);
    const tex = dst.texture as unknown as GLTexture;
    dev._encoding(tex, tex.format, true);
    const origin = originOf(dst.origin);
    const so = source.origin as { x?: number; y?: number } | number[] | undefined;
    const sx = Array.isArray(so) ? so[0] ?? 0 : so?.x ?? 0;
    const sy = Array.isArray(so) ? so[1] ?? 0 : so?.y ?? 0;
    let image = source.source as TexImageSource;
    const iw = (image as { width: number }).width, ih = (image as { height: number }).height;
    if (sx !== 0 || sy !== 0 || w !== iw || h !== ih) {
      // a part of the image: through a canvas, texSubImage2D takes whole sources only
      const c = new OffscreenCanvas(w, h);
      c.getContext("2d")!.drawImage(image as CanvasImageSource, sx, sy, w, h, 0, 0, w, h);
      image = c;
    }
    dev._unpackDefaults();
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, source.flipY === true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, dst.premultipliedAlpha === true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.activeTexture(gl.TEXTURE0 + dev.scratchUnit);
    gl.bindTexture(tex._target, tex._tex);
    const level = dst.mipLevel ?? 0;
    if (tex._target === gl.TEXTURE_2D) gl.texSubImage2D(gl.TEXTURE_2D, level, origin[0], origin[1], tex._fmt.format, tex._fmt.type, image);
    else if (tex._target === gl.TEXTURE_CUBE_MAP) gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + origin[2], level, origin[0], origin[1], tex._fmt.format, tex._fmt.type, image);
    else gl.texSubImage3D(tex._target, level, origin[0], origin[1], origin[2], w, h, 1, tex._fmt.format, tex._fmt.type, image);
    gl.bindTexture(tex._target, null);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    dev._touched(tex);
  }

  submit(buffers: Iterable<GPUCommandBuffer>): void {
    const dev = this._dev;
    for (const b of buffers) for (const cmd of (b as unknown as GLCommandBuffer)._cmds) cmd();
    dev._present();
  }

  onSubmittedWorkDone(): Promise<undefined> { return this._dev._settle().then(() => undefined); }
}

function originOf(o: GPUOrigin3D | undefined): [number, number, number] {
  if (o === undefined) return [0, 0, 0];
  if (Array.isArray(o) || Symbol.iterator in (o as object)) {
    const a = [...(o as Iterable<number>)];
    return [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0];
  }
  const d = o as GPUOrigin3DDict;
  return [d.x ?? 0, d.y ?? 0, d.z ?? 0];
}

// ─── Canvas ───────────────────────────────────────────────────────────

/** What `canvas.getContext("webgpu")` is on this device: `device.canvasContext(canvas)`. */
export class GLCanvasContext {
  readonly __wgl = "canvas";
  private _texture: GLTexture | null = null;
  private _format: GPUTextureFormat = "rgba8unorm";
  private _bitmap: ImageBitmapRenderingContext | null = null;
  private _viewFormats: GPUTextureFormat[] = [];
  _dirty = false;

  constructor(readonly _dev: GLDevice, readonly canvas: HTMLCanvasElement | OffscreenCanvas) {
    if (canvas !== _dev.canvas) {
      const ctx = (canvas as HTMLCanvasElement).getContext("bitmaprenderer");
      if (ctx === null) fail("this canvas already has another context; give it to requestWebGL2Device({ canvas }) or use a fresh one");
      this._bitmap = ctx as ImageBitmapRenderingContext;
    }
  }

  configure(config: { format?: GPUTextureFormat; device?: unknown; alphaMode?: string; viewFormats?: Iterable<GPUTextureFormat>; usage?: number }): void {
    this._format = config.format ?? "rgba8unorm";
    this._viewFormats = [...(config.viewFormats ?? [])];
    this._drop();
  }
  unconfigure(): void { this._drop(); }
  getConfiguration(): { format: GPUTextureFormat } { return { format: this._format }; }

  private _drop(): void {
    if (this._texture !== null) { this._texture.destroy(); this._texture = null; }
  }

  getCurrentTexture(): GLTexture {
    const w = Math.max(1, this.canvas.width), h = Math.max(1, this.canvas.height);
    if (this._texture === null || this._texture.width !== w || this._texture.height !== h) {
      this._drop();
      this._texture = new GLTexture(this._dev, { size: [w, h, 1], format: this._format, viewFormats: this._viewFormats, usage: 0x10 | 4 | 1, label: "canvas" });
      this._texture._canvas = this;
    }
    return this._texture;
  }

  /** Put the current texture on the canvas (row 0 is the top row: flipped on the way). */
  _present(): void {
    this._dirty = false;
    const t = this._texture;
    if (t === null || t._tex === null) return;
    const dev = this._dev;
    const gl = dev.gl;
    // (the canvas shows the bytes of the texture's own format)
    dev._encoding(t, t.format, true);
    const target = dev.canvas;
    if (target.width !== t.width || target.height !== t.height) { target.width = t.width; target.height = t.height; }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, dev._scratchFbo);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t._tex, 0);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.blitFramebuffer(0, 0, t.width, t.height, 0, t.height, t.width, 0, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    dev._stateLost();
    if (this._bitmap !== null) {
      const bitmap = (target as OffscreenCanvas).transferToImageBitmap();
      this._bitmap.transferFromImageBitmap(bitmap);
    }
  }
}

// ─── Device ───────────────────────────────────────────────────────────

export interface WebGL2DeviceOptions {
  /** The canvas whose context the device is. Default: an OffscreenCanvas; canvases are then presented to through a bitmap. */
  readonly canvas?: HTMLCanvasElement | OffscreenCanvas;
  readonly powerPreference?: WebGLPowerPreference;
  readonly label?: string;
}

export class GLDevice extends EventTarget {
  readonly __wombatBackend = "webgl2";
  label: string;
  readonly gl: GL;
  readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  readonly queue: GLQueue;
  readonly limits: Record<string, number>;
  readonly features: ReadonlySet<string>;
  readonly adapterInfo: { vendor: string; architecture: string; device: string; description: string };
  readonly lost: Promise<GPUDeviceLostInfo>;
  /** Texels in a row of a storage buffer's texture (a power of two). */
  readonly storageWidth: number;
  readonly storageWidthLog2: number;
  readonly maxTextureSize: number;
  /** A texture unit no pipeline uses: uploads and creation bind there. */
  readonly scratchUnit: number;
  readonly _scratchFbo: WebGLFramebuffer;
  readonly _scratchFbo2: WebGLFramebuffer;
  /** Draws onto the storage textures a fragment stage stores to (GLRenderPipeline._stores). */
  _storeFbo: WebGLFramebuffer | null = null;
  readonly _aniso: EXT_texture_filter_anisotropic | null;
  readonly _maxAniso: number;
  private readonly _indexedBlend: { enableiOES(t: number, i: number): void; disableiOES(t: number, i: number): void; blendEquationSeparateiOES(i: number, a: number, b: number): void; blendFuncSeparateiOES(i: number, a: number, b: number, c: number, d: number): void; colorMaskiOES(i: number, r: boolean, g: boolean, b: boolean, a: boolean): void } | null;
  private readonly _programs = new Map<string, Program>();
  private readonly _fbos = new Map<string, { fbo: WebGLFramebuffer; textures: number[] }>();
  private readonly _canvases = new Map<object, GLCanvasContext>();
  private _program: WebGLProgram | null = null;
  private _destroyed = false;

  constructor(options: WebGL2DeviceOptions = {}) {
    super();
    this.label = options.label ?? "";
    this.canvas = options.canvas ?? new OffscreenCanvas(1, 1);
    const gl = (this.canvas as HTMLCanvasElement).getContext("webgl2", {
      alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false,
      preserveDrawingBuffer: false, powerPreference: options.powerPreference ?? "high-performance",
    }) as GL | null;
    if (gl === null) fail("no WebGL2 context");
    (this.canvas as { __wombatGL?: WebGL2RenderingContext }).__wombatGL = gl;
    this.gl = gl;
    gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("EXT_color_buffer_half_float");
    const floatLinear = gl.getExtension("OES_texture_float_linear") !== null;
    this._aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    this._maxAniso = this._aniso !== null ? gl.getParameter(this._aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number : 1;
    this._indexedBlend = gl.getExtension("OES_draw_buffers_indexed") as GLDevice["_indexedBlend"];
    gl.getExtension("WEBGL_provoking_vertex")?.provokingVertexWEBGL(0x8e4d /* FIRST_VERTEX_CONVENTION */);

    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    this.storageWidthLog2 = this.maxTextureSize >= 4096 ? 12 : 11;
    this.storageWidth = 1 << this.storageWidthLog2;
    const units = gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) as number;
    this.scratchUnit = units - 1;
    this._scratchFbo = gl.createFramebuffer()!;
    this._scratchFbo2 = gl.createFramebuffer()!;
    const maxStorage = Math.min(this.storageWidth * this.maxTextureSize * 16, 0x7fffffff - 15);
    this.limits = {
      maxTextureDimension1D: this.maxTextureSize,
      maxTextureDimension2D: this.maxTextureSize,
      maxTextureDimension3D: gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number,
      maxTextureArrayLayers: gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS) as number,
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      maxSampledTexturesPerShaderStage: Math.min(16, gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) as number),
      maxSamplersPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 0,
      maxUniformBuffersPerShaderStage: Math.min(12, gl.getParameter(gl.MAX_VERTEX_UNIFORM_BLOCKS) as number),
      maxUniformBufferBindingSize: gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) as number,
      maxStorageBufferBindingSize: maxStorage,
      maxBufferSize: maxStorage,
      minUniformBufferOffsetAlignment: gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT) as number,
      minStorageBufferOffsetAlignment: 16,
      maxVertexBuffers: 8,
      maxVertexAttributes: gl.getParameter(gl.MAX_VERTEX_ATTRIBS) as number,
      maxVertexBufferArrayStride: 2048,
      maxInterStageShaderVariables: Math.min(16, (gl.getParameter(gl.MAX_VARYING_VECTORS) as number) - 1),
      maxColorAttachments: Math.min(8, gl.getParameter(gl.MAX_DRAW_BUFFERS) as number),
      maxColorAttachmentBytesPerSample: 64,
      maxComputeWorkgroupStorageSize: 0,
      maxComputeInvocationsPerWorkgroup: 0,
      maxComputeWorkgroupSizeX: 0, maxComputeWorkgroupSizeY: 0, maxComputeWorkgroupSizeZ: 0,
      maxComputeWorkgroupsPerDimension: 0,
    };
    const features = new Set<string>();
    if (floatLinear) features.add("float32-filterable");
    this.features = features;
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = dbg !== null ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
    const vendor = dbg !== null ? String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)) : String(gl.getParameter(gl.VENDOR));
    this.adapterInfo = { vendor, architecture: "", device: renderer, description: `WebGL2: ${renderer}` };
    this.queue = new GLQueue(this);
    this.lost = new Promise((resolve) => {
      (this.canvas as HTMLCanvasElement).addEventListener("webglcontextlost", (e) => {
        e.preventDefault();
        (this.gl as { __wombatLostSeen?: boolean }).__wombatLostSeen = true;
        resolve({ reason: this._destroyed ? "destroyed" : "unknown", message: "WebGL context lost" } as GPUDeviceLostInfo);
      });
    });
  }

  // ── creation

  createBuffer(desc: GPUBufferDescriptor): GLBuffer { return new GLBuffer(this, desc); }
  createTexture(desc: GPUTextureDescriptor): GLTexture { return new GLTexture(this, desc); }
  createSampler(desc?: GPUSamplerDescriptor): GLSampler { return new GLSampler(this, desc); }
  createBindGroupLayout(desc: GPUBindGroupLayoutDescriptor): GLBindGroupLayout { return new GLBindGroupLayout(desc); }
  createPipelineLayout(desc: GPUPipelineLayoutDescriptor): GLPipelineLayout { return new GLPipelineLayout(desc); }
  createBindGroup(desc: GPUBindGroupDescriptor): GLBindGroup { return new GLBindGroup(desc); }
  createShaderModule(desc: GPUShaderModuleDescriptor): GLShaderModule { return new GLShaderModule(desc, this.gl); }
  createRenderPipeline(desc: GPURenderPipelineDescriptor): GLRenderPipeline { return new GLRenderPipeline(this, desc); }
  async createRenderPipelineAsync(desc: GPURenderPipelineDescriptor): Promise<GLRenderPipeline> { return new GLRenderPipeline(this, desc); }
  createComputePipeline(desc: GPUComputePipelineDescriptor): GLComputePipeline { return new GLComputePipeline(this, desc); }
  async createComputePipelineAsync(desc: GPUComputePipelineDescriptor): Promise<GLComputePipeline> { return new GLComputePipeline(this, desc); }
  createCommandEncoder(desc?: GPUCommandEncoderDescriptor): GLCommandEncoder { return new GLCommandEncoder(this, desc); }
  // Error scopes. Most mistakes THROW on this device, where they are made
  // (there is no validation layer to defer them to); what WebGPU reports
  // for a resource that could not be created goes through here.
  private readonly _scopes: { filter: string; error: { message: string } | null }[] = [];
  onuncapturederror: ((e: { error: { message: string } }) => void) | null = null;
  pushErrorScope(filter: string): void { this._scopes.push({ filter, error: null }); }
  async popErrorScope(): Promise<GPUError | null> {
    const s = this._scopes.pop();
    return (s?.error ?? null) as GPUError | null;
  }
  _reportError(kind: "validation" | "out-of-memory", message: string): void {
    for (let i = this._scopes.length - 1; i >= 0; i--) {
      const s = this._scopes[i]!;
      if (s.filter !== kind) continue;
      s.error ??= { message };
      return;
    }
    const e = { error: { message } };
    this.onuncapturederror?.(e);
    this.dispatchEvent(Object.assign(new Event("uncapturederror"), e));
  }

  /** The context a canvas is presented through (in place of `canvas.getContext("webgpu")`). */
  canvasContext(canvas: HTMLCanvasElement | OffscreenCanvas): GLCanvasContext {
    let c = this._canvases.get(canvas);
    if (c === undefined) { c = new GLCanvasContext(this, canvas); this._canvases.set(canvas, c); }
    return c;
  }

  /** A storage buffer's contents as a render target: what a kernel writes into. */
  storageTexture(buffer: GPUBuffer): GPUTexture { return (buffer as unknown as GLBuffer)._storageTexture() as unknown as GPUTexture; }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    // (kept on the context: who wants a device on this canvas again asks it to restore the context)
    const lose = this.gl.getExtension("WEBGL_lose_context");
    (this.gl as { __wombatLose?: WEBGL_lose_context | null }).__wombatLose = lose;
    lose?.loseContext();
  }

  // ── internals

  /** Wait until the GPU has done everything submitted so far. */
  async _settle(): Promise<void> {
    const gl = this.gl;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (sync === null) { gl.finish(); return; }
    gl.flush();
    for (;;) {
      const r = gl.clientWaitSync(sync, 0, 0);
      if (r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED) break;
      if (r === gl.WAIT_FAILED || gl.isContextLost()) break;
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
    gl.deleteSync(sync);
  }

  /** GL state this file caches was changed behind its back. */
  _stateLost(): void { this._program = null; }

  _unpackDefaults(): void {
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_IMAGES, 0);
  }

  _touched(t: GLTexture): void {
    if (t._canvas !== null) t._canvas._dirty = true;
    if (t._buffer !== null && t._buffer._gl !== null) t._buffer._glStale = true;
    if (t._other !== null) t._other.current = false;
    t._version++;
  }

  /**
   * The GL texture a view that is not its texture's own shape is sampled from: the view's layers, copied
   * into a texture of the view's dimension. Copied again when the texture has changed since.
   */
  _shape(view: GLTextureView): { tex: WebGLTexture; target: number } {
    const gl = this.gl;
    const tex = view.texture;
    const key = view._shapeKey!, target = view._shapeTarget, count = view.arrayLayerCount;
    if (target === 0 || tex._rb !== null || tex._target === gl.TEXTURE_3D || target === gl.TEXTURE_3D
      || (target === gl.TEXTURE_CUBE_MAP && (count !== 6 || tex.width !== tex.height)) || (target === gl.TEXTURE_2D && count !== 1)) {
      fail(`texture "${tex.label}": a view of dimension ${view.dimension} over ${count} layer(s) from ${view.baseArrayLayer} is not possible`);
    }
    tex._shapes ??= new Map();
    let sh = tex._shapes.get(key);
    if (sh !== undefined && sh.stored !== tex._stored) { gl.deleteTexture(sh.tex); sh = undefined; }
    gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
    if (sh === undefined) {
      sh = { tex: gl.createTexture()!, target, stored: tex._stored, version: -1 };
      gl.bindTexture(target, sh.tex);
      if (target === gl.TEXTURE_2D_ARRAY) gl.texStorage3D(target, tex.mipLevelCount, tex._fmt.internal, tex.width, tex.height, count);
      else gl.texStorage2D(target, tex.mipLevelCount, tex._fmt.internal, tex.width, tex.height);
      gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, tex.mipLevelCount > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST);
      gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      tex._shapes.set(key, sh);
    }
    if (sh.version === tex._version) return sh;
    sh.version = tex._version;
    const point = this._attachmentPoint(tex);
    const color = point === gl.COLOR_ATTACHMENT0;
    const mask = color ? gl.COLOR_BUFFER_BIT : point === gl.DEPTH_ATTACHMENT ? gl.DEPTH_BUFFER_BIT : gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT;
    gl.disable(gl.SCISSOR_TEST);
    gl.depthMask(true);
    gl.stencilMask(0xff);
    gl.bindTexture(target, sh.tex);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._scratchFbo);
    if (color) gl.readBuffer(gl.COLOR_ATTACHMENT0);
    for (let level = 0; level < tex.mipLevelCount; level++) {
      const w = Math.max(1, tex.width >> level), h = Math.max(1, tex.height >> level);
      for (let i = 0; i < count; i++) {
        this._attach(gl.READ_FRAMEBUFFER, point, tex, level, view.baseArrayLayer + i);
        if (level === 0 && i === 0 && gl.checkFramebufferStatus(gl.READ_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          this._detach(gl.READ_FRAMEBUFFER, point);
          gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
          fail(`texture "${tex.label}" (${tex.format}): a view of dimension ${view.dimension} needs a copy, and this format cannot be copied on this device`);
        }
        if (color) {
          // (bytes as they are: no conversion between two storages of one format)
          if (target === gl.TEXTURE_2D_ARRAY) gl.copyTexSubImage3D(target, level, 0, 0, i, 0, 0, w, h);
          else gl.copyTexSubImage2D(target === gl.TEXTURE_CUBE_MAP ? gl.TEXTURE_CUBE_MAP_POSITIVE_X + i : target, level, 0, 0, 0, 0, w, h);
        } else {
          gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this._scratchFbo2);
          if (target === gl.TEXTURE_2D_ARRAY) gl.framebufferTextureLayer(gl.DRAW_FRAMEBUFFER, point, sh.tex, level, i);
          else gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, point, target === gl.TEXTURE_CUBE_MAP ? gl.TEXTURE_CUBE_MAP_POSITIVE_X + i : target, sh.tex, level);
          gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, mask, gl.NEAREST);
          this._detach(gl.DRAW_FRAMEBUFFER, point);
        }
      }
    }
    this._detach(gl.READ_FRAMEBUFFER, point);
    gl.bindTexture(target, null);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    this._stateLost();
    return sh;
  }

  private _recodeProgram: { program: WebGLProgram; level: WebGLUniformLocation | null; decode: WebGLUniformLocation | null } | null = null;

  /**
   * Make the storage of `tex` the one in `format` (its own format or the sRGB twin it names in viewFormats).
   * `keep`: the image is needed there (false: all of it is about to be written). The two storages hold the
   * same BYTES, as two views of one texture do on WebGPU: the image is taken over by a pass that undoes
   * what sampling the one and writing the other do to it.
   */
  _encoding(tex: GLTexture, format: GPUTextureFormat, keep: boolean): void {
    const o = tex._other;
    if (o === null || tex._stored === format || tex._invalid || tex._destroyed) return;
    const gl = this.gl;
    if (!o.made) {
      o.made = true;
      if (tex._rb !== null) {
        o.rb = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, o.rb);
        gl.renderbufferStorageMultisample(gl.RENDERBUFFER, Math.min(tex.sampleCount, gl.getParameter(gl.MAX_SAMPLES) as number), o.fmt.internal, tex.width, tex.height);
        gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      } else {
        o.tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
        gl.bindTexture(gl.TEXTURE_2D, o.tex);
        gl.texStorage2D(gl.TEXTURE_2D, tex.mipLevelCount, o.fmt.internal, tex.width, tex.height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, tex.mipLevelCount > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
    }
    if (keep && !o.current) {
      if (tex._rb !== null) this._reportError("validation", `texture "${tex.label}": the samples of a multisampled texture cannot be taken from one of its formats to the other on WebGL2 (a pass through the other format's view has to clear it)`);
      else this._recode(tex, o.tex!);
    }
    const t = tex._tex, r = tex._rb, f = tex._fmt, s = tex._stored;
    tex._tex = o.tex; tex._rb = o.rb; tex._fmt = o.fmt; tex._stored = o.format;
    o.tex = t; o.rb = r; o.fmt = f; o.format = s;
    o.current = keep;
  }

  /** The image of `tex`'s storage into `to`, its storage in the other encoding, byte for byte. */
  private _recode(tex: GLTexture, to: WebGLTexture): void {
    const gl = this.gl;
    if (this._recodeProgram === null) {
      const make = (type: number, code: string): WebGLShader => {
        const sh = gl.createShader(type)!;
        gl.shaderSource(sh, code); gl.compileShader(sh);
        return sh;
      };
      const program = gl.createProgram()!;
      gl.attachShader(program, make(gl.VERTEX_SHADER, `#version 300 es
void main() { gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }`));
      gl.attachShader(program, make(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;
uniform highp sampler2D src;
uniform int level;
uniform int decode;
out vec4 o;
vec3 enc(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
vec3 dec(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
void main() {
    vec4 c = texelFetch(src, ivec2(gl_FragCoord.xy), level);
    o = vec4(decode != 0 ? dec(c.rgb) : enc(c.rgb), c.a);
}`));
      gl.linkProgram(program);
      if (!(gl.getProgramParameter(program, gl.LINK_STATUS) as boolean) && !gl.isContextLost()) fail(`the sRGB twin pass does not link: ${gl.getProgramInfoLog(program) ?? ""}`);
      gl.useProgram(program);
      gl.uniform1i(gl.getUniformLocation(program, "src"), this.scratchUnit);
      this._recodeProgram = { program, level: gl.getUniformLocation(program, "level"), decode: gl.getUniformLocation(program, "decode") };
    }
    const prog = this._recodeProgram;
    gl.useProgram(prog.program);
    // Sampling an sRGB storage decodes: encode again, and the other storage gets the bytes. Writing to an sRGB
    // storage encodes: decode before, and it gets the bytes of the other.
    gl.uniform1i(prog.decode, /-srgb$/.test(tex._stored) ? 0 : 1);
    gl.bindVertexArray(null);
    gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST); gl.disable(gl.CULL_FACE);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
    gl.bindTexture(gl.TEXTURE_2D, tex._tex);
    gl.bindSampler(this.scratchUnit, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, tex.mipLevelCount - 1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._scratchFbo2);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    for (let level = 0; level < tex.mipLevelCount; level++) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, to, level);
      gl.viewport(0, 0, Math.max(1, tex.width >> level), Math.max(1, tex.height >> level));
      gl.uniform1i(prog.level, level);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this._stateLost();
  }

  _present(): void {
    for (const c of this._canvases.values()) if (c._dirty) c._present();
  }

  _forgetTexture(t: GLTexture): void {
    for (const [key, entry] of this._fbos) {
      if (entry.textures.includes(t.id)) { this.gl.deleteFramebuffer(entry.fbo); this._fbos.delete(key); }
    }
  }

  // ── storage buffers as textures

  /** Rectangles of the texture that the texel range [first, first + count) covers, in order. */
  private _pieces(first: number, count: number, each: (x: number, y: number, w: number, h: number, done: number) => void): void {
    const W = this.storageWidth;
    let done = 0;
    let x = first % W, y = Math.floor(first / W);
    if (x !== 0) {
      const w = Math.min(W - x, count);
      each(x, y, w, 1, 0);
      done = w; x = 0; y++;
    }
    const rows = Math.floor((count - done) / W);
    if (rows > 0) { each(0, y, W, rows, done); done += rows * W; y += rows; }
    if (done < count) each(0, y, count - done, 1, done);
  }

  _writeStorage(b: GLBuffer, offset: number, src: ArrayBufferLike, srcOffset: number, length: number): void {
    const gl = this.gl;
    const tb = b._texelBytes;
    if (offset % 4 !== 0 || length % 4 !== 0) fail(`write to storage buffer "${b.label}" at ${offset}+${length}: must be in multiples of 4 bytes`);
    if (length === 0) return;
    if (offset % tb !== 0 || length % tb !== 0) {
      // Part of a four-word texel at one end or both. Those words are written
      // one by one, as a clear of that texel with the other channels masked
      // (nothing is read back); what lies between goes up as whole texels.
      const all = srcOffset % 4 === 0 ? new Uint32Array(src, srcOffset, length / 4) : new Uint32Array((src as ArrayBuffer).slice(srcOffset, srcOffset + length));
      const w0 = offset / 4, w1 = w0 + all.length;
      const mid0 = Math.min(w1, Math.ceil(w0 / 4) * 4), mid1 = Math.max(mid0, Math.floor(w1 / 4) * 4);
      const W = this.storageWidth;
      const value = new Uint32Array(4);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this._scratchFbo);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, b._tex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      gl.enable(gl.SCISSOR_TEST);
      const word = (w: number): void => {
        const t = w >> 2, c = w & 3;
        value[c] = all[w - w0]!;
        gl.scissor(t % W, Math.floor(t / W), 1, 1);
        gl.colorMask(c === 0, c === 1, c === 2, c === 3);
        gl.clearBufferuiv(gl.COLOR, 0, value);
      };
      for (let w = w0; w < mid0; w++) word(w);
      for (let w = mid1; w < w1; w++) word(w);
      gl.colorMask(true, true, true, true);
      gl.disable(gl.SCISSOR_TEST);
      gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      this._stateLost();
      if (mid1 > mid0) this._writeStorage(b, mid0 * 4, all.buffer, all.byteOffset + (mid0 - w0) * 4, (mid1 - mid0) * 4);
      return;
    }
    const data = srcOffset % 4 === 0 ? new Uint32Array(src, srcOffset, length / 4) : new Uint32Array((src as ArrayBuffer).slice(srcOffset, srcOffset + length));
    const format = b._texelU32 === 4 ? gl.RGBA_INTEGER : gl.RED_INTEGER;
    this._unpackDefaults();
    gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
    gl.bindTexture(gl.TEXTURE_2D, b._tex);
    this._pieces(offset / tb, length / tb, (x, y, w, h, done) => {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, h, format, gl.UNSIGNED_INT, data, done * b._texelU32);
    });
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Read bytes of a storage buffer (synchronously: this stalls, it is for readbacks). */
  _readStorage(b: GLBuffer, offset: number, out: Uint8Array, outOffset: number, length: number): void {
    const gl = this.gl;
    const tb = b._texelBytes;
    const first = Math.floor(offset / tb);
    const count = Math.ceil((offset + length) / tb) - first;
    const texels = new Uint32Array(count * 4);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._scratchFbo);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, b._tex, 0);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.pixelStorei(gl.PACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    this._pieces(first, count, (x, y, w, h, done) => {
      // RGBA_INTEGER / UNSIGNED_INT is the one pair every unsigned-integer target can be read with
      gl.readPixels(x, y, w, h, gl.RGBA_INTEGER, gl.UNSIGNED_INT, texels, done * 4);
    });
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    let words: Uint32Array;
    if (b._texelU32 === 4) words = texels;
    else {
      words = new Uint32Array(count);
      for (let i = 0; i < count; i++) words[i] = texels[i * 4]!;
    }
    const bytes = new Uint8Array(words.buffer, offset - first * tb, length);
    out.set(bytes, outOffset);
  }

  _copyBufferToBuffer(src: GLBuffer, srcOffset: number, dst: GLBuffer, dstOffset: number, size: number): void {
    const gl = this.gl;
    if (size === 0) return;
    if (src._tex !== null && src._gl !== null) this._refreshGl(src);
    if (src._gl !== null && dst._gl !== null && dst._tex === null) {
      if (dst._isElement) gl.bindVertexArray(null);
      const dt = dst._isElement ? gl.ELEMENT_ARRAY_BUFFER : gl.COPY_WRITE_BUFFER;
      gl.bindBuffer(gl.COPY_READ_BUFFER, src._gl);
      gl.bindBuffer(dt, dst._gl);
      gl.copyBufferSubData(gl.COPY_READ_BUFFER, dt, srcOffset, dstOffset, size);
      gl.bindBuffer(gl.COPY_READ_BUFFER, null);
      gl.bindBuffer(dt, null);
      if (dst._mirror !== null && src._mirror !== null) dst._mirror.set(src._mirror.subarray(srcOffset, srcOffset + size), dstOffset);
      return;
    }
    if (src._tex !== null && dst._tex !== null && src._texelU32 === dst._texelU32) {
      const tb = src._texelBytes;
      if (srcOffset % tb !== 0 || dstOffset % tb !== 0 || size % tb !== 0) fail(`copy between storage buffers "${src.label}" and "${dst.label}": must be in multiples of ${tb} bytes`);
      const W = this.storageWidth;
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._scratchFbo);
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, src._tex, 0);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
      gl.bindTexture(gl.TEXTURE_2D, dst._tex);
      const s0 = srcOffset / tb, d0 = dstOffset / tb, count = size / tb;
      if (s0 % W === d0 % W) {
        this._pieces(d0, count, (x, y, w, h, done) => {
          gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, x, y, x, Math.floor((s0 + done) / W), w, h);
        });
      } else {
        // the rows do not line up: one copy per run that stays in one row of both
        let done = 0;
        while (done < count) {
          const sx = (s0 + done) % W, dx = (d0 + done) % W;
          const w = Math.min(count - done, W - sx, W - dx);
          gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, dx, Math.floor((d0 + done) / W), sx, Math.floor((s0 + done) / W), w, 1);
          done += w;
        }
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      if (dst._mirror !== null) this._readStorage(dst, 0, dst._mirror, 0, dst.size - (dst.size % tb));
      if (dst._gl !== null) dst._glStale = true;
      return;
    }
    // storage ↔ plain buffer, or two texel layouts: through the CPU
    const bytes = new Uint8Array(size);
    if (src._tex !== null) this._readStorage(src, srcOffset, bytes, 0, size);
    else {
      gl.bindBuffer(gl.COPY_READ_BUFFER, src._gl);
      gl.getBufferSubData(gl.COPY_READ_BUFFER, srcOffset, bytes);
      gl.bindBuffer(gl.COPY_READ_BUFFER, null);
    }
    this.queue.writeBuffer(dst as unknown as GPUBuffer, dstOffset, bytes.buffer, 0, size);
  }

  // ── texture transfers

  /** Write rows of texels into a texture: from memory (`bytes`) or from a GL buffer bound as the unpack buffer. */
  _upload(
    dst: GPUTexelCopyTextureInfo, w: number, h: number, d: number, layout: GPUTexelCopyBufferLayout,
    bytes: ((fmt: GLFormat, offset: number, length: number) => ArrayBufferView) | null, unpack: WebGLBuffer | null,
  ): void {
    const gl = this.gl;
    const tex = dst.texture as unknown as GLTexture;
    if (tex._invalid) return;
    this._encoding(tex, tex.format, true);
    if (tex._tex === null) fail(`texture "${tex.label}" cannot be written (it is multisampled or destroyed)`);
    const fmt = tex._fmt;
    const origin = originOf(dst.origin);
    const level = dst.mipLevel ?? 0;
    const offset = layout.offset ?? 0;
    const bytesPerRow = layout.bytesPerRow ?? w * fmt.bytes;
    const rowsPerImage = layout.rowsPerImage ?? h;
    if (bytesPerRow % fmt.bytes !== 0) fail(`writeTexture to "${tex.label}": bytesPerRow ${bytesPerRow} is not a multiple of the texel size ${fmt.bytes}`);
    this._unpackDefaults();
    if (unpack !== null) gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, unpack);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, bytesPerRow / fmt.bytes);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
    gl.bindTexture(tex._target, tex._tex);
    for (let layer = 0; layer < d; layer++) {
      const at = offset + layer * rowsPerImage * bytesPerRow;
      const length = (h - 1) * bytesPerRow + w * fmt.bytes;
      const put = (target: number, z: number | null): void => {
        if (bytes !== null) {
          const view = bytes(fmt, at, length);
          if (z === null) gl.texSubImage2D(target, level, origin[0], origin[1], w, h, fmt.format, fmt.type, view);
          else gl.texSubImage3D(target, level, origin[0], origin[1], z, w, h, 1, fmt.format, fmt.type, view);
        } else if (z === null) gl.texSubImage2D(target, level, origin[0], origin[1], w, h, fmt.format, fmt.type, at);
        else gl.texSubImage3D(target, level, origin[0], origin[1], z, w, h, 1, fmt.format, fmt.type, at);
      };
      if (tex._target === gl.TEXTURE_2D) put(gl.TEXTURE_2D, null);
      else if (tex._target === gl.TEXTURE_CUBE_MAP) put(gl.TEXTURE_CUBE_MAP_POSITIVE_X + origin[2] + layer, null);
      else put(tex._target, origin[2] + layer);
    }
    gl.bindTexture(tex._target, null);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    if (unpack !== null) gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    this._touched(tex);
  }

  private _attach(target: number, point: number, tex: GLTexture, level: number, layer: number): void {
    const gl = this.gl;
    if (tex._rb !== null) gl.framebufferRenderbuffer(target, point, gl.RENDERBUFFER, tex._rb);
    else if (tex._target === gl.TEXTURE_2D) gl.framebufferTexture2D(target, point, gl.TEXTURE_2D, tex._tex, level);
    else if (tex._target === gl.TEXTURE_CUBE_MAP) gl.framebufferTexture2D(target, point, gl.TEXTURE_CUBE_MAP_POSITIVE_X + layer, tex._tex, level);
    else gl.framebufferTextureLayer(target, point, tex._tex, level, layer);
  }

  private _detach(target: number, point: number): void {
    const gl = this.gl;
    gl.framebufferTexture2D(target, point, gl.TEXTURE_2D, null, 0);
    gl.framebufferRenderbuffer(target, point, gl.RENDERBUFFER, null);
  }

  private _attachmentPoint(tex: GLTexture): number {
    const gl = this.gl;
    return tex._fmt.kind === "depth" ? gl.DEPTH_ATTACHMENT : tex._fmt.kind === "depth-stencil" ? gl.DEPTH_STENCIL_ATTACHMENT : gl.COLOR_ATTACHMENT0;
  }

  _copyTextureToTexture(src: GPUTexelCopyTextureInfo, dst: GPUTexelCopyTextureInfo, size: [number, number, number]): void {
    const gl = this.gl;
    const s = src.texture as unknown as GLTexture, d = dst.texture as unknown as GLTexture;
    if (s._invalid || d._invalid) return;
    this._encoding(s, s.format, true);
    this._encoding(d, d.format, true);
    const so = originOf(src.origin), dorg = originOf(dst.origin);
    const [w, h, layers] = size;
    const point = this._attachmentPoint(s);
    const mask = point === gl.COLOR_ATTACHMENT0 ? gl.COLOR_BUFFER_BIT : point === gl.DEPTH_ATTACHMENT ? gl.DEPTH_BUFFER_BIT : gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT;
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.stencilMask(0xff);
    for (let layer = 0; layer < layers; layer++) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._scratchFbo);
      this._attach(gl.READ_FRAMEBUFFER, point, s, src.mipLevel ?? 0, so[2] + layer);
      if (point === gl.COLOR_ATTACHMENT0) gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this._scratchFbo2);
      this._attach(gl.DRAW_FRAMEBUFFER, point, d, dst.mipLevel ?? 0, dorg[2] + layer);
      if (point === gl.COLOR_ATTACHMENT0) gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      gl.blitFramebuffer(so[0], so[1], so[0] + w, so[1] + h, dorg[0], dorg[1], dorg[0] + w, dorg[1] + h, mask, gl.NEAREST);
      this._detach(gl.READ_FRAMEBUFFER, point);
      this._detach(gl.DRAW_FRAMEBUFFER, point);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    this._stateLost();
    this._touched(d);
  }

  _copyTextureToBuffer(src: GPUTexelCopyTextureInfo, dst: GPUTexelCopyBufferInfo, size: [number, number, number]): void {
    const gl = this.gl;
    const tex = src.texture as unknown as GLTexture;
    if (tex._invalid) return;
    this._encoding(tex, tex.format, true);
    const buffer = dst.buffer as unknown as GLBuffer;
    const fmt = tex._fmt;
    if (fmt.kind === "depth" || fmt.kind === "depth-stencil") fail(`reading back the depth texture "${tex.label}" is not possible on this device`);
    const origin = originOf(src.origin);
    const [w, h, layers] = size;
    const bytesPerRow = dst.bytesPerRow ?? w * fmt.bytes;
    const rowsPerImage = dst.rowsPerImage ?? h;
    // read as 4 channels of the format's class (always allowed), then keep the format's channels
    const cls = fmt.kind === "uint" ? { format: gl.RGBA_INTEGER, type: gl.UNSIGNED_INT, make: (n: number) => new Uint32Array(n) }
      : fmt.kind === "sint" ? { format: gl.RGBA_INTEGER, type: gl.INT, make: (n: number) => new Int32Array(n) }
      : fmt.array === "u8" ? { format: gl.RGBA, type: gl.UNSIGNED_BYTE, make: (n: number) => new Uint8Array(n) }
      : { format: gl.RGBA, type: gl.FLOAT, make: (n: number) => new Float32Array(n) };
    const out = new Uint8Array(((layers - 1) * rowsPerImage + h - 1) * bytesPerRow + w * fmt.bytes);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._scratchFbo);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.pixelStorei(gl.PACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    for (let layer = 0; layer < layers; layer++) {
      this._attach(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, src.mipLevel ?? 0, origin[2] + layer);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      const px = cls.make(w * h * 4);
      gl.readPixels(origin[0], origin[1], w, h, cls.format, cls.type, px);
      const view = new DataView(out.buffer);
      for (let y = 0; y < h; y++) {
        let at = (layer * rowsPerImage + y) * bytesPerRow;
        for (let x = 0; x < w; x++) {
          for (let c = 0; c < fmt.channels; c++) {
            const v = px[(y * w + x) * 4 + c]!;
            switch (fmt.array) {
              case "u8": out[at] = v; at += 1; break;
              case "i8": view.setInt8(at, v); at += 1; break;
              case "u16": view.setUint16(at, fmt.type === gl.HALF_FLOAT ? toHalf(v) : v, true); at += 2; break;
              case "i16": view.setInt16(at, v, true); at += 2; break;
              case "u32": view.setUint32(at, v, true); at += 4; break;
              case "i32": view.setInt32(at, v, true); at += 4; break;
              case "f32": view.setFloat32(at, v, true); at += 4; break;
            }
          }
        }
      }
    }
    this._detach(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    const n = Math.min(out.byteLength, buffer.size - (dst.offset ?? 0));
    if (buffer._gl !== null) {
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, buffer._gl);
      gl.bufferSubData(gl.COPY_WRITE_BUFFER, dst.offset ?? 0, out.subarray(0, n));
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    } else {
      this.queue.writeBuffer(buffer as unknown as GPUBuffer, dst.offset ?? 0, out.buffer, 0, n - (n % buffer._texelBytes));
    }
  }

  _copyBufferToTexture(src: GPUTexelCopyBufferInfo, dst: GPUTexelCopyTextureInfo, size: [number, number, number]): void {
    const buffer = src.buffer as unknown as GLBuffer;
    const [w, h, d] = size;
    if (buffer._gl !== null && !buffer._isElement) { this._upload(dst, w, h, d, src, null, buffer._gl); return; }
    const bytes = new Uint8Array(buffer.size);
    if (buffer._tex !== null) this._readStorage(buffer, 0, bytes, 0, buffer.size - (buffer.size % buffer._texelBytes));
    else fail(`copyBufferToTexture from the index buffer "${buffer.label}" is not possible`);
    this._upload(dst, w, h, d, src, (fmt, off, len) => typedArrayOf(fmt.array, bytes.buffer, off, len), null);
  }

  // ── programs

  /** The GLSL modules of a pipeline's two WGSL stages. */
  private readonly _translated = new Map<string, Translated>();
  _glslOf(vs: GLShaderModule, ve: string | undefined, vc: Constants, fs: GLShaderModule, fe: string | undefined, fc: Constants, wide: readonly string[]): Translated {
    const key = [vs.code, ve, JSON.stringify(vc ?? {}), fs.code, fe, JSON.stringify(fc ?? {}), wide.join(",")].join("\u0000");
    let hit = this._translated.get(key);
    if (hit === undefined) {
      const t = translateRender(
        { code: vs.code, entry: ve, constants: vc, label: vs.label }, { code: fs.code, entry: fe, constants: fc, label: fs.label },
        this.storageWidthLog2, wide);
      const gl = this.gl;
      hit = {
        vs: new GLShaderModule({ code: t.vs, label: vs.label }, gl), fs: new GLShaderModule({ code: t.fs, label: fs.label }, gl),
        stores: t.stores.map((x) => ({
          group: x.group, binding: x.binding, name: x.name,
          vs: new GLShaderModule({ code: x.vs, label: vs.label }, gl), fs: new GLShaderModule({ code: x.fs, label: `${fs.label}/store(${x.name})` }, gl),
        })),
      };
      this._translated.set(key, hit);
    }
    return hit;
  }

  _programFor(vs: GLShaderModule, fs: GLShaderModule, label: string): Program {
    const key = vs.code + "\u0000" + fs.code;
    const hit = this._programs.get(key);
    if (hit !== undefined) return hit;
    const gl = this.gl;
    const compile = (stage: "vertex" | "fragment", module: GLShaderModule): WebGLShader => {
      const sh = module._compile(gl, stage);
      if (sh === null) {
        const log = module._messages.map((m) => `${m.type} ${m.lineNum}: ${m.message}`).join("\n");
        const numbered = module.code.split("\n").map((l, i) => `${String(i + 1).padStart(4)}  ${l}`).join("\n");
        fail(`shader "${module.label || label}" (${stage}) does not compile:\n${log}\n${numbered}`);
      }
      return sh;
    };
    const v = compile("vertex", vs);
    const f = compile("fragment", fs);
    const program = gl.createProgram()!;
    gl.attachShader(program, v);
    gl.attachShader(program, f);
    gl.linkProgram(program);
    if (gl.getProgramParameter(program, gl.LINK_STATUS) !== true) {
      fail(`pipeline "${label}" does not link:\n${gl.getProgramInfoLog(program) ?? ""}\n--- vertex\n${vs.code}\n--- fragment\n${fs.code}`);
    }
    gl.deleteShader(v);
    gl.deleteShader(f);
    gl.useProgram(program);
    this._program = program;
    const ubos: Program["ubos"] = [];
    const units: Program["units"] = [];
    const seenUbo = new Map<string, number>();
    const seenUnit = new Set<string>();
    for (const m of [vs, fs]) {
      for (const u of m.pragmas.ubos) {
        if (seenUbo.has(u.name)) continue;
        const index = gl.getUniformBlockIndex(program, u.name);
        if (index === gl.INVALID_INDEX) continue;   // not used by the linked program
        const point = ubos.length;
        gl.uniformBlockBinding(program, index, point);
        seenUbo.set(u.name, point);
        ubos.push({ group: u.group, binding: u.binding, point });
      }
      const sampler = (name: string, group: number, binding: number, storage: boolean, sg: number | undefined, sb: number | undefined): void => {
        if (seenUnit.has(name)) return;
        const loc = gl.getUniformLocation(program, name);
        if (loc === null) return;
        const unit = units.length;
        if (unit >= this.scratchUnit) fail(`pipeline "${label}" reads more textures than this device has units (${this.scratchUnit})`);
        gl.uniform1i(loc, unit);
        seenUnit.add(name);
        units.push({ unit, group, binding, storage, samplerGroup: sg, samplerBinding: sb, name });
      };
      for (const t of m.pragmas.textures) sampler(t.name, t.group, t.binding, false, t.samplerGroup, t.samplerBinding);
      for (const s of m.pragmas.storages) sampler(s.name, s.group, s.binding, true, undefined, undefined);
    }
    const p: Program = { program, ubos, units };
    this._programs.set(key, p);
    return p;
  }

  // ── passes

  private _fboFor(desc: GPURenderPassDescriptor): { fbo: WebGLFramebuffer; width: number; height: number; colors: (GLTextureView | null)[]; depth: GLTextureView | null } {
    const gl = this.gl;
    const colors: (GLTextureView | null)[] = [];
    for (const a of desc.colorAttachments) colors.push(a === null || a === undefined ? null : a.view as unknown as GLTextureView);
    const depth = desc.depthStencilAttachment !== undefined ? desc.depthStencilAttachment.view as unknown as GLTextureView : null;
    const part = (v: GLTextureView | null): string => v === null ? "-" : `${v.texture.id}${v.texture._stored === v.texture.format ? "" : "s"}.${v.baseMipLevel}.${v.baseArrayLayer}`;
    const key = colors.map(part).join(",") + "|" + part(depth);
    const first = colors.find((c) => c !== null) ?? depth;
    if (first === null || first === undefined) fail("render pass without attachments");
    let entry = this._fbos.get(key);
    if (entry === undefined) {
      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const textures: number[] = [];
      colors.forEach((v, i) => {
        if (v === null) return;
        this._attach(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, v.texture, v.baseMipLevel, v.baseArrayLayer);
        textures.push(v.texture.id);
      });
      if (depth !== null) {
        this._attach(gl.FRAMEBUFFER, hasStencil(depth.texture.format) ? gl.DEPTH_STENCIL_ATTACHMENT : gl.DEPTH_ATTACHMENT, depth.texture, depth.baseMipLevel, depth.baseArrayLayer);
        textures.push(depth.texture.id);
      }
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteFramebuffer(fbo);
        fail(`render pass "${desc.label ?? ""}": its attachments (${colors.map((c) => c?.texture.format ?? "-").join(", ")}${depth !== null ? "; " + depth.texture.format : ""}) cannot be rendered to together (status 0x${status.toString(16)})`);
      }
      entry = { fbo, textures };
      this._fbos.set(key, entry);
    }
    return { fbo: entry.fbo, width: first._width, height: first._height, colors, depth };
  }

  _runPass(pass: GLRenderPass): void {
    const gl = this.gl;
    const desc = pass._desc;
    // (a pass onto an invalid texture draws nothing)
    for (const a of desc.colorAttachments) {
      if (a === null || a === undefined) continue;
      if ((a.view as unknown as GLTextureView).texture._invalid || (a.resolveTarget as unknown as GLTextureView | undefined)?.texture._invalid === true) return;
    }
    if ((desc.depthStencilAttachment?.view as unknown as GLTextureView | undefined)?.texture._invalid === true) return;
    // Textures that have a twin storage: each in the encoding of the view it is used through.
    for (const group of pass._groups) {
      for (const e of group.entries.values()) {
        if (e.kind !== "view") continue;
        if (e.view.texture._other !== null) this._encoding(e.view.texture, e.view.format, true);
        // (views in another shape than their texture: the copies they are sampled from, before the pass draws)
        if (e.view._shapeKey !== null && !e.view.texture._invalid && e.view.texture._tex !== null) this._shape(e.view);
      }
    }
    for (const a of desc.colorAttachments) {
      if (a === null || a === undefined) continue;
      const view = a.view as unknown as GLTextureView, to = a.resolveTarget as unknown as GLTextureView | undefined;
      if (view.texture._other !== null) this._encoding(view.texture, view.format, a.loadOp !== "clear");
      // (a resolve writes all of its target, unless it is a larger texture's level: then keep what is there)
      if (to !== undefined && to.texture._other !== null) this._encoding(to.texture, to.format, to.texture.mipLevelCount > 1);
    }
    const target = this._fboFor(desc);
    const buffers = target.colors.map((c, i) => c === null ? gl.NONE : gl.COLOR_ATTACHMENT0 + i);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.drawBuffers(buffers);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, target.width, target.height);
    gl.depthRange(0, 1);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.stencilMask(0xff);
    let i = 0;
    for (const a of desc.colorAttachments) {
      const view = target.colors[i];
      if (a !== null && a !== undefined && view !== null && view !== undefined && a.loadOp === "clear") {
        const c = a.clearValue ?? [0, 0, 0, 0];
        const v = Array.isArray(c) || Symbol.iterator in (c as object) ? [...(c as Iterable<number>)] : [(c as GPUColorDict).r, (c as GPUColorDict).g, (c as GPUColorDict).b, (c as GPUColorDict).a];
        const kind = view.texture._fmt.kind;
        if (kind === "uint") gl.clearBufferuiv(gl.COLOR, i, new Uint32Array(v));
        else if (kind === "sint") gl.clearBufferiv(gl.COLOR, i, new Int32Array(v));
        else gl.clearBufferfv(gl.COLOR, i, new Float32Array(v));
      }
      if (view !== null && view !== undefined) this._touched(view.texture);
      i++;
    }
    const ds = desc.depthStencilAttachment;
    const dsStencil = target.depth !== null && hasStencil(target.depth.texture.format);
    if (ds !== undefined && target.depth !== null) {
      const clearDepth = ds.depthLoadOp === "clear", clearStencil = dsStencil && ds.stencilLoadOp === "clear";
      if (clearDepth && clearStencil) gl.clearBufferfi(gl.DEPTH_STENCIL, 0, ds.depthClearValue ?? 1, ds.stencilClearValue ?? 0);
      else if (clearDepth) gl.clearBufferfv(gl.DEPTH, 0, new Float32Array([ds.depthClearValue ?? 1]));
      else if (clearStencil) gl.clearBufferiv(gl.STENCIL, 0, new Int32Array([ds.stencilClearValue ?? 0]));
    }
    const st: PassState = {
      pipeline: null, groups: [], offsets: [], vertex: [], index: null, stencilRef: 0, blend: [0, 0, 0, 0], applied: null,
      hasStencil: dsStencil, hasDepth: target.depth !== null, fbo: target.fbo, buffers,
    };
    gl.blendColor(0, 0, 0, 0);
    for (const cmd of pass._cmds) cmd(st);
    gl.bindVertexArray(null);
    // resolve the multisampled attachments
    i = 0;
    for (const a of desc.colorAttachments) {
      const view = target.colors[i];
      if (a !== null && a !== undefined && a.resolveTarget !== undefined && view !== null && view !== undefined) {
        const to = a.resolveTarget as unknown as GLTextureView;
        gl.disable(gl.SCISSOR_TEST);
        gl.colorMask(true, true, true, true);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, target.fbo);
        gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this._scratchFbo2);
        this._attach(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, to.texture, to.baseMipLevel, to.baseArrayLayer);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
        gl.blitFramebuffer(0, 0, target.width, target.height, 0, 0, target.width, target.height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        this._detach(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0);
        this._touched(to.texture);
      }
      i++;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this._stateLost();
  }

  private _applyPipeline(p: GLRenderPipeline, st: PassState): void {
    const gl = this.gl;
    const desc = p._desc;
    if (this._program !== p._program.program) { gl.useProgram(p._program.program); this._program = p._program.program; }
    // rasterizer (the y flip of the vertex shader turns the winding around)
    const prim = desc.primitive ?? {};
    gl.frontFace(prim.frontFace === "cw" ? gl.CCW : gl.CW);
    if (prim.cullMode === undefined || prim.cullMode === "none") gl.disable(gl.CULL_FACE);
    else { gl.enable(gl.CULL_FACE); gl.cullFace(prim.cullMode === "front" ? gl.FRONT : gl.BACK); }
    // depth and stencil
    const ds = desc.depthStencil;
    if (ds === undefined || !st.hasDepth) {
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.disable(gl.POLYGON_OFFSET_FILL);
    } else {
      const compare = ds.depthCompare ?? "always";
      if (compare === "always" && ds.depthWriteEnabled !== true) gl.disable(gl.DEPTH_TEST);
      else { gl.enable(gl.DEPTH_TEST); gl.depthFunc(compareFn(gl, compare)); }
      gl.depthMask(ds.depthWriteEnabled === true);
      if ((ds.depthBias ?? 0) !== 0 || (ds.depthBiasSlopeScale ?? 0) !== 0) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(ds.depthBiasSlopeScale ?? 0, ds.depthBias ?? 0);
      } else gl.disable(gl.POLYGON_OFFSET_FILL);
      const face = (f: GPUStencilFaceState | undefined): boolean =>
        f !== undefined && ((f.compare ?? "always") !== "always" || (f.failOp ?? "keep") !== "keep" || (f.depthFailOp ?? "keep") !== "keep" || (f.passOp ?? "keep") !== "keep");
      if (st.hasStencil && (face(ds.stencilFront) || face(ds.stencilBack))) {
        gl.enable(gl.STENCIL_TEST);
        const read = ds.stencilReadMask ?? 0xffffffff;
        // (front and back swap with the winding)
        const set = (glFace: number, f: GPUStencilFaceState | undefined): void => {
          gl.stencilFuncSeparate(glFace, compareFn(gl, f?.compare ?? "always"), st.stencilRef, read);
          gl.stencilOpSeparate(glFace, stencilOp(gl, f?.failOp), stencilOp(gl, f?.depthFailOp), stencilOp(gl, f?.passOp));
        };
        set(gl.FRONT, ds.stencilFront);
        set(gl.BACK, ds.stencilBack);
        gl.stencilMask(ds.stencilWriteMask ?? 0xffffffff);
      } else gl.disable(gl.STENCIL_TEST);
    }
    // blending and write masks
    const targets = [...(desc.fragment?.targets ?? [])];
    const first = targets.find((t) => t !== null && t !== undefined) ?? undefined;
    const same = targets.every((t) => t === null || t === undefined || (JSON.stringify(t.blend ?? null) === JSON.stringify(first?.blend ?? null) && (t.writeMask ?? 0xf) === (first?.writeMask ?? 0xf)));
    if (same || this._indexedBlend === null) {
      const b = first?.blend;
      if (b === undefined) gl.disable(gl.BLEND);
      else {
        gl.enable(gl.BLEND);
        gl.blendEquationSeparate(blendOp(gl, b.color.operation), blendOp(gl, b.alpha.operation));
        gl.blendFuncSeparate(blendFactor(gl, b.color.srcFactor, gl.ONE), blendFactor(gl, b.color.dstFactor, gl.ZERO), blendFactor(gl, b.alpha.srcFactor, gl.ONE), blendFactor(gl, b.alpha.dstFactor, gl.ZERO));
      }
      const m = first?.writeMask ?? 0xf;
      gl.colorMask((m & 1) !== 0, (m & 2) !== 0, (m & 4) !== 0, (m & 8) !== 0);
    } else {
      const ext = this._indexedBlend;
      targets.forEach((t, i) => {
        if (t === null || t === undefined) return;
        const b = t.blend;
        if (b === undefined) ext.disableiOES(gl.BLEND, i);
        else {
          ext.enableiOES(gl.BLEND, i);
          ext.blendEquationSeparateiOES(i, blendOp(gl, b.color.operation), blendOp(gl, b.alpha.operation));
          ext.blendFuncSeparateiOES(i, blendFactor(gl, b.color.srcFactor, gl.ONE), blendFactor(gl, b.color.dstFactor, gl.ZERO), blendFactor(gl, b.alpha.srcFactor, gl.ONE), blendFactor(gl, b.alpha.dstFactor, gl.ZERO));
        }
        const m = t.writeMask ?? 0xf;
        ext.colorMaskiOES(i, (m & 1) !== 0, (m & 2) !== 0, (m & 4) !== 0, (m & 8) !== 0);
      });
    }
    if (desc.multisample?.alphaToCoverageEnabled === true) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    else gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
  }

  /** Binds what `prog` reads from the pass's bind groups. False: it reads an invalid texture (no draw). */
  private _bindResources(prog: Program, st: PassState, label: string): boolean {
    const gl = this.gl;
    for (const u of prog.ubos) {
      const e = st.groups[u.group]?.entries.get(u.binding);
      if (e === undefined || e.kind !== "buffer" || e.buffer._gl === null) fail(`pipeline "${label}": no uniform buffer bound at group ${u.group} binding ${u.binding}`);
      let size = e.size ?? e.buffer.size - e.offset;
      const whole = Math.ceil(size / 16) * 16;
      if (e.offset + whole <= Math.ceil(e.buffer.size / 16) * 16) size = whole;
      gl.bindBufferRange(gl.UNIFORM_BUFFER, u.point, e.buffer._gl, e.offset, size);
    }
    for (const t of prog.units) {
      const e = st.groups[t.group]?.entries.get(t.binding);
      gl.activeTexture(gl.TEXTURE0 + t.unit);
      if (t.storage) {
        if (e === undefined || e.kind !== "buffer" || e.buffer._tex === null) fail(`pipeline "${label}": no storage buffer bound at group ${t.group} binding ${t.binding} (${t.name})`);
        gl.bindTexture(gl.TEXTURE_2D, e.buffer._tex);
        gl.bindSampler(t.unit, null);
        continue;
      }
      if (e !== undefined && e.kind === "view" && e.view.texture._invalid) return false; // (reads an invalid texture: no draw)
      if (e === undefined || e.kind !== "view" || e.view.texture._tex === null) fail(`pipeline "${label}": no texture bound at group ${t.group} binding ${t.binding} (${t.name})`);
      const tex = e.view.texture;
      const shape = e.view._shapeKey !== null ? tex._shapes?.get(e.view._shapeKey) : undefined;
      const target = shape?.target ?? tex._target;
      gl.bindTexture(target, shape?.tex ?? tex._tex);
      gl.texParameteri(target, gl.TEXTURE_BASE_LEVEL, e.view.baseMipLevel);
      gl.texParameteri(target, gl.TEXTURE_MAX_LEVEL, e.view.baseMipLevel + e.view.mipLevelCount - 1);
      let sampler: WebGLSampler | null = null;
      if (t.samplerGroup !== undefined && t.samplerBinding !== undefined) {
        const s = st.groups[t.samplerGroup]?.entries.get(t.samplerBinding);
        if (s === undefined || s.kind !== "sampler") fail(`pipeline "${label}": no sampler bound at group ${t.samplerGroup} binding ${t.samplerBinding} (${t.name})`);
        sampler = s.sampler._s;
      }
      gl.bindSampler(t.unit, sampler);
    }
    return true;
  }

  /** After a draw with a pipeline whose fragment stage stores to storage textures: the draw again onto each. */
  _drawStores(st: PassState, p: GLRenderPipeline, draw: () => void): void {
    const gl = this.gl;
    this._storeFbo ??= gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._storeFbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.colorMask(true, true, true, true);
    for (const x of p._stores) {
      const e = st.groups[x.group]?.entries.get(x.binding);
      if (e === undefined || e.kind !== "view") fail(`pipeline "${p.label}": no storage texture bound at group ${x.group} binding ${x.binding}`);
      const view = e.view;
      if (view.texture._invalid || view.texture._tex === null) continue;
      gl.useProgram(x.program.program);
      this._program = x.program.program;
      if (!this._bindResources(x.program, st, p.label)) continue;
      this._attach(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, view.texture, view.baseMipLevel, view.baseArrayLayer);
      draw();
      this._detach(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0);
      this._touched(view.texture);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo);
    gl.drawBuffers(st.buffers);
    // (the pipeline's state again at the next draw)
    st.applied = null;
  }

  private _tfPrograms = new Map<number, { program: WebGLProgram; sampler: WebGLUniformLocation | null }>();
  private _tf: WebGLTransformFeedback | null = null;

  /**
   * A storage buffer's GL buffer from its texture (see GLBuffer._glStale), on the GPU: a point a texel whose
   * vertex shader fetches it, caught by transform feedback.
   */
  _refreshGl(b: GLBuffer): void {
    b._glStale = false;
    if (b._tex === null || b._gl === null) return;
    const gl = this.gl;
    let tf = this._tfPrograms.get(b._texelU32);
    if (tf === undefined) {
      const wide = b._texelU32 === 4;
      const vs = `#version 300 es
precision highp int;
uniform highp usampler2D s;
flat out ${wide ? "uvec4" : "uint"} v;
void main() {
  uint i = uint(gl_VertexID);
  uvec4 t = texelFetch(s, ivec2(int(i & ${this.storageWidth - 1}u), int(i >> ${this.storageWidthLog2}u)), 0);
  v = t${wide ? "" : ".r"};
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}`;
      const fs = "#version 300 es\nprecision highp float;\nvoid main() {}";
      const compile = (type: number, src: string): WebGLShader => {
        const sh = gl.createShader(type)!;
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) fail(`webgl2: buffer refresh shader: ${gl.getShaderInfoLog(sh)}`);
        return sh;
      };
      const program = gl.createProgram()!;
      gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
      gl.transformFeedbackVaryings(program, ["v"], gl.INTERLEAVED_ATTRIBS);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) fail(`webgl2: buffer refresh program: ${gl.getProgramInfoLog(program)}`);
      tf = { program, sampler: gl.getUniformLocation(program, "s") };
      this._tfPrograms.set(b._texelU32, tf);
    }
    this._tf ??= gl.createTransformFeedback()!;
    gl.useProgram(tf.program);
    this._program = tf.program;
    gl.activeTexture(gl.TEXTURE0 + this.scratchUnit);
    gl.bindTexture(gl.TEXTURE_2D, b._tex);
    gl.bindSampler(this.scratchUnit, null);
    gl.uniform1i(tf.sampler, this.scratchUnit);
    gl.bindVertexArray(null);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this._tf);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, b._gl);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, Math.ceil(b.size / b._texelBytes));
    gl.endTransformFeedback();
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Make GL ready for a draw of the pass's current state. Null: there is nothing to draw with. */
  _applyDraw(st: PassState, baseVertex: number, firstInstance: number): GLRenderPipeline | null {
    const gl = this.gl;
    const p = st.pipeline;
    if (p === null) return null;
    // (storage buffers drawn from as vertices or uniforms that the GPU has written: their GL buffers first)
    for (const u of p._program.ubos) {
      const e = st.groups[u.group]?.entries.get(u.binding);
      if (e !== undefined && e.kind === "buffer" && e.buffer._glStale) this._refreshGl(e.buffer);
    }
    for (const a of p._attrs) { const vb = st.vertex[a.slot]; if (vb !== null && vb !== undefined && vb.buffer._glStale) this._refreshGl(vb.buffer); }
    if (st.applied !== p || this._program !== p._program.program) { this._applyPipeline(p, st); st.applied = p; }
    if (!this._bindResources(p._program, st, p.label)) return null;
    gl.bindVertexArray(p._vao);
    for (const a of p._attrs) {
      const vb = st.vertex[a.slot];
      if (vb === null || vb === undefined || vb.buffer._gl === null) fail(`pipeline "${p.label}": no vertex buffer in slot ${a.slot}`);
      gl.bindBuffer(gl.ARRAY_BUFFER, vb.buffer._gl);
      gl.enableVertexAttribArray(a.location);
      // no base vertex / first instance in WebGL2: both are an offset into the buffer
      const offset = vb.offset + a.offset + (a.instance ? firstInstance : baseVertex) * a.stride;
      if (a.integer) gl.vertexAttribIPointer(a.location, a.size, a.type, a.stride, offset);
      else gl.vertexAttribPointer(a.location, a.size, a.type, a.normalized, a.stride, offset);
      gl.vertexAttribDivisor(a.location, a.instance ? 1 : 0);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, st.index !== null ? st.index.buffer._gl : null);
    return p;
  }
}

function toHalf(v: number): number {
  const f = new Float32Array([v]);
  const x = new Uint32Array(f.buffer)[0]!;
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >> (1 - exp);
    return sign | ((mant + 0x1000) >> 13);
  }
  if (exp >= 31) return sign | 0x7c00 | (((x >> 23) & 0xff) === 255 && mant !== 0 ? 0x200 : 0);
  return (sign | (exp << 10) | (mant >> 13)) + ((mant & 0x1000) !== 0 ? 1 : 0);
}

export { isDepthFormat };
