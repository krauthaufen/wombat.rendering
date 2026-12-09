// prepareUniformBuffer — pack a name-keyed bag of `aval<unknown>`
// uniforms into a single UBO described by a `UniformBlockInfo`
// (from wombat.shader's ProgramInterface).
//
// The layout dictates byte offsets + sizes per field; this packer
// trusts those numbers and just encodes values into a Float32-
// addressable scratch buffer, then uploads via `queue.writeBuffer`
// on each change.
//
// Value encoding by type:
//   - `number`             → 1 × f32 at offset
//   - `Float32Array`       → memcpy floats
//   - `Int32Array`/`Uint32Array` → memcpy as-is (also valid for f32 storage)
//   - any object with `_data: Float32Array | Int32Array | Uint32Array`
//     (V2f/V3f/V4f/M44f/M33f/M22f, etc. from wombat.base) → memcpy `_data`
//
// Missing inputs (a layout field with no corresponding entry in
// the bag) are left zero-initialised. Extras in the bag are
// silently ignored — same "pull, don't push" semantics as the
// rest of the renderer.

import {
  AdaptiveResource,
  tryAcquire,
  tryRelease,
  type UniformBlockInfo,
} from "../core/index.js";
import {
  type AdaptiveToken,
  type aval,
  type HashMap,
} from "@aardworx/wombat.adaptive";
import { supply } from "../durable/index.js";
import { BufferUsage } from "./webgpuFlags.js";

export interface PackedView {
  readonly bytes: ArrayBuffer;
  readonly f32: Float32Array;
  readonly i32: Int32Array;
  readonly u32: Uint32Array;
}

export function makePackedView(byteSize: number): PackedView {
  const bytes = new ArrayBuffer(roundUp4(byteSize));
  return {
    bytes,
    f32: new Float32Array(bytes),
    i32: new Int32Array(bytes),
    u32: new Uint32Array(bytes),
  };
}

class UniformBufferResource extends AdaptiveResource<GPUBuffer> {
  private _gpu: GPUBuffer | undefined;
  private readonly _scratch: PackedView;

  constructor(
    private readonly device: GPUDevice,
    private readonly layout: UniformBlockInfo,
    private readonly inputs: HashMap<string, aval<unknown>>,
    private readonly label: string | undefined,
  ) {
    super();
    const bytes = new ArrayBuffer(roundUp4(layout.size));
    this._scratch = {
      bytes,
      f32: new Float32Array(bytes),
      i32: new Int32Array(bytes),
      u32: new Uint32Array(bytes),
    };
  }

  protected create(): void {
    for (const f of this.layout.fields) {
      const av = this.inputs.tryFind(f.name);
      if (av !== undefined) tryAcquire(av);
    }
  }

  protected destroy(): void {
    if (this._gpu !== undefined) {
      this._gpu.destroy();
      this._gpu = undefined;
    }
    for (const f of this.layout.fields) {
      const av = this.inputs.tryFind(f.name);
      if (av !== undefined) tryRelease(av);
    }
  }

  override compute(token: AdaptiveToken): GPUBuffer {
    // Pack scratch.
    new Uint8Array(this._scratch.bytes).fill(0);
    for (const field of this.layout.fields) {
      const av = this.inputs.tryFind(field.name);
      if (av === undefined) continue;
      writeField(this._scratch, field.offset, av.getValue(token), field.type);
    }
    if (this._gpu === undefined) {
      const desc: GPUBufferDescriptor = {
        size: this._scratch.bytes.byteLength,
        usage: BufferUsage.UNIFORM | BufferUsage.COPY_DST,
        // default label: the block's field names — makes GPU debugging
        // (writeBuffer interception, buffer inspectors) attributable.
        label: this.label ?? `ubo{${this.layout.fields.map((f) => f.name).join(",")}}`,
      };
      // not kept by a durable device (../durable): after a loss it is filled from what was packed last
      this._gpu = supply(this.device.createBuffer(desc), () => new Uint8Array(this._scratch.bytes));
    }
    this.device.queue.writeBuffer(this._gpu, 0, this._scratch.bytes);
    return this._gpu;
  }
}

/**
 * Write a value into a UBO scratch buffer at the given byte offset.
 * `fieldType`, when supplied, disambiguates a bare `number`:
 *   - Int (signed)    → i32
 *   - Int (unsigned)  → u32
 *   - Float (default) → f32
 * Without it, numbers are assumed to be f32.
 */
export function writeField(
  view: PackedView,
  offset: number,
  value: unknown,
  fieldType?: import("../core/index.js").UniformFieldInfo["type"],
): void {
  if (typeof value === "number") {
    if (fieldType?.kind === "Int") {
      if (fieldType.signed) view.i32[offset >> 2] = value;
      else view.u32[offset >> 2] = value;
    } else {
      view.f32[offset >> 2] = value;
    }
    return;
  }
  // Packed data goes in as the field's declared element type: a value of
  // another one is converted (`TypedArray.set` coerces each element), so
  // a `V2i` feeds a `vec2<f32>` field and a `V2f` a `vec2<i32>` one.
  // Without a declared type the data's own type decides.
  const el = elementOf(fieldType);
  const put = (data: ArrayLike<number>, own: "f32" | "i32" | "u32"): void => {
    view[el ?? own].set(data, offset >> 2);
  };
  if (value instanceof Float32Array) { put(value, "f32"); return; }
  // Aardvark's V/M types in the F#-on-JS path use Float64Array internally
  // (V4d / M44d / Trafo3d) but GPU uniforms are f32: converted here, so
  // no F# user sprinkles V4f / V3f conversions across Sg.Uniform values.
  if (value instanceof Float64Array) { put(value, "f32"); return; }
  if (value instanceof Int32Array) { put(value, "i32"); return; }
  if (value instanceof Uint32Array) { put(value, "u32"); return; }
  // Plain number[] — wombat.base's d-types (V*d/M*d/Trafo3d) back
  // `_data` with packed-double JS arrays (V8-optimal for f64), and
  // users may hand raw arrays directly.
  if (Array.isArray(value)) { put(value as number[], "f32"); return; }
  // Trafo3d: pack its forward matrix. The runtime treats `Trafo3d`
  // uniforms uniformly as their forward-mat4 — callers who want the
  // inverse should bind a derived uniform that exposes `.backward`
  // (or use the derived-uniforms compute pass which handles both).
  // Recognised via duck-type on `.forward._data` to stay decoupled
  // from the wombat.base import.
  if (
    value !== null && typeof value === "object" &&
    "forward" in (value as object) &&
    (value as { forward: unknown }).forward !== null &&
    typeof (value as { forward: unknown }).forward === "object" &&
    "_data" in ((value as { forward: object }).forward as object)
  ) {
    const data = ((value as { forward: { _data: unknown } }).forward._data);
    if (data instanceof Float32Array || data instanceof Float64Array || Array.isArray(data)) {
      view.f32.set(data as ArrayLike<number>, offset >> 2);
      return;
    }
  }
  if (value !== null && typeof value === "object" && "_data" in (value as object)) {
    const data = (value as { _data: unknown })._data;
    if (data instanceof Float32Array || data instanceof Float64Array || Array.isArray(data)) {
      put(data as ArrayLike<number>, "f32");
      return;
    }
    if (data instanceof Int32Array)   { put(data, "i32"); return; }
    if (data instanceof Uint32Array)  { put(data, "u32"); return; }
  }
  throw new Error(`prepareUniformBuffer: unsupported uniform value at offset ${offset}: ${String(value)}`);
}

/** The element type a field's data is stored as, if the field says. */
function elementOf(
  t: import("../core/index.js").UniformFieldInfo["type"] | undefined,
): "f32" | "i32" | "u32" | undefined {
  type T = { kind: string; signed?: boolean; element?: unknown };
  let e = t as T | undefined;
  while (e !== undefined && (e.kind === "Vector" || e.kind === "Matrix")) e = e.element as T | undefined;
  if (e === undefined) return undefined;
  if (e.kind === "Float") return "f32";
  if (e.kind === "Int") return e.signed ? "i32" : "u32";
  return undefined;
}

function roundUp4(n: number): number {
  return (n + 3) & ~3;
}

export interface PrepareUniformBufferOptions {
  readonly label?: string;
}

export function prepareUniformBuffer(
  device: GPUDevice,
  layout: UniformBlockInfo,
  inputs: HashMap<string, aval<unknown>>,
  opts: PrepareUniformBufferOptions = {},
): AdaptiveResource<GPUBuffer> {
  return new UniformBufferResource(device, layout, inputs, opts.label);
}
