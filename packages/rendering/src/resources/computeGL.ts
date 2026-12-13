// Compute shaders on the WebGL2 device, which has no compute stage.
//
// A compute shader is run as a draw of POINTS: one vertex is one
// invocation, the body of the shader runs in the vertex stage, and what it
// writes decides where the point lands. A storage buffer is a texture on
// that device (../webgl2/device.ts) and a storage texture is a texture
// anyway, so "write element i" is "put a point on texel i". Nothing moves
// to the CPU.
//
// The body is rewritten in the shader IR, once for every place it writes
// (a SITE: `buffer[i] = v` or `textureStore(t, p, v)`): the site hands its
// address and value to the vertex stage's epilogue, the other sites are
// dropped. One dispatch is one draw a site.
//
// What follows from running in a vertex stage:
//   - Reads see the state BEFORE the dispatch: a resource that is both
//     read and written is read from a copy taken first. What ANOTHER
//     invocation writes in the same dispatch is never seen (in WebGPU that
//     is a data race). What the invocation ITSELF wrote to a storage buffer
//     is: where a read of a buffer may follow a write to it, the writes are
//     kept in a log of words in the shader (`_cs_lw_*`) and every load of
//     that buffer looks there first. That costs a scan of the log a word
//     read. Storage TEXTURES are not forwarded.
//   - A site inside a loop writes many times an invocation. It is drawn
//     with one instance for every time it may run: instance k runs the
//     whole body and keeps the k-th write. How often that is has to be
//     known when the draw is recorded: it is taken from the loops around
//     the site (`for (let i = a; i < b; i += c)` with a, b, c from
//     constants and uniforms), or from `maxLoopWrites`. Writes beyond it
//     are lost. The cost is the body times that count.
//   - What is written may be an element or a part of one (a field, an
//     item, components), of any type: it is drawn one point a word.
//   - Refused: atomics.
//   - Two invocations that write the same element: one of them wins (in
//     WebGPU that is a data race as well).

import { computeShader } from "@aardworx/wombat.shader";
import type { ComputeShader } from "../core/index.js";
import type { UniformBlockInfo } from "../core/index.js";
import type { Module, Type, ValueDef } from "@aardworx/wombat.shader/ir";
import { storageWidthLog2Of } from "../core/backend.js";
import { makePackedView, writeField } from "./uniformBuffer.js";

/* eslint-disable @typescript-eslint/no-explicit-any */
type Node = any;

const Ti32: Type = { kind: "Int", signed: true, width: 32 };
const Tu32: Type = { kind: "Int", signed: false, width: 32 };
const Tbool: Type = { kind: "Bool" };
const Tv3u: Type = { kind: "Vector", element: Tu32, dim: 3 };

const BUILTINS: Record<string, { name: string; type: Type }> = {
  global_invocation_id: { name: "_cs_gid", type: Tv3u },
  local_invocation_id: { name: "_cs_lid", type: Tv3u },
  workgroup_id: { name: "_cs_wid", type: Tv3u },
  num_workgroups: { name: "_cs_nwg", type: Tv3u },
  local_invocation_index: { name: "_cs_lidx", type: Tu32 },
};

const LOOPS = new Set(["For", "While", "DoWhile", "Loop"]);

/** Copy of an IR tree, bottom-up through `f`; `inLoop`: the node is inside a loop of its function. */
function rewrite(n: Node, f: (n: Node, loops: readonly Node[]) => Node, loops: readonly Node[] = []): Node {
  if (Array.isArray(n)) return n.map((c) => rewrite(c, f, loops));
  if (n === null || typeof n !== "object") return n;
  const inner = typeof n.kind === "string" && LOOPS.has(n.kind) ? [...loops, n] : loops;
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(n)) out[k] = k === "span" ? n[k] : rewrite(n[k], f, inner);
  return typeof out.kind === "string" ? f(out, loops) : out;
}

function visit(n: Node, f: (n: Node) => void): void {
  if (Array.isArray(n)) { for (const c of n) visit(c, f); return; }
  if (n === null || typeof n !== "object") return;
  if (typeof n.kind === "string") f(n);
  for (const k of Object.keys(n)) if (k !== "span") visit(n[k], f);
}

interface Site {
  readonly target: string;
  readonly kind: "buffer" | "texture";
  /** Type of the value written. */
  readonly type: Type;
  /** The loops around it (as the shader has them), outermost first. */
  readonly loops: readonly Node[];
  /** Buffer sites: the words written, each with its offset from the place written and where it is in the value. */
  readonly words: readonly Word[];
}

interface Word { readonly off: number; readonly acc: string; readonly scalar: Type }

const roundUp = (n: number, a: number): number => Math.ceil(n / a) * a;

/** WGSL's alignment and size of a type in a storage buffer (as wombat.shader's GLSL emitter reads it). */
function storageLayout(t: Node): { align: number; size: number } {
  switch (t.kind) {
    case "Int": case "Float": return { align: 4, size: 4 };
    case "Vector": return t.dim === 2 ? { align: 8, size: 8 } : t.dim === 3 ? { align: 16, size: 12 } : { align: 16, size: 16 };
    case "Matrix": {
      const col = storageLayout({ kind: "Vector", element: t.element, dim: t.rows });
      return { align: col.align, size: t.cols * roundUp(col.size, col.align) };
    }
    case "Array": {
      if (typeof t.length !== "number") throw new Error("a runtime-sized array inside a storage buffer element");
      const e = storageLayout(t.element);
      return { align: e.align, size: t.length * roundUp(e.size, e.align) };
    }
    case "Struct": {
      let off = 0, align = 4;
      for (const f of t.fields) {
        const l = storageLayout(f.type);
        off = roundUp(off, l.align) + l.size;
        align = Math.max(align, l.align);
      }
      return { align, size: roundUp(off, align) };
    }
    default: throw new Error(`a value of kind '${t.kind}' cannot be in a storage buffer`);
  }
}
const strideOf = (t: Node): number => { const l = storageLayout(t); return roundUp(l.size, l.align); };
const glMember = (n: string): string => n.startsWith("gl_") ? `_${n}` : n;

function glType(t: Node): string {
  switch (t.kind) {
    case "Float": return "float";
    case "Int": return t.signed ? "int" : "uint";
    case "Bool": return "bool";
    case "Vector": return `${t.element.kind === "Float" ? "" : t.element.kind === "Bool" ? "b" : t.element.signed ? "i" : "u"}vec${t.dim}`;
    case "Matrix": return t.cols === t.rows ? `mat${t.cols}` : `mat${t.cols}x${t.rows}`;
    case "Struct": return t.name;
    case "Array": return `${glType(t.element)}[${t.length}]`;
    default: throw new Error(`a value of kind '${t.kind}' cannot be written to a storage buffer`);
  }
}
const wordBits = (value: string, w: Word): string => w.scalar.kind === "Float" ? `floatBitsToUint(${value}${w.acc})` : `uint(${value}${w.acc})`;

/** The words of a value of type `t`: offsets in words, and the GLSL that picks each out of the value. */
function wordsOf(t: Node, off = 0, acc = "", out: Word[] = []): Word[] {
  switch (t.kind) {
    case "Int": case "Float": out.push({ off: off / 4, acc, scalar: t }); break;
    case "Vector": for (let i = 0; i < t.dim; i++) wordsOf(t.element, off + 4 * i, `${acc}[${i}]`, out); break;
    case "Matrix": {
      const col = { kind: "Vector", element: t.element, dim: t.rows }, stride = strideOf(col);
      for (let c = 0; c < t.cols; c++) wordsOf(col, off + stride * c, `${acc}[${c}]`, out);
      break;
    }
    case "Array": {
      const stride = strideOf(t.element);
      for (let i = 0; i < t.length; i++) wordsOf(t.element, off + stride * i, `${acc}[${i}]`, out);
      break;
    }
    case "Struct": {
      let o = 0;
      for (const f of t.fields) {
        const l = storageLayout(f.type);
        o = roundUp(o, l.align);
        wordsOf(f.type, off + o, `${acc}.${glMember(f.name)}`, out);
        o += l.size;
      }
      break;
    }
    default: throw new Error(`a value of kind '${t.kind}' cannot be written to a storage buffer`);
  }
  return out;
}

type Uniforms = (name: string) => unknown;

/**
 * How often a loop runs, as a function of the uniforms: for
 * `for (let i = a; i < b; i += c)` whose a, b, c are made of constants,
 * uniforms and the entry's constants (`consts`). undefined: not such a loop.
 */
function tripCount(loop: Node, consts: ReadonlyMap<string, Node>): ((u: Uniforms) => number | undefined) | undefined {
  if (loop.kind !== "For") return undefined;
  const init = loop.init, cond = loop.cond, step = loop.step;
  if (init?.kind !== "Declare" || init.init?.kind !== "Expr") return undefined;
  const i = init.var.name as string;
  const isI = (e: Node): boolean => e?.kind === "Var" && e.var.name === i;
  if (!["Lt", "Le", "Gt", "Ge"].includes(cond?.kind) || !isI(cond.lhs)) return undefined;
  let c: Node, sign = 1;
  const one: Node = { kind: "Const", value: { kind: "Int", signed: true, value: 1 }, type: Ti32 };
  if (step?.kind === "Increment" || step?.kind === "Decrement") {
    if (step.target.kind !== "LVar" || step.target.var.name !== i) return undefined;
    c = one; sign = step.kind === "Increment" ? 1 : -1;
  } else if (step?.kind === "Write" && step.target.kind === "LVar" && step.target.var.name === i
    && (step.value.kind === "Add" || step.value.kind === "Sub") && isI(step.value.lhs)) {
    c = step.value.rhs; sign = step.value.kind === "Add" ? 1 : -1;
  } else return undefined;
  // the body must leave the counter alone
  let touched = false;
  visit(loop.body, (n) => { if (n.kind === "LVar" && n.var.name === i) touched = true; });
  if (touched) return undefined;

  const num = (e: Node, u: Uniforms, depth = 0): number | undefined => {
    if (e === undefined || depth > 32) return undefined;
    const bin = (g: (a: number, b: number) => number): number | undefined => {
      const a = num(e.lhs, u, depth + 1), b = num(e.rhs, u, depth + 1);
      return a === undefined || b === undefined ? undefined : g(a, b);
    };
    const int = e.type?.kind === "Int";
    switch (e.kind) {
      case "Const": return typeof e.value?.value === "number" ? e.value.value : undefined;
      case "Var": return e.var.mutable === false && consts.has(e.var.name) ? num(consts.get(e.var.name), u, depth + 1) : undefined;
      case "ReadInput": { const v = e.scope === "Uniform" ? u(e.name) : undefined; return typeof v === "number" ? v : undefined; }
      case "Convert": { const v = num(e.value, u, depth + 1); return v === undefined ? undefined : int ? Math.trunc(v) : v; }
      case "Neg": { const v = num(e.value, u, depth + 1); return v === undefined ? undefined : -v; }
      case "Add": return bin((a, b) => a + b);
      case "Sub": return bin((a, b) => a - b);
      case "Mul": return bin((a, b) => a * b);
      case "Div": return bin((a, b) => int ? Math.trunc(a / b) : a / b);
      case "CallIntrinsic": {
        const g = e.op?.name === "min" ? Math.min : e.op?.name === "max" ? Math.max : undefined;
        if (g === undefined || e.args.length !== 2) return undefined;
        const a = num(e.args[0], u, depth + 1), b = num(e.args[1], u, depth + 1);
        return a === undefined || b === undefined ? undefined : g(a, b);
      }
      default: return undefined;
    }
  };
  return (u) => {
    const a = num(init.init.value, u), b = num(cond.rhs, u), s0 = num(c, u);
    if (a === undefined || b === undefined || s0 === undefined || !(s0 > 0)) return undefined;
    const up = sign > 0;
    if (up !== (cond.kind === "Lt" || cond.kind === "Le")) return undefined;
    const d = up ? b - a : a - b;
    const n = cond.kind === "Lt" || cond.kind === "Gt" ? Math.ceil(d / s0) : Math.floor(d / s0) + 1;
    return Number.isFinite(n) ? Math.max(0, n) : undefined;
  };
}

function sampledOf(format: string): { kind: "Float" } | { kind: "Int"; signed: boolean } {
  if (/uint$/.test(format)) return { kind: "Int", signed: false };
  if (/sint$/.test(format)) return { kind: "Int", signed: true };
  return { kind: "Float" };
}

interface SiteProgram {
  readonly site: Site;
  readonly pipeline: GPURenderPipeline;
  readonly layout: GPUBindGroupLayout;
  readonly blocks: readonly { binding: number; info: UniformBlockInfo }[];
  readonly storages: readonly { binding: number; name: string }[];
  readonly textures: readonly { binding: number; name: string; sampler: number | undefined; storage: boolean }[];
  /** Words an element of the target buffer takes (the points drawn an invocation); 1 for a texture. */
  readonly words: number;
  /** How often the site may run an invocation. */
  readonly runs: (u: Uniforms) => number;
}

/** What a dispatch reads its resources from (a `ComputeInputBinding`). */
export interface GLComputeInputs {
  uniformValue(name: string): unknown;
  buffer(name: string): GPUBuffer;
  texture(name: string): GPUTextureView | undefined;
  sampler(name: string): GPUSampler | undefined;
  storageTexture(name: string): { view: GPUTextureView; texture: GPUTexture | undefined };
  /** A uniform buffer holding `bytes` for this dispatch; `key` names the block (stable across dispatches). */
  uniform(key: string, bytes: ArrayBuffer): GPUBufferBinding;
}

export interface GLCompute {
  encode(enc: GPUCommandEncoder, inputs: GLComputeInputs, groups: { x: number; y: number; z: number }): void;
}

const PARAMS_BINDING = 0;

export function prepareGLCompute(
  device: GPUDevice, shader: ComputeShader, workgroupSize: readonly number[], label: string | undefined,
  maxLoopWrites?: number,
): GLCompute {
  const template = (shader as unknown as { stage: { template: Module; holes: unknown; avalHoles: unknown } }).stage;
  const values = template.template.values as readonly ValueDef[];
  const name = label ?? "compute";

  const buffers = new Map<string, ValueDef & { kind: "StorageBuffer" }>();
  const stexs = new Map<string, ValueDef & { kind: "Sampler" }>();
  for (const v of values) {
    if (v.kind === "StorageBuffer") buffers.set(v.name, v);
    else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") stexs.set(v.name, v);
  }
  const entryDef = values.find((v) => v.kind === "Entry" && v.entry.stage === "compute") as (ValueDef & { kind: "Entry" }) | undefined;
  if (entryDef === undefined) throw new Error(`${name}: no compute entry`);

  // A place in a storage buffer that a write names: `buf[i]`, or a field, an item or components of one.
  // Offsets and strides are in words.
  interface Place {
    name: string; index: Node; stride: number; type: Node;
    off: number; dyn: { index: Node; stride: number }[]; words: readonly Word[];
  }
  const constOf = (e: Node): number | undefined => e.kind === "Const" && typeof e.value?.value === "number" ? e.value.value : undefined;
  const placeOf = (t: Node): Place | undefined => {
    if (t.kind === "LItem" && t.target.kind === "LVar" && buffers.has(t.target.var.name)) {
      const elem = (buffers.get(t.target.var.name)!.layout as Node).element;
      return { name: t.target.var.name, index: t.index, stride: strideOf(elem) / 4, type: elem, off: 0, dyn: [], words: wordsOf(elem) };
    }
    const inner: Place | undefined =
      t.kind === "LField" || t.kind === "LItem" || t.kind === "LSwizzle" ? placeOf(t.target) : undefined;
    if (inner === undefined) return undefined;
    const it = inner.type;
    const refuse = (): never => { throw new Error(`${name}: this write into storage buffer "${inner.name}" cannot run on WebGL2`); };
    const at = (type: Node, off: number): Place => ({ ...inner, type, off: inner.off + off / 4, words: wordsOf(type) });
    if (t.kind === "LField" && it.kind !== "Vector") {
      if (it.kind !== "Struct") return refuse();
      let o = 0;
      for (const f of it.fields) {
        const l = storageLayout(f.type);
        o = roundUp(o, l.align);
        if (f.name === t.name) return at(f.type, o);
        o += l.size;
      }
      return refuse();
    }
    if (t.kind === "LSwizzle" || t.kind === "LField") {
      if (it.kind !== "Vector") return refuse();
      const comps = (t.kind === "LField" ? [...(t.name as string)] : t.comps as string[]).map((c) => Math.max("xyzw".indexOf(c), "rgba".indexOf(c)));
      if (comps.some((c) => c < 0)) return refuse();
      const single = comps.length === 1;
      return { ...inner, type: single ? it.element : { kind: "Vector", element: it.element, dim: comps.length },
        words: comps.map((c, j) => ({ off: c, acc: single ? "" : `[${j}]`, scalar: it.element })) };
    }
    // an item: of an array, a column of a matrix, a component of a vector
    const elem: Node = it.kind === "Array" ? it.element
      : it.kind === "Matrix" ? { kind: "Vector", element: it.element, dim: it.rows }
      : it.kind === "Vector" ? it.element : refuse();
    const stride = it.kind === "Vector" ? 4 : strideOf(elem);
    const c = constOf(t.index);
    if (c !== undefined) return at(elem, c * stride);
    return { ...inner, type: elem, words: wordsOf(elem), dyn: [...inner.dyn, { index: t.index, stride: stride / 4 }] };
  };

  // The module with site `k` kept (k = -1: none; used to count the sites).
  const sites: Site[] = [];
  // buffers a read of which may follow a write of the same invocation: their writes are logged (see the head)
  const forwarded = new Set<string>();
  const writtenIn = (loop: Node, buffer: string): boolean => {
    let w = false;
    visit(loop, (n) => { if (n.kind === "LVar" && n.var.name === buffer) w = true; });
    return w;
  };
  const build = (k: number): Module => {
    let next = 0;
    const writtenSoFar = new Set<string>();
    const counter: Node = { name: "_cs_n", type: Ti32, mutable: true };
    const emit = (loops: readonly Node[], value: Node, at: Node): Node => {
      const set: Node = { kind: "Sequential", body: [
        { kind: "WriteOutput", name: "_cs_val", value: { kind: "Expr", value } },
        { kind: "WriteOutput", name: "_cs_at", value: { kind: "Expr", value: at } },
        { kind: "WriteOutput", name: "_cs_on", value: { kind: "Expr", value: { kind: "Const", value: { kind: "Bool", value: true }, type: Tbool } } },
      ] };
      if (loops.length === 0) return set;
      // in a loop: this instance keeps the _cs_k-th time the site runs
      const n: Node = { kind: "Var", var: counter, type: Ti32 };
      return { kind: "Sequential", body: [
        { kind: "If", cond: { kind: "Eq", lhs: n, rhs: { kind: "Var", var: { name: "_cs_k", type: Ti32, mutable: false }, type: Ti32 }, type: Tbool }, then: set },
        { kind: "Write", target: { kind: "LVar", var: counter, type: Ti32 },
          value: { kind: "Add", lhs: n, rhs: { kind: "Const", value: { kind: "Int", signed: true, value: 1 }, type: Ti32 }, type: Ti32 } },
      ] };
    };
    const f = (n: Node, loops: readonly Node[]): Node => {
      switch (n.kind) {
        case "ReadInput":
          if (k < 0 && n.scope === "Uniform" && buffers.has(n.name)
            && (writtenSoFar.has(n.name) || (loops.length > 0 && writtenIn(loops[0], n.name)))) forwarded.add(n.name);
          if (n.scope === "Builtin") {
            const b = BUILTINS[n.name as string];
            if (b === undefined) throw new Error(`${name}: builtin "${n.name}" is not available on WebGL2`);
            return { kind: "Var", var: { name: b.name, type: b.type, mutable: false }, type: b.type };
          }
          return n;
        case "Write": {
          const place = placeOf(n.target);
          if (place === undefined) return n;
          const i = next++;
          writtenSoFar.add(place.name);
          if (k < 0) sites.push({ target: place.name, kind: "buffer", type: place.type, loops, words: place.words });
          const log = forwarded.has(place.name);
          if (i !== k && !log) return { kind: "Nop" };
          // the word the place starts at; -1 for an index below zero
          const int = (v: number): Node => ({ kind: "Const", value: { kind: "Int", signed: true, value: v }, type: Ti32 });
          const i32 = (e: Node): Node => e.type.kind === "Int" && e.type.signed ? e : { kind: "Convert", value: e, type: Ti32 };
          const index = i32(place.index);
          let addr: Node = { kind: "Add", lhs: { kind: "Mul", lhs: index, rhs: int(place.stride), type: Ti32 }, rhs: int(place.off), type: Ti32 };
          for (const d of place.dyn) addr = { kind: "Add", lhs: addr, rhs: { kind: "Mul", lhs: i32(d.index), rhs: int(d.stride), type: Ti32 }, type: Ti32 };
          const at: Node = { kind: "Conditional", cond: { kind: "Lt", lhs: index, rhs: int(0), type: Tbool }, ifTrue: int(-1), ifFalse: addr, type: Ti32 };
          const body: Node[] = [];
          if (i === k) body.push(emit(loops, n.value, at));
          // (after the value is taken: it may read what it overwrites)
          if (log) body.push({ kind: "Expression", value: {
            kind: "CallIntrinsic", type: { kind: "Void" }, args: [at, n.value],
            op: { name: `_cs_log${i}`, pure: false, emit: { glsl: `_cs_log${i}`, wgsl: `_cs_log${i}` } },
          } });
          return { kind: "Sequential", body };
        }
        case "Item": {
          // A load of a logged buffer is not a value: the shader compiler must not reuse one across a
          // write (it does not see the writes any more). An index that is a call it cannot look into says so.
          const t = n.target;
          if (k < 0 || t.kind !== "ReadInput" || t.scope !== "Uniform" || !forwarded.has(t.name)) return n;
          const index = n.index.type.kind === "Int" ? n.index : { kind: "Convert", value: n.index, type: Ti32 };
          return { ...n, index: {
            kind: "CallIntrinsic", type: index.type, args: [index],
            op: { name: "_cs_same", pure: false, emit: { glsl: "_cs_same", wgsl: "_cs_same" } },
          } };
        }
        case "Expression": {
          const c = n.value;
          if (c.kind !== "CallIntrinsic" || c.op.name !== "textureStore") return n;
          const tex = c.args[0];
          if (c.args.length !== 3 || c.args[1].type.kind !== "Vector" || c.args[1].type.dim !== 2) {
            throw new Error(`${name}: only 2D storage textures can be written on WebGL2 ("${tex.name}")`);
          }
          const i = next++;
          if (k < 0) sites.push({ target: tex.name, kind: "texture", type: c.args[2].type, loops, words: [] });
          if (i !== k) return { kind: "Nop" };
          return emit(loops, c.args[2], c.args[1]);
        }
        case "CallIntrinsic": {
          const a0 = n.args[0];
          if (n.op.name !== "textureLoad" || a0?.type?.kind !== "StorageTexture") return n;
          const type: Type = { kind: "Sampler", target: "2D", sampled: sampledOf(a0.type.format), comparison: false };
          return {
            ...n,
            op: { name: "texelFetch", pure: true, samplerBinding: true, emit: { glsl: "texelFetch", wgsl: "textureLoad" } },
            args: [{ ...a0, type }, n.args[1], { kind: "Const", value: { kind: "Int", signed: true, value: 0 }, type: Ti32 }],
          };
        }
        default:
          return n;
      }
    };
    const entry = entryDef.entry;
    const body = rewrite(entry.body, f);
    const inEntry = next;
    const others = values.filter((v) => v.kind === "Function" || v.kind === "Constant").map((v) => rewrite(v, f));
    if (next !== inEntry) throw new Error(`${name}: writes inside functions other than the entry cannot run on WebGL2`);
    const site = k >= 0 ? sites[k]! : undefined;

    // what the rewritten code still reads
    const read = new Set<string>();
    visit([body, others], (n) => {
      if (n.kind === "ReadInput" && typeof n.name === "string") read.add(n.name);
      else if ((n.kind === "Var" || n.kind === "LVar") && n.var !== undefined) {
        if (n.kind === "LVar" && buffers.has(n.var.name)) {
          throw new Error(`${name}: this use of storage buffer "${n.var.name}" cannot run on WebGL2`);
        }
        read.add(n.var.name);
      }
      if (n.kind === "CallIntrinsic" && /^atomic/.test(n.op?.name ?? "")) throw new Error(`${name}: atomics cannot run on WebGL2`);
    });

    const out: ValueDef[] = [];
    for (const v of values) {
      if (v.kind === "Entry") continue;
      if (v.kind === "Function" || v.kind === "Constant") continue;
      if (v.kind === "StorageBuffer") {
        if (read.has(v.name)) out.push({ ...v, access: "read" });
      } else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") {
        if (read.has(v.name)) out.push({ ...v, type: { kind: "Sampler", target: "2D", sampled: sampledOf(v.type.format), comparison: false } });
      } else out.push(v);
    }
    out.push(...others);
    const at: Type = site?.kind === "texture" ? { kind: "Vector", element: Ti32, dim: 2 } : Ti32;
    const param = (n: string, type: Type, loc: number): Node => ({ name: n, type, semantic: n, decorations: [{ kind: "Location", value: loc }] });
    out.push({
      kind: "Entry",
      entry: {
        ...entry, stage: "fragment", inputs: [], arguments: [], decorations: [], body,
        outputs: site === undefined ? [] : [param("_cs_val", site.type, 0), param("_cs_at", at, 1), param("_cs_on", Tbool, 2)],
      },
    } as ValueDef);
    // struct types that only a buffer written here names
    const types = [...((template.template as Node).types ?? [])];
    const declare = (t: Node): void => {
      if (t.kind === "Array") declare(t.element);
      else if (t.kind === "Struct") {
        for (const fl of t.fields) declare(fl.type);
        if (!types.some((x: Node) => x.kind === "Struct" && x.name === t.name)) types.push(t);
      }
    };
    for (const b of buffers.values()) declare((b.layout as Node).element);
    return { ...template.template, types, values: out };
  };
  build(-1);

  // the entry's constants, for the loops' bounds (a name declared twice is left out)
  const consts = new Map<string, Node>();
  const twice = new Set<string>();
  visit(entryDef.entry.body, (n) => {
    if (n.kind !== "Declare") return;
    if (consts.has(n.var.name) || twice.has(n.var.name)) { consts.delete(n.var.name); twice.add(n.var.name); return; }
    if (n.var.mutable === false && n.init?.kind === "Expr") consts.set(n.var.name, n.init.value);
  });
  const runsOf = (site: Site): ((u: Uniforms) => number) => {
    if (site.loops.length === 0) return () => 1;
    const trips = site.loops.map((l) => tripCount(l, consts));
    const product = (u: Uniforms): number | undefined => {
      let n = 1;
      for (const t of trips) { const c = t?.(u); if (c === undefined) return undefined; n *= c; }
      return n;
    };
    const why = `${name}: how often the write to "${site.target}" runs in its loop cannot be told from constants and uniforms; pass maxLoopWrites`;
    if (maxLoopWrites === undefined && product(() => 1) === undefined) throw new Error(why);
    return (u) => {
      const n = product(u) ?? maxLoopWrites;
      if (n === undefined) throw new Error(why);
      return n;
    };
  };

  const shift = storageWidthLog2Of(device);
  const mask = ((1 << shift) - 1) >>> 0;
  const [wx, wy, wz] = [workgroupSize[0] ?? 1, workgroupSize[1] ?? 1, workgroupSize[2] ?? 1];

  // the programs with a log of `cap` words a forwarded buffer
  const compile = (cap: number): SiteProgram[] => sites.map((site, k) => {
    const cs = computeShader(build(k), template.holes as never, undefined, template.avalHoles as never);
    const compiled = cs.compile({ target: "glsl" });
    const stage = compiled.stages[0]!;
    const iface = compiled.interface;

    // the value, as the fragment stage takes it
    let fsType = "uvec4", format: GPUTextureFormat = "r32uint", vsValue = "uvec4(_cs_bits(_cs_w))", pick = "";
    const stride = site.kind === "buffer" ? site.words.length : 1;
    if (site.kind === "buffer") {
      pick = `uint _cs_bits(int j) {\n${site.words.map((w, j) => `    if (j == ${j}) return ${wordBits("_cs_val", w)};\n`).join("")}    return 0u;\n}\n`
        + `int _cs_off(int j) {\n${site.words.map((w, j) => `    if (j == ${j}) return ${w.off};\n`).join("")}    return 0;\n}\n`;
    } else {
      const def = stexs.get(site.target);
      if (def === undefined) throw new Error(`${name}: "${site.target}" is not a storage texture`);
      format = (def.type as { format: string }).format as GPUTextureFormat;
      const s = sampledOf(format);
      fsType = s.kind === "Float" ? "vec4" : s.signed ? "ivec4" : "uvec4";
      vsValue = "_cs_val";
    }

    let binding = PARAMS_BINDING + 1;
    const blocks = iface.uniformBlocks.map((info) => ({ binding: binding++, info }));
    const storages = iface.storageBuffers.map((s) => ({ binding: binding++, name: s.name }));
    const textures = iface.samplers.map((s) => {
      const storage = stexs.has(s.name);
      const b = binding++;
      return { binding: b, name: s.name, storage, sampler: storage ? undefined : binding++ };
    });

    // forwarding: the log, loads that look into it, a function a site that appends to it
    const fw = [...forwarded];
    const logDecl = fw.map((b) => `uint _cs_lw_${b}[${cap}]; uint _cs_lv_${b}[${cap}]; int _cs_ln_${b};`).join("\n");
    const logFns = sites.map((st, i) => {
      if (!forwarded.has(st.target)) return "";
      const b = st.target;
      return `void _cs_log${i}(int at, ${glType(st.type)} v) {\n    if (at < 0) return;\n`
        + st.words.map((w) => `    if (_cs_ln_${b} < ${cap}) { _cs_lw_${b}[_cs_ln_${b}] = uint(at + ${w.off}); _cs_lv_${b}[_cs_ln_${b}] = ${wordBits("v", w)}; _cs_ln_${b}++; }\n`).join("")
        + "}\n";
    }).join("");

    let code = stage.source;
    for (const b of fw) {
      const decl = `uniform usampler2D ${b};`;
      if (!code.includes(decl)) continue;
      code = code.split(`_wsb_u(${b}, `).join(`_cs_ru_${b}(`).split(`_wsb_f(${b}, `).join(`_cs_rf_${b}(`);
      code = code.replace(decl, `${decl}
uint _cs_ru_${b}(uint w) {
    for (int i = _cs_ln_${b} - 1; i >= 0; i--) { if (_cs_lw_${b}[i] == w) return _cs_lv_${b}[i]; }
    return _wsb_u(${b}, w);
}
float _cs_rf_${b}(uint w) { return uintBitsToFloat(_cs_ru_${b}(w)); }`);
    }
    if (!/\bvoid\s+main\s*\(\s*\)/.test(code)) throw new Error(`${name}: unexpected GLSL (no main)`);
    code = code
      .replace(/^[ \t]*layout\s*\(\s*location\s*=\s*\d+\s*\)\s*out\s+/gm, "")
      .replace(/\bvoid\s+main\s*\(\s*\)/, `${logFns}void _cs_body()`)
      .replace(/^(precision highp int;)$/m,
        "$1\nuvec3 _cs_gid; uvec3 _cs_lid; uvec3 _cs_wid; uvec3 _cs_nwg; uint _cs_lidx; int _cs_n; int _cs_k; int _cs_w;\n" +
        "layout(std140) uniform CsParams { uvec4 _cs_dims; uvec4 _cs_tgt; };" + (logDecl === "" ? "" : `\n${logDecl}\nint _cs_same(int i) { return i; }\nuint _cs_same(uint i) { return i; }`));
    if (!code.includes("uniform CsParams")) throw new Error(`${name}: unexpected GLSL (no header)`);
    const place = site.kind === "buffer"
      ? `    if (_cs_at < 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    uint w = uint(_cs_at + _cs_off(_cs_w));
    ivec2 p = ivec2(int(w & ${mask}u), int(w >> ${shift}u));`
      : `    ivec2 p = _cs_at;`;
    const vs = `${code}
${pick}flat out ${fsType} _cs_v;
void main() {
    uint id = uint(gl_VertexID);
    uvec3 d = _cs_dims.xyz;
    uvec3 wg = uvec3(${wx}u, ${wy}u, ${wz}u);
    _cs_gid = uvec3(id % d.x, (id / d.x) % d.y, id / (d.x * d.y));
    _cs_lid = _cs_gid % wg;
    _cs_wid = _cs_gid / wg;
    _cs_lidx = _cs_lid.x + _cs_lid.y * wg.x + _cs_lid.z * wg.x * wg.y;
    _cs_nwg = d / wg;
    _cs_on = false;
${fw.map((b) => `    _cs_ln_${b} = 0;\n`).join("")}    _cs_n = 0;
    _cs_k = gl_InstanceID / ${stride};
    _cs_w = gl_InstanceID % ${stride};
    _cs_v = ${fsType}(0);
    _cs_body();
    if (!_cs_on) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
${place}
    if (p.x < 0 || p.y < 0 || p.x >= int(_cs_tgt.x) || p.y >= int(_cs_tgt.y)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    _cs_v = ${vsValue};
    gl_Position = vec4((float(p.x) + 0.5) / float(_cs_tgt.x) * 2.0 - 1.0, 1.0 - (float(p.y) + 0.5) / float(_cs_tgt.y) * 2.0, 0.0, 1.0);
}
//#wgl stage vertex
//#wgl ubo 0 ${PARAMS_BINDING} CsParams
${blocks.map((b) => `//#wgl ubo 0 ${b.binding} ${b.info.name}`).join("\n")}
${storages.map((s) => `//#wgl storage 0 ${s.binding} ${s.name}`).join("\n")}
${textures.map((t) => `//#wgl tex 0 ${t.binding} ${t.name}${t.sampler !== undefined ? ` 0 ${t.sampler}` : ""}`).join("\n")}
`;
    const fs = `#version 300 es
precision highp float;
precision highp int;
flat in ${fsType} _cs_v;
layout(location = 0) out ${fsType} _cs_out;
void main() { _cs_out = _cs_v; }
//#wgl stage fragment
`;
    const V = GPUShaderStage.VERTEX;
    const layout = device.createBindGroupLayout({
      label: `${name}/site${k}/bgl`,
      entries: [
        { binding: PARAMS_BINDING, visibility: V, buffer: { type: "uniform" } },
        ...blocks.map((b): GPUBindGroupLayoutEntry => ({ binding: b.binding, visibility: V, buffer: { type: "uniform" } })),
        ...storages.map((s): GPUBindGroupLayoutEntry => ({ binding: s.binding, visibility: V, buffer: { type: "read-only-storage" } })),
        ...textures.flatMap((t): GPUBindGroupLayoutEntry[] => {
          const sampled = iface.samplers.find((s) => s.name === t.name)!.type as { sampled?: { kind: string; signed?: boolean } };
          const sampleType: GPUTextureSampleType = sampled.sampled?.kind === "Int" ? (sampled.sampled.signed ? "sint" : "uint") : "float";
          return [
            { binding: t.binding, visibility: V, texture: { sampleType } },
            ...(t.sampler !== undefined ? [{ binding: t.sampler, visibility: V, sampler: { type: "filtering" as const } }] : []),
          ];
        }),
      ],
    });
    const pipeline = device.createRenderPipeline({
      label: `${name}/site${k}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: device.createShaderModule({ code: vs, label: `${name}/site${k}/vs` }), entryPoint: "main", buffers: [] },
      fragment: { module: device.createShaderModule({ code: fs, label: `${name}/site${k}/fs` }), entryPoint: "main", targets: [{ format }] },
      primitive: { topology: "point-list" },
    });
    return { site, pipeline, layout, blocks, storages, textures, words: stride, runs: runsOf(site) };
  });

  const storageTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture.bind(device);
  // copies of what a dispatch both reads and writes
  const bufferCopies = new WeakMap<GPUBuffer, GPUBuffer>();
  const textureCopies = new WeakMap<GPUTexture, GPUTexture>();
  const written = new Set(sites.map((s) => s.target));

  // The log's size is in the shader text: programs by size, the smallest made now (so that a shader that
  // does not compile says so here).
  const MIN_LOG = 16, MAX_LOG = 4096;
  const bySize = new Map<number, SiteProgram[]>();
  const programsFor = (cap: number): SiteProgram[] => {
    let p = bySize.get(cap);
    if (p === undefined) { p = compile(cap); bySize.set(cap, p); }
    return p;
  };
  const first = programsFor(forwarded.size === 0 ? 0 : MIN_LOG);
  const logged = first.filter((p) => forwarded.has(p.site.target));
  let nearest: GPUSampler | undefined;

  return {
    encode(enc, inputs, groups) {
      const dims = [groups.x * wx, groups.y * wy, groups.z * wz];
      const count = dims[0]! * dims[1]! * dims[2]!;
      if (count <= 0) return;

      // what is read as it was before the dispatch
      const readBuffer = new Map<string, GPUBuffer>();
      const readTexture = new Map<string, GPUTextureView>();
      const uniformOf: Uniforms = (n) => inputs.uniformValue(n);
      let programs = first;
      if (logged.length > 0) {
        // words one invocation may write to a forwarded buffer
        let need = 0;
        for (const p of logged) need += p.words * Math.max(0, p.runs(uniformOf));
        if (need > MAX_LOG) throw new Error(`${name}: an invocation writes up to ${need} words to buffers it reads back; WebGL2 keeps at most ${MAX_LOG}`);
        let cap = MIN_LOG;
        while (cap < need) cap *= 2;
        programs = programsFor(cap);
      }
      for (const p of programs) {
        for (const s of p.storages) {
          if (readBuffer.has(s.name)) continue;
          const b = inputs.buffer(s.name);
          if (!written.has(s.name)) { readBuffer.set(s.name, b); continue; }
          let copy = bufferCopies.get(b);
          if (copy === undefined || copy.size !== b.size) {
            copy?.destroy();
            copy = device.createBuffer({ label: `${name}/before(${s.name})`, size: b.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            bufferCopies.set(b, copy);
          }
          enc.copyBufferToBuffer(b, 0, copy, 0, b.size);
          readBuffer.set(s.name, copy);
        }
        for (const t of p.textures) {
          if (!t.storage || readTexture.has(t.name)) continue;
          const st = inputs.storageTexture(t.name);
          if (!written.has(t.name)) { readTexture.set(t.name, st.view); continue; }
          const tex = st.texture;
          if (tex === undefined) throw new Error(`${name}: storage texture "${t.name}" is read and written; bind the texture, not a view of it`);
          let copy = textureCopies.get(tex);
          if (copy === undefined || copy.width !== tex.width || copy.height !== tex.height) {
            copy?.destroy();
            copy = device.createTexture({
              label: `${name}/before(${t.name})`, size: [tex.width, tex.height, 1], format: tex.format,
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            textureCopies.set(tex, copy);
          }
          enc.copyTextureToTexture({ texture: tex }, { texture: copy }, [tex.width, tex.height, 1]);
          readTexture.set(t.name, copy.createView());
        }
      }

      programs.forEach((p, k) => {
        const runs = p.runs(uniformOf);
        if (runs <= 0) return;
        let view: GPUTextureView, tw: number, th: number;
        if (p.site.kind === "buffer") {
          const target = storageTexture(inputs.buffer(p.site.target));
          view = target.createView(); tw = target.width; th = target.height;
        } else {
          const st = inputs.storageTexture(p.site.target);
          if (st.texture === undefined) throw new Error(`${name}: bind storage texture "${p.site.target}" as a texture, not a view (its size is needed)`);
          view = st.view; tw = st.texture.width; th = st.texture.height;
        }
        const params = new Uint32Array([dims[0]!, dims[1]!, dims[2]!, 0, tw, th, 0, 0]);
        const entries: GPUBindGroupEntry[] = [
          { binding: PARAMS_BINDING, resource: inputs.uniform(`${k}:CsParams`, params.buffer) },
        ];
        for (const b of p.blocks) {
          const packed = makePackedView(Math.ceil(b.info.size / 16) * 16);
          for (const f of b.info.fields) {
            const v = inputs.uniformValue(f.name);
            if (v !== undefined) writeField(packed, f.offset, v, f.type);
          }
          entries.push({ binding: b.binding, resource: inputs.uniform(`${k}:${b.info.name}`, packed.bytes) });
        }
        for (const s of p.storages) entries.push({ binding: s.binding, resource: { buffer: readBuffer.get(s.name)! } });
        for (const t of p.textures) {
          if (t.storage) { entries.push({ binding: t.binding, resource: readTexture.get(t.name)! }); continue; }
          const tv = inputs.texture(t.name) ?? inputs.texture(`${t.name}_view`);
          if (tv === undefined) throw new Error(`${name}: missing texture "${t.name}"`);
          entries.push({ binding: t.binding, resource: tv });
          if (t.sampler !== undefined) {
            entries.push({ binding: t.sampler, resource: inputs.sampler(t.name) ?? (nearest ??= device.createSampler({ label: `${name}/nearest` })) });
          }
        }
        const pass = enc.beginRenderPass({
          label: `${name}/site${k}`,
          colorAttachments: [{ view, loadOp: "load", storeOp: "store" }],
        });
        pass.setPipeline(p.pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: p.layout, entries }));
        pass.draw(count, p.words * runs);
        pass.end();
      });
    },
  };
}
