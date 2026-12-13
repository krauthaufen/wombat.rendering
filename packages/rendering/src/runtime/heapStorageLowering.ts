// WebGL2: storage buffers of the heap shaders become texel fetches.
//
// A storage buffer is an unsigned-integer texture there (see
// ../../webgl2/device.ts): `2^widthLog2` texels a row, R32UI (one u32 a
// texel) or RGBA32UI (four). GLSL ES 3.00 has no buffer blocks, so before
// a heap module is emitted as GLSL every `Name[i]` on a storage buffer is
// rewritten, on the IR, into a fetch of the texel that holds it, and the
// buffer's declaration into a `usampler2D`.
//
// The three typed views of the arena (`heapU32` / `heapF32` / `heapV4f`)
// and the index view are ONE texture: they share a sampler.

import { mapStmt } from "@aardworx/wombat.shader/passes";
import { Tf32, Tu32, Vec, type Expr, type Module, type Stmt, type Type, type ValueDef } from "@aardworx/wombat.shader/ir";

export interface StorageView {
  /** The sampler uniform the view reads through. */
  readonly sampler: string;
  /** u32 per texel of the buffer's texture. */
  readonly texel: "r" | "rgba";
}

/** The sampler all views of the arena read through. */
export const ARENA_SAMPLER = "heapU32";

/** The heap's own storage buffers. Anything else is its own R32UI sampler. */
const HEAP_VIEWS: Record<string, StorageView> = {
  heapU32:      { sampler: ARENA_SAMPLER, texel: "rgba" },
  heapF32:      { sampler: ARENA_SAMPLER, texel: "rgba" },
  heapV4f:      { sampler: ARENA_SAMPLER, texel: "rgba" },
  indexStorage: { sampler: ARENA_SAMPLER, texel: "rgba" },
};

const USAMPLER: Type = { kind: "Sampler", target: "2D", sampled: { kind: "Int", signed: false }, comparison: false };
const Tvec4 = Vec(Tf32, 4);

const Tv2i = Vec({ kind: "Int", signed: true, width: 32 } as Type, 2), Tv4u = Vec(Tu32, 4);
const Ti32: Type = { kind: "Int", signed: true, width: 32 } as Type;
const TEXEL_FETCH = {
  name: "texelFetch", returnTypeOf: () => Tv4u, pure: true, samplerBinding: true, emit: { wgsl: "textureLoad", glsl: "texelFetch" },
};
const u = (v: number): Expr => ({ kind: "Const", value: { kind: "Int", signed: false, value: v }, type: Tu32 });
/** The row width, which the scene defines for its device (`withStorageWidth`): two macros of the emitted text. */
const macro = (name: string): Expr => ({ kind: "Var", var: { name, type: Tu32, mutable: false }, type: Tu32 });
const toInt = (e: Expr): Expr => ({ kind: "Convert", value: e, type: Ti32 });

/** The texel `t` of a storage buffer's texture: four words. */
function texel(sampler: string, t: Expr): Expr {
  const at: Expr = { kind: "NewVector", type: Tv2i, components: [
    toInt({ kind: "BitAnd", lhs: t, rhs: macro("WGL_MASK"), type: Tu32 }),
    toInt({ kind: "ShiftRight", lhs: t, rhs: macro("WGL_SHIFT"), type: Tu32 }),
  ] };
  return {
    kind: "CallIntrinsic", op: TEXEL_FETCH, type: Tv4u,
    args: [{ kind: "ReadInput", scope: "Uniform", name: sampler, type: USAMPLER }, at, { kind: "Const", value: { kind: "Int", signed: true, value: 0 }, type: Ti32 }],
  } as Expr;
}
const asFloat = (e: Expr, type: Type): Expr => ({ kind: "Bitcast", value: e, type });

/** Element `index` of a view: the word (or the four) at that place of the texture. */
function load(view: StorageView, elem: Type, index: Expr): Expr {
  if (elem.kind === "Vector") return asFloat(texel(view.sampler, index), Tvec4);
  const word: Expr = view.texel === "rgba"
    ? { kind: "VecItem", value: texel(view.sampler, { kind: "ShiftRight", lhs: index, rhs: u(2), type: Tu32 }), index: toInt({ kind: "BitAnd", lhs: index, rhs: u(3), type: Tu32 }), type: Tu32 }
    : { kind: "VecSwizzle", value: texel(view.sampler, index), comps: ["x"], type: Tu32 };
  return elem.kind === "Float" ? asFloat(word, Tf32) : word;
}

/**
 * Rewrite every storage read of `m` into a texel fetch, and every storage
 * declaration into its sampler. Returns the module and, per sampler, the
 * binding of the buffer it reads (for the device's `//#wgl storage` pragmas).
 */
export function lowerStorageReads(m: Module): { module: Module; samplers: Map<string, number> } {
  const views = new Map<string, { view: StorageView; elem: Type }>();
  const samplers = new Map<string, number>();
  const values: ValueDef[] = [];
  for (const v of m.values) {
    if (v.kind !== "StorageBuffer") { values.push(v); continue; }
    if (v.access !== "read") throw new Error(`webgl2: storage buffer '${v.name}' is written by the shader; that does not exist on WebGL2`);
    if (v.layout.kind !== "Array") throw new Error(`webgl2: storage buffer '${v.name}' must be an array`);
    const elem = v.layout.element;
    const scalar = (elem.kind === "Int" && !elem.signed) || elem.kind === "Float";
    const vec4 = elem.kind === "Vector" && elem.dim === 4 && elem.element.kind === "Float";
    if (!scalar && !vec4) throw new Error(`webgl2: storage buffer '${v.name}': only arrays of u32, f32 and vec4<f32> can be read`);
    const view = HEAP_VIEWS[v.name] ?? { sampler: v.name, texel: "r" as const };
    if (vec4 && view.texel !== "rgba") throw new Error(`webgl2: storage buffer '${v.name}': vec4 elements need a four-word texel`);
    views.set(v.name, { view, elem });
    if (!samplers.has(view.sampler)) {
      samplers.set(view.sampler, v.binding.slot);
      values.push({ kind: "Sampler", binding: v.binding, name: view.sampler, type: USAMPLER });
    }
  }
  if (views.size === 0) return { module: m, samplers };

  const rewrite = (e: Expr): Expr => {
    if (e.kind !== "Item") return e;
    const t = e.target;
    if (t.kind !== "ReadInput" || t.scope !== "Uniform") return e;
    const hit = views.get(t.name);
    if (hit === undefined) return e;
    const { view, elem } = hit;
    const index: Expr = e.index.type.kind === "Int" && !e.index.type.signed ? e.index : { kind: "Convert", value: e.index, type: Tu32 };
    return load(view, elem, index);
  };
  const body = (s: Stmt): Stmt => mapStmt(s, { expr: rewrite });
  const out: ValueDef[] = values.map((v) => {
    if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: body(v.entry.body) } };
    if (v.kind === "Function") return { ...v, body: body(v.body) };
    return v;
  });
  return { module: { ...m, values: out }, samplers };
}

/** Put `text` after the version and precision lines that open a GLSL source. */
export function insertAfterPreamble(glsl: string, text: string): string {
  const lines = glsl.split("\n");
  let at = 0;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i]!.trim();
    if (l.startsWith("#version") || l.startsWith("precision ") || l === "") at = i + 1;
    else break;
  }
  return [...lines.slice(0, at), text, ...lines.slice(at)].join("\n");
}
