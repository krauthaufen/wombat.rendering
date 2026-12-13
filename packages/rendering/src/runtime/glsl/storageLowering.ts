// WebGL2: storage buffers of the heap shaders become texel fetches.
//
// A storage buffer is an unsigned-integer texture there (see
// ../../webgl2/device.ts): `2^widthLog2` texels a row, R32UI (one u32 a
// texel) or RGBA32UI (four). GLSL ES 3.00 has no buffer blocks, so before
// a heap module is emitted as GLSL every `Name[i]` on a storage buffer is
// rewritten into a call of one of the loaders below, and the buffer's
// declaration into a `usampler2D`.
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

function loader(name: string, ret: Type, sampler: string, index: Expr): Expr {
  return {
    kind: "CallIntrinsic",
    op: { name, returnTypeOf: () => ret, pure: true, emit: { wgsl: name, glsl: name } },
    args: [{ kind: "ReadInput", scope: "Uniform", name: sampler, type: USAMPLER }, index],
    type: ret,
  } as Expr;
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
    if (elem.kind === "Vector") return loader("_wgl_v4", Tvec4, view.sampler, e.index);
    const float = elem.kind === "Float";
    if (view.texel === "rgba") return loader(float ? "_wgl_f4" : "_wgl_u4", float ? Tf32 : Tu32, view.sampler, e.index);
    return loader(float ? "_wgl_f1" : "_wgl_u1", float ? Tf32 : Tu32, view.sampler, e.index);
  };
  const body = (s: Stmt): Stmt => mapStmt(s, { expr: rewrite });
  const out: ValueDef[] = values.map((v) => {
    if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: body(v.entry.body) } };
    if (v.kind === "Function") return { ...v, body: body(v.body) };
    return v;
  });
  return { module: { ...m, values: out }, samplers };
}

/**
 * GLSL of the loaders (and of what GLSL ES 3.00 lacks). `shift` / `mask`:
 * the row width as GLSL expressions (log2 of the texels a row, and that
 * count minus one), numbers or macros.
 */
export function storageLoadersGlsl(shift: string, mask: string): string {
  return `
ivec2 _wgl_at(uint t) { return ivec2(int(t & ${mask}), int(t >> ${shift})); }
uint _wgl_u1(highp usampler2D s, uint i) { return texelFetch(s, _wgl_at(i), 0).r; }
float _wgl_f1(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i), 0).r); }
uint _wgl_u4(highp usampler2D s, uint i) { return texelFetch(s, _wgl_at(i >> 2u), 0)[i & 3u]; }
float _wgl_f4(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i >> 2u), 0)[i & 3u]); }
vec4 _wgl_v4(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i), 0)); }
vec4 unpackUnorm4x8(uint v) { return vec4(float(v & 255u), float((v >> 8u) & 255u), float((v >> 16u) & 255u), float(v >> 24u)) / 255.0; }
vec4 unpackSnorm4x8(uint v) { ivec4 b = ivec4(int(v << 24u) >> 24, int(v << 16u) >> 24, int(v << 8u) >> 24, int(v) >> 24); return clamp(vec4(b) / 127.0, -1.0, 1.0); }
`;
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
