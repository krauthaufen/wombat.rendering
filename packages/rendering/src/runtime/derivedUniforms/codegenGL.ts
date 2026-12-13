// §7 v2 on WebGL2 — the uber-kernel as fragment passes.
//
// WebGL2 has no compute shaders, and a fragment shader cannot write the
// texture it reads. So what codegen.ts emits as one compute kernel (one
// thread a record, storing into the main heap) is two passes here, both on
// the GPU (see ../glsl/kernel.ts):
//
//   derive   a fragment kernel over a scratch buffer of TEXELS a record:
//            fragment (record, k) computes texel k of the record's output —
//            for a rule, row k of its value (four f32); for a chain, half a
//            row of the df32 product (two hi/lo pairs).
//   scatter  a point per scratch texel, placed on the texel of the main
//            heap (or the constituents) that the record's output handle
//            names; it copies the scratch texel there.
//
// The maths is the WGSL kernel's, in the same df32 arithmetic. A product is
// evaluated one ROW at a time (a row vector through the factors: 16 df32
// multiplies a factor), so the four fragments of a mat4 together cost what
// the compute thread did.
//
// Buffers: `RecordData` one u32 a texel; `MainHeap` (the arena) and
// `Constituents` four words a texel — a constituent texel is two df32
// entries (hi, lo, hi, lo), eight texels a slot.

import type { Expr, Type, Literal } from "@aardworx/wombat.shader/ir";
import type { DerivedUniformRegistry, RuleEntry } from "./registry.js";
import { CHAIN_RULE_ID, classify, planGeneric, type Shape } from "./codegen.js";

/** Scratch texels a record: a rule's value in rows of four f32; a chain's df32 mat4. */
export const GL_RULE_TEXELS = 4;
export const GL_CHAIN_TEXELS = 8;

export interface GLUberKernel {
  /** Body of the derive kernel: defines `uvec4 kernel(uint i)`. */
  readonly derive: string;
  /** Body of the scatter kernel: defines `uint target(uint v)` and `uvec4 value(uint v)`. */
  readonly scatter: string;
  /** Scratch texels a record. */
  readonly texels: number;
}

const BINDINGS = (strideU32: number): string => `
uniform usampler2D Constituents;
uniform usampler2D MainHeap;
uniform usampler2D RecordData;
layout(std140) uniform CountUniform { uint count; uint zeroBits; float one; float negOne; } Count;
const uint RECORD_STRIDE = ${strideU32 >>> 0}u;
const uint SLOT_PAYLOAD_MASK = 0x1FFFFFFFu;
uint rd(uint i) { return _wgl_u1(RecordData, i); }
`;

// The error-free transforms of codegen.ts's DF32_LIB. GLSL ES 3.00 has no
// fma(): where the WGSL writes fma(Count.one, s, -a) — an exact s - a the
// compiler cannot fold, `one` being a runtime value — this writes
// Count.one * s - a, which is the same number (1 * s is exact). The two
// fma() of df_mul only add the cross terms; unfused is what Adreno and
// Intel Xe make of them under WebGPU as well.
const DF32_LIB = `
float ln_(float x) { return uintBitsToFloat(floatBitsToUint(x) ^ Count.zeroBits); }
vec2 two_sum(float a, float b) {
    float s = a + b;
    float bb = Count.one * s - a;
    float t1 = Count.one * s - bb;
    float t2 = Count.one * a - t1;
    float t3 = Count.one * b - bb;
    return vec2(s, t2 + t3);
}
vec2 quick_two_sum(float a, float b) {
    float s = a + b;
    float t = Count.one * s - a;
    return vec2(s, Count.one * b - t);
}
vec2 lsplit12(float a) {
    float hi = uintBitsToFloat(floatBitsToUint(a) & 0xFFFFF000u);
    return vec2(ln_(hi), ln_(a - hi));
}
vec2 two_prod(float a, float b) {
    float p = a * b;
    vec2 A = lsplit12(a);
    vec2 B = lsplit12(b);
    float err = ((A.x * B.x - p) + A.x * B.y + A.y * B.x) + A.y * B.y;
    return vec2(p, err);
}
vec2 df_add(vec2 a, vec2 b) {
    vec2 s = two_sum(a.x, b.x);
    vec2 t = two_sum(a.y, b.y);
    vec2 s3 = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(s3.x, s3.y + t.y);
}
vec2 df_mul(vec2 a, vec2 b) {
    vec2 p = two_prod(a.x, b.x);
    float cross1 = a.x * b.y + p.y;
    float cross2 = a.y * b.x + cross1;
    return quick_two_sum(p.x, cross2);
}
`;

const HELPERS = `
uint slot_tag(uint h) { return h >> 29u; }
uint slot_payload(uint h) { return h & SLOT_PAYLOAD_MASK; }
// df32 entry e of the constituents: two a texel
vec2 cst(uint e) {
    uvec4 t = texelFetch(Constituents, _wgl_at(e >> 1u), 0);
    return (e & 1u) == 0u ? uintBitsToFloat(t.xy) : uintBitsToFloat(t.zw);
}
// One df32 mat4 entry (r, c) of the matrix handle h names (see codegen.ts).
vec2 load_entry_mat4(uint h, uint r, uint c) {
    uint p = slot_payload(h);
    if (slot_tag(h) == 0u) { return cst(p * 16u + r * 4u + c); }
    return vec2(_wgl_f4(MainHeap, (p >> 2u) + r * 4u + c), 0.0);
}
// Row r of the matrix h names: four df32 entries. A row is two texels of the
// constituents (two entries each) or one of the main heap (a value there starts
// on a texel). Whole texels, no entry-by-entry loads: those cost Direct3D's
// compiler seconds a matrix.
void row_of(uint h, uint r, out vec2 v[4]) {
    uint p = slot_payload(h);
    if (slot_tag(h) == 0u) {
        vec4 a = uintBitsToFloat(texelFetch(Constituents, _wgl_at(p * 8u + r * 2u), 0));
        vec4 b = uintBitsToFloat(texelFetch(Constituents, _wgl_at(p * 8u + r * 2u + 1u), 0));
        v[0] = a.xy; v[1] = a.zw; v[2] = b.xy; v[3] = b.zw;
    } else {
        vec4 a = _wgl_v4(MainHeap, (p >> 4u) + r);
        v[0] = vec2(a.x, 0.0); v[1] = vec2(a.y, 0.0); v[2] = vec2(a.z, 0.0); v[3] = vec2(a.w, 0.0);
    }
}
// The same row as f32.
vec4 row_f32(uint h, uint r) {
    uint p = slot_payload(h);
    if (slot_tag(h) == 0u) {
        vec4 a = uintBitsToFloat(texelFetch(Constituents, _wgl_at(p * 8u + r * 2u), 0));
        vec4 b = uintBitsToFloat(texelFetch(Constituents, _wgl_at(p * 8u + r * 2u + 1u), 0));
        return vec4(a.x + a.y, a.z + a.w, b.x + b.y, b.z + b.w);
    }
    return _wgl_v4(MainHeap, (p >> 4u) + r);
}
// v := v · (the matrix h names), v a row vector.
void row_mul(inout vec2 v[4], uint h) {
    vec2 q[4];
    q[0] = vec2(0.0); q[1] = vec2(0.0); q[2] = vec2(0.0); q[3] = vec2(0.0);
    for (uint t = 0u; t < 4u; t++) {
        vec2 m[4];
        row_of(h, t, m);
        q[0] = df_add(q[0], df_mul(v[t], m[0]));
        q[1] = df_add(q[1], df_mul(v[t], m[1]));
        q[2] = df_add(q[2], df_mul(v[t], m[2]));
        q[3] = df_add(q[3], df_mul(v[t], m[3]));
    }
    v = q;
}
vec4 collapse_row(vec2 v[4]) { return vec4(v[0].x + v[0].y, v[1].x + v[1].y, v[2].x + v[2].y, v[3].x + v[3].y); }
`;

// codegen.ts's RULE_LIB.
const RULE_LIB = `
mat3 wr_upper3(mat4 m) { return mat3(m[0].xyz, m[1].xyz, m[2].xyz); }
mat4 wr_face(mat4 m) {
    return mat4(
        vec4(length(m[0].xyz), 0.0, 0.0, 0.0),
        vec4(0.0, length(m[1].xyz), 0.0, 0.0),
        vec4(0.0, 0.0, length(m[2].xyz), 0.0),
        m[3]);
}
mat4 wr_pixel(mat4 m, mat4 p, mat4 k, float face) {
    vec4 t = m[3];
    vec4 c0 = p * t;
    vec4 c1 = p * (t + vec4(0.0, 1.0, 0.0, 0.0));
    float per = abs(c1.y / max(c1.w, 1.0e-5) - c0.y / max(c0.w, 1.0e-5));
    float s = k[0][0] / max(per, 1.0e-20);
    if (face > 0.5) {
        return mat4(vec4(s, 0.0, 0.0, 0.0), vec4(0.0, s, 0.0, 0.0), vec4(0.0, 0.0, s, 0.0), t);
    }
    vec3 a0 = m[0].xyz / max(length(m[0].xyz), 1.0e-20);
    vec3 a1 = m[1].xyz / max(length(m[1].xyz), 1.0e-20);
    vec3 a2 = m[2].xyz / max(length(m[2].xyz), 1.0e-20);
    return mat4(vec4(a0 * s, 0.0), vec4(a1 * s, 0.0), vec4(a2 * s, 0.0), t);
}
mat4 wr_inv_ortho(mat4 m) {
    vec3 r0 = m[0].xyz / max(dot(m[0].xyz, m[0].xyz), 1.0e-30);
    vec3 r1 = m[1].xyz / max(dot(m[1].xyz, m[1].xyz), 1.0e-30);
    vec3 r2 = m[2].xyz / max(dot(m[2].xyz, m[2].xyz), 1.0e-30);
    vec3 t = m[3].xyz;
    return mat4(
        vec4(r0.x, r1.x, r2.x, 0.0),
        vec4(r0.y, r1.y, r2.y, 0.0),
        vec4(r0.z, r1.z, r2.z, 0.0),
        vec4(-dot(r0, t), -dot(r1, t), -dot(r2, t), 1.0));
}
`;

// ─── Types and values of the generic path ─────────────────────────────

interface GlslT { readonly glsl: string; readonly sym: string; readonly kind: "f32" | "i32" | "u32" | "vec" | "mat"; readonly dim: number }

function glslTypeOf(t: Type, where: string): GlslT {
  switch (t.kind) {
    case "Float": return { glsl: "float", sym: "f32", kind: "f32", dim: 1 };
    case "Int": return t.signed ? { glsl: "int", sym: "i32", kind: "i32", dim: 1 } : { glsl: "uint", sym: "u32", kind: "u32", dim: 1 };
    case "Vector":
      if (t.element.kind !== "Float") throw new Error(`derived rule (${where}): only vecN<f32> supported`);
      return { glsl: `vec${t.dim}`, sym: `vec${t.dim}_f32`, kind: "vec", dim: t.dim };
    case "Matrix":
      if (t.element.kind !== "Float" || t.rows !== t.cols || (t.rows !== 3 && t.rows !== 4)) {
        throw new Error(`derived rule (${where}): only mat3x3<f32> / mat4x4<f32> supported`);
      }
      return { glsl: `mat${t.rows}`, sym: `mat${t.rows}_f32`, kind: "mat", dim: t.rows };
    default: throw new Error(`derived rule (${where}): unsupported type kind '${t.kind}'`);
  }
}

/** Main-heap texels a value of this type takes (rows of four words). */
function rowsOf(t: GlslT): number { return t.kind === "mat" ? t.dim : 1; }

function emitLoader(t: GlslT): string {
  if (t.kind === "mat") {
    const sw = t.dim === 4 ? "" : ".xyz";
    const rows = Array.from({ length: t.dim }, (_, r) => `row_f32(h, ${r}u)${sw}`).join(", ");
    // (the rows are the columns of the matrix built from them)
    return `\n${t.glsl} load_${t.sym}(uint h) { return transpose(${t.glsl}(${rows})); }\n`;
  }
  const word = (i: number): string => i === 0 ? "b" : `b + ${i}u`;
  const b = "uint b = slot_payload(h) >> 2u;";
  if (t.kind === "f32") return `\nfloat load_f32(uint h) { ${b} return _wgl_f4(MainHeap, b); }\n`;
  if (t.kind === "u32") return `\nuint load_u32(uint h) { ${b} return _wgl_u4(MainHeap, b); }\n`;
  if (t.kind === "i32") return `\nint load_i32(uint h) { ${b} return int(_wgl_u4(MainHeap, b)); }\n`;
  const comps = Array.from({ length: t.dim }, (_, i) => `_wgl_f4(MainHeap, ${word(i)})`).join(", ");
  return `\n${t.glsl} load_${t.sym}(uint h) { ${b} return ${t.glsl}(${comps}); }\n`;
}

/** Texel k of a value `v` of type t, as it lies in the main heap. */
function texelOf(t: GlslT, v: string): string {
  switch (t.kind) {
    case "f32": return `floatBitsToUint(vec4(${v}, 0.0, 0.0, 0.0))`;
    case "u32": return `uvec4(${v}, 0u, 0u, 0u)`;
    case "i32": return `uvec4(uint(${v}), 0u, 0u, 0u)`;
    case "vec": return `floatBitsToUint(vec4(${v}${", 0.0".repeat(4 - t.dim)}))`;
    // the heap holds a matrix by rows, four words a row (a mat3's fourth is padding)
    case "mat": return t.dim === 4
      ? `floatBitsToUint(vec4(${v}[0][k], ${v}[1][k], ${v}[2][k], ${v}[3][k]))`
      : `floatBitsToUint(vec4(${v}[0][k], ${v}[1][k], ${v}[2][k], 0.0))`;
  }
}

// ─── IR → GLSL expressions (the subset a rule body can be) ────────────

function scalarName(t: Type): string {
  switch (t.kind) {
    case "Float": return "float";
    case "Bool": return "bool";
    case "Int": return t.signed ? "int" : "uint";
    default: throw new Error("derived rule: non-scalar type where scalar expected");
  }
}
function typeName(t: Type): string {
  switch (t.kind) {
    case "Float": case "Bool": case "Int": return scalarName(t);
    case "Vector": return `${t.element.kind === "Float" ? "" : t.element.kind === "Bool" ? "b" : t.element.kind === "Int" && t.element.signed ? "i" : "u"}vec${t.dim}`;
    case "Matrix":
      if (t.rows !== t.cols) return `mat${t.cols}x${t.rows}`;
      return `mat${t.rows}`;
    default: throw new Error(`derived rule: unsupported type '${t.kind}' in rule body`);
  }
}
function literal(l: Literal): string {
  switch (l.kind) {
    case "Bool": return l.value ? "true" : "false";
    case "Int": return l.signed ? `${l.value}` : `${l.value >>> 0}u`;
    case "Float": {
      if (!Number.isFinite(l.value)) return "0.0";
      const s = `${l.value}`;
      return /[.e]/.test(s) ? s : `${s}.0`;
    }
    case "Null": return "0";
  }
}
const BIN: Partial<Record<Expr["kind"], string>> = {
  Add: "+", Sub: "-", Mul: "*", Div: "/",
  MulMatMat: "*", MulMatVec: "*", MulVecMat: "*",
  And: "&&", Or: "||", BitAnd: "&", BitOr: "|", BitXor: "^",
  Eq: "==", Neq: "!=", Lt: "<", Le: "<=", Gt: ">", Ge: ">=",
};
function printExpr(e: Expr): string {
  switch (e.kind) {
    case "Var": return e.var.name;
    case "Const": return literal(e.value);
    case "Neg": return `(-${printExpr(e.value)})`;
    case "Not": return `(!${printExpr(e.value)})`;
    case "BitNot": return `(~${printExpr(e.value)})`;
    case "Add": case "Sub": case "Mul": case "Div":
    case "MulMatMat": case "MulMatVec": case "MulVecMat":
    case "And": case "Or": case "BitAnd": case "BitOr": case "BitXor":
    case "Eq": case "Neq": case "Lt": case "Le": case "Gt": case "Ge":
      return `(${printExpr(e.lhs)} ${BIN[e.kind]} ${printExpr(e.rhs)})`;
    case "Mod": {
      const l = printExpr(e.lhs), r = printExpr(e.rhs);
      // `%` is for integers only; WGSL's on floats truncates
      return e.type.kind === "Int" ? `(${l} % ${r})` : `(${l} - ${r} * trunc(${l} / ${r}))`;
    }
    case "ShiftLeft": case "ShiftRight":
      return `(${printExpr(e.lhs)} ${e.kind === "ShiftLeft" ? "<<" : ">>"} ${printExpr(e.rhs)})`;
    case "Transpose": return `transpose(${printExpr(e.value)})`;
    case "Determinant": return `determinant(${printExpr(e.value)})`;
    case "Dot": return `dot(${printExpr(e.lhs)}, ${printExpr(e.rhs)})`;
    case "Cross": return `cross(${printExpr(e.lhs)}, ${printExpr(e.rhs)})`;
    case "Length": return `length(${printExpr(e.value)})`;
    case "VecSwizzle": return `${printExpr(e.value)}.${e.comps.join("")}`;
    case "VecItem": return `${printExpr(e.value)}[${printExpr(e.index)}]`;
    case "MatrixCol": return `${printExpr(e.matrix)}[${printExpr(e.col)}]`;
    case "MatrixElement": return `${printExpr(e.matrix)}[${printExpr(e.col)}][${printExpr(e.row)}]`;
    case "NewVector": return `${typeName(e.type)}(${e.components.map(printExpr).join(", ")})`;
    case "Conditional":
      return e.cond.type.kind === "Vector"
        ? `mix(${printExpr(e.ifFalse)}, ${printExpr(e.ifTrue)}, ${printExpr(e.cond)})`
        : `(${printExpr(e.cond)} ? ${printExpr(e.ifTrue)} : ${printExpr(e.ifFalse)})`;
    case "ConvertMatrix":
    case "Convert": return `${typeName(e.type)}(${printExpr(e.value)})`;
    case "Field": return `${printExpr(e.target)}.${e.name}`;
    case "Item": return `${printExpr(e.target)}[${printExpr(e.index)}]`;
    case "CallIntrinsic": {
      // the rule library has the same names in both languages
      const name = e.op.emit.wgsl.startsWith("wr_") ? e.op.emit.wgsl : e.op.emit.glsl;
      return `${name}(${e.args.map(printExpr).join(", ")})`;
    }
    default:
      throw new Error(`derived rule: IR node '${e.kind}' is not supported in a rule body`);
  }
}

// ─── Arms: `uvec4 arm_<id>(in0, …, k)` = texel k of the rule's value ──
//
// The df32 products are NOT part of an arm. The kernel has ONE place that
// multiplies chains (see buildUberKernelGL): an arm only says which of its
// inputs form which chain (`chainsOf`) and gets the products. With the
// product code in every arm, Direct3D's compiler (ANGLE on Windows) took
// minutes for a kernel of seven rules; its time grows much faster than the
// code it is given.

/** The df32 chains a rule needs: lists of input indices. `rowOnly`: only row k of the (one) product. */
function chainsOf(entry: RuleEntry, shape: Shape): { chains: number[][]; rowOnly: boolean } {
  switch (shape.kind) {
    case "collapse": return { chains: [[0]], rowOnly: true };
    case "matmulChain": return { chains: [Array.from({ length: shape.arity }, (_, i) => i)], rowOnly: true };
    case "normalMatrix": return { chains: [], rowOnly: false };
    case "generic": {
      const plan = planGeneric(entry);
      return { chains: plan.chs.map((j) => [...plan.chains[j]!]), rowOnly: false };
    }
  }
}

/** The arm of a rule, and the call of it (`rows`: name of the array of product rows, four a chain). */
function emitArm(entry: RuleEntry, shape: Shape): { fn: string; call: (ins: string[], rows: string) => string } {
  const id = entry.id;
  switch (shape.kind) {
    case "collapse": case "matmulChain":
      return { fn: "", call: (_ins, rows) => `floatBitsToUint(${rows}[k])` };
    case "normalMatrix":
      // row k of the upper 3×3 of the transpose: NM[k, j] = M[j, k]
      return {
        fn: `
uvec4 arm_${id}(uint in0, uint k) {
    vec2 a = load_entry_mat4(in0, 0u, k);
    vec2 b = load_entry_mat4(in0, 1u, k);
    vec2 c = load_entry_mat4(in0, 2u, k);
    return floatBitsToUint(vec4(a.x + a.y, b.x + b.y, c.x + c.y, 0.0));
}
`,
        call: (ins) => `arm_${id}(${ins[0]}, k)`,
      };
    case "generic": {
      const plan = planGeneric(entry);
      const inTs = entry.inputs.map((inp, i) => glslTypeOf(inp.type, `rule ${id} input ${i}`));
      const outT = glslTypeOf(entry.outputType, `rule ${id} output`);
      const ruleParams = [...plan.ins.map(i => `${inTs[i]!.glsl} in${i}`), ...plan.chs.map(j => `mat4 ch${j}`)].join(", ");
      const armParams = [...plan.ins.map(i => `uint in${i}`), ...plan.chs.map(j => `mat4 c${j}`), "uint k"].join(", ");
      let arm = "";
      for (const i of plan.ins) arm += `    ${inTs[i]!.glsl} a${i} = load_${inTs[i]!.sym}(in${i});\n`;
      const args = [...plan.ins.map(i => `a${i}`), ...plan.chs.map(j => `c${j}`)].join(", ");
      arm += `    ${outT.glsl} v = rule_${id}(${args});\n    return ${texelOf(outT, "v")};\n`;
      return {
        fn: `\n${outT.glsl} rule_${id}(${ruleParams}) {\n    return ${printExpr(plan.body)};\n}\n\nuvec4 arm_${id}(${armParams}) {\n${arm}}\n`,
        // (the rows of a product are the columns of the mat4 built from them)
        call: (ins, rows) => `arm_${id}(${[
          ...plan.ins.map(i => ins[i]!),
          ...plan.chs.map((_j, s) => `transpose(mat4(${rows}[${4 * s}], ${rows}[${4 * s + 1}], ${rows}[${4 * s + 2}], ${rows}[${4 * s + 3}]))`),
          "k",
        ].join(", ")})`,
      };
    }
  }
}

function outputRows(entry: RuleEntry, shape: Shape): number {
  switch (shape.kind) {
    case "collapse": case "matmulChain": return 4;
    case "normalMatrix": return 3;
    case "generic": return rowsOf(glslTypeOf(entry.outputType, `rule ${entry.id} output`));
  }
}

// ─── Top level ────────────────────────────────────────────────────────

/** The rules of a chunk's records: values into the main heap. */
export function buildUberKernelGL(registry: DerivedUniformRegistry, strideU32: number): GLUberKernel {
  const entries = registry.entries();
  const shapes = entries.map((e) => classify(e));
  const loaders = new Map<string, GlslT>();
  let usesLib = false;
  entries.forEach((e, i) => {
    if (shapes[i]!.kind !== "generic") return;
    e.inputs.forEach((inp, k) => { const t = glslTypeOf(inp.type, `rule ${e.id} input ${k}`); loaders.set(t.sym, t); });
    usesLib ||= planGeneric(e).usesLib;
  });
  const support = (usesLib ? RULE_LIB : "") + [...loaders.values()].map(emitLoader).join("");
  const arms = entries.map((e, i) => emitArm(e, shapes[i]!));
  const chains = entries.map((e, i) => chainsOf(e, shapes[i]!));
  // C chains a rule at most, each of L links at most
  const C = Math.max(0, ...chains.map((c) => c.chains.length));
  const L = Math.max(1, ...chains.flatMap((c) => c.chains.map((x) => x.length)));
  const inOf = (k: number): string => `rd(base + ${2 + k}u)`;
  // which inputs a rule multiplies
  const setup = entries.map((e, i) => {
    const c = chains[i]!;
    if (c.chains.length === 0) return "";
    let body = "";
    c.chains.forEach((chain, s) => {
      chain.forEach((inp, j) => { body += ` H[${s * L + j}] = ${inOf(inp)};`; });
      body += ` N[${s}] = ${chain.length}u;`;
    });
    body += ` slots = ${c.chains.length}u;`;
    if (c.rowOnly) body += " rlo = k; rhi = k + 1u;";
    return `    if (rule == ${e.id >>> 0}u) {${body} }`;
  }).filter((x) => x !== "").join("\n");
  const cases = entries.map((e, i) => {
    const ins = Array.from({ length: shapes[i]!.arity }, (_, k) => inOf(k));
    return `    if (rule == ${e.id >>> 0}u) { return ${arms[i]!.call(ins, "R")}; }`;
  }).join("\n");
  const rows = entries.map((e, i) => `    if (rule == ${e.id >>> 0}u) { return ${outputRows(e, shapes[i]!)}u; }`).join("\n");
  // The one place that multiplies: row r of chain s into R[4 s + r]. Its loops have bounds the
  // compiler does not know, so that it keeps them loops.
  const products = C === 0 ? "" : `
    uint H[${C * L}];
    uint N[${C}];
    for (int q = 0; q < ${C * L}; q++) { H[q] = 0u; }
    for (int q = 0; q < ${C}; q++) { N[q] = 0u; }
    uint slots = 0u;
    uint rlo = 0u;
    uint rhi = 4u ^ Count.zeroBits;
${setup}
    vec4 R[${4 * C}];
    for (int q = 0; q < ${4 * C}; q++) { R[q] = vec4(0.0); }
    for (uint s = 0u; s < slots; s++) {
        for (uint r = rlo; r < rhi; r++) {
            vec2 v[4];
            row_of(H[s * ${L}u], r, v);
            for (uint j = 1u; j < N[s]; j++) { row_mul(v, H[s * ${L}u + j]); }
            R[s * 4u + r] = collapse_row(v);
        }
    }`;
  const derive = `${BINDINGS(strideU32)}${DF32_LIB}${HELPERS}${support}${arms.map((a) => a.fn).join("")}
uvec4 kernel(uint i) {
    uint rec = i >> 2u;
    uint k = i & 3u;
    if (rec >= Count.count) { return uvec4(0u); }
    uint base = rec * RECORD_STRIDE;
    uint rule = rd(base);${products}
${cases}
    return uvec4(0u);
}`;
  const scatter = `
uniform usampler2D RecordData;
uniform usampler2D Scratch;
const uint RECORD_STRIDE = ${strideU32 >>> 0}u;
uint rd(uint i) { return _wgl_u1(RecordData, i); }
uint rows_of(uint rule) {
${rows}
    return 0u;
}
uint target(uint v) {
    uint base = (v >> 2u) * RECORD_STRIDE;
    uint k = v & 3u;
    if (k >= rows_of(rd(base))) { return 0xFFFFFFFFu; }
    // the output handle's payload is a byte offset in the heap; a texel is 16 bytes
    return ((rd(base + 1u) & 0x1FFFFFFFu) >> 4u) + k;
}
uvec4 value(uint v) { return texelFetch(Scratch, _wgl_at(v), 0); }`;
  return { derive, scatter, texels: GL_RULE_TEXELS };
}

/**
 * The chain records (GPU transform propagation, codegen.ts's CHAIN arm):
 * the df32 product of a record's links into its constituent slot, both
 * halves kept.
 */
export function buildChainKernelGL(strideU32: number): GLUberKernel {
  const derive = `${BINDINGS(strideU32)}${DF32_LIB}${HELPERS}
uvec4 kernel(uint i) {
    uint rec = i >> 3u;
    uint k = i & 7u;
    if (rec >= Count.count) { return uvec4(0u); }
    uint base = rec * RECORD_STRIDE;
    if (rd(base) != ${CHAIN_RULE_ID >>> 0}u) { return uvec4(0u); }
    uint count = rd(base + 2u);
    uint r = k >> 1u;
    vec2 v[4];
    for (uint c = 0u; c < 4u; c++) { v[c] = vec2(c == r ? 1.0 : 0.0, 0.0); }
    for (uint j = 0u; j < count; j++) { row_mul(v, rd(base + 3u + j)); }
    uint c0 = (k & 1u) * 2u;
    return floatBitsToUint(vec4(v[c0], v[c0 + 1u]));
}`;
  const scatter = `
uniform usampler2D RecordData;
uniform usampler2D Scratch;
const uint RECORD_STRIDE = ${strideU32 >>> 0}u;
uint rd(uint i) { return _wgl_u1(RecordData, i); }
uint target(uint v) {
    uint base = (v >> 3u) * RECORD_STRIDE;
    if (rd(base) != ${CHAIN_RULE_ID >>> 0}u) { return 0xFFFFFFFFu; }
    // a slot is eight texels of the constituents (two df32 entries each)
    return (rd(base + 1u) & 0x1FFFFFFFu) * 8u + (v & 7u);
}
uvec4 value(uint v) { return texelFetch(Scratch, _wgl_at(v), 0); }`;
  return { derive, scatter, texels: GL_CHAIN_TEXELS };
}
