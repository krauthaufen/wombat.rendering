// §7 v2 — uber-kernel codegen.
//
// Emits the single compute kernel from the rule registry. One thread per
// record; each thread switches on `rule_id` and runs the matching arm:
// load the inputs (df32 from a constituent slot, or plain f32 from the
// drawHeader), do the math, write the result to MainHeap.
//
// v0 supports the rule shapes the standard trafo recipes need:
//   • a single mat4 input, output mat4  → collapse
//   • a left-fold MulMatMat over N mat4 inputs, output mat4 → dfmulN + collapse
//   • a single mat4 input, output mat3  → upper-3×3 of the transposed input (normal matrix)
// Arbitrary IR rules (the wgsl `expr()` lowering path) land in a follow-up;
// codegen throws on a shape it doesn't recognise. See docs/derived-uniforms-extensible.md.

import type { Expr, Type, Literal } from "@aardworx/wombat.shader/ir";
import { visitExprChildren } from "@aardworx/wombat.shader/ir";
import { mapExpr } from "@aardworx/wombat.shader/passes";
import type { DerivedUniformRegistry, RuleEntry } from "./registry.js";

export interface UberKernel {
  readonly wgsl: string;
  /** Record stride (u32 words) the kernel was generated for — must match RecordsBuffer.strideWords. */
  readonly strideU32: number;
}

/**
 * Reserved rule id for the built-in variable-length trafo-chain arm (GPU
 * transform propagation). A chain record is laid out as
 *   [ CHAIN_RULE_ID, out_slot, count, link0, link1, … ]
 * where each `linkK` is a Constituent handle. The arm folds the df32 product
 * `link0 · link1 · … · link(count-1)` and writes it (collapsed) to `out_slot`.
 * One arm handles every chain length, so distinct SG ancestor paths don't each
 * spawn a kernel arm / recompile. Kept far above the registry's monotonic ids
 * (which start at 0) so it can never collide. See docs/gpu-transform-propagation.md.
 */
export const CHAIN_RULE_ID = 0x7fffffff;

// ─── Rule-shape classification ────────────────────────────────────────

export type Shape =
  | { kind: "collapse"; arity: 1 }                 // mat4 in → mat4 out (df32-precise)
  | { kind: "matmulChain"; arity: number }         // L1·…·LN (all mat4) → mat4 out (df32-precise)
  | { kind: "normalMatrix"; arity: 1 }             // mat4 in → mat3 out (upper-3×3 of transpose, df32)
  | { kind: "generic"; arity: number };            // arbitrary IR, lowered via the wgsl printer (f32)

function isMat4(e: Expr): boolean {
  const t = e.type;
  return t.kind === "Matrix" && t.rows === 4 && t.cols === 4 && t.element.kind === "Float";
}
function isMat3(t: Expr["type"]): boolean {
  return t.kind === "Matrix" && t.rows === 3 && t.cols === 3 && t.element.kind === "Float";
}

/** A mat4 "leaf" is `ReadInput("Uniform", …)` or `Inverse(ReadInput("Uniform", …))`. */
function isMat4Leaf(e: Expr): boolean {
  if (e.kind === "ReadInput" && e.scope === "Uniform" && isMat4(e)) return true;
  if (e.kind === "Inverse" && isMat4(e) && e.value.kind === "ReadInput" && e.value.scope === "Uniform") return true;
  return false;
}

/** Flatten a left-assoc `MulMatMat` tree into its leaf list (left→right), or undefined if it isn't one. */
function matmulChainLeaves(e: Expr): Expr[] | undefined {
  if (isMat4Leaf(e)) return [e];
  if (e.kind === "MulMatMat" && isMat4(e)) {
    const left = matmulChainLeaves(e.lhs);
    const right = matmulChainLeaves(e.rhs);
    if (left && right) return [...left, ...right];
  }
  return undefined;
}

export function classify(entry: RuleEntry): Shape {
  const ir = entry.ir;
  // Preferred (df32-precise) shapes for the standard trafo recipes.
  if (isMat3(entry.outputType) && entry.inputs.length === 1) return { kind: "normalMatrix", arity: 1 };
  if (!isMat3(entry.outputType)) {
    const chain = matmulChainLeaves(ir);
    if (chain !== undefined) {
      if (chain.length === 1) return { kind: "collapse", arity: 1 };
      // The arm consumes inputs positionally in chain order; that matches `entry.inputs`
      // (first-appearance order) only when no leaf is repeated — otherwise fall to generic.
      if (chain.length === entry.inputs.length) return { kind: "matmulChain", arity: chain.length };
    }
  }
  // Anything else: lower the IR via the wgsl printer (single precision).
  return { kind: "generic", arity: entry.inputs.length };
}

// ─── WGSL fragments ───────────────────────────────────────────────────

// Error-free transforms survive ONLY if the compiler cannot see their
// algebra: WebKit's WGSL→MSL path compiles with fast-math, which folds
// (a+b)-a → b (two_sum dies) and distributes Dekker's split products into
// exact cancellation (two_prod dies) — df32 silently degrades to f32, the
// planet-scale 0.25m wobble on iOS. Desktop drivers fold the naked forms
// too. Defense: the EFT-critical constants 1/-1/0 come from the `Count`
// uniform, whose contents no shader compiler can constant-fold; validated
// per-primitive on Apple M-series + NVIDIA/Vulkan (df32-probe, variant J).
const DF32_LIB = /* wgsl */ `
// launder: value-preserving, but an opaque integer op the optimizer
// cannot trace through (Count.zeroBits == 0 at runtime).
fn ln_(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ Count.zeroBits); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let s  = a + b;
  let bb = fma(Count.one, s, -a);
  let t1 = fma(Count.one, s, -bb);
  let t2 = fma(Count.one, a, -t1);
  let t3 = fma(Count.one, b, -bb);
  return vec2<f32>(s, t2 + t3);
}
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let t = fma(Count.one, s, -a);
  return vec2<f32>(s, fma(Count.one, b, -t));
}
// Veltkamp split with LAUNDERED halves. The laundering is load-bearing on
// two fronts: Apple's fast-math distributes Dekker's partial products into
// exact symbolic cancellation (err ≡ a*b - p ≡ 0) unless the halves are
// opaque; and an fma-based two_prod (err = fma(a,b,-p)) is NOT an option —
// Qualcomm Adreno and Intel Xe lower fma() to an unfused multiply-add,
// which makes that error term exactly zero. Laundered Dekker needs no fma
// at all, so it is exact on every backend probed (NVIDIA/Vulkan, Apple
// M-series/Metal, Adreno/Android, Intel Xe/D3D).
fn lsplit12(a: f32) -> vec2<f32> {
  // 12/12 mantissa split (11 explicit + implicit high bits): every partial
  // product below is <= 24 bits, i.e. exactly representable in f32.
  let hi = bitcast<f32>(bitcast<u32>(a) & 0xFFFFF000u);
  return vec2<f32>(ln_(hi), ln_(a - hi));
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  let A = lsplit12(a);
  let B = lsplit12(b);
  let err = ((A.x * B.x - p) + A.x * B.y + A.y * B.x) + A.y * B.y;
  return vec2<f32>(p, err);
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = two_sum(a.x, b.x);
  let t = two_sum(a.y, b.y);
  let s3 = quick_two_sum(s.x, s.y + t.x);
  return quick_two_sum(s3.x, s3.y + t.y);
}
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let p      = two_prod(a.x, b.x);
  let cross1 = fma(a.x, b.y, p.y);
  let cross  = fma(a.y, b.x, cross1);
  return quick_two_sum(p.x, cross);
}
`;

// Tagged-handle decode (must mirror records.ts: tag in top 3 bits, payload in low 29).
const HANDLE_HELPERS = /* wgsl */ `
const SLOT_PAYLOAD_MASK: u32 = 0x1FFFFFFFu;
fn slot_tag(h: u32) -> u32 { return h >> 29u; }
fn slot_payload(h: u32) -> u32 { return h & SLOT_PAYLOAD_MASK; }

// One df32 mat4 entry (r,c) of the matrix referenced by handle h.
//   tag 0 = constituent slot: Constituents[idx*16 + r*4 + c]   (df32 hi/lo)
//   tag 1 = host drawHeader:  MainHeap[(byte>>2) + r*4 + c]     (plain f32 → (v, 0))
fn load_entry_mat4(h: u32, r: u32, c: u32) -> vec2<f32> {
  let tag = slot_tag(h);
  let p   = slot_payload(h);
  if (tag == 0u) {
    return Constituents[p * 16u + r * 4u + c];
  }
  return vec2<f32>(MainHeap[(p >> 2u) + r * 4u + c], 0.0);
}

fn write_mat4_entry(out_byte: u32, r: u32, c: u32, v: f32) {
  MainHeap[(out_byte >> 2u) + r * 4u + c] = v;
}
// Write one df32 mat4 entry (r,c) into a constituent slot — keeps both hi+lo
// so a downstream §7 pass reads it at full df32 precision. Used by the chain
// pass, whose output IS a per-RO Model constituent (not a collapsed uniform).
fn write_constituent_entry(slot: u32, r: u32, c: u32, e: vec2<f32>) {
  Constituents[slot * 16u + r * 4u + c] = e;
}
fn write_mat3_entry(out_byte: u32, r: u32, c: u32, v: f32) {
  // std140 mat3<f32>: 3 rows × 4-float stride; the 4th column per row is left untouched.
  MainHeap[(out_byte >> 2u) + r * 4u + c] = v;
}
`;

function bindings(strideU32: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> Constituents: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> MainHeap:     array<f32>;
@group(0) @binding(2) var<storage, read>       RecordData:   array<u32>;
struct CountUniform { count: u32, zeroBits: u32, one: f32, negOne: f32 }
@group(0) @binding(3) var<uniform>             Count: CountUniform;

const RECORD_STRIDE: u32 = ${strideU32 >>> 0}u;
`;
}

/** `collapse`: copy a single mat4 input (collapsing df32 hi+lo) to the output. */
function emitCollapseArm(id: number): string {
  return /* wgsl */ `
fn arm_${id}(in0: u32, out_byte: u32) {
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let e = load_entry_mat4(in0, r, c);
      write_mat4_entry(out_byte, r, c, e.x + e.y);
    }
  }
}
`;
}

/** `normalMatrix`: mat3 = upper-3×3 of the transpose of the single mat4 input. NM[i,j] = M[j,i]. */
function emitNormalMatrixArm(id: number): string {
  return /* wgsl */ `
fn arm_${id}(in0: u32, out_byte: u32) {
  for (var i: u32 = 0u; i < 3u; i = i + 1u) {
    for (var j: u32 = 0u; j < 3u; j = j + 1u) {
      let e = load_entry_mat4(in0, j, i);
      write_mat3_entry(out_byte, i, j, e.x + e.y);
    }
  }
}
`;
}

/** `matmulChain` of N mat4 inputs L0·L1·…·L(N-1), collapsed to f32. */
function emitMatMulChainArm(id: number, n: number): string {
  const params = Array.from({ length: n }, (_, i) => `in${i}: u32`).join(", ");
  let body = dfProductBody(n);
  body += `  for (var r: u32 = 0u; r < 4u; r = r + 1u) {\n`;
  body += `    for (var c: u32 = 0u; c < 4u; c = c + 1u) {\n`;
  body += `      let e = P[r * 4u + c];\n`;
  body += `      write_mat4_entry(out_byte, r, c, e.x + e.y);\n`;
  body += `    }\n`;
  body += `  }\n`;
  return `\nfn arm_${id}(${params}, out_byte: u32) {\n${body}}\n`;
}

/** `var P` = the df32 product `in0 · in1 · … · in(n-1)` of mat4 handles, row-major. */
function dfProductBody(n: number): string {
  // P holds the running product in df32, row-major (16 entries). Start P = L0, then P = P · Lk.
  let body = `  var P: array<vec2<f32>, 16>;\n`;
  body += `  for (var r: u32 = 0u; r < 4u; r = r + 1u) {\n`;
  body += `    for (var c: u32 = 0u; c < 4u; c = c + 1u) { P[r * 4u + c] = load_entry_mat4(in0, r, c); }\n`;
  body += `  }\n`;
  for (let k = 1; k < n; k++) {
    body += `  {\n`;
    body += `    var Q: array<vec2<f32>, 16>;\n`;
    body += `    for (var r: u32 = 0u; r < 4u; r = r + 1u) {\n`;
    body += `      for (var c: u32 = 0u; c < 4u; c = c + 1u) {\n`;
    body += `        var acc = vec2<f32>(0.0, 0.0);\n`;
    body += `        for (var t: u32 = 0u; t < 4u; t = t + 1u) {\n`;
    body += `          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(in${k}, t, c)));\n`;
    body += `        }\n`;
    body += `        Q[r * 4u + c] = acc;\n`;
    body += `      }\n`;
    body += `    }\n`;
    body += `    P = Q;\n`;
    body += `  }\n`;
  }
  return body;
}

/**
 * `dfchain_<n>(h0, …)`: the df32 product of n mat4 handles, collapsed to an
 * f32 matrix value. A generic (f32) rule takes the leaf products it contains
 * through this: `View · Model` cancels two planet-scale translations, which
 * only df32 survives; the collapsed result is view-space sized and safe in f32.
 */
function emitDfChainFn(n: number): string {
  const params = Array.from({ length: n }, (_, i) => `in${i}: u32`).join(", ");
  let body = dfProductBody(n);
  body += `  var m: mat4x4<f32>;\n`;
  body += `  for (var r: u32 = 0u; r < 4u; r = r + 1u) {\n`;
  body += `    for (var c: u32 = 0u; c < 4u; c = c + 1u) { let e = P[r * 4u + c]; m[c][r] = e.x + e.y; }\n`;
  body += `  }\n`;
  body += `  return m;\n`;
  return `\nfn dfchain_${n}(${params}) -> mat4x4<f32> {\n${body}}\n`;
}

/**
 * Functions a rule body may call by name (`CallIntrinsic`), beyond WGSL's
 * builtins. Emitted only into a kernel that has a rule calling one. The CPU
 * interpreter has the same functions (cpuEval.ts).
 *
 *   wr_upper3(m)            upper-left 3x3 of a mat4
 *   wr_face(m)              m with its upper 3x3 replaced by diag(|col0|, |col1|, |col2|):
 *                           the frame of m turned to the axes of the space m maps to
 *   wr_pixel(m, p, k, face) m with its upper 3x3 replaced so that one unit is
 *                           k[0][0] NDC-y units under the projection p at m's origin
 *                           (k = 2 * pixels / viewport height): s * identity when
 *                           face > 0.5, else s * the normalised columns of m
 *   wr_inv_ortho(m)         inverse of an affine m whose upper 3x3 has orthogonal columns
 */
export const RULE_LIB = /* wgsl */ `
fn wr_upper3(m: mat4x4<f32>) -> mat3x3<f32> { return mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz); }
fn wr_face(m: mat4x4<f32>) -> mat4x4<f32> {
  return mat4x4<f32>(
    vec4<f32>(length(m[0].xyz), 0.0, 0.0, 0.0),
    vec4<f32>(0.0, length(m[1].xyz), 0.0, 0.0),
    vec4<f32>(0.0, 0.0, length(m[2].xyz), 0.0),
    m[3]);
}
fn wr_pixel(m: mat4x4<f32>, p: mat4x4<f32>, k: mat4x4<f32>, face: f32) -> mat4x4<f32> {
  let t = m[3];
  let c0 = p * t;
  let c1 = p * (t + vec4<f32>(0.0, 1.0, 0.0, 0.0));
  let per = abs(c1.y / max(c1.w, 1.0e-5) - c0.y / max(c0.w, 1.0e-5));
  let s = k[0][0] / max(per, 1.0e-20);
  if (face > 0.5) {
    return mat4x4<f32>(vec4<f32>(s, 0.0, 0.0, 0.0), vec4<f32>(0.0, s, 0.0, 0.0), vec4<f32>(0.0, 0.0, s, 0.0), t);
  }
  let a0 = m[0].xyz / max(length(m[0].xyz), 1.0e-20);
  let a1 = m[1].xyz / max(length(m[1].xyz), 1.0e-20);
  let a2 = m[2].xyz / max(length(m[2].xyz), 1.0e-20);
  return mat4x4<f32>(vec4<f32>(a0 * s, 0.0), vec4<f32>(a1 * s, 0.0), vec4<f32>(a2 * s, 0.0), t);
}
fn wr_inv_ortho(m: mat4x4<f32>) -> mat4x4<f32> {
  let r0 = m[0].xyz / max(dot(m[0].xyz, m[0].xyz), 1.0e-30);
  let r1 = m[1].xyz / max(dot(m[1].xyz, m[1].xyz), 1.0e-30);
  let r2 = m[2].xyz / max(dot(m[2].xyz, m[2].xyz), 1.0e-30);
  let t = m[3].xyz;
  return mat4x4<f32>(
    vec4<f32>(r0.x, r1.x, r2.x, 0.0),
    vec4<f32>(r0.y, r1.y, r2.y, 0.0),
    vec4<f32>(r0.z, r1.z, r2.z, 0.0),
    vec4<f32>(-dot(r0, t), -dot(r1, t), -dot(r2, t), 1.0));
}
`;

/** Built-in `CHAIN` arm (GPU transform propagation): variable-length df32
 *  matmul chain read straight from the record. `RecordData[base+2]` = count;
 *  `RecordData[base+3+k]` = link k (Constituent handle). Folds
 *  P = L0·L1·…·L(count-1) in df32 and writes it — keeping BOTH hi+lo — into the
 *  output CONSTITUENT slot (`out_slot` = the out handle's payload), so a later
 *  §7 pass reads it at full df32 precision. The inverse half is produced by a
 *  second chain record over the links' inv slots in reverse order (same arm).
 *  P starts at identity so count==0 yields identity. */
const CHAIN_ARM = /* wgsl */ `
fn arm_chain(base: u32, out_slot: u32) {
  let count = RecordData[base + 2u];
  var P: array<vec2<f32>, 16>;
  for (var i: u32 = 0u; i < 16u; i = i + 1u) { P[i] = vec2<f32>(0.0, 0.0); }
  P[0] = vec2<f32>(1.0, 0.0); P[5] = vec2<f32>(1.0, 0.0);
  P[10] = vec2<f32>(1.0, 0.0); P[15] = vec2<f32>(1.0, 0.0);
  for (var k: u32 = 0u; k < count; k = k + 1u) {
    let h = RecordData[base + 3u + k];
    var Q: array<vec2<f32>, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {
          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(h, t, c)));
        }
        Q[r * 4u + c] = acc;
      }
    }
    P = Q;
  }
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      write_constituent_entry(out_slot, r, c, P[r * 4u + c]);
    }
  }
}
`;

// ─── Generic path: arbitrary IR lowered via the wgsl printer (f32) ────
//
// The rule's IR is rewritten so each input leaf — `ReadInput("Uniform", x)` or
// `Inverse(ReadInput("Uniform", x))` (the constituent's stored backward half, already
// inverted) — becomes a `Var("in<i>")`, then the wgsl `expr()` printer prints the body.
// Inputs/outputs are f32 (constituents are loaded collapsed); a leftover `Inverse` of a
// non-leaf throws (WGSL has no matrix inverse). Matrices are stored row-major in the heap
// and df32-row-major in the constituents, so the loader transposes into a WGSL (column-major)
// matrix value and the storer transposes back.

interface WgslT { readonly wgsl: string; readonly sym: string; readonly isMat: boolean; readonly dim: number }

function wgslTypeOf(t: Type, where: string): WgslT {
  switch (t.kind) {
    case "Float": return { wgsl: "f32", sym: "f32", isMat: false, dim: 1 };
    case "Bool": throw new Error(`derived rule (${where}): bool is not a heap-storable type`);
    case "Int": return t.signed
      ? { wgsl: "i32", sym: "i32", isMat: false, dim: 1 }
      : { wgsl: "u32", sym: "u32", isMat: false, dim: 1 };
    case "Vector": {
      if (t.element.kind !== "Float") throw new Error(`derived rule (${where}): only vecN<f32> supported`);
      return { wgsl: `vec${t.dim}<f32>`, sym: `vec${t.dim}_f32`, isMat: false, dim: t.dim };
    }
    case "Matrix": {
      if (t.element.kind !== "Float") throw new Error(`derived rule (${where}): only matNxM<f32> supported`);
      if (t.rows !== t.cols || (t.rows !== 3 && t.rows !== 4)) {
        throw new Error(`derived rule (${where}): only mat3x3<f32> / mat4x4<f32> supported`);
      }
      return { wgsl: `mat${t.cols}x${t.rows}<f32>`, sym: `mat${t.cols}x${t.rows}_f32`, isMat: true, dim: t.rows };
    }
    default: throw new Error(`derived rule (${where}): unsupported type kind '${t.kind}'`);
  }
}

/** `load_<sym>(h: u32) -> <wgsl>` — from a constituent slot (df32, collapsed) or the main heap. */
function emitLoader(t: WgslT): string {
  if (t.isMat) {
    const n = t.dim;
    return `
fn load_${t.sym}(h: u32) -> ${t.wgsl} {
  var m: ${t.wgsl};
  for (var r: u32 = 0u; r < ${n}u; r = r + 1u) {
    for (var c: u32 = 0u; c < ${n}u; c = c + 1u) {
      let e = load_entry_mat4(h, r, c);
      m[c][r] = e.x + e.y;
    }
  }
  return m;
}
`;
  }
  // Scalar / vector: from the main heap only (constituents are mat4 trafos).
  const b = "let b = slot_payload(h) >> 2u;";
  if (t.dim === 1) {
    const conv = t.wgsl === "f32" ? "MainHeap[b]" : `bitcast<${t.wgsl}>(MainHeap[b])`;
    return `\nfn load_${t.sym}(h: u32) -> ${t.wgsl} { ${b} return ${conv}; }\n`;
  }
  const comps = Array.from({ length: t.dim }, (_, i) => (i === 0 ? "MainHeap[b]" : `MainHeap[b + ${i}u]`)).join(", ");
  return `\nfn load_${t.sym}(h: u32) -> ${t.wgsl} { ${b} return ${t.wgsl}(${comps}); }\n`;
}

/** `store_<sym>(out_byte: u32, v: <wgsl>)` — into the main heap. */
function emitStorer(t: WgslT): string {
  if (t.isMat) {
    const n = t.dim;
    const writeFn = n === 3 ? "write_mat3_entry" : "write_mat4_entry";
    return `
fn store_${t.sym}(out_byte: u32, v: ${t.wgsl}) {
  for (var r: u32 = 0u; r < ${n}u; r = r + 1u) {
    for (var c: u32 = 0u; c < ${n}u; c = c + 1u) { ${writeFn}(out_byte, r, c, v[c][r]); }
  }
}
`;
  }
  const b = "let b = out_byte >> 2u;";
  if (t.dim === 1) {
    const v = t.wgsl === "f32" ? "v" : "bitcast<f32>(v)";
    return `\nfn store_${t.sym}(out_byte: u32, v: ${t.wgsl}) { ${b} MainHeap[b] = ${v}; }\n`;
  }
  const comp = ["x", "y", "z", "w"];
  const writes = Array.from({ length: t.dim }, (_, i) => `MainHeap[b + ${i}u] = v.${comp[i]};`).join(" ");
  return `\nfn store_${t.sym}(out_byte: u32, v: ${t.wgsl}) { ${b} ${writes} }\n`;
}

function varExpr(idx: number, type: Type): Expr {
  return { kind: "Var", var: { name: `in${idx}`, type, mutable: false }, type };
}

// ── Minimal IR → WGSL expression printer (self-contained; covers the subset a
//    derived-rule body can be). Throws on anything not lowerable to plain WGSL. ──

function wgslScalar(t: Type): string {
  switch (t.kind) {
    case "Float": return "f32";
    case "Bool": return "bool";
    case "Int": return t.signed ? "i32" : "u32";
    default: throw new Error(`derived rule: non-scalar type where scalar expected`);
  }
}
function wgslTypeName(t: Type): string {
  switch (t.kind) {
    case "Float": return "f32";
    case "Bool": return "bool";
    case "Int": return t.signed ? "i32" : "u32";
    case "Vector": return `vec${t.dim}<${wgslScalar(t.element)}>`;
    case "Matrix": return `mat${t.cols}x${t.rows}<${wgslScalar(t.element)}>`;
    default: throw new Error(`derived rule: unsupported type '${t.kind}' in rule body`);
  }
}
function wgslLiteral(l: Literal): string {
  switch (l.kind) {
    case "Bool": return l.value ? "true" : "false";
    case "Int": return l.signed ? `${l.value}i` : `${l.value >>> 0}u`;
    case "Float": return Number.isFinite(l.value) ? (Number.isInteger(l.value) ? `${l.value}.0` : `${l.value}`) : "0.0";
    case "Null": return "0";
  }
}
const BIN: Partial<Record<Expr["kind"], string>> = {
  Add: "+", Sub: "-", Mul: "*", Div: "/", Mod: "%",
  MulMatMat: "*", MulMatVec: "*", MulVecMat: "*",
  And: "&&", Or: "||", BitAnd: "&", BitOr: "|", BitXor: "^",
  Eq: "==", Neq: "!=", Lt: "<", Le: "<=", Gt: ">", Ge: ">=",
};
function printExpr(e: Expr): string {
  switch (e.kind) {
    case "Var": return e.var.name;
    case "Const": return wgslLiteral(e.value);
    case "Neg": return `(-${printExpr(e.value)})`;
    case "Not": return `(!${printExpr(e.value)})`;
    case "BitNot": return `(~${printExpr(e.value)})`;
    case "Add": case "Sub": case "Mul": case "Div": case "Mod":
    case "MulMatMat": case "MulMatVec": case "MulVecMat":
    case "And": case "Or": case "BitAnd": case "BitOr": case "BitXor":
    case "Eq": case "Neq": case "Lt": case "Le": case "Gt": case "Ge":
      return `(${printExpr(e.lhs)} ${BIN[e.kind]} ${printExpr(e.rhs)})`;
    case "ShiftLeft": case "ShiftRight": {
      const op = e.kind === "ShiftLeft" ? "<<" : ">>";
      const r = e.rhs.type.kind === "Int" && !e.rhs.type.signed ? printExpr(e.rhs) : `u32(${printExpr(e.rhs)})`;
      return `(${printExpr(e.lhs)} ${op} ${r})`;
    }
    case "Transpose": return `transpose(${printExpr(e.value)})`;
    case "Determinant": return `determinant(${printExpr(e.value)})`;
    case "Dot": return `dot(${printExpr(e.lhs)}, ${printExpr(e.rhs)})`;
    case "Cross": return `cross(${printExpr(e.lhs)}, ${printExpr(e.rhs)})`;
    case "Length": return `length(${printExpr(e.value)})`;
    case "VecSwizzle": return `${printExpr(e.value)}.${e.comps.join("")}`;
    case "VecItem": return `${printExpr(e.value)}[${printExpr(e.index)}]`;
    case "MatrixCol": return `${printExpr(e.matrix)}[${printExpr(e.col)}]`;
    case "MatrixElement": return `${printExpr(e.matrix)}[${printExpr(e.col)}][${printExpr(e.row)}]`;
    case "NewVector": return `${wgslTypeName(e.type)}(${e.components.map(printExpr).join(", ")})`;
    case "Conditional": return `select(${printExpr(e.ifFalse)}, ${printExpr(e.ifTrue)}, ${printExpr(e.cond)})`;
    case "ConvertMatrix": {
      // WGSL has no constructor that truncates a matrix.
      const from = e.value.type, to = e.type;
      if (from.kind === "Matrix" && to.kind === "Matrix" && from.rows === 4 && to.rows === 3) return `wr_upper3(${printExpr(e.value)})`;
      return `${wgslTypeName(e.type)}(${printExpr(e.value)})`;
    }
    case "Convert": return `${wgslTypeName(e.type)}(${printExpr(e.value)})`;
    case "Field": return `${printExpr(e.target)}.${e.name}`;
    case "Item": return `${printExpr(e.target)}[${printExpr(e.index)}]`;
    case "CallIntrinsic": return `${e.op.emit.wgsl}(${e.args.map(printExpr).join(", ")})`;
    default:
      throw new Error(`derived rule: IR node '${e.kind}' is not supported in a rule body`);
  }
}

const INV_SUFFIX = "inv"; // names a synthetic "inverted constituent" leaf during rewriting

export interface GenericPlan {
  /** `rule_<id>` and `arm_<id>`. */
  readonly src: string;
  /** The rule body over `in<i>` (inputs) and `ch<j>` (df32 leaf products) — what `src` prints. */
  readonly body: Expr;
  /** Inputs the body reads, ascending. */
  readonly ins: readonly number[];
  /** Leaf products the body reads, ascending. */
  readonly chs: readonly number[];
  /** Factors (input indices) of every leaf product. */
  readonly chains: readonly (readonly number[])[];
  /** Arities of the `dfchain_<n>` functions the arm calls. */
  readonly chainArities: readonly number[];
  /** Whether the body calls a `wr_*` library function. */
  readonly usesLib: boolean;
}
const genericPlans = new WeakMap<RuleEntry, GenericPlan>();

/**
 * A generic rule as WGSL: `rule_<id>(…)`, the body printed over its inputs,
 * and `arm_<id>`, which loads them and stores the result.
 *
 * Input leaves — `ReadInput("Uniform", x)` or `Inverse(ReadInput("Uniform", x))`
 * (a constituent's stored backward half) — become parameters `in<i>`. A
 * product of two or more mat4 leaves is NOT printed as an f32 product: the
 * arm evaluates it in df32 (`dfchain_<n>`) and the body takes the collapsed
 * result as a parameter `ch<j>`.
 */
export function planGeneric(entry: RuleEntry): GenericPlan {
  const known = genericPlans.get(entry);
  if (known !== undefined) return known;
  const byName = new Map<string, number>();
  entry.inputs.forEach((inp, i) => byName.set(inp.inverse ? inp.name + INV_SUFFIX : inp.name, i));
  // Pass 1: collapse `Inverse(ReadInput("Uniform", x))` → `ReadInput("Uniform", xinv)`.
  const collapsed = mapExpr(entry.ir, (e) =>
    e.kind === "Inverse" && e.value.kind === "ReadInput" && e.value.scope === "Uniform"
      ? ({ kind: "ReadInput", scope: "Uniform", name: e.value.name + INV_SUFFIX, type: e.type } as Expr)
      : e,
  );
  // Pass 2 (bottom-up): every `ReadInput("Uniform", n)` → `Var("in<i>")`; a
  // mat4 product whose two sides are mat4 inputs or leaf products becomes
  // (or extends) a leaf product `Var("ch<j>")`.
  const chains: number[][] = [];
  const factorsOf = (e: Expr): number[] | undefined => {
    if (e.kind !== "Var" || !isMat4(e)) return undefined;
    const m = /^(in|ch)(\d+)$/.exec(e.var.name);
    if (m === null) return undefined;
    return m[1] === "in" ? [Number(m[2])] : chains[Number(m[2])];
  };
  const body = mapExpr(collapsed, (e) => {
    if (e.kind === "ReadInput" && e.scope === "Uniform") {
      const idx = byName.get(e.name);
      if (idx === undefined) throw new Error(`derived rule ${entry.id}: input leaf '${e.name}' not in the rule's input list`);
      return varExpr(idx, e.type);
    }
    if (e.kind === "MulMatMat" && isMat4(e)) {
      const l = factorsOf(e.lhs), r = factorsOf(e.rhs);
      if (l !== undefined && r !== undefined) {
        chains.push([...l, ...r]);
        return { kind: "Var", var: { name: `ch${chains.length - 1}`, type: e.type, mutable: false }, type: e.type } as Expr;
      }
    }
    return e;
  });
  // Anything not lowerable to plain WGSL? And: which inputs and products does the body read?
  const usedIn = new Set<number>(), usedCh = new Set<number>();
  let usesLib = false;
  const walk = (e: Expr): void => {
    if (e.kind === "Inverse") {
      throw new Error(`derived rule ${entry.id}: a matrix inverse in the rule body is not supported (WGSL has no inverse — only Inverse of a constituent input is, which reads its stored backward half)`);
    }
    if (e.kind === "ReadInput") throw new Error(`derived rule ${entry.id}: unresolved input leaf '${e.name}'`);
    if (e.kind === "Var") {
      const m = /^(in|ch)(\d+)$/.exec(e.var.name);
      if (m !== null) (m[1] === "in" ? usedIn : usedCh).add(Number(m[2]));
    }
    if (e.kind === "CallIntrinsic" && e.op.emit.wgsl.startsWith("wr_")) usesLib = true;
    if (e.kind === "ConvertMatrix") usesLib = true;
    visitExprChildren(e, walk);
  };
  walk(body);
  const inTs = entry.inputs.map((inp, i) => wgslTypeOf(inp.type, `rule ${entry.id} input ${i}`));
  const outT = wgslTypeOf(entry.outputType, `rule ${entry.id} output`);
  const ins = [...usedIn].sort((a, b) => a - b), chs = [...usedCh].sort((a, b) => a - b);
  const ruleParams = [...ins.map(i => `in${i}: ${inTs[i]!.wgsl}`), ...chs.map(j => `ch${j}: mat4x4<f32>`)].join(", ");
  const ruleFn = `\nfn rule_${entry.id}(${ruleParams}) -> ${outT.wgsl} {\n  return ${printExpr(body)};\n}\n`;
  const armParams = inTs.map((_, i) => `in${i}: u32`).join(", ");
  let arm = "";
  for (const i of ins) arm += `  let a${i} = load_${inTs[i]!.sym}(in${i});\n`;
  for (const j of chs) arm += `  let c${j} = dfchain_${chains[j]!.length}(${chains[j]!.map(i => `in${i}`).join(", ")});\n`;
  const callArgs = [...ins.map(i => `a${i}`), ...chs.map(j => `c${j}`)].join(", ");
  arm += `  store_${outT.sym}(out_byte, rule_${entry.id}(${callArgs}));\n`;
  const plan: GenericPlan = {
    src: `${ruleFn}\nfn arm_${entry.id}(${armParams.length > 0 ? armParams + ", " : ""}out_byte: u32) {\n${arm}}\n`,
    body, ins, chs, chains,
    chainArities: [...new Set(chs.map(j => chains[j]!.length))],
    usesLib,
  };
  genericPlans.set(entry, plan);
  return plan;
}

function emitGenericArm(entry: RuleEntry): string {
  return planGeneric(entry).src;
}

function genericTypes(entry: RuleEntry): WgslT[] {
  return [...entry.inputs.map((inp, i) => wgslTypeOf(inp.type, `rule ${entry.id} input ${i}`)), wgslTypeOf(entry.outputType, `rule ${entry.id} output`)];
}

function emitArm(entry: RuleEntry, shape: Shape): string {
  switch (shape.kind) {
    case "collapse": return emitCollapseArm(entry.id);
    case "normalMatrix": return emitNormalMatrixArm(entry.id);
    case "matmulChain": return emitMatMulChainArm(entry.id, shape.arity);
    case "generic": return emitGenericArm(entry);
  }
}

function emitCase(entry: RuleEntry, shape: Shape): string {
  const ins = Array.from({ length: shape.arity }, (_, i) => `RecordData[base + ${2 + i}u]`).join(", ");
  const args = shape.arity === 0 ? "out_byte" : `${ins}, out_byte`;
  return `    case ${entry.id >>> 0}u: { arm_${entry.id}(${args}); }`;
}

// ─── Top-level ────────────────────────────────────────────────────────

export function buildUberKernel(registry: DerivedUniformRegistry, strideU32: number): UberKernel {
  const entries = registry.entries();
  const shapes = entries.map((e) => classify(e));

  // Loaders / storers needed by the generic-path rules, deduped by WGSL type symbol.
  const ioTypes = new Map<string, WgslT>();
  entries.forEach((e, i) => {
    if (shapes[i]!.kind === "generic") for (const t of genericTypes(e)) ioTypes.set(t.sym, t);
  });
  const loadersStorers = [...ioTypes.values()].map((t) => emitLoader(t) + emitStorer(t)).join("");
  // What the generic rules call: df32 leaf products, and the rule library.
  const chainArities = new Set<number>();
  let usesLib = false;
  entries.forEach((e, i) => {
    if (shapes[i]!.kind !== "generic") return;
    const plan = planGeneric(e);
    for (const n of plan.chainArities) chainArities.add(n);
    usesLib ||= plan.usesLib;
  });
  const genericSupport = (usesLib ? RULE_LIB : "") + [...chainArities].sort((a, b) => a - b).map(emitDfChainFn).join("");

  const arms = entries.map((e, i) => emitArm(e, shapes[i]!)).join("");
  const cases = entries.map((e, i) => emitCase(e, shapes[i]!)).join("\n");
  // The CHAIN arm is always present (GPU transform propagation) and always
  // needs the df32 library.
  const needsDf32 = true;

  const wgsl = `${bindings(strideU32)}
${needsDf32 ? DF32_LIB : ""}
${HANDLE_HELPERS}
${loadersStorers}${genericSupport}
${arms}
${CHAIN_ARM}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= Count.count) { return; }
  let base = gid.x * RECORD_STRIDE;
  let rule_id = RecordData[base];
  let out_byte = RecordData[base + 1u] & SLOT_PAYLOAD_MASK;
  switch rule_id {
    case ${CHAIN_RULE_ID >>> 0}u: { arm_chain(base, out_byte); }
${cases}
    default: { return; }
  }
}
`;
  return { wgsl, strideU32 };
}
