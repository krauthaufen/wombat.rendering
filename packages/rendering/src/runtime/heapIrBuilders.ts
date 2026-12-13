// Shared IR builders for the heap-rendering path.
//
// Centralises the tiny utility helpers (constU32 / item / add / …) plus
// the heap-load expressions (loadHeaderRef / loadUniformByRef /
// loadAttributeByRef / loadInstanceByRef). Both `heapEffectIR.ts` (the
// substitute-based legacy path) and `heapDecoder.ts` (the
// composition-based decoder synthesis) consume these.
//
// Storage buffers heapU32 / headersU32 / heapF32 / heapV4f are exposed
// as `ReadInput("Uniform", name)` of array<...> type; indexing is
// `Item(buffer, index)`. The buffers themselves are added as
// StorageBuffer ValueDefs (see `heapStorageBufferDecls`) so the WGSL
// emitter materialises the `@group(0) @binding(N) var<storage, read>`
// declarations.

import {
  type Expr, type Stmt, type Type, type ValueDef,
  Tu32, Tf32, Vec,
} from "@aardworx/wombat.shader/ir";

// ─── Type shorthands ───────────────────────────────────────────────────

export const Tbool: Type = { kind: "Bool" };
export const Tvec2 = Vec(Tf32, 2);
export const Tvec3 = Vec(Tf32, 3);
export const Tvec4 = Vec(Tf32, 4);
export const Tmat4 = { kind: "Matrix" as const, element: Tf32, rows: 4, cols: 4 } as Type;
export const TarrU32:  Type = { kind: "Array", element: Tu32, length: "runtime" } as Type;
export const TarrF32:  Type = { kind: "Array", element: Tf32, length: "runtime" } as Type;
export const TarrVec4: Type = { kind: "Array", element: Tvec4, length: "runtime" } as Type;

// ─── Const + leaf expression builders ─────────────────────────────────

export const constU32 = (n: number): Expr => ({
  kind: "Const", type: Tu32, value: { kind: "Int", signed: false, value: n },
});
export const constF32 = (n: number): Expr => ({
  kind: "Const", type: Tf32, value: { kind: "Float", value: n },
});
export const readScope = (
  scope: "Uniform" | "Input" | "Builtin",
  name: string,
  type: Type,
): Expr => ({ kind: "ReadInput", scope, name, type });

// ─── Compound expression builders ─────────────────────────────────────

export const item = (target: Expr, index: Expr, elemType: Type): Expr => ({
  kind: "Item", target, index, type: elemType,
});
export const add = (lhs: Expr, rhs: Expr, type: Type): Expr => ({ kind: "Add", lhs, rhs, type });
export const sub = (lhs: Expr, rhs: Expr, type: Type): Expr => ({ kind: "Sub", lhs, rhs, type });
export const mul = (lhs: Expr, rhs: Expr, type: Type): Expr => ({ kind: "Mul", lhs, rhs, type });
export const div = (lhs: Expr, rhs: Expr, type: Type): Expr => ({ kind: "Div", lhs, rhs, type });
export const mod = (lhs: Expr, rhs: Expr, type: Type): Expr => ({ kind: "Mod", lhs, rhs, type });
export const eqU32 = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Eq", lhs, rhs, type: Tbool });
export const geU32 = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Ge", lhs, rhs, type: Tbool });
export const leU32 = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Le", lhs, rhs, type: Tbool });
export const shr = (lhs: Expr, rhs: Expr, type: Type): Expr => ({
  kind: "ShiftRight", lhs, rhs, type,
});
export const select = (cond: Expr, ifTrue: Expr, ifFalse: Expr, type: Type): Expr => ({
  kind: "Conditional", cond, ifTrue, ifFalse, type,
});
export const bitAnd = (lhs: Expr, rhs: Expr, type: Type): Expr => ({
  kind: "BitAnd", lhs, rhs, type,
});
export const ltF32 = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Lt", lhs, rhs, type: Tbool });
export const geF32 = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Ge", lhs, rhs, type: Tbool });
/** u32 → f32 numeric conversion. */
export const toF32 = (value: Expr): Expr => ({ kind: "Convert", value, type: Tf32 } as Expr);
/** Pure WGSL/GLSL intrinsic call (same emit name unless glsl differs). */
const callIntrinsic = (wgsl: string, glsl: string, ret: Type, args: Expr[]): Expr => ({
  kind: "CallIntrinsic",
  op: { name: wgsl, returnTypeOf: () => ret, pure: true, emit: { wgsl, glsl } },
  args, type: ret,
} as Expr);
export const absF32 = (e: Expr): Expr => callIntrinsic("abs", "abs", Tf32, [e]);
export const normalize3 = (e: Expr): Expr => callIntrinsic("normalize", "normalize", Tvec3, [e]);
export const unpack4x8unorm = (e: Expr): Expr =>
  callIntrinsic("unpack4x8unorm", "unpackUnorm4x8", Tvec4, [e]);
export const newVec = (components: Expr[], type: Type): Expr => ({
  kind: "NewVector", components, type,
});
export const matFromRows = (rows: Expr[], type: Type): Expr => ({
  kind: "MatrixFromRows", rows, type,
});

// ─── Storage-buffer references (Expr-form) ────────────────────────────

export const heapU32     = readScope("Uniform", "heapU32",     TarrU32);
export const headersU32  = readScope("Uniform", "headersU32",  TarrU32);
export const heapF32     = readScope("Uniform", "heapF32",     TarrF32);
export const heapV4f     = readScope("Uniform", "heapV4f",     TarrVec4);
export const drawTable        = readScope("Uniform", "drawTable",       TarrU32);
export const indexStorage     = readScope("Uniform", "indexStorage",    TarrU32);
export const firstDrawInTile  = readScope("Uniform", "firstDrawInTile", TarrU32);

// ─── Storage-buffer ValueDefs ─────────────────────────────────────────
//
// Bindings 0..3 are heap-arena typed views; 4..6 are megacall lookup
// buffers. Order matches the BindGroupLayout entries the runtime sets
// up — both sides walk module ValueDefs in declaration order and increment
// a slot counter to derive `@binding(N)`.

// `keep: true` on every heap-rendering binding: the host-side
// BindGroupLayout pins these at slots 0..6, so the WGSL must declare
// them at the same slots whether or not any code path on the current
// effect happens to reference each one (e.g. a shader with no mat4
// uniforms doesn't touch heapV4f, but the BGL still has slot 3).
export function heapArenaStorageDecls(): ValueDef[] {
  return [
    { kind: "StorageBuffer", binding: { group: 0, slot: 0 }, name: "heapU32",    layout: TarrU32,  access: "read", keep: true },
    { kind: "StorageBuffer", binding: { group: 0, slot: 1 }, name: "headersU32", layout: TarrU32,  access: "read", keep: true },
    { kind: "StorageBuffer", binding: { group: 0, slot: 2 }, name: "heapF32",    layout: TarrF32,  access: "read", keep: true },
    { kind: "StorageBuffer", binding: { group: 0, slot: 3 }, name: "heapV4f",    layout: TarrVec4, access: "read", keep: true },
  ];
}

/** Binding of the megacall's prefix buffer on WebGL2 (see `heapPrefix`). */
export const HEAP_PREFIX_BINDING = 60;

/**
 * WebGL2 only. There the scan cannot write `firstEmit` into the draw table
 * it reads, so its result lives in a buffer of its own:
 * `heapPrefix[0]` is the total emit count, `heapPrefix[1 + r]` record r's
 * first emit.
 */
export const heapPrefix = readScope("Uniform", "heapPrefix", TarrU32);

export function megacallPrefixStorageDecl(): ValueDef {
  return { kind: "StorageBuffer", binding: { group: 0, slot: HEAP_PREFIX_BINDING }, name: "heapPrefix", layout: TarrU32, access: "read", keep: true };
}

export function megacallLookupStorageDecls(): ValueDef[] {
  return [
    { kind: "StorageBuffer", binding: { group: 0, slot: 4 }, name: "drawTable",       layout: TarrU32, access: "read", keep: true },
    { kind: "StorageBuffer", binding: { group: 0, slot: 5 }, name: "indexStorage",    layout: TarrU32, access: "read", keep: true },
    { kind: "StorageBuffer", binding: { group: 0, slot: 6 }, name: "firstDrawInTile", layout: TarrU32, access: "read", keep: true },
  ];
}

// ─── Heap-load address builders ───────────────────────────────────────

/** `headersU32[drawIdx * stride + offset]` — a u32 ref slot in the drawHeader. */
export function loadHeaderRef(drawIdx: Expr, fieldByteOffset: number, strideU32: number): Expr {
  const fieldU32 = fieldByteOffset / 4;
  if (!Number.isInteger(fieldU32)) {
    throw new Error(`loadHeaderRef: byteOffset ${fieldByteOffset} is not 4-byte aligned`);
  }
  const drawOff = mul(drawIdx, constU32(strideU32), Tu32);
  const idx = fieldU32 === 0 ? drawOff : add(drawOff, constU32(fieldU32), Tu32);
  return item(headersU32, idx, Tu32);
}

/**
 * Load a per-draw uniform value from the heap given its `u32` ref.
 * Matrix → 4 vec4 columns from heapV4f; vec4 → one heapV4f read;
 * vec3/2/scalar → heapF32 reads + NewVector.
 */
export function loadUniformByRef(refIdent: Expr, wgslType: string): Expr {
  switch (wgslType) {
    case "mat4x4<f32>": {
      const base = div(add(refIdent, constU32(16), Tu32), constU32(16), Tu32);
      const cols: Expr[] = [];
      for (let i = 0; i < 4; i++) {
        const idx = i === 0 ? base : add(base, constU32(i), Tu32);
        cols.push(item(heapV4f, idx, Tvec4));
      }
      return matFromRows(cols, Tmat4);
    }
    case "vec4<f32>":
      return item(heapV4f, div(add(refIdent, constU32(16), Tu32), constU32(16), Tu32), Tvec4);
    case "vec3<f32>": {
      const base = div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32);
      return newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
        item(heapF32, add(base, constU32(2), Tu32), Tf32),
      ], Tvec3);
    }
    case "vec2<f32>": {
      const base = div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32);
      return newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
      ], Tvec2);
    }
    case "f32":
      return item(heapF32, div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32), Tf32);
    case "u32":
      return item(heapU32, div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32), Tu32);
    default:
      throw new Error(`heap: no IR loader for uniform type '${wgslType}'`);
  }
}

/**
 * Cyclic per-vertex/per-instance attribute load. `idx` is the vertex or
 * instance index. The allocation header at `ref/4 + 1` holds the
 * element length so `idx % length` broadcasts length-1 allocations.
 */
export function loadAttributeByRef(refIdent: Expr, idx: Expr, wgslType: string): Expr {
  const dataF32Base = div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32);
  const cyclic = (elemSize: number): Expr => {
    const length = item(heapU32, add(div(refIdent, constU32(4), Tu32), constU32(1), Tu32), Tu32);
    return mul(mod(idx, length, Tu32), constU32(elemSize), Tu32);
  };
  /** Header typeId (word 0 — same 16-byte cache line as the length the
   *  broadcast modulo already loads, so the packed-encoding branch costs
   *  no extra memory round-trip and is warp-coherent per field). */
  const typeId = item(heapU32, div(refIdent, constU32(4), Tu32), Tu32);
  /** One u32 element at the cyclic index (packed encodings: 4 B/elt). */
  const packedWord = (): Expr => add(dataF32Base, cyclic(1), Tu32);
  switch (wgslType) {
    case "vec3<f32>": {
      const base = add(dataF32Base, cyclic(3), Tu32);
      const tight = newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
        item(heapF32, add(base, constU32(2), Tu32), Tf32),
      ], Tvec3);
      // ENC_OCT32 (typeId 2): one u32/element — x = low unorm16, y = high
      // unorm16, both → [-1,1]; octahedral fold when z<0 (matches
      // build_vienna.py's oct_pack and the CPU decoder in renderbench).
      const u = item(heapU32, packedWord(), Tu32);
      const toSnorm = (word: Expr): Expr =>
        add(mul(toF32(word), constF32(2 / 65535), Tf32), constF32(-1.0), Tf32);
      const fx = toSnorm(bitAnd(u, constU32(0xffff), Tu32));
      const fy = toSnorm(shr(u, constU32(16), Tu32));
      const z = sub(sub(constF32(1.0), absF32(fx), Tf32), absF32(fy), Tf32);
      const neg = ltF32(z, constF32(0.0));
      const signOf = (v: Expr): Expr =>
        select(geF32(v, constF32(0.0)), constF32(1.0), constF32(-1.0), Tf32);
      const fold = (a: Expr, b: Expr): Expr =>   // (1-|b|) * sign(a)
        mul(sub(constF32(1.0), absF32(b), Tf32), signOf(a), Tf32);
      const oct = normalize3(newVec([
        select(neg, fold(fx, fy), fx, Tf32),
        select(neg, fold(fy, fx), fy, Tf32),
        z,
      ], Tvec3));
      return select(eqU32(typeId, constU32(2 /* ENC_OCT32 */)), oct, tight, Tvec3);
    }
    case "vec4<f32>": {
      const strideBytes = item(heapU32, add(div(refIdent, constU32(4), Tu32), constU32(2), Tu32), Tu32);
      const strideF = div(strideBytes, constU32(4), Tu32);
      const cycled = mod(idx, item(heapU32, add(div(refIdent, constU32(4), Tu32), constU32(1), Tu32), Tu32), Tu32);
      const off = mul(cycled, strideF, Tu32);
      const base = add(dataF32Base, off, Tu32);
      const w = select(eqU32(strideF, constU32(4)), item(heapF32, add(base, constU32(3), Tu32), Tf32), constF32(1.0), Tf32);
      const tight = newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
        item(heapF32, add(base, constU32(2), Tu32), Tf32),
        w,
      ], Tvec4);
      // ENC_C4B (typeId 3): one u32/element, RGBA8 unorm — a single
      // hardware unpack. (Vienna colours ship as C4b; storing them raw is
      // 4 B/vertex instead of the 12 B tight-RGB expansion.)
      const c4b = unpack4x8unorm(item(heapU32, packedWord(), Tu32));
      return select(eqU32(typeId, constU32(3 /* ENC_C4B */)), c4b, tight, Tvec4);
    }
    case "vec2<f32>": {
      const base = add(dataF32Base, cyclic(2), Tu32);
      return newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
      ], Tvec2);
    }
    case "f32": {
      const base = add(dataF32Base, cyclic(1), Tu32);
      return item(heapF32, base, Tf32);
    }
    case "u32": {
      const base = add(div(refIdent, constU32(4), Tu32), add(constU32(4), cyclic(1), Tu32), Tu32);
      return item(heapU32, base, Tu32);
    }
    default:
      throw new Error(`heap: no IR loader for attribute type '${wgslType}'`);
  }
}

/**
 * Per-instance uniform/attribute load: read element `iidx` from the
 * allocation (no cyclic-modulo wrap — instance count is exact).
 */
export function loadInstanceByRef(refIdent: Expr, iidx: Expr, wgslType: string): Expr {
  const dataF32Base = div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32);
  const dataVec4Base = div(add(refIdent, constU32(16), Tu32), constU32(16), Tu32);
  switch (wgslType) {
    case "mat4x4<f32>": {
      const off = mul(iidx, constU32(4), Tu32);
      const base = add(dataVec4Base, off, Tu32);
      const cols: Expr[] = [];
      for (let i = 0; i < 4; i++) {
        cols.push(item(heapV4f, add(base, constU32(i), Tu32), Tvec4));
      }
      return matFromRows(cols, Tmat4);
    }
    case "vec4<f32>":
      return item(heapV4f, add(dataVec4Base, iidx, Tu32), Tvec4);
    case "vec3<f32>": {
      const off = mul(iidx, constU32(3), Tu32);
      const base = add(dataF32Base, off, Tu32);
      return newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
        item(heapF32, add(base, constU32(2), Tu32), Tf32),
      ], Tvec3);
    }
    case "vec2<f32>": {
      const off = mul(iidx, constU32(2), Tu32);
      const base = add(dataF32Base, off, Tu32);
      return newVec([
        item(heapF32, base, Tf32),
        item(heapF32, add(base, constU32(1), Tu32), Tf32),
      ], Tvec2);
    }
    case "f32":
      return item(heapF32, add(dataF32Base, iidx, Tu32), Tf32);
    case "u32":
      return item(heapU32, add(div(add(refIdent, constU32(16), Tu32), constU32(4), Tu32), iidx, Tu32), Tu32);
    default:
      throw new Error(`heap: no IR loader for per-instance type '${wgslType}'`);
  }
}

// ─── Megacall search prelude (IR-level) ───────────────────────────────
//
// Reproduces the binary-search prelude (currently emitted as raw WGSL by
// `megacallSearchPrelude()` in heapEffect.ts) as a sequence of IR Stmts.
// Returns:
//   - the Stmt list to prepend at the top of the entry body
//   - Var handles for `heap_drawIdx`, `instId`, `vid` that body code can
//     reference via `{kind: "Var", var: ...}` expressions
//
// The bit-tile cadence (tile = 64 emits) matches the prefix-sum scan
// kernel's tile size; if that changes upstream this MUST change too.

import type { Var } from "@aardworx/wombat.shader/ir";

export interface MegacallLocals {
  readonly heapDrawIdx: Var;
  readonly instId: Var;
  readonly vid: Var;
}

const TILE_BITS = 6; // 64 emits per tile — must match the scan kernel.
const RECORD_U32 = 5; // drawTable record stride — must match heapScene.

export function buildMegacallPrelude(emitIdx: Expr, prefix = false): { stmts: Stmt[]; locals: MegacallLocals } {
  /** Record `rec`'s first emit: field 0 of its draw-table record, or (WebGL2) its entry of the prefix buffer. */
  const firstEmitOf = (rec: Expr): Expr => prefix
    ? item(heapPrefix, add(rec, constU32(1), Tu32), Tu32)
    : item(drawTable, mul(rec, constU32(RECORD_U32), Tu32), Tu32);
  // Local Var declarations. `mutable: false` for the result locals;
  // `mutable: true` for the lo/hi loop indices.
  const tileIdx: Var       = { name: "_tileIdx",  type: Tu32, mutable: false };
  const lo: Var            = { name: "lo",        type: Tu32, mutable: true  };
  const hi: Var            = { name: "hi",        type: Tu32, mutable: true  };
  const mid: Var           = { name: "_mid",      type: Tu32, mutable: false };
  const slot: Var          = { name: "_slot",     type: Tu32, mutable: false };
  const firstEmit: Var     = { name: "_firstEmit", type: Tu32, mutable: false };
  const heapDrawIdx: Var   = { name: "heap_drawIdx", type: Tu32, mutable: false };
  const indexStart: Var    = { name: "_indexStart", type: Tu32, mutable: false };
  const indexCount: Var    = { name: "_indexCount", type: Tu32, mutable: false };
  const localOff: Var      = { name: "_local",    type: Tu32, mutable: false };
  const instId: Var        = { name: "instId",    type: Tu32, mutable: false };
  const vid: Var           = { name: "vid",       type: Tu32, mutable: false };

  const varExpr = (v: Var): Expr => ({ kind: "Var", var: v, type: v.type });

  const stmts: Stmt[] = [];
  // let _tileIdx = emitIdx >> 6u;
  stmts.push({ kind: "Declare", var: tileIdx, init: { kind: "Expr", value: shr(emitIdx, constU32(TILE_BITS), Tu32) } });
  // var lo: u32 = firstDrawInTile[_tileIdx];
  stmts.push({ kind: "Declare", var: lo, init: { kind: "Expr", value: item(firstDrawInTile, varExpr(tileIdx), Tu32) } });
  // var hi: u32 = firstDrawInTile[_tileIdx + 1u];
  stmts.push({ kind: "Declare", var: hi, init: { kind: "Expr", value: item(firstDrawInTile, add(varExpr(tileIdx), constU32(1), Tu32), Tu32) } });

  // loop {
  //   if (lo >= hi) { break; }
  //   let _mid = (lo + hi + 1u) >> 1u;
  //   if (drawTable[_mid * 5u] <= emitIdx) { lo = _mid; } else { hi = _mid - 1u; }
  // }
  const loopBody: Stmt[] = [];
  loopBody.push({
    kind: "If",
    cond: geU32(varExpr(lo), varExpr(hi)),
    then: { kind: "Break" },
  });
  // (lo + hi + 1) >> 1 — half-up midpoint
  const midInit = shr(
    add(add(varExpr(lo), varExpr(hi), Tu32), constU32(1), Tu32),
    constU32(1),
    Tu32,
  );
  loopBody.push({ kind: "Declare", var: mid, init: { kind: "Expr", value: midInit } });
  // drawTable[_mid * 5u]
  const midDrawStart = firstEmitOf(varExpr(mid));
  loopBody.push({
    kind: "If",
    cond: leU32(midDrawStart, emitIdx),
    then: { kind: "Write", target: { kind: "LVar", var: lo, type: Tu32 }, value: varExpr(mid) },
    else: { kind: "Write", target: { kind: "LVar", var: hi, type: Tu32 }, value: sub(varExpr(mid), constU32(1), Tu32) },
  });
  stmts.push({ kind: "Loop", body: { kind: "Sequential", body: loopBody } });

  // let _slot = lo;
  stmts.push({ kind: "Declare", var: slot, init: { kind: "Expr", value: varExpr(lo) } });
  const slotBase = mul(varExpr(slot), constU32(RECORD_U32), Tu32);
  // let _firstEmit  = drawTable[_slot * 5u + 0u];
  stmts.push({ kind: "Declare", var: firstEmit, init: { kind: "Expr", value: firstEmitOf(varExpr(slot)) } });
  // let heap_drawIdx = drawTable[_slot * 5u + 1u];
  stmts.push({ kind: "Declare", var: heapDrawIdx, init: { kind: "Expr", value: item(drawTable, add(slotBase, constU32(1), Tu32), Tu32) } });
  // let _indexStart = drawTable[_slot * 5u + 2u];
  stmts.push({ kind: "Declare", var: indexStart, init: { kind: "Expr", value: item(drawTable, add(slotBase, constU32(2), Tu32), Tu32) } });
  // let _indexCount = drawTable[_slot * 5u + 3u];
  stmts.push({ kind: "Declare", var: indexCount, init: { kind: "Expr", value: item(drawTable, add(slotBase, constU32(3), Tu32), Tu32) } });
  // let _local = emitIdx - _firstEmit;
  stmts.push({ kind: "Declare", var: localOff, init: { kind: "Expr", value: sub(emitIdx, varExpr(firstEmit), Tu32) } });
  // let instId = _local / _indexCount;
  stmts.push({ kind: "Declare", var: instId, init: { kind: "Expr", value: div(varExpr(localOff), varExpr(indexCount), Tu32) } });
  // Non-indexed records carry _indexStart == 0xffffffff (HEAP_NONINDEXED): the
  // vertex is the local index directly; otherwise decode through indexStorage.
  //   let vid = (_indexStart == 0xffffffff)
  //     ? (_local % _indexCount)
  //     : indexStorage[_indexStart + (_local % _indexCount)];
  const liExpr = (): Expr => mod(varExpr(localOff), varExpr(indexCount), Tu32);
  stmts.push({
    kind: "Declare",
    var: vid,
    init: { kind: "Expr", value: select(
      eqU32(varExpr(indexStart), constU32(0xffffffff)),
      liExpr(),
      item(indexStorage, add(varExpr(indexStart), liExpr(), Tu32), Tu32),
      Tu32,
    ) },
  });

  return { stmts, locals: { heapDrawIdx, instId, vid } };
}

// ─── Heap-managed storage buffers ─────────────────────────────────────
//
// A host-backed, read-only `var<storage>` of the user effect lives in the
// arena like any other per-draw input: the drawHeader holds a ref to its
// allocation and `Name[i]` (optionally `.field`) becomes a read at
// `ref + header + i * stride (+ field offset)`. The bytes are the host
// buffer's, verbatim, so every offset below follows WGSL's own layout
// rules (a `vec3<f32>` element takes 16 bytes, a struct member sits at
// its aligned offset, …).

/** Size and alignment of a type in a WGSL storage buffer (bytes). */
export function storageLayoutOf(t: Type): { size: number; align: number } {
  switch (t.kind) {
    case "Float": case "Int": case "Bool":
      return { size: 4, align: 4 };
    case "Vector": {
      const n = t.dim;
      return n === 2 ? { size: 8, align: 8 } : n === 3 ? { size: 12, align: 16 } : { size: 16, align: 16 };
    }
    case "Matrix": {
      // `cols` column vectors of `rows` components, each column padded to its alignment.
      const col = storageLayoutOf({ kind: "Vector", element: t.element, dim: t.rows } as Type);
      const colStride = roundUpTo(col.size, col.align);
      return { size: colStride * t.cols, align: col.align };
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("heap storage: a runtime-sized array has no size");
      const e = storageLayoutOf(t.element);
      return { size: roundUpTo(e.size, e.align) * t.length, align: e.align };
    }
    case "Struct": {
      let off = 0, align = 4;
      for (const f of t.fields) {
        const l = storageLayoutOf(f.type);
        off = roundUpTo(off, l.align) + l.size;
        if (l.align > align) align = l.align;
      }
      return { size: roundUpTo(off, align), align };
    }
    default:
      throw new Error(`heap storage: type kind '${t.kind}' cannot live in a heap-managed storage buffer`);
  }
}

/** Bytes from one array element to the next. */
export function storageStrideOf(elem: Type): number {
  const l = storageLayoutOf(elem);
  return roundUpTo(l.size, l.align);
}

/** Byte offset of a struct member, by WGSL's layout rules. */
export function storageFieldOffset(struct: Type, name: string): { offset: number; type: Type } {
  if (struct.kind !== "Struct") throw new Error(`heap storage: '.${name}' on a non-struct element`);
  let off = 0;
  for (const f of struct.fields) {
    const l = storageLayoutOf(f.type);
    off = roundUpTo(off, l.align);
    if (f.name === name) return { offset: off, type: f.type };
    off += l.size;
  }
  throw new Error(`heap storage: struct '${struct.name}' has no member '${name}'`);
}

function roundUpTo(v: number, m: number): number { return Math.ceil(v / m) * m; }

const Ti32: Type = { kind: "Int", signed: true, width: 32 } as Type;
const bitcastI32 = (e: Expr): Expr => callIntrinsic("bitcast<i32>", "int", Ti32, [e]);

/** `base + k` in bytes, folded when `k` is 0. */
function plusBytes(base: Expr, k: number): Expr {
  return k === 0 ? base : add(base, constU32(k), Tu32);
}

/**
 * Read a value of type `t` stored at arena BYTE offset `byteOff` (a u32
 * expression). Floats come from the f32 view, vec4s from the vec4 view
 * (their offsets are 16-aligned by construction), integers from the u32
 * view; vectors, matrices and whole structs are assembled from those.
 */
export function loadStorageValue(byteOff: Expr, t: Type): Expr {
  const word = (k: number): Expr => div(plusBytes(byteOff, k), constU32(4), Tu32);
  switch (t.kind) {
    case "Float":
      return item(heapF32, word(0), Tf32);
    case "Int":
      return t.signed ? bitcastI32(item(heapU32, word(0), Tu32)) : item(heapU32, word(0), Tu32);
    case "Vector": {
      const e = t.element;
      if (e.kind === "Float" && t.dim === 4) {
        return item(heapV4f, div(byteOff, constU32(16), Tu32), Tvec4);
      }
      const comps: Expr[] = [];
      for (let i = 0; i < t.dim; i++) {
        const w = item(e.kind === "Float" ? heapF32 : heapU32, word(i * 4), e.kind === "Float" ? Tf32 : Tu32);
        comps.push(e.kind === "Int" && e.signed ? bitcastI32(w) : w);
      }
      return newVec(comps, t);
    }
    case "Matrix": {
      const colType = { kind: "Vector", element: t.element, dim: t.rows } as Type;
      const colStride = storageStrideOf(colType);
      const cols: Expr[] = [];
      for (let c = 0; c < t.cols; c++) cols.push(loadStorageValue(plusBytes(byteOff, c * colStride), colType));
      return { kind: "MatrixFromCols", cols, type: t } as Expr;
    }
    case "Struct": {
      // A whole struct: every member loaded at its offset, handed to the
      // struct's constructor (`Name(a, b, …)` in WGSL and GLSL alike).
      let off = 0;
      const members: Expr[] = [];
      for (const f of t.fields) {
        const l = storageLayoutOf(f.type);
        off = roundUpTo(off, l.align);
        members.push(loadStorageValue(plusBytes(byteOff, off), f.type));
        off += l.size;
      }
      return callIntrinsic(t.name, t.name, t, members);
    }
    default:
      throw new Error(
        `heap storage: cannot read a value of kind '${t.kind}' from a heap-managed storage buffer`,
      );
  }
}

/**
 * `Name[index]` (and `Name[index].field…`) for a heap-managed storage
 * buffer whose allocation ref is `refIdent`. `elem` is the array's
 * element type, `path` the member names applied to the element.
 */
export function loadStorageElement(refIdent: Expr, index: Expr, elem: Type, path: readonly string[] = []): Expr {
  const idx: Expr = index.type.kind === "Int" && !index.type.signed
    ? index
    : ({ kind: "Convert", value: index, type: Tu32 } as Expr);
  const stride = storageStrideOf(elem);
  let t = elem, fieldOff = 0;
  for (const name of path) {
    const f = storageFieldOffset(t, name);
    fieldOff += f.offset;
    t = f.type;
  }
  // data starts one allocation header (16 bytes) after the ref
  const byteOff = add(plusBytes(refIdent, 16 + fieldOff), mul(idx, constU32(stride), Tu32), Tu32);
  return loadStorageValue(byteOff, t);
}
