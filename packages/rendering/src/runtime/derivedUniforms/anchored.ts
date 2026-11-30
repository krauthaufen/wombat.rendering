// Anchored trafo rules: the model-dependent derived uniforms of a subtree
// that turns to face the camera and / or keeps a fixed size on screen
// (wombat.dom's `Billboard` / `PixelScale` scopes; any scene graph can use
// them).
//
// The subtree's model trafo is split where the scope stands:
//
//   A = `BillboardAnchor`  the model trafo accumulated ABOVE the scope
//   I = `BillboardInner`   the model trafo accumulated INSIDE it
//
// and the rules replace the rotation / scale of A as seen from the camera,
// keeping its origin:
//
//   F    = face(View · A)                   "face":       axes of the view, A's scale
//        | pixel(View · A, Proj, K, 1)      "facePixel":  axes of the view, K pixels per unit
//        | pixel(View · A, Proj, K, 0)      "pixel":      A's orientation, K pixels per unit
//   ModelViewTrafo     = F · I              ModelViewTrafoInv     = I⁻¹ · F⁻¹
//   ModelViewProjTrafo = Proj · F · I       ModelViewProjTrafoInv = I⁻¹ · F⁻¹ · Proj⁻¹
//   ModelTrafo         = View⁻¹ · F · I     ModelTrafoInv         = I⁻¹ · F⁻¹ · View
//   NormalMatrix       = upper3((ModelTrafoInv)ᵀ)
//
// `K` = `BillboardScale`: a Trafo3d scaling by 2 · pixels / viewport height
// (so it is a constituent, shared by every draw of one size under one
// viewport, and a resize or a new size is one upload).
//
// Precision: `View · A` is a product of two leaves, which the kernel takes
// in df32 (codegen.ts, `dfchain`) — the anchor's position goes through the
// same path as an ordinary ModelViewTrafo. Everything after it is
// view-space sized and safe in f32. The exception is ModelTrafo /
// ModelTrafoInv / NormalMatrix: they multiply by the camera's own position
// in f32, the same order of error a collapsed ModelTrafo has far from the
// origin.
//
// Nothing here runs on the CPU per draw when the camera moves: View, Proj
// and K are shared constituents, and each rule is one record of the §7 pass.

import type { Expr, Type } from "@aardworx/wombat.shader/ir";
import type { M44d } from "@aardworx/wombat.base";
import { ruleFromIR, uniformRef, type DerivedRule } from "./rule.js";
import { interpretExpr } from "./cpuEval.js";

const Tf32: Type = { kind: "Float", width: 32 };
const Tmat4: Type = { kind: "Matrix", element: Tf32, rows: 4, cols: 4 };
const Tmat3: Type = { kind: "Matrix", element: Tf32, rows: 3, cols: 3 };

const mat4 = (name: string): Expr => uniformRef(name, Tmat4);
const inv = (v: Expr): Expr => ({ kind: "Inverse", value: v, type: Tmat4 });
const mul = (lhs: Expr, rhs: Expr): Expr => ({ kind: "MulMatMat", lhs, rhs, type: Tmat4 });
const call = (name: string, type: Type, ...args: Expr[]): Expr => ({
  kind: "CallIntrinsic",
  op: { name, returnTypeOf: () => type, pure: true, emit: { glsl: name, wgsl: name } },
  args, type,
});
const f32 = (value: number): Expr => ({ kind: "Const", value: { kind: "Float", value }, type: Tf32 });

/** The leaf names an anchored rule reads besides `View` / `Proj`. */
export const ANCHOR_LEAF = "BillboardAnchor";
export const ANCHOR_INNER_LEAF = "BillboardInner";
export const ANCHOR_SCALE_LEAF = "BillboardScale";

export type AnchoredKind = "face" | "facePixel" | "pixel";

/** The uniform names the anchored rules produce (every model-dependent standard trafo). */
export const ANCHORED_NAMES: readonly string[] = [
  "ModelTrafo", "ModelTrafoInv", "ModelViewTrafo", "ModelViewTrafoInv",
  "ModelViewProjTrafo", "ModelViewProjTrafoInv", "NormalMatrix",
];

function build(kind: AnchoredKind): ReadonlyMap<string, DerivedRule> {
  const View = mat4("View"), Proj = mat4("Proj");
  const A = mat4(ANCHOR_LEAF), I = mat4(ANCHOR_INNER_LEAF), K = mat4(ANCHOR_SCALE_LEAF);
  const mvo = mul(View, A);
  const F = kind === "face"
    ? call("wr_face", Tmat4, mvo)
    : call("wr_pixel", Tmat4, mvo, Proj, K, f32(kind === "facePixel" ? 1 : 0));
  const Fi = call("wr_inv_ortho", Tmat4, F);
  const mv = mul(F, I);
  const mvi = mul(inv(I), Fi);
  const mi = mul(mvi, View);
  return new Map<string, DerivedRule>([
    ["ModelViewTrafo", ruleFromIR(mv)],
    ["ModelViewTrafoInv", ruleFromIR(mvi)],
    ["ModelViewProjTrafo", ruleFromIR(mul(Proj, mv))],
    ["ModelViewProjTrafoInv", ruleFromIR(mul(mvi, inv(Proj)))],
    ["ModelTrafo", ruleFromIR(mul(inv(View), mv))],
    ["ModelTrafoInv", ruleFromIR(mi)],
    ["NormalMatrix", ruleFromIR(call("wr_upper3", Tmat3, { kind: "Transpose", value: mi, type: Tmat4 }), Tmat3)],
  ]);
}

const byKind = new Map<AnchoredKind, ReadonlyMap<string, DerivedRule>>();

/**
 * The rules of one kind, keyed by the uniform each produces. One shared set
 * per kind: handing the same rule objects to every draw costs nothing per
 * draw and dedups in the registry by identity of content.
 */
export function anchoredTrafoRules(kind: AnchoredKind): ReadonlyMap<string, DerivedRule> {
  let r = byKind.get(kind);
  if (r === undefined) { r = build(kind); byKind.set(kind, r); }
  return r;
}

/**
 * The anchored `ModelTrafo` and its inverse, computed on the CPU in doubles
 * (the same rules through the interpreter). For what happens outside the
 * renderer — event coordinates, hit tests — and only when asked: this is
 * camera-dependent, so do not keep it live per draw.
 * `leaf` returns the Trafo3d (or matrix) of a leaf name: `View`, `Proj`,
 * `BillboardAnchor`, `BillboardInner`, and `BillboardScale` for the pixel kinds.
 */
export function anchoredModelTrafo(kind: AnchoredKind, leaf: (name: string) => unknown): { forward: M44d; backward: M44d } {
  const rules = anchoredTrafoRules(kind);
  return {
    forward: interpretExpr(rules.get("ModelTrafo")!.ir, leaf) as M44d,
    backward: interpretExpr(rules.get("ModelTrafoInv")!.ir, leaf) as M44d,
  };
}
