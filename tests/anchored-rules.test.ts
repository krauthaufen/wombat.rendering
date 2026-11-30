// The anchored trafo rules (derivedUniforms/anchored.ts), evaluated by the
// CPU interpreter: what a subtree's derived trafos are under a facing /
// fixed-pixel-size scope.

import { describe, expect, it } from "vitest";
import { Trafo3d, V3d, V4d, M44d } from "@aardworx/wombat.base";
import { anchoredTrafoRules, ANCHORED_NAMES, type AnchoredKind } from "../packages/rendering/src/runtime/derivedUniforms/anchored.js";
import { interpretExpr } from "../packages/rendering/src/runtime/derivedUniforms/cpuEval.js";
import { inputsOf } from "../packages/rendering/src/runtime/derivedUniforms/flatten.js";

const H = 600;
const proj = Trafo3d.perspectiveProjectionRH(-0.1, 0.1, -0.1, 0.1, 0.1, 1000);
/** A camera at `eye` aimed at the origin (an orthonormal frame, whatever `up`). */
const lookAt = (eye: V3d, up = new V3d(0, 0, 1)): Trafo3d => {
  const forward = eye.neg().normalize(), right = forward.cross(up).normalize();
  return Trafo3d.viewTrafoRH(eye, right.cross(forward), forward);
};
const view = lookAt(new V3d(3, 4, 5));
// rotated, scaled by 2, somewhere in the world
const anchor = Trafo3d.scaling(new V3d(2, 2, 2)).mul(Trafo3d.rotation(new V3d(1, 1, 0).normalize(), 0.8)).mul(Trafo3d.translation(new V3d(1, -2, 0.5)));
const inner = Trafo3d.rotation(new V3d(0, 0, 1), 0.3).mul(Trafo3d.translation(new V3d(0.2, 0, 0)));
const pixels = 24;
const scale = Trafo3d.scaling(new V3d(2 * pixels / H, 2 * pixels / H, 2 * pixels / H));

const leaves: Record<string, unknown> = { View: view, Proj: proj, BillboardAnchor: anchor, BillboardInner: inner, BillboardScale: scale };
const evalRule = (kind: AnchoredKind, name: string, over: Record<string, unknown> = {}): M44d =>
  interpretExpr(anchoredTrafoRules(kind).get(name)!.ir, (n) => {
    const t = (over[n] ?? leaves[n]) as Trafo3d;
    return t;
  }) as M44d;
// `Inverse(leaf)` reads the trafo's backward half on the GPU; the interpreter inverts the forward.
const col = (m: M44d, c: number): V3d => new V3d((m as never as { _data: Float64Array })._data[c]!, (m as never as { _data: Float64Array })._data[4 + c]!, (m as never as { _data: Float64Array })._data[8 + c]!);
const close = (a: M44d, b: M44d, eps = 1e-9): void => {
  const da = (a as never as { _data: Float64Array })._data, db = (b as never as { _data: Float64Array })._data;
  for (let i = 0; i < da.length; i++) expect(Math.abs(da[i]! - db[i]!), `element ${i}`).toBeLessThanOrEqual(eps * (1 + Math.abs(db[i]!)));
};
const identityInner = { BillboardInner: Trafo3d.identity };

describe("anchored trafo rules", () => {
  it("there is a rule for every model-dependent standard trafo, of every kind, reading only the documented leaves", () => {
    for (const kind of ["face", "facePixel", "pixel"] as AnchoredKind[]) {
      const rules = anchoredTrafoRules(kind);
      expect([...rules.keys()].sort()).toEqual([...ANCHORED_NAMES].sort());
      expect(anchoredTrafoRules(kind)).toBe(rules);
      for (const r of rules.values()) {
        for (const inp of inputsOf(r.ir)) expect(Object.keys(leaves)).toContain(inp.name);
      }
      // only the pixel kinds read the scale
      const mv = inputsOf(rules.get("ModelViewTrafo")!.ir).map(i => i.name);
      expect(mv.includes("BillboardScale")).toBe(kind !== "face");
    }
  });

  it("face: the anchor's origin stays, its axes become the view's, its scale is kept", () => {
    const mv = evalRule("face", "ModelViewTrafo", identityInner);
    const mvo = view.forward.mul(anchor.forward);
    const o = mvo.mul(new V4d(0, 0, 0, 1)), got = mv.mul(new V4d(0, 0, 0, 1));
    expect(got.x).toBeCloseTo(o.x, 9); expect(got.y).toBeCloseTo(o.y, 9); expect(got.z).toBeCloseTo(o.z, 9);
    for (let c = 0; c < 3; c++) {
      const a = col(mv, c);
      const want = [0, 0, 0]; want[c] = 2;
      expect(a.x).toBeCloseTo(want[0]!, 9); expect(a.y).toBeCloseTo(want[1]!, 9); expect(a.z).toBeCloseTo(want[2]!, 9);
    }
  });

  it("facePixel / pixel: one unit at the origin is the given number of pixels, whatever the anchor's scale and the distance", () => {
    for (const eye of [new V3d(3, 4, 5), new V3d(30, 40, 50)]) {
      const v = lookAt(eye);
      for (const kind of ["facePixel", "pixel"] as AnchoredKind[]) {
        const mvp = evalRule(kind, "ModelViewProjTrafo", { ...identityInner, View: v });
        const px = (p: V4d): [number, number] => { const c = mvp.mul(p); return [c.x / c.w * H / 2, c.y / c.w * H / 2]; };
        const o = px(new V4d(0, 0, 0, 1));
        if (kind === "facePixel") {
          // the unit step along the subtree's y is `pixels` up on screen, along x to the right
          const y = px(new V4d(0, 1, 0, 1)), x = px(new V4d(1, 0, 0, 1));
          // (perspective: a point off the origin's ray sits at the same depth, so the step is exact)
          expect(y[1] - o[1]).toBeCloseTo(pixels, 6); expect(y[0] - o[0]).toBeCloseTo(0, 6);
          expect(x[0] - o[0]).toBeCloseTo(pixels, 6); expect(x[1] - o[1]).toBeCloseTo(0, 6);
        } else {
          // orientation kept: the three axes are as long as the facing kind's (the same pixels per unit)
          const mv = evalRule(kind, "ModelViewTrafo", { ...identityInner, View: v });
          const unit = col(evalRule("facePixel", "ModelViewTrafo", { ...identityInner, View: v }), 1).length();
          for (let c = 0; c < 3; c++) expect(col(mv, c).length()).toBeCloseTo(unit, 9);
          // and the directions of View · Anchor's
          const mvo = v.forward.mul(anchor.forward);
          for (let c = 0; c < 3; c++) expect(col(mv, c).normalize().dot(col(mvo, c).normalize())).toBeCloseTo(1, 9);
        }
      }
    }
  });

  it("the trafos inside the scope apply first, unchanged", () => {
    for (const kind of ["face", "facePixel", "pixel"] as AnchoredKind[]) {
      close(evalRule(kind, "ModelViewTrafo"), evalRule(kind, "ModelViewTrafo", identityInner).mul(inner.forward));
    }
  });

  it("the seven trafos are consistent with each other", () => {
    for (const kind of ["face", "facePixel", "pixel"] as AnchoredKind[]) {
      const mv = evalRule(kind, "ModelViewTrafo");
      close(evalRule(kind, "ModelViewTrafoInv"), mv.inverse());
      close(evalRule(kind, "ModelViewProjTrafo"), proj.forward.mul(mv));
      close(evalRule(kind, "ModelViewProjTrafoInv"), proj.forward.mul(mv).inverse(), 1e-7);
      const m = view.backward.mul(mv);
      close(evalRule(kind, "ModelTrafo"), m);
      close(evalRule(kind, "ModelTrafoInv"), m.inverse());
      const n = interpretExpr(anchoredTrafoRules(kind).get("NormalMatrix")!.ir, (name) => leaves[name]);
      const mit = m.inverse().transpose();
      const nd = (n as never as { _data: Float64Array })._data, md = (mit as never as { _data: Float64Array })._data;
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) expect(nd[r * 3 + c]).toBeCloseTo(md[r * 4 + c]!, 9);
    }
  });
});
