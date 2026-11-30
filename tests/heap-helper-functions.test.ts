// Helper functions that read per-draw data (see _heapHelperEffect.ts),
// through the heap rewrite: whichever stage calls the helper, the vertex
// stage has to hand the draw index on to a fragment stage that reads per
// draw — a fragment input without its vertex output invalidates the
// pipeline ("The fragment input at location N doesn't have a corresponding
// vertex output").

import { describe, expect, it } from "vitest";
import { compileHeapEffectIR, type HeapEffectEmitMode } from "../packages/rendering/src/runtime/heapEffectIR.js";
import { buildShaderFamily } from "../packages/rendering/src/runtime/heapShaderFamily.js";
import { makeHelperEffect, type HelperWhere } from "./_heapHelperEffect.js";

function compile(where: HelperWhere, mode: HeapEffectEmitMode = "standalone") {
  const effect = makeHelperEffect(where);
  const fol = { locations: new Map([["outColor", 0]]) };
  const fam = buildShaderFamily([effect], fol);
  return compileHeapEffectIR(effect, fam.drawHeaderUnion, { target: "wgsl", fragmentOutputLayout: fol }, mode);
}

/** `@location(n) name: type` members of the struct the entry takes (`io` = "in") or returns ("out"). */
function interstage(src: string, stage: "vertex" | "fragment", io: "in" | "out"): Map<number, string> {
  const entry = new RegExp(`@${stage}\\s+fn\\s+\\w+\\((.*)\\)\\s*->\\s*(\\w+)`).exec(src);
  if (entry === null) throw new Error(`no @${stage} entry in\n${src}`);
  const structName = io === "out" ? entry[2]! : /^in:\s*(\w+)$/.exec(entry[1]!.trim())?.[1];
  const out = new Map<number, string>();
  if (structName === undefined) return out;
  const body = new RegExp(`struct ${structName}\\s*\\{([^}]*)\\}`).exec(src);
  if (body === null) throw new Error(`no struct ${structName}`);
  for (const m of body[1]!.matchAll(/@location\((\d+)\)\s*(?:@interpolate\([^)]*\)\s*)?(\w+)\s*:\s*([\w<>]+)/g)) {
    out.set(Number(m[1]), `${m[2]}: ${m[3]}`);
  }
  return out;
}

const cases: HelperWhere[] = ["none", "vertex", "fragment", "both", "nested"];

describe("heap rewrite: helper functions that read per-draw uniforms", () => {
  for (const where of cases) {
    it(`helper in "${where}": every fragment input has its vertex output`, () => {
      const ir = compile(where);
      const vsOut = interstage(ir.vs, "vertex", "out");
      const fsIn = interstage(ir.fs, "fragment", "in");
      // the fragment stage reads a per-draw uniform: it needs the draw index
      expect([...fsIn.values()].some(v => v.startsWith("_h_drawIdx"))).toBe(true);
      for (const [loc, member] of fsIn) expect(vsOut.get(loc), `location ${loc} (${member})`).toBe(member);
    });

    it(`helper in "${where}": no function names the entry's input, and each gets the draw index it loads through`, () => {
      const ir = compile(where);
      for (const src of [ir.vs, ir.fs]) {
        for (const f of src.matchAll(/(?<!@vertex\s|@fragment\s)\bfn (\w+)\(([^)]*)\)[^{]*\{([\s\S]*?)\n\}/g)) {
          const [, name, params, body] = f;
          if (!/^(offsetOf|colorOf|scaleOf|outerOffset|outerColor)$/.test(name!)) continue;
          expect(body, name).not.toMatch(/\bin\./);
          expect(params, name).toMatch(/_h_drawIdx: u32/);
        }
      }
    });
  }

  it("family-member mode: the helpers are threaded the same way", () => {
    for (const where of cases) {
      const ir = compile(where, "family-member");
      for (const src of [ir.vs, ir.fs]) {
        for (const f of src.matchAll(/\bfn (offsetOf|colorOf|scaleOf|outerOffset|outerColor)\(([^)]*)\)[^{]*\{([\s\S]*?)\n\}/g)) {
          expect(f[3], f[1]).not.toMatch(/\bin\./);
          expect(f[2], f[1]).toMatch(/_h_drawIdx: u32/);
        }
      }
    }
  });
});
