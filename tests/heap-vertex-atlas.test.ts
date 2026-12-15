// Atlas textures read in the VERTEX stage: a per-vertex table lookup
// (`textureLoad` of a colour ramp, its `textureSize`), in the entry itself or
// in a helper it calls. On the heap every texture is an atlas sub-rect, so
// the vertex stage has to read it as one too — its placement from the draw
// header, the atlas helpers declared in the vertex module — or the WGSL names
// a texture binding that no longer exists.

import { describe, expect, it } from "vitest";
import { compileHeapEffectIR, type HeapEffectEmitMode } from "../packages/rendering/src/runtime/heapEffectIR.js";
import { buildShaderFamily, compileShaderFamily } from "../packages/rendering/src/runtime/heapShaderFamily.js";
import { makeHeapTestEffectVertexTable } from "./_heapTestEffect.js";
import { makeVertexTableHelperEffect } from "./_heapVertexTableEffect.js";

type Where = "entry" | "helper" | "fragment";
const fol = { locations: new Map([["outColor", 0]]) };

function compile(where: Where, mode: HeapEffectEmitMode = "standalone", target: "wgsl" | "glsl" = "wgsl") {
  const effect = where === "helper" ? makeVertexTableHelperEffect() : makeHeapTestEffectVertexTable(where);
  const fam = buildShaderFamily([effect], fol, undefined, { atlasizeAllTextures: true });
  return compileHeapEffectIR(effect, fam.drawHeaderUnion, { target, fragmentOutputLayout: fol }, mode);
}

describe("heap: atlas textures read in the vertex stage", () => {
  for (const where of ["entry", "helper", "fragment"] as const) {
    it(`${where}: the vertex stage reads the atlas, not the texture`, () => {
      const { vs } = compile(where);
      expect(vs).toMatch(/\batlasLoad\(/);
      expect(vs).toMatch(/\bfn atlasLoad\(/);
      expect(vs).toMatch(/var atlasLinear: texture_2d_array<f32>/);
      // no trace of the user's texture binding
      expect(vs).not.toMatch(/\b(checker|ramp)(_view)?\b/);
      // the placement comes from the draw header
      expect(vs).toMatch(/headersU32\[/);
      // no derivatives in a vertex stage
      expect(vs).not.toMatch(/\bdpdx\b|\bdpdy\b/);
    });
  }

  it("entry: textureSize is the header's size", () => {
    const { vs } = compile("entry");
    expect(vs).not.toMatch(/textureDimensions\(checker/);
  });

  it("helper: the read is rewritten in the helper (whether or not the optimiser inlines it after)", () => {
    const { vs } = compile("helper");
    const f = /fn rampAt\w*\(([^)]*)\)/.exec(vs);
    if (f !== null) expect(f[1]).toMatch(/_h_drawIdx: u32/);
    expect(vs).toMatch(/atlasLoad\([^;]*vec2<i32>\(3i, 0i\)/);
  });

  it("fragment: both stages read the atlas, the fragment stage with derivatives", () => {
    const { vs, fs } = compile("fragment");
    expect(vs).toMatch(/\batlasLoad\(/);
    expect(fs).toMatch(/\batlasSample\(/);
    expect(fs).toMatch(/\bfn atlasSample\(/);
  });

  it("family-member mode: the vertex helper reads the atlas too", () => {
    const { vs } = compile("helper", "family-member");
    expect(vs).toMatch(/\batlasLoad\(/);
    expect(vs).not.toMatch(/\b(checker|ramp)(_view)?\b/);
  });

  it("a family merging members that read the atlas in the vertex stage declares the helpers once", () => {
    const effects = [makeHeapTestEffectVertexTable("entry"), makeVertexTableHelperEffect(), makeHeapTestEffectVertexTable("fragment")];
    const fam = buildShaderFamily(effects, fol, undefined, { atlasizeAllTextures: true });
    const { vs, fs } = compileShaderFamily(fam, fol);
    expect(vs.match(/\bfn atlasLoad\(/g)?.length).toBe(1);
    expect(vs.match(/var atlasLinear:/g)?.length).toBe(1);
    expect(vs).not.toMatch(/\b(checker|ramp)(_view)?\b/);
    expect(fs.match(/\bfn atlasSample\(/g)?.length).toBe(1);
  });

  it("GLSL: the vertex stage has the atlas helpers and its page arrays", () => {
    const { vs } = compile("helper", "standalone", "glsl");
    expect(vs).toMatch(/atlasLoad\(/);
    expect(vs).toMatch(/atlasLinear/);
    expect(vs).not.toMatch(/dFdx|dFdy/);
  });
});
