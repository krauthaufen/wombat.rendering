// An effect whose vertex stage reads a texture in a HELPER FUNCTION (as a
// colour ramp lookup in F#/FShade code stays one): the heap's atlas rewrite
// has to reach into the helper and hand it the draw index.

import type { Effect } from "@aardworx/wombat.shader";
import { Tf32, Vec, type Type, type ValueDef } from "@aardworx/wombat.shader/ir";
import { makeEffect } from "./_makeEffect.js";

const Tvec4f: Type = Vec(Tf32, 4);
const Tsampler2D: Type = { kind: "Sampler", target: "2D", sampled: { kind: "Float" }, comparison: false } as Type;

export function makeVertexTableHelperEffect(): Effect {
  const source = `
    function rampAt(i: i32): V4f { return texelFetch(ramp, new V2i(i, 0), 0); }
    function vsMain(input: { Positions: V4f }): { gl_Position: V4f; color: V4f } {
      return { gl_Position: input.Positions, color: rampAt(3) };
    }
    function fsMain(input: { color: V4f }): { outColor: V4f } {
      return { outColor: input.color };
    }
  `;
  const extraValues: ValueDef[] = [
    { kind: "Sampler", binding: { group: 0, slot: 98 }, name: "ramp", type: Tsampler2D } as ValueDef,
  ];
  return makeEffect(source, [
    {
      name: "vsMain", stage: "vertex",
      inputs: [{ name: "Positions", type: Tvec4f, semantic: "Positions", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [
        { name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] },
        { name: "color", type: Tvec4f, semantic: "color", decorations: [{ kind: "Location", value: 0 }] },
      ],
    },
    {
      name: "fsMain", stage: "fragment",
      inputs: [{ name: "color", type: Tvec4f, semantic: "color", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "outColor", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }],
    },
  ], { extraValues, helpers: ["rampAt"] });
}
