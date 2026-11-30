// Effects whose per-draw uniforms are read inside HELPER FUNCTIONS, for the
// heap rewrite's tests: a helper has no stage input of its own, so what it
// reads per draw has to reach it through the draw index of its caller.
//
//   "vertex"    a helper called from the vertex stage reads uOffset
//   "fragment"  a helper called from the fragment stage reads uColor
//   "both"      ONE helper (reads uScale) is called from both stages
//   "nested"    a helper that reads nothing calls one that reads uOffset
//               (vertex stage) / uColor (fragment stage)
//
// Every variant draws `Positions` moved by uOffset.xy * uScale.x in the
// colour uColor * uScale.x, and its fragment stage reads a per-draw uniform
// itself or through a helper, so the draw index has to cross the stages.

import type { Effect } from "@aardworx/wombat.shader";
import { Tf32, Vec, type Type, type ValueDef } from "@aardworx/wombat.shader/ir";
import { makeEffect } from "./_makeEffect.js";

const Tvec4f: Type = Vec(Tf32, 4);

export type HelperWhere = "none" | "vertex" | "fragment" | "both" | "nested";

export function makeHelperEffect(where: HelperWhere): Effect {
  const vsOffset = where === "vertex" ? "offsetOf()" : where === "nested" ? "outerOffset()" : "uOffset";
  const fsColor = where === "fragment" ? "colorOf()" : where === "nested" ? "outerColor()" : "uColor";
  const scale = where === "both" ? "scaleOf()" : "uScale.x";
  const helpers: string[] = [];
  let source = "";
  const helper = (name: string, type: string, body: string): void => {
    helpers.push(name);
    source += `function ${name}(): ${type} { return ${body}; }\n`;
  };
  if (where === "vertex" || where === "nested") helper("offsetOf", "V4f", "uOffset");
  if (where === "fragment" || where === "nested") helper("colorOf", "V4f", "uColor");
  if (where === "nested") { helper("outerOffset", "V4f", "offsetOf()"); helper("outerColor", "V4f", "colorOf()"); }
  if (where === "both") helper("scaleOf", "f32", "uScale.x");
  source += `
    function vsMain(input: { Positions: V4f }): { gl_Position: V4f } {
      const o = ${vsOffset};
      const s = ${scale};
      return { gl_Position: new V4f(input.Positions.x + o.x * s, input.Positions.y + o.y * s, input.Positions.z, 1.0) };
    }
    function fsMain(input: {}): { outColor: V4f } {
      const c = ${fsColor};
      const s = ${scale};
      return { outColor: new V4f(c.x * s, c.y * s, c.z * s, 1.0) };
    }
  `;
  const extraValues: ValueDef[] = [
    { kind: "Uniform", binding: { group: 0, slot: 99 }, name: "U", uniforms: [
      { name: "uOffset", type: Tvec4f },
      { name: "uColor", type: Tvec4f }, { name: "uScale", type: Tvec4f },
    ] } as ValueDef,
  ];
  return makeEffect(source, [
    {
      name: "vsMain", stage: "vertex",
      inputs: [{ name: "Positions", type: Tvec4f, semantic: "Positions", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }],
    },
    {
      name: "fsMain", stage: "fragment", inputs: [],
      outputs: [{ name: "outColor", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }],
    },
  ], { extraValues, ...(helpers.length > 0 ? { helpers } : {}) });
}
