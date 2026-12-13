// Effects of the backend benchmark (tests-browser/backends.bench.ts).

import { effect, vertex, fragment, type Effect } from "@aardworx/wombat.shader";
import { type Sampler2D, texture } from "@aardworx/wombat.shader/types";
import { uniform } from "@aardworx/wombat.shader/uniforms";
import { V2f, V3f, V4f } from "@aardworx/wombat.base";

declare module "@aardworx/wombat.shader/uniforms" {
  interface UniformScope {
    readonly Color: V4f;
  }
}

const diffuse: Sampler2D = null as unknown as Sampler2D;

// the view-projection supplied whole
const plainVS = vertex((v: { Positions: V4f; Normals: V3f }) => {
  const wp = uniform.ModelTrafo.mul(v.Positions);
  const n4 = uniform.ModelTrafo.mul(new V4f(v.Normals, 0.0));
  return { gl_Position: uniform.ViewProjTrafo.mul(wp), normal: n4.xyz, color: uniform.Color, uv: new V2f(v.Positions.x + 0.5, v.Positions.y + 0.5) };
});

// model, view and projection supplied apart: ModelViewProjTrafo is a derived uniform
const derivedVS = vertex((v: { Positions: V4f; Normals: V3f }) => {
  const n4 = uniform.ModelTrafo.mul(new V4f(v.Normals, 0.0));
  return { gl_Position: uniform.ModelViewProjTrafo.mul(v.Positions), normal: n4.xyz, color: uniform.Color, uv: new V2f(v.Positions.x + 0.5, v.Positions.y + 0.5) };
});

const shadedFS = fragment((v: { color: V4f; normal: V3f }) => {
  const s = 0.35 + 0.65 * v.normal.z * v.normal.z;
  return { outColor: new V4f(v.color.x * s, v.color.y * s, v.color.z * s, 1.0) };
});

const texturedFS = fragment((v: { color: V4f; normal: V3f; uv: V2f }) => {
  const t = texture(diffuse, v.uv);
  const s = 0.35 + 0.65 * v.normal.z * v.normal.z;
  return { outColor: new V4f(v.color.x * t.x * s, v.color.y * t.y * s, v.color.z * t.z * s, 1.0) };
});

export const benchEffects = {
  plain: (): Effect => effect(plainVS, shadedFS),
  derived: (): Effect => effect(derivedVS, shadedFS),
  textured: (): Effect => effect(plainVS, texturedFS),
};
