// A draw call whose instanceCount changes (lines whose number grows) keeps it
// live: the adapter handed the heap the first value, so a node drew as many
// instances as it began with.
import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import {
  IBuffer, ElementType, PipelineState,
  type BufferView, type DrawCall, type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { AttributeProvider, UniformProvider } from "../packages/rendering/src/core/provider.js";
import { renderObjectToHeapSpec } from "../packages/rendering/src/runtime/heapAdapter.js";
import { Tf32, Vec } from "@aardworx/wombat.shader/ir";
import { makeEffect } from "./_makeEffect.js";

const Tvec3f = Vec(Tf32, 3), Tvec4f = Vec(Tf32, 4);
const effect = makeEffect(
  `
    function vsMain(input: { position: V3f; offset: V3f }): { gl_Position: V4f } {
      return { gl_Position: new V4f(input.position.x + input.offset.x, input.position.y, input.position.z, 1.0) };
    }
    function fsMain(_input: {}): { outColor: V4f } {
      return { outColor: new V4f(1.0, 0.0, 0.0, 1.0) };
    }
  `,
  [
    { name: "vsMain", stage: "vertex",
      inputs: [
        { name: "position", type: Tvec3f, semantic: "Position", decorations: [{ kind: "Location", value: 0 }] },
        { name: "offset", type: Tvec3f, semantic: "Position", decorations: [{ kind: "Location", value: 1 }] },
      ],
      outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }],
    },
    { name: "fsMain", stage: "fragment",
      outputs: [{ name: "outColor", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }],
    },
  ],
);

/** A triangle drawn once per offset. */
function instanced(count: aval<number>): RenderObject {
  const view = (buffer: aval<IBuffer>): BufferView => ({ buffer, offset: 0, stride: 12, elementType: ElementType.V3f });
  return {
    effect,
    pipelineState: PipelineState.constant({ rasterizer: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" } }),
    vertexAttributes: AttributeProvider.ofObject({ position: view(AVal.constant(IBuffer.fromHost(new Float32Array(9).buffer))) }),
    instanceAttributes: AttributeProvider.ofObject({ offset: view(count.map((n) => IBuffer.fromHost(new Float32Array(3 * n).buffer))) }),
    uniforms: UniformProvider.empty,
    textures: HashMap.empty(),
    samplers: HashMap.empty(),
    drawCall: count.map((instanceCount): DrawCall => ({ kind: "non-indexed", vertexCount: 3, instanceCount, firstVertex: 0, firstInstance: 0 })),
  } as RenderObject;
}

describe("the heap's instance count", () => {
  it("follows a draw call that changes, from 1 and from 0 too", () => {
    for (const first of [0, 1, 3]) {
      const count = cval(first);
      const spec = renderObjectToHeapSpec(instanced(count), AdaptiveToken.top)!;
      const live = spec.instanceCount as aval<number>;
      expect(live.force()).toBe(first);
      transact(() => { count.value = 7; });
      expect(live.force()).toBe(7);
    }
  });
  it("of a constant draw call is a number, and none when it is 1", () => {
    expect(renderObjectToHeapSpec(instanced(AVal.constant(3)), AdaptiveToken.top)!.instanceCount).toBe(3);
    expect(renderObjectToHeapSpec(instanced(AVal.constant(1)), AdaptiveToken.top)!.instanceCount).toBeUndefined();
  });
});
