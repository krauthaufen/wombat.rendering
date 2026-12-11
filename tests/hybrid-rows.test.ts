// The row store's hybrid consumption: a `Rows` node feeds the heap
// directly (one choose stage per set — no per-row RenderObject in the
// flat pipeline), reacts to row add/remove, and falls back to the
// legacy path only when the global heap toggle is off.

import { describe, expect, it } from "vitest";
import {
  AdaptiveToken, HashMap, cval, cset, transact, AVal,
  ChangeableHashSetOps as CSet,
} from "@aardworx/wombat.adaptive";
import { Tf32, Vec, type Type } from "@aardworx/wombat.shader/ir";
import {
  IBuffer,
  ElementType,
  PipelineState,
  type BufferView,
  type DrawCall,
  type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { RenderTree } from "../packages/rendering/src/core/renderTree.js";
import type { RenderRow, RenderRowSet } from "../packages/rendering/src/core/rowSet.js";
import { AttributeProvider, UniformProvider } from "../packages/rendering/src/core/provider.js";
import { createFramebufferSignature } from "@aardworx/wombat.rendering/resources";
import { compileHybridScene } from "../packages/rendering/src/runtime/hybridScene.js";
import { makeEffect } from "./_makeEffect.js";
import { MockGPU } from "./_mockGpu.js";

const Tvec3f: Type = Vec(Tf32, 3);
const Tvec4f: Type = Vec(Tf32, 4);

function flatEffect() {
  return makeEffect(
    `
      function vsMain(input: { position: V3f }): { gl_Position: V4f } {
        return { gl_Position: new V4f(input.position.x, input.position.y, input.position.z, 1.0) };
      }
      function fsMain(_input: {}): { outColor: V4f } {
        return { outColor: new V4f(1.0, 0.0, 0.0, 1.0) };
      }
    `,
    [
      { name: "vsMain", stage: "vertex",
        inputs: [{ name: "position", type: Tvec3f, semantic: "Position", decorations: [{ kind: "Location", value: 0 }] }],
        outputs: [{ name: "gl_Position", type: Tvec4f, semantic: "Position", decorations: [{ kind: "Builtin", value: "position" }] }],
      },
      { name: "fsMain", stage: "fragment",
        outputs: [{ name: "outColor", type: Tvec4f, semantic: "Color", decorations: [{ kind: "Location", value: 0 }] }],
      },
    ],
  );
}

const dc: DrawCall = {
  kind: "non-indexed", vertexCount: 3, instanceCount: 1,
  firstVertex: 0, firstInstance: 0,
};

function templateRO(): RenderObject {
  const view: BufferView = {
    buffer: AVal.constant(IBuffer.fromHost(new Float32Array(9).buffer)),
    offset: 0, stride: 12, elementType: ElementType.V3f,
  };
  return {
    effect: flatEffect(),
    pipelineState: PipelineState.constant({
      rasterizer: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" },
    }),
    vertexAttributes: AttributeProvider.ofObject({ position: view }),
    uniforms: UniformProvider.empty,
    textures: HashMap.empty(),
    samplers: HashMap.empty(),
    drawCall: AVal.constant(dc),
    heapAsserted: true,
  };
}

function row(pickId: number): RenderRow {
  return {
    uniforms: UniformProvider.empty,
    drawCall: AVal.constant(dc),
    pickId,
  };
}

const sig = () => createFramebufferSignature({
  colors: { outColor: "rgba8unorm" },
  depthStencil: { format: "depth24plus" },
});

describe("hybrid — Rows direct consumption", () => {
  it("rows feed the heap; add/remove reacts; toggle falls back to legacy", () => {
    const gpu = new MockGPU();
    const rows = cset<RenderRow>(new Set([row(1), row(2), row(3)]));
    const set: RenderRowSet = { template: templateRO(), rows };
    const heapEnabled = cval(true);
    const tree = RenderTree.unordered(RenderTree.rows(set));
    const scene = compileHybridScene(gpu.device, sig(), tree, { heapEnabled });

    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(3);
    expect(scene.__legacyCount()).toBe(0);

    const extra = row(4);
    transact(() => { CSet.add(rows, extra); });
    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(4);

    transact(() => { CSet.remove(rows, extra); });
    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(3);

    // Global toggle off → rows render through the legacy ScenePass.
    transact(() => { heapEnabled.value = false; });
    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(0);
    expect(scene.__legacyCount()).toBe(3);

    transact(() => { heapEnabled.value = true; });
    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(3);
    expect(scene.__legacyCount()).toBe(0);
  });
});

describe("hybrid — a row missing an attribute its shader reads", () => {
  it("is left out on both paths and reported once; the other rows draw", async () => {
    const { deviceErrors } = await import("../packages/rendering/src/runtime/deviceErrors.js");
    const gpu = new MockGPU();
    const bad: RenderRow = { ...row(9), vertexAttributes: AttributeProvider.ofObject({}) };
    const rows = cset<RenderRow>(new Set([row(1), row(2), bad]));
    const set: RenderRowSet = { template: { ...templateRO(), debugName: "row leaf" }, rows };
    const heapEnabled = cval(true);
    const scene = compileHybridScene(gpu.device, sig(), RenderTree.unordered(RenderTree.rows(set)), { heapEnabled });
    scene.update(AdaptiveToken.top);
    expect(scene.heapTotalDraws()).toBe(2);
    transact(() => { heapEnabled.value = false; });
    scene.update(AdaptiveToken.top);
    expect(scene.__legacyCount()).toBe(2);
    const errs = deviceErrors(gpu.device).filter((e) => e.kind === "scene");
    expect(errs.map((e) => e.message)).toEqual([
      `row leaf: its shader reads attribute "position", which it does not have (it has none); not drawn`,
    ]);
  });
});

describe("hybrid — the debug registry globalThis.__hybridScenes", () => {
  const scene = () => compileHybridScene(new MockGPU().device, sig(),
    RenderTree.unordered(RenderTree.rows({ template: templateRO(), rows: cset<RenderRow>(new Set([row(1)])) })),
    { heapEnabled: cval(true) });

  it("drops a scene's entry when the scene is disposed", () => {
    const registry = (globalThis as { __hybridScenes?: unknown[] }).__hybridScenes ??= [];
    const s = scene();
    const entry = registry[registry.length - 1];
    s.dispose();
    expect(registry).not.toContain(entry);
  });

  it("removes nothing else from a registry that holds no entry of the scene", () => {
    const g = globalThis as { __hybridScenes?: unknown[] };
    const kept = g.__hybridScenes;
    const sink: unknown[] = ["other"];
    sink.push = () => sink.length;
    g.__hybridScenes = sink;
    try {
      scene().dispose();
      expect([...sink]).toEqual(["other"]);
    } finally {
      g.__hybridScenes = kept;
    }
  });
});

describe("hybrid — the debug global globalThis.__atlasDebug", () => {
  it("lets go of a disposed scene's atlas pool", () => {
    const g = globalThis as { __atlasDebug?: unknown };
    const s = compileHybridScene(new MockGPU().device, sig(),
      RenderTree.unordered(RenderTree.rows({ template: templateRO(), rows: cset<RenderRow>(new Set([row(1)])) })),
      { heapEnabled: cval(true) });
    expect(g.__atlasDebug).toBeDefined();
    s.dispose();
    expect(g.__atlasDebug).toBeUndefined();
  });
});

describe("hybrid — the debug global globalThis.__wombatAtlasPool", () => {
  it("lets go of a disposed scene's atlas pool", () => {
    const g = globalThis as { __wombatAtlasPool?: unknown };
    const s = compileHybridScene(new MockGPU().device, sig(),
      RenderTree.unordered(RenderTree.rows({ template: templateRO(), rows: cset<RenderRow>(new Set([row(1)])) })),
      { heapEnabled: cval(true) });
    s.update(AdaptiveToken.top);
    expect(g.__wombatAtlasPool).toBeDefined();
    s.dispose();
    expect(g.__wombatAtlasPool).toBeUndefined();
  });
});
