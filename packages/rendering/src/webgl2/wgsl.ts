// WGSL on the WebGL2 device.
//
// A shader module of this device is GLSL ES 3.00 for one stage, with the
// bindings in `//#wgl` lines (./shader.ts). A module given as WGSL is taken
// through wombat.shader instead: its WGSL front end parses it into the IR,
// and the GLSL emitter writes it out again. Nothing is translated as text,
// and no GLSL is written by hand for it. What `@group / @binding` say goes
// into the pragma lines here.

import { compileModule } from "@aardworx/wombat.shader";
import { parseWgsl, textureSamplerPairs } from "@aardworx/wombat.shader/wgsl";
import { splitFragmentStores } from "@aardworx/wombat.shader/passes";
import type { Module } from "@aardworx/wombat.shader/ir";
import { pragmaLines, type GLStage, type StoragePragma, type TexPragma, type UboPragma } from "./shader.js";

/** Whether a module's code is WGSL (GLSL for this device starts with its `#version` line). */
export function isWgsl(code: string): boolean {
  return !/^\s*#version\b/m.test(code);
}

export type Constants = Record<string, number | boolean> | undefined;

/** What a parsed module binds where, by name. */
export interface WgslBindings {
  readonly ubos: readonly UboPragma[];
  readonly storages: readonly StoragePragma[];
  /** Textures (sampled and storage), with the sampler a sampled one is read through. */
  readonly textures: readonly (TexPragma & { readonly storage: boolean })[];
  /** WGSL samplers: name → binding. */
  readonly samplers: ReadonlyMap<string, { group: number; binding: number }>;
}

export function bindingsOf(module: Module): WgslBindings {
  const ubos: UboPragma[] = [], storages: StoragePragma[] = [];
  const textures: (TexPragma & { storage: boolean })[] = [];
  const samplers = new Map<string, { group: number; binding: number }>();
  const pairs = textureSamplerPairs(module);
  for (const v of module.values) {
    if (v.kind === "Sampler" && v.type.kind === "Sampler") samplers.set(v.name, { group: v.binding.group, binding: v.binding.slot });
  }
  const seen = new Set<string>();
  for (const v of module.values) {
    if (v.kind === "Uniform") {
      for (const u of v.uniforms) {
        if (u.buffer === undefined || seen.has(u.buffer)) continue;
        seen.add(u.buffer);
        ubos.push({ group: u.group ?? 0, binding: u.slot ?? 0, name: u.buffer });
      }
    } else if (v.kind === "StorageBuffer") {
      storages.push({ group: v.binding.group, binding: v.binding.slot, name: v.name });
    } else if (v.kind === "Sampler" && v.type.kind !== "Sampler") {
      const s = pairs[v.name] !== undefined ? samplers.get(pairs[v.name]!) : undefined;
      textures.push({
        group: v.binding.group, binding: v.binding.slot, name: v.name,
        samplerGroup: s?.group, samplerBinding: s?.binding,
        storage: v.type.kind === "StorageTexture",
      });
    }
  }
  return { ubos, storages, textures, samplers };
}

const uses = (source: string, name: string): boolean => new RegExp(`\\b${name}\\b`).test(source);

/** The pragma lines of one emitted stage: the resources of `b` its source names. */
export function pragmasFor(stage: GLStage, source: string, b: WgslBindings): string {
  return pragmaLines({
    stage,
    ubos: b.ubos.filter((u) => uses(source, u.name)),
    storages: b.storages.filter((s) => uses(source, s.name)),
    textures: b.textures.filter((t) => uses(source, t.name)),
  });
}

/**
 * What the emitted GLSL is told about this device's storage textures: how
 * wide they are, and which buffers have four words a texel (`wide`).
 */
export function storageDefines(glsl: string, widthLog2: number, wide: readonly string[]): string {
  const lines = [`#define WGL_SHIFT ${widthLog2}u`, `#define WGL_MASK ${((1 << widthLog2) - 1) >>> 0}u`, ...wide.map((n) => `#define WSB_WIDE_${n}`)];
  // (after the #version line, which must stay the first)
  const nl = glsl.indexOf("\n");
  return glsl.slice(0, nl + 1) + lines.join("\n") + "\n" + glsl.slice(nl + 1);
}

const overridesOf = (...cs: Constants[]): Record<string, number | boolean> => Object.assign({}, ...cs.map((c) => c ?? {}));

/**
 * The GLSL of a render pipeline's two stages given as WGSL. One source
 * for both is parsed once; two sources are parsed apart and joined, so
 * that the stages are linked by `@location` either way.
 */
export function translateRender(
  vs: { code: string; entry: string | undefined; constants: Constants; label: string },
  fs: { code: string; entry: string | undefined; constants: Constants; label: string },
  widthLog2: number, wide: readonly string[],
): { vs: string; fs: string; stores: { group: number; binding: number; name: string; vs: string; fs: string }[] } {
  const entryOf = (code: string, stage: "vertex" | "fragment", given: string | undefined, label: string): string => {
    if (given !== undefined) return given;
    const m = new RegExp(`@${stage}\\b[^{]*?\\bfn\\s+(\\w+)`).exec(code);
    if (m === null) throw new Error(`webgl2: shader module "${label}" has no @${stage} entry`);
    return m[1]!;
  };
  const ve = entryOf(vs.code, "vertex", vs.entry, vs.label), fe = entryOf(fs.code, "fragment", fs.entry, fs.label);
  let module: Module;
  if (vs.code === fs.code) {
    module = parseWgsl(vs.code, { overrides: overridesOf(vs.constants, fs.constants), label: vs.label, entryPoints: [ve, fe] });
  } else {
    const a = parseWgsl(vs.code, { overrides: overridesOf(vs.constants), label: vs.label, entryPoints: [ve] });
    const b = parseWgsl(fs.code, { overrides: overridesOf(fs.constants), label: fs.label, entryPoints: [fe] });
    module = { types: [...a.types, ...b.types], values: [...a.values, ...b.values] };
  }
  // (a fragment stage that stores to storage textures: drawn once without the stores, and once a texture onto it)
  const split = splitFragmentStores(module, fs.label);
  const both = (m: Module): { vs: string; fs: string } => {
    const bindings = bindingsOf(m);
    const compiled = compileModule(m, { target: "glsl" });
    const v = compiled.stages.find((s) => s.stage === "vertex"), f = compiled.stages.find((s) => s.stage === "fragment");
    if (v === undefined || f === undefined) throw new Error(`webgl2: "${vs.label}" did not compile to a vertex and a fragment stage`);
    const done = (stage: "vertex" | "fragment", source: string): string =>
      storageDefines(source, widthLog2, wide) + pragmasFor(stage, source, bindings);
    return { vs: done("vertex", v.source), fs: done("fragment", f.source) };
  };
  return {
    ...both(split?.main ?? module),
    stores: (split?.stores ?? []).map((t) => ({ group: t.group, binding: t.binding, name: t.name, ...both(t.module) })),
  };
}
