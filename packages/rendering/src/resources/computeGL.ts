// Compute shaders on the WebGL2 device, which has no compute stage.
//
// A compute shader is run as a draw of POINTS: one vertex is one
// invocation, the body of the shader runs in the vertex stage, and what it
// writes decides where the point lands. A storage buffer is a texture on
// that device (../webgl2/device.ts) and a storage texture is a texture
// anyway, so "write element i" is "put a point on texel i". Nothing moves
// to the CPU.
//
// The shader itself is made by wombat.shader's `computeAsPoints` pass (its
// head says what a shader may do and what it costs): one vertex + fragment
// module for every place the compute shader writes (a SITE). This file
// compiles those to GLSL, binds what they read and records the draws: one
// dispatch is one draw a site.
//
//   - A resource that is both read and written is read from a copy taken
//     before the dispatch (a texture cannot be read while it is drawn to).
//   - Two invocations that write the same element: one of them wins (in
//     WebGPU that is a data race as well).

import { stage } from "@aardworx/wombat.shader";
import { computeAsPoints, COMPUTE_POINTS, type ComputePointSite } from "@aardworx/wombat.shader/passes";
import type { ComputeShader } from "../core/index.js";
import type { UniformBlockInfo } from "../core/index.js";
import type { Module } from "@aardworx/wombat.shader/ir";
import { storageWidthLog2Of } from "../core/backend.js";
import { makePackedView, writeField } from "./uniformBuffer.js";
import { pragmaLines } from "../webgl2/shader.js";

interface SiteProgram {
  readonly site: ComputePointSite;
  readonly pipeline: GPURenderPipeline;
  readonly layout: GPUBindGroupLayout;
  readonly blocks: readonly { binding: number; info: UniformBlockInfo }[];
  readonly storages: readonly { binding: number; name: string }[];
  readonly textures: readonly { binding: number; name: string; sampler: number | undefined; storage: boolean }[];
}

/** What a dispatch reads its resources from (a `ComputeInputBinding`). */
export interface GLComputeInputs {
  uniformValue(name: string): unknown;
  buffer(name: string): GPUBuffer;
  texture(name: string): GPUTextureView | undefined;
  sampler(name: string): GPUSampler | undefined;
  storageTexture(name: string): { view: GPUTextureView; texture: GPUTexture | undefined };
  /** A uniform buffer holding `bytes` for this dispatch; `key` names the block (stable across dispatches). */
  uniform(key: string, bytes: ArrayBuffer): GPUBufferBinding;
}

export interface GLCompute {
  encode(enc: GPUCommandEncoder, inputs: GLComputeInputs, groups: { x: number; y: number; z: number }): void;
}

export function prepareGLCompute(
  device: GPUDevice, shader: ComputeShader, label: string | undefined, maxLoopWrites?: number,
): GLCompute {
  const template = (shader as unknown as { stage: { template: Module; holes: unknown; avalHoles: unknown } }).stage;
  const name = label ?? "compute";
  const points = computeAsPoints(template.template, {
    widthLog2: storageWidthLog2Of(device), label: name,
    ...(maxLoopWrites !== undefined ? { maxLoopWrites } : {}),
  });
  const [wx, wy, wz] = points.workgroupSize;
  const storageTextures = new Set<string>();
  for (const v of template.template.values) if (v.kind === "Sampler" && v.type.kind === "StorageTexture") storageTextures.add(v.name);

  // the programs with a log of `cap` words a logged buffer
  const compile = (cap: number): SiteProgram[] => points.sites.map((site, k) => {
    const effect = stage(points.module(k, cap), template.holes as never, undefined, template.avalHoles as never);
    const compiled = effect.compile({ target: "glsl" });
    const vs = compiled.stages.find((s) => s.stage === "vertex"), fs = compiled.stages.find((s) => s.stage === "fragment");
    if (vs === undefined || fs === undefined) throw new Error(`${name}: site ${k} did not compile to a vertex and a fragment stage`);
    const iface = compiled.interface;

    let binding = 0;
    const blocks = iface.uniformBlocks.map((info) => ({ binding: binding++, info }));
    const storages = iface.storageBuffers.map((s) => ({ binding: binding++, name: s.name }));
    const textures = iface.samplers.map((s) => {
      const storage = storageTextures.has(s.name);
      const b = binding++;
      return { binding: b, name: s.name, storage, sampler: storage ? undefined : binding++ };
    });
    const pragmas = (stageName: "vertex" | "fragment"): string => pragmaLines({
      stage: stageName,
      ubos: blocks.map((b) => ({ group: 0, binding: b.binding, name: b.info.name })),
      storages: storages.map((s) => ({ group: 0, binding: s.binding, name: s.name })),
      textures: textures.map((t) => ({
        group: 0, binding: t.binding, name: t.name,
        samplerGroup: t.sampler !== undefined ? 0 : undefined, samplerBinding: t.sampler,
      })),
    });

    const V = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const layout = device.createBindGroupLayout({
      label: `${name}/site${k}/bgl`,
      entries: [
        ...blocks.map((b): GPUBindGroupLayoutEntry => ({ binding: b.binding, visibility: V, buffer: { type: "uniform" } })),
        ...storages.map((s): GPUBindGroupLayoutEntry => ({ binding: s.binding, visibility: V, buffer: { type: "read-only-storage" } })),
        ...textures.flatMap((t): GPUBindGroupLayoutEntry[] => {
          const sampled = iface.samplers.find((s) => s.name === t.name)!.type as { sampled?: { kind: string; signed?: boolean } };
          const sampleType: GPUTextureSampleType = sampled.sampled?.kind === "Int" ? (sampled.sampled.signed ? "sint" : "uint") : "float";
          return [
            { binding: t.binding, visibility: V, texture: { sampleType } },
            ...(t.sampler !== undefined ? [{ binding: t.sampler, visibility: V, sampler: { type: "filtering" as const } }] : []),
          ];
        }),
      ],
    });
    const format = (site.kind === "texture" ? site.format : "r32uint") as GPUTextureFormat;
    const pipeline = device.createRenderPipeline({
      label: `${name}/site${k}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: device.createShaderModule({ code: vs.source + pragmas("vertex"), label: `${name}/site${k}/vs` }), entryPoint: "main", buffers: [] },
      fragment: { module: device.createShaderModule({ code: fs.source + pragmas("fragment"), label: `${name}/site${k}/fs` }), entryPoint: "main", targets: [{ format }] },
      primitive: { topology: "point-list" },
    });
    return { site, pipeline, layout, blocks, storages, textures };
  });

  const storageTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture.bind(device);
  // copies of what a dispatch both reads and writes
  const bufferCopies = new WeakMap<GPUBuffer, GPUBuffer>();
  const textureCopies = new WeakMap<GPUTexture, GPUTexture>();
  const written = new Set(points.sites.map((s) => s.target));
  let nearest: GPUSampler | undefined;

  // The log's size is in the shader: programs by size, the smallest made now (so that a shader that does
  // not compile says so here).
  const MIN_LOG = 16, MAX_LOG = 4096;
  const bySize = new Map<number, SiteProgram[]>();
  const programsFor = (cap: number): SiteProgram[] => {
    let p = bySize.get(cap);
    if (p === undefined) { p = compile(cap); bySize.set(cap, p); }
    return p;
  };
  const first = programsFor(points.logged.length === 0 ? 0 : MIN_LOG);

  return {
    encode(enc, inputs, groups) {
      const dims = [groups.x * wx, groups.y * wy, groups.z * wz];
      const count = dims[0]! * dims[1]! * dims[2]!;
      if (count <= 0) return;

      const uniformOf = (n: string): unknown => inputs.uniformValue(n);
      const runs = points.sites.map((s) => Math.max(0, s.runs(uniformOf)));
      let programs = first;
      if (points.logged.length > 0) {
        // words one invocation may write to a logged buffer
        const need = new Map<string, number>();
        points.sites.forEach((s, i) => { if (s.logged) need.set(s.target, (need.get(s.target) ?? 0) + s.points * runs[i]!); });
        const most = Math.max(0, ...need.values());
        if (most > MAX_LOG) throw new Error(`${name}: an invocation writes up to ${most} words to a buffer it reads back; WebGL2 keeps at most ${MAX_LOG}`);
        let cap = MIN_LOG;
        while (cap < most) cap *= 2;
        programs = programsFor(cap);
      }

      // what is read as it was before the dispatch
      const readBuffer = new Map<string, GPUBuffer>();
      const readTexture = new Map<string, GPUTextureView>();
      for (const p of programs) {
        for (const s of p.storages) {
          if (readBuffer.has(s.name)) continue;
          const b = inputs.buffer(s.name);
          if (!written.has(s.name)) { readBuffer.set(s.name, b); continue; }
          let copy = bufferCopies.get(b);
          if (copy === undefined || copy.size !== b.size) {
            copy?.destroy();
            copy = device.createBuffer({ label: `${name}/before(${s.name})`, size: b.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            bufferCopies.set(b, copy);
          }
          enc.copyBufferToBuffer(b, 0, copy, 0, b.size);
          readBuffer.set(s.name, copy);
        }
        for (const t of p.textures) {
          if (!t.storage || readTexture.has(t.name)) continue;
          const st = inputs.storageTexture(t.name);
          if (!written.has(t.name)) { readTexture.set(t.name, st.view); continue; }
          const tex = st.texture;
          if (tex === undefined) throw new Error(`${name}: storage texture "${t.name}" is read and written; bind the texture, not a view of it`);
          let copy = textureCopies.get(tex);
          if (copy === undefined || copy.width !== tex.width || copy.height !== tex.height) {
            copy?.destroy();
            copy = device.createTexture({
              label: `${name}/before(${t.name})`, size: [tex.width, tex.height, 1], format: tex.format,
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            textureCopies.set(tex, copy);
          }
          enc.copyTextureToTexture({ texture: tex }, { texture: copy }, [tex.width, tex.height, 1]);
          readTexture.set(t.name, copy.createView());
        }
      }

      programs.forEach((p, k) => {
        if (runs[k]! <= 0) return;
        let view: GPUTextureView, tw: number, th: number;
        if (p.site.kind === "buffer") {
          const target = storageTexture(inputs.buffer(p.site.target));
          view = target.createView(); tw = target.width; th = target.height;
        } else {
          const st = inputs.storageTexture(p.site.target);
          if (st.texture === undefined) throw new Error(`${name}: bind storage texture "${p.site.target}" as a texture, not a view (its size is needed)`);
          view = st.view; tw = st.texture.width; th = st.texture.height;
        }
        // the pass's own uniforms, then the shader's
        const value = (n: string): unknown =>
          n === COMPUTE_POINTS.dims ? new Uint32Array([dims[0]!, dims[1]!, dims[2]!, 0])
          : n === COMPUTE_POINTS.target ? new Uint32Array([tw, th, 0, 0])
          : inputs.uniformValue(n);
        const entries: GPUBindGroupEntry[] = [];
        for (const b of p.blocks) {
          const packed = makePackedView(Math.ceil(b.info.size / 16) * 16);
          for (const f of b.info.fields) {
            const v = value(f.name);
            if (v !== undefined) writeField(packed, f.offset, v, f.type);
          }
          entries.push({ binding: b.binding, resource: inputs.uniform(`${k}:${b.info.name}`, packed.bytes) });
        }
        for (const s of p.storages) entries.push({ binding: s.binding, resource: { buffer: readBuffer.get(s.name)! } });
        for (const t of p.textures) {
          if (t.storage) { entries.push({ binding: t.binding, resource: readTexture.get(t.name)! }); continue; }
          const tv = inputs.texture(t.name) ?? inputs.texture(`${t.name}_view`);
          if (tv === undefined) throw new Error(`${name}: missing texture "${t.name}"`);
          entries.push({ binding: t.binding, resource: tv });
          if (t.sampler !== undefined) {
            entries.push({ binding: t.sampler, resource: inputs.sampler(t.name) ?? (nearest ??= device.createSampler({ label: `${name}/nearest` })) });
          }
        }
        const pass = enc.beginRenderPass({
          label: `${name}/site${k}`,
          colorAttachments: [{ view, loadOp: "load", storeOp: "store" }],
        });
        pass.setPipeline(p.pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: p.layout, entries }));
        pass.draw(count, p.site.points * runs[k]!);
        pass.end();
      });
    },
  };
}
