// Compute shaders on the WebGL2 device, which has no compute stage.
//
// A compute shader is run as a draw of POINTS: one vertex is one
// invocation, the body of the shader runs in the vertex stage, and what it
// writes decides where the point lands. A storage buffer is a texture on
// that device (../webgl2/device.ts) and a storage texture is a texture
// anyway, so "write element i" is "put a point on texel i". Nothing moves
// to the CPU.
//
// The body is rewritten in the shader IR, once for every place it writes
// (a SITE: `buffer[i] = v` or `textureStore(t, p, v)`): the site hands its
// address and value to the vertex stage's epilogue, the other sites are
// dropped. One dispatch is one draw a site.
//
// What follows from running in a vertex stage:
//   - Reads see the state BEFORE the dispatch. A resource that is both
//     read and written is read from a copy taken first, so an invocation
//     does not see what it (or another one) wrote in the same dispatch.
//   - A site runs at most once an invocation: a write inside a loop is
//     refused. So are writes to a part of an element (`b[i].x = …`), to
//     elements that are structs or matrices, and atomics.
//   - Two invocations that write the same element: one of them wins (in
//     WebGPU that is a data race as well).

import { computeShader } from "@aardworx/wombat.shader";
import type { ComputeShader } from "../core/index.js";
import type { UniformBlockInfo } from "../core/index.js";
import type { Module, Type, ValueDef } from "@aardworx/wombat.shader/ir";
import { storageWidthLog2Of } from "../core/backend.js";
import { makePackedView, writeField } from "./uniformBuffer.js";

/* eslint-disable @typescript-eslint/no-explicit-any */
type Node = any;

const Ti32: Type = { kind: "Int", signed: true, width: 32 };
const Tu32: Type = { kind: "Int", signed: false, width: 32 };
const Tbool: Type = { kind: "Bool" };
const Tv3u: Type = { kind: "Vector", element: Tu32, dim: 3 };

const BUILTINS: Record<string, { name: string; type: Type }> = {
  global_invocation_id: { name: "_cs_gid", type: Tv3u },
  local_invocation_id: { name: "_cs_lid", type: Tv3u },
  workgroup_id: { name: "_cs_wid", type: Tv3u },
  num_workgroups: { name: "_cs_nwg", type: Tv3u },
  local_invocation_index: { name: "_cs_lidx", type: Tu32 },
};

const LOOPS = new Set(["For", "While", "DoWhile", "Loop"]);

/** Copy of an IR tree, bottom-up through `f`; `inLoop`: the node is inside a loop of its function. */
function rewrite(n: Node, f: (n: Node, inLoop: boolean) => Node, inLoop = false): Node {
  if (Array.isArray(n)) return n.map((c) => rewrite(c, f, inLoop));
  if (n === null || typeof n !== "object") return n;
  const loop = inLoop || (typeof n.kind === "string" && LOOPS.has(n.kind));
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(n)) out[k] = k === "span" ? n[k] : rewrite(n[k], f, loop);
  return typeof out.kind === "string" ? f(out, inLoop) : out;
}

function visit(n: Node, f: (n: Node) => void): void {
  if (Array.isArray(n)) { for (const c of n) visit(c, f); return; }
  if (n === null || typeof n !== "object") return;
  if (typeof n.kind === "string") f(n);
  for (const k of Object.keys(n)) if (k !== "span") visit(n[k], f);
}

interface Site {
  readonly target: string;
  readonly kind: "buffer" | "texture";
  /** Type of the value written. */
  readonly type: Type;
}

function sampledOf(format: string): { kind: "Float" } | { kind: "Int"; signed: boolean } {
  if (/uint$/.test(format)) return { kind: "Int", signed: false };
  if (/sint$/.test(format)) return { kind: "Int", signed: true };
  return { kind: "Float" };
}

interface SiteProgram {
  readonly site: Site;
  readonly pipeline: GPURenderPipeline;
  readonly layout: GPUBindGroupLayout;
  readonly blocks: readonly { binding: number; info: UniformBlockInfo }[];
  readonly storages: readonly { binding: number; name: string }[];
  readonly textures: readonly { binding: number; name: string; sampler: number | undefined; storage: boolean }[];
  /** Words an element of the target buffer takes (the points drawn an invocation); 1 for a texture. */
  readonly words: number;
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

const PARAMS_BINDING = 0;

export function prepareGLCompute(
  device: GPUDevice, shader: ComputeShader, workgroupSize: readonly number[], label: string | undefined,
): GLCompute {
  const template = (shader as unknown as { stage: { template: Module; holes: unknown; avalHoles: unknown } }).stage;
  const values = template.template.values as readonly ValueDef[];
  const name = label ?? "compute";

  const buffers = new Map<string, ValueDef & { kind: "StorageBuffer" }>();
  const stexs = new Map<string, ValueDef & { kind: "Sampler" }>();
  for (const v of values) {
    if (v.kind === "StorageBuffer") buffers.set(v.name, v);
    else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") stexs.set(v.name, v);
  }
  const entryDef = values.find((v) => v.kind === "Entry" && v.entry.stage === "compute") as (ValueDef & { kind: "Entry" }) | undefined;
  if (entryDef === undefined) throw new Error(`${name}: no compute entry`);

  // The module with site `k` kept (k = -1: none; used to count the sites).
  const sites: Site[] = [];
  const build = (k: number): Module => {
    let next = 0;
    const f = (n: Node, inLoop: boolean): Node => {
      switch (n.kind) {
        case "ReadInput":
          if (n.scope === "Builtin") {
            const b = BUILTINS[n.name as string];
            if (b === undefined) throw new Error(`${name}: builtin "${n.name}" is not available on WebGL2`);
            return { kind: "Var", var: { name: b.name, type: b.type, mutable: false }, type: b.type };
          }
          return n;
        case "Write": {
          const t = n.target;
          if (t.kind !== "LItem" || t.target.kind !== "LVar" || !buffers.has(t.target.var.name)) return n;
          if (inLoop) throw new Error(`${name}: a write to storage buffer "${t.target.var.name}" inside a loop cannot run on WebGL2`);
          const i = next++;
          if (k < 0) sites.push({ target: t.target.var.name, kind: "buffer", type: t.type });
          if (i !== k) return { kind: "Nop" };
          const index = t.index.type.kind === "Int" && t.index.type.signed ? t.index : { kind: "Convert", value: t.index, type: Ti32 };
          return { kind: "Sequential", body: [
            { kind: "WriteOutput", name: "_cs_val", value: { kind: "Expr", value: n.value } },
            { kind: "WriteOutput", name: "_cs_at", value: { kind: "Expr", value: index } },
            { kind: "WriteOutput", name: "_cs_on", value: { kind: "Expr", value: { kind: "Const", value: { kind: "Bool", value: true }, type: Tbool } } },
          ] };
        }
        case "Expression": {
          const c = n.value;
          if (c.kind !== "CallIntrinsic" || c.op.name !== "textureStore") return n;
          const tex = c.args[0];
          if (inLoop) throw new Error(`${name}: textureStore to "${tex.name}" inside a loop cannot run on WebGL2`);
          if (c.args.length !== 3 || c.args[1].type.kind !== "Vector" || c.args[1].type.dim !== 2) {
            throw new Error(`${name}: only 2D storage textures can be written on WebGL2 ("${tex.name}")`);
          }
          const i = next++;
          if (k < 0) sites.push({ target: tex.name, kind: "texture", type: c.args[2].type });
          if (i !== k) return { kind: "Nop" };
          return { kind: "Sequential", body: [
            { kind: "WriteOutput", name: "_cs_val", value: { kind: "Expr", value: c.args[2] } },
            { kind: "WriteOutput", name: "_cs_at", value: { kind: "Expr", value: c.args[1] } },
            { kind: "WriteOutput", name: "_cs_on", value: { kind: "Expr", value: { kind: "Const", value: { kind: "Bool", value: true }, type: Tbool } } },
          ] };
        }
        case "CallIntrinsic": {
          const a0 = n.args[0];
          if (n.op.name !== "textureLoad" || a0?.type?.kind !== "StorageTexture") return n;
          const type: Type = { kind: "Sampler", target: "2D", sampled: sampledOf(a0.type.format), comparison: false };
          return {
            ...n,
            op: { name: "texelFetch", pure: true, samplerBinding: true, emit: { glsl: "texelFetch", wgsl: "textureLoad" } },
            args: [{ ...a0, type }, n.args[1], { kind: "Const", value: { kind: "Int", signed: true, value: 0 }, type: Ti32 }],
          };
        }
        default:
          return n;
      }
    };
    const entry = entryDef.entry;
    const body = rewrite(entry.body, f);
    const others = values.filter((v) => v.kind === "Function" || v.kind === "Constant").map((v) => rewrite(v, f));
    if (next !== (k < 0 ? sites.length : sites.length)) throw new Error(`${name}: writes inside functions other than the entry cannot run on WebGL2`);
    const site = k >= 0 ? sites[k]! : undefined;

    // what the rewritten code still reads
    const read = new Set<string>();
    visit([body, others], (n) => {
      if (n.kind === "ReadInput" && typeof n.name === "string") read.add(n.name);
      else if ((n.kind === "Var" || n.kind === "LVar") && n.var !== undefined) {
        if (n.kind === "LVar" && buffers.has(n.var.name)) {
          throw new Error(`${name}: only whole elements of storage buffer "${n.var.name}" can be written on WebGL2`);
        }
        read.add(n.var.name);
      }
      if (n.kind === "CallIntrinsic" && /^atomic/.test(n.op?.name ?? "")) throw new Error(`${name}: atomics cannot run on WebGL2`);
    });

    const out: ValueDef[] = [];
    for (const v of values) {
      if (v.kind === "Entry") continue;
      if (v.kind === "Function" || v.kind === "Constant") continue;
      if (v.kind === "StorageBuffer") {
        if (read.has(v.name)) out.push({ ...v, access: "read" });
      } else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") {
        if (read.has(v.name)) out.push({ ...v, type: { kind: "Sampler", target: "2D", sampled: sampledOf(v.type.format), comparison: false } });
      } else out.push(v);
    }
    out.push(...others);
    const at: Type = site?.kind === "texture" ? { kind: "Vector", element: Ti32, dim: 2 } : Ti32;
    const param = (n: string, type: Type, loc: number): Node => ({ name: n, type, semantic: n, decorations: [{ kind: "Location", value: loc }] });
    out.push({
      kind: "Entry",
      entry: {
        ...entry, stage: "fragment", inputs: [], arguments: [], decorations: [], body,
        outputs: site === undefined ? [] : [param("_cs_val", site.type, 0), param("_cs_at", at, 1), param("_cs_on", Tbool, 2)],
      },
    } as ValueDef);
    return { ...template.template, values: out };
  };
  build(-1);

  const shift = storageWidthLog2Of(device);
  const mask = ((1 << shift) - 1) >>> 0;
  const [wx, wy, wz] = [workgroupSize[0] ?? 1, workgroupSize[1] ?? 1, workgroupSize[2] ?? 1];

  const programs: SiteProgram[] = sites.map((site, k) => {
    const cs = computeShader(build(k), template.holes as never, undefined, template.avalHoles as never);
    const compiled = cs.compile({ target: "glsl" });
    const stage = compiled.stages[0]!;
    const iface = compiled.interface;

    // the value's type, as GLSL sees it
    let words = 1, component = "_cs_val", scalar: Type = site.type;
    let fsType = "uvec4", format: GPUTextureFormat = "r32uint", vsValue: string;
    if (site.kind === "buffer") {
      const t = site.type;
      if (t.kind === "Vector") { words = t.dim === 2 ? 2 : 4; scalar = t.element; component = `_cs_val[min(gl_InstanceID, ${t.dim - 1})]`; }
      else if (t.kind !== "Int" && t.kind !== "Float") {
        throw new Error(`${name}: elements of storage buffer "${site.target}" are not scalars or vectors; they cannot be written on WebGL2`);
      }
      vsValue = `uvec4(${scalar.kind === "Float" ? `floatBitsToUint(${component})` : `uint(${component})`})`;
    } else {
      const def = stexs.get(site.target);
      if (def === undefined) throw new Error(`${name}: "${site.target}" is not a storage texture`);
      format = (def.type as { format: string }).format as GPUTextureFormat;
      const s = sampledOf(format);
      fsType = s.kind === "Float" ? "vec4" : s.signed ? "ivec4" : "uvec4";
      vsValue = "_cs_val";
    }
    const stride = site.kind === "buffer" && site.type.kind === "Vector" && site.type.dim === 3 ? 4 : words;

    let binding = PARAMS_BINDING + 1;
    const blocks = iface.uniformBlocks.map((info) => ({ binding: binding++, info }));
    const storages = iface.storageBuffers.map((s) => ({ binding: binding++, name: s.name }));
    const textures = iface.samplers.map((s) => {
      const storage = stexs.has(s.name);
      const b = binding++;
      return { binding: b, name: s.name, storage, sampler: storage ? undefined : binding++ };
    });

    let code = stage.source;
    if (!/\bvoid\s+main\s*\(\s*\)/.test(code)) throw new Error(`${name}: unexpected GLSL (no main)`);
    code = code
      .replace(/^[ \t]*layout\s*\(\s*location\s*=\s*\d+\s*\)\s*out\s+/gm, "")
      .replace(/\bvoid\s+main\s*\(\s*\)/, "void _cs_body()")
      .replace(/^(precision highp int;)$/m,
        "$1\nuvec3 _cs_gid; uvec3 _cs_lid; uvec3 _cs_wid; uvec3 _cs_nwg; uint _cs_lidx;\n" +
        "layout(std140) uniform CsParams { uvec4 _cs_dims; uvec4 _cs_tgt; };");
    if (!code.includes("uniform CsParams")) throw new Error(`${name}: unexpected GLSL (no header)`);
    const place = site.kind === "buffer"
      ? `    uint w = uint(_cs_at) * ${stride}u + uint(gl_InstanceID);
    if (_cs_at < 0 || gl_InstanceID >= ${site.type.kind === "Vector" ? site.type.dim : 1}) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    ivec2 p = ivec2(int(w & ${mask}u), int(w >> ${shift}u));`
      : `    ivec2 p = _cs_at;`;
    const vs = `${code}
flat out ${fsType} _cs_v;
void main() {
    uint id = uint(gl_VertexID);
    uvec3 d = _cs_dims.xyz;
    uvec3 wg = uvec3(${wx}u, ${wy}u, ${wz}u);
    _cs_gid = uvec3(id % d.x, (id / d.x) % d.y, id / (d.x * d.y));
    _cs_lid = _cs_gid % wg;
    _cs_wid = _cs_gid / wg;
    _cs_lidx = _cs_lid.x + _cs_lid.y * wg.x + _cs_lid.z * wg.x * wg.y;
    _cs_nwg = d / wg;
    _cs_on = false;
    _cs_v = ${fsType}(0);
    _cs_body();
    if (!_cs_on) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
${place}
    if (p.x < 0 || p.y < 0 || p.x >= int(_cs_tgt.x) || p.y >= int(_cs_tgt.y)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    _cs_v = ${vsValue};
    gl_Position = vec4((float(p.x) + 0.5) / float(_cs_tgt.x) * 2.0 - 1.0, 1.0 - (float(p.y) + 0.5) / float(_cs_tgt.y) * 2.0, 0.0, 1.0);
}
//#wgl stage vertex
//#wgl ubo 0 ${PARAMS_BINDING} CsParams
${blocks.map((b) => `//#wgl ubo 0 ${b.binding} ${b.info.name}`).join("\n")}
${storages.map((s) => `//#wgl storage 0 ${s.binding} ${s.name}`).join("\n")}
${textures.map((t) => `//#wgl tex 0 ${t.binding} ${t.name}${t.sampler !== undefined ? ` 0 ${t.sampler}` : ""}`).join("\n")}
`;
    const fs = `#version 300 es
precision highp float;
precision highp int;
flat in ${fsType} _cs_v;
layout(location = 0) out ${fsType} _cs_out;
void main() { _cs_out = _cs_v; }
//#wgl stage fragment
`;
    const V = GPUShaderStage.VERTEX;
    const layout = device.createBindGroupLayout({
      label: `${name}/site${k}/bgl`,
      entries: [
        { binding: PARAMS_BINDING, visibility: V, buffer: { type: "uniform" } },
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
    const pipeline = device.createRenderPipeline({
      label: `${name}/site${k}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: device.createShaderModule({ code: vs, label: `${name}/site${k}/vs` }), entryPoint: "main", buffers: [] },
      fragment: { module: device.createShaderModule({ code: fs, label: `${name}/site${k}/fs` }), entryPoint: "main", targets: [{ format }] },
      primitive: { topology: "point-list" },
    });
    return { site, pipeline, layout, blocks, storages, textures, words: site.kind === "buffer" ? stride : 1 };
  });

  const storageTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture.bind(device);
  // copies of what a dispatch both reads and writes
  const bufferCopies = new WeakMap<GPUBuffer, GPUBuffer>();
  const textureCopies = new WeakMap<GPUTexture, GPUTexture>();
  const written = new Set(sites.map((s) => s.target));
  let nearest: GPUSampler | undefined;

  return {
    encode(enc, inputs, groups) {
      const dims = [groups.x * wx, groups.y * wy, groups.z * wz];
      const count = dims[0]! * dims[1]! * dims[2]!;
      if (count <= 0) return;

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
        let view: GPUTextureView, tw: number, th: number;
        if (p.site.kind === "buffer") {
          const target = storageTexture(inputs.buffer(p.site.target));
          view = target.createView(); tw = target.width; th = target.height;
        } else {
          const st = inputs.storageTexture(p.site.target);
          if (st.texture === undefined) throw new Error(`${name}: bind storage texture "${p.site.target}" as a texture, not a view (its size is needed)`);
          view = st.view; tw = st.texture.width; th = st.texture.height;
        }
        const params = new Uint32Array([dims[0]!, dims[1]!, dims[2]!, 0, tw, th, 0, 0]);
        const entries: GPUBindGroupEntry[] = [
          { binding: PARAMS_BINDING, resource: inputs.uniform(`${k}:CsParams`, params.buffer) },
        ];
        for (const b of p.blocks) {
          const packed = makePackedView(Math.ceil(b.info.size / 16) * 16);
          for (const f of b.info.fields) {
            const v = inputs.uniformValue(f.name);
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
        pass.draw(count, p.words);
        pass.end();
      });
    },
  };
}
