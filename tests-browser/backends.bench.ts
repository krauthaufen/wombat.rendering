// Backend benchmark: the same scenes, built with the same code, drawn by the
// WebGPU device and by the WebGL2 one in the same page. For each scene and
// backend it reports
//   cpuMs    JS time of a frame (update + encode + submit), median
//   frameMs  wall time of a frame when 20 frames are submitted back to back and
//            the last one is read back (so the GPU's work is included); the
//            median over such batches
// and compares the two backends' images of one fixed frame.
//
//   VITE_BENCH_SCENES=plain,derived,…  VITE_BENCH_BACKENDS=webgpu,webgl2  VITE_BENCH_SCALE=1  VITE_BENCH_FRAMES=120
//   npx vitest run --config vitest.bench.cdp.config.ts
//
// Results are printed as lines `BENCH {json}`.

import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, HashMap, cval, transact, type aval } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, V4f } from "@aardworx/wombat.base";
import {
  IBuffer, ITexture, ISampler, ElementType, PipelineState, RenderTree,
  type BufferView, type DrawCall, type RenderObject,
} from "@aardworx/wombat.rendering/core";
import { AttributeProvider, UniformProvider } from "../packages/rendering/src/core/provider.js";
import { compileHybridScene } from "../packages/rendering/src/runtime/hybridScene.js";
import { createFramebufferSignature } from "../packages/rendering/src/resources/index.js";
import { requestWebGL2Device } from "../packages/rendering/src/webgl2/index.js";
import { benchEffects } from "../tests/_benchEffect.js";

const ENV = (import.meta as unknown as { env?: Record<string, string | undefined> }).env ?? {};
const SCALE = Number(ENV.VITE_BENCH_SCALE ?? "1");
const FRAMES = Number(ENV.VITE_BENCH_FRAMES ?? "300");
const ONLY = (ENV.VITE_BENCH_SCENES ?? "").split(",").filter((s) => s !== "");
const BACKENDS = (ENV.VITE_BENCH_BACKENDS ?? "webgpu,webgl2").split(",").filter((s) => s !== "") as ("webgpu" | "webgl2")[];
const W = 1280, H = 720;

// ─── geometry ──────────────────────────────────────────────────────────
function box(): { pos: Float32Array; nrm: Float32Array } {
  const pos: number[] = [], nrm: number[] = [];
  const face = (n: number[], u: number[], v: number[]) => {
    const c = (su: number, sv: number) => [0, 1, 2].map((k) => 0.5 * (n[k]! + su * u[k]! + sv * v[k]!));
    for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { pos.push(...c(su!, sv!)); nrm.push(...n); }
  };
  face([1, 0, 0], [0, 1, 0], [0, 0, 1]); face([-1, 0, 0], [0, 0, 1], [0, 1, 0]);
  face([0, 1, 0], [0, 0, 1], [1, 0, 0]); face([0, -1, 0], [1, 0, 0], [0, 0, 1]);
  face([0, 0, 1], [1, 0, 0], [0, 1, 0]); face([0, 0, -1], [0, 1, 0], [1, 0, 0]);
  return { pos: new Float32Array(pos), nrm: new Float32Array(nrm) };
}
/** A sphere of radius 0.5 with n x n quads, indexed. */
function sphere(n: number): { pos: Float32Array; nrm: Float32Array; idx: Uint32Array } {
  const pos = new Float32Array((n + 1) * (n + 1) * 3), nrm = new Float32Array(pos.length), idx = new Uint32Array(n * n * 6);
  for (let j = 0, o = 0; j <= n; j++) for (let i = 0; i <= n; i++, o += 3) {
    const th = Math.PI * j / n, ph = 2 * Math.PI * i / n;
    const x = Math.sin(th) * Math.cos(ph), y = Math.sin(th) * Math.sin(ph), z = Math.cos(th);
    nrm[o] = x; nrm[o + 1] = y; nrm[o + 2] = z; pos[o] = 0.5 * x; pos[o + 1] = 0.5 * y; pos[o + 2] = 0.5 * z;
  }
  for (let j = 0, o = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
    idx[o++] = a; idx[o++] = c; idx[o++] = b; idx[o++] = b; idx[o++] = c; idx[o++] = d;
  }
  return { pos, nrm, idx };
}
const v3view = (a: Float32Array): BufferView =>
  ({ buffer: AVal.constant(IBuffer.fromHost(a.buffer as ArrayBuffer)), offset: 0, stride: 12, elementType: ElementType.V3f });

function checker(k: number): ITexture {
  const S = 64, data = new Uint8Array(S * S * 4);
  const r = 128 + ((k * 53) % 128), g = 128 + ((k * 101) % 128), b = 128 + ((k * 29) % 128);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const on = (((x >> 3) + (y >> 3)) & 1) === 0, o = (y * S + x) * 4;
    data[o] = on ? r : 40; data[o + 1] = on ? g : 40; data[o + 2] = on ? b : 40; data[o + 3] = 255;
  }
  return ITexture.fromRaw({ data, width: S, height: S, format: "rgba8unorm" });
}

// ─── scenes ────────────────────────────────────────────────────────────
interface Camera { view: Trafo3d; proj: Trafo3d }
interface Scene {
  ros: RenderObject[];
  /** Sets the camera of frame `f` (and whatever else changes in a frame). */
  step(f: number): void;
  triangles: number;
}
type Kind = "plain" | "many" | "derived" | "cull" | "textured" | "bigmesh" | "dynamic";

function grid(n: number): { at: (i: number) => V3d; extent: number } {
  const side = Math.ceil(Math.cbrt(n)), spacing = 2.2;
  return {
    extent: side * spacing,
    at: (i) => new V3d(((i % side) - side / 2) * spacing, ((Math.floor(i / side) % side) - side / 2) * spacing, (Math.floor(i / (side * side)) - side / 2) * spacing),
  };
}

function buildScene(kind: Kind, n: number): Scene {
  const g = grid(n);
  const proj = Trafo3d.perspectiveProjectionRH(Math.PI / 3, W / H, 0.1, 10 * g.extent + 100);
  // the cull scene looks from INSIDE the grid, so most of it is outside the frustum
  const dist = kind === "cull" ? 0 : 1.1 * g.extent;
  const camera = (f: number): Camera =>
    ({ view: Trafo3d.rotationZ(0.01 * f).mul(Trafo3d.rotationX(-1.1)).mul(Trafo3d.translation(new V3d(0, 0, -dist))), proj });
  const c0 = camera(0);
  const viewC = cval<Trafo3d>(c0.view), projC = cval<Trafo3d>(c0.proj), viewProjC = cval<Trafo3d>(c0.view.mul(c0.proj));
  const light = AVal.constant(new V3d(0, 0, 1));
  const state = PipelineState.constant({
    rasterizer: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" },
    depth: { write: true, compare: "less" },
  });
  const sampler = AVal.constant(ISampler.fromDescriptor({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat", addressModeV: "repeat" }));
  const textures = kind === "textured" ? Array.from({ length: 64 }, (_, k) => AVal.constant(checker(k))) : [];
  const b = box();
  const s = kind === "bigmesh" ? sphere(256) : undefined;
  const attrs = AttributeProvider.ofObject(s !== undefined ? { Positions: v3view(s.pos), Normals: v3view(s.nrm) } : { Positions: v3view(b.pos), Normals: v3view(b.nrm) });
  const indices: BufferView | undefined = s !== undefined
    ? { buffer: AVal.constant(IBuffer.fromHost(s.idx.buffer as ArrayBuffer)), offset: 0, stride: 4, elementType: ElementType.U32 } as BufferView : undefined;
  const draw = AVal.constant<DrawCall>(s !== undefined
    ? { kind: "indexed", indexCount: s.idx.length, instanceCount: 1, firstIndex: 0, baseVertex: 0, firstInstance: 0 }
    : { kind: "non-indexed", vertexCount: 36, instanceCount: 1, firstVertex: 0, firstInstance: 0 });
  const effect = kind === "derived" ? benchEffects.derived() : kind === "textured" ? benchEffects.textured() : benchEffects.plain();
  const bounds = AVal.constant({ min: { x: -0.5, y: -0.5, z: -0.5 }, max: { x: 0.5, y: 0.5, z: 0.5 } });
  const models: ReturnType<typeof cval<Trafo3d>>[] = [];
  const scale = kind === "bigmesh" ? 2 : 1;
  const ros: RenderObject[] = [];
  for (let i = 0; i < n; i++) {
    const m = cval<Trafo3d>(Trafo3d.scaling(scale).mul(Trafo3d.translation(g.at(i))));
    models.push(m);
    const color = AVal.constant(new V4f(0.3 + 0.7 * ((i * 37) % 100) / 100, 0.3 + 0.7 * ((i * 59) % 100) / 100, 0.3 + 0.7 * ((i * 83) % 100) / 100, 1));
    const uniforms: Record<string, aval<unknown>> = kind === "derived"
      ? { ModelTrafo: m, ViewTrafo: viewC, ProjTrafo: projC, Color: color, LightLocation: light }
      : { ModelTrafo: m, ViewProjTrafo: viewProjC, Color: color, LightLocation: light };
    const tex = textures.length > 0 ? textures[i % textures.length]! : undefined;
    ros.push({
      effect, pipelineState: state, vertexAttributes: attrs,
      uniforms: UniformProvider.ofObject(uniforms),
      textures: tex !== undefined ? HashMap.empty<string, aval<ITexture>>().add("diffuse", tex).add("diffuse_view", tex) : HashMap.empty<string, aval<ITexture>>(),
      samplers: tex !== undefined ? HashMap.empty<string, aval<ISampler>>().add("diffuse", sampler) : HashMap.empty<string, aval<ISampler>>(),
      ...(indices !== undefined ? { indices } : {}),
      ...(kind === "cull" ? { bounds } : {}),
      drawCall: draw,
    } as RenderObject);
  }
  const moving = kind === "dynamic" ? Math.min(n, Math.round(1000 * SCALE)) : 0;
  return {
    ros,
    triangles: n * (s !== undefined ? s.idx.length / 3 : 12),
    step(f) {
      const c = camera(f);
      transact(() => {
        viewC.value = c.view; projC.value = c.proj; viewProjC.value = c.view.mul(c.proj);
        for (let k = 0; k < moving; k++) {
          const i = (k * 7919) % n, p = g.at(i);
          models[i]!.value = Trafo3d.translation(new V3d(p.x, p.y, p.z + 0.6 * Math.sin(0.1 * f + i)));
        }
      });
    },
  };
}

// ─── running a scene on a device ───────────────────────────────────────
interface Result { cpuMs: number; frameMs: number; buildMs: number; firstFrameMs: number; heapDraws: number; legacyDraws: number; image: Uint8Array }

async function readPixels(device: GPUDevice, texture: GPUTexture, w: number, h: number): Promise<Uint8Array> {
  const bpr = Math.ceil((w * 4) / 256) * 256;
  const staging = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: h }, { width: w, height: h, depthOrArrayLayers: 1 });
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(padded.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
  staging.unmap(); staging.destroy();
  return out;
}

async function run(device: GPUDevice, kind: Kind, n: number): Promise<Result> {
  const errors: string[] = [];
  device.onuncapturederror = (e) => { errors.push((e.error as { message?: string }).message ?? "?"); };
  const sig = createFramebufferSignature({ colors: { outColor: "rgba8unorm" }, depthStencil: { format: "depth24plus" } });
  const colorTex = device.createTexture({ size: { width: W, height: H }, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depthTex = device.createTexture({ size: { width: W, height: H }, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const colorView = colorTex.createView(), depthView = depthTex.createView();
  const t0 = performance.now();
  const scene = buildScene(kind, n);
  const hybrid = compileHybridScene(device, sig, RenderTree.unordered(...scene.ros.map((r) => RenderTree.leaf(r))), {});
  const frame = (f: number): number => {
    const s = performance.now();
    scene.step(f);
    hybrid.update(AdaptiveToken.top);
    const enc = device.createCommandEncoder();
    hybrid.encodeComputePrep(enc, AdaptiveToken.top);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: colorView, clearValue: { r: 0.05, g: 0.05, b: 0.08, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    hybrid.encodeIntoPass(pass, AdaptiveToken.top);
    pass.end();
    device.queue.submit([enc.finish()]);
    return performance.now() - s;
  };
  frame(0);
  const buildMs = performance.now() - t0;
  await readPixels(device, colorTex, 1, 1);
  const firstFrameMs = performance.now() - t0;
  // textures arrive in the atlas over the first frames; pipelines compile
  for (let f = 0; f < 30; f++) { frame(0); if (f % 10 === 9) await readPixels(device, colorTex, 1, 1); }
  frame(0);
  const image = await readPixels(device, colorTex, W, H);
  // throughput: batches of frames back to back, each batch ended by a readback
  const cpu: number[] = [];
  const batch = 20;
  const perFrame: number[] = [];
  for (let f = 1; f <= FRAMES; ) {
    const s = performance.now();
    let k = 0;
    for (; k < batch && f <= FRAMES; k++, f++) cpu.push(frame(f));
    await readPixels(device, colorTex, 1, 1);
    perFrame.push((performance.now() - s) / k);
  }
  perFrame.sort((a, b) => a - b);
  cpu.sort((a, b) => a - b);
  if (errors.length > 0) throw new Error(`GPU errors (${kind}): ${errors.slice(0, 3).join("; ")}`);
  const res: Result = {
    cpuMs: cpu[cpu.length >> 1]!, frameMs: perFrame[perFrame.length >> 1]!, buildMs, firstFrameMs,
    heapDraws: hybrid.heapTotalDraws(), legacyDraws: hybrid.__legacyCount(), image,
  };
  colorTex.destroy(); depthTex.destroy();
  return res;
}

function compare(a: Uint8Array, b: Uint8Array): { differing: number; maxDiff: number; coverage: number } {
  let differing = 0, maxDiff = 0, covered = 0;
  for (let i = 0; i < a.length; i += 4) {
    const d = Math.max(Math.abs(a[i]! - b[i]!), Math.abs(a[i + 1]! - b[i + 1]!), Math.abs(a[i + 2]! - b[i + 2]!));
    if (d > 2) differing++;
    if (d > maxDiff) maxDiff = d;
    if (a[i]! > 30 || a[i + 1]! > 30 || a[i + 2]! > 40) covered++;
  }
  const px = a.length / 4;
  return { differing: differing / px, maxDiff, coverage: covered / px };
}

async function gpuNames(): Promise<{ webgpu: string; webgl2: string }> {
  const adapter = await navigator.gpu?.requestAdapter();
  const i = adapter?.info;
  const c = document.createElement("canvas").getContext("webgl2");
  const e = c?.getExtension("WEBGL_debug_renderer_info");
  return {
    webgpu: i !== undefined ? `${i.vendor} ${i.architecture} ${i.device} ${i.description}`.trim() : "none",
    webgl2: c ? String(e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : c.getParameter(c.RENDERER)) : "none",
  };
}

const SCENES: { kind: Kind; n: number }[] = [
  { kind: "plain", n: 20000 },
  { kind: "many", n: 100000 },
  { kind: "derived", n: 20000 },
  { kind: "cull", n: 20000 },
  { kind: "textured", n: 20000 },
  { kind: "dynamic", n: 20000 },
  { kind: "bigmesh", n: 64 },
];

describe("backends: WebGPU and WebGL2 on the same scenes", () => {
  it("names the GPUs", async () => {
    console.log("BENCH " + JSON.stringify({ gpu: await gpuNames(), scale: SCALE, frames: FRAMES, size: [W, H] }));
  });
  for (const sc of SCENES) {
    if (ONLY.length > 0 && !ONLY.includes(sc.kind)) continue;
    const n = Math.max(1, Math.round(sc.n * SCALE));
    it(`${sc.kind} x ${n}`, async () => {
      try { globalThis.localStorage?.clear(); } catch { /* no storage */ }
      const out: Record<string, unknown> = { scene: sc.kind, n };
      const images: Uint8Array[] = [];
      for (const backend of BACKENDS) {
        let device: GPUDevice;
        if (backend === "webgl2") device = await requestWebGL2Device();
        else {
          const adapter = await navigator.gpu?.requestAdapter();
          if (!adapter) { out[backend] = "no adapter"; continue; }
          device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
        }
        try {
          const r = await run(device, sc.kind, n);
          images.push(r.image);
          const round = (x: number) => Math.round(x * 100) / 100;
          out[backend] = { cpuMs: round(r.cpuMs), frameMs: round(r.frameMs), buildMs: Math.round(r.buildMs), firstFrameMs: Math.round(r.firstFrameMs), heapDraws: r.heapDraws, legacyDraws: r.legacyDraws };
        } catch (e) {
          out[backend] = { error: String((e as Error).message ?? e).slice(0, 400) };
        } finally { device.destroy(); }
      }
      if (images.length === 2) {
        const c = compare(images[0]!, images[1]!);
        out.images = { differing: Math.round(c.differing * 1e6) / 1e4 + "%", maxDiff: c.maxDiff, coverage: Math.round(c.coverage * 1000) / 10 + "%" };
      }
      console.log("BENCH " + JSON.stringify(out));
      expect(images.length).toBe(BACKENDS.length);
    }, 600000);
  }
});
