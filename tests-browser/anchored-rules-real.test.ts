// The anchored trafo rules on a real GPU: the §7 kernel (WGSL library +
// df32 leaf products inside generic rules) against the CPU interpreter
// (doubles), near the origin and at planet scale.

import { ARENA_BUFFER } from "../packages/rendering/src/core/backend.js";
import { describe, expect, it } from "vitest";
import { AVal, AdaptiveToken, cval, transact } from "@aardworx/wombat.adaptive";
import { Trafo3d, V3d, M44d, M33d } from "@aardworx/wombat.base";
import {
  DerivedUniformsScene, registerRoDerivations, type RoDerivedRequest,
} from "../packages/rendering/src/runtime/derivedUniforms/sceneIntegration.js";
import { anchoredTrafoRules, ANCHORED_NAMES, type AnchoredKind } from "../packages/rendering/src/runtime/derivedUniforms/anchored.js";
import { interpretExpr } from "../packages/rendering/src/runtime/derivedUniforms/cpuEval.js";
import { requestRealDevice } from "./_realGpu.js";

async function readFloats(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Float32Array> {
  const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, staging, 0, count * 4);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap(); staging.destroy();
  return out;
}

const lookAt = (eye: V3d, target: V3d, up = new V3d(0, 0, 1)): Trafo3d => {
  const forward = target.sub(eye).normalize(), right = forward.cross(up).normalize();
  return Trafo3d.viewTrafoRH(eye, right.cross(forward), forward);
};
const H = 600, pixels = 24;
const scale = Trafo3d.scaling(new V3d(2 * pixels / H, 2 * pixels / H, 2 * pixels / H));
const proj = Trafo3d.perspectiveProjectionRH(-0.1, 0.1, -0.1, 0.1, 0.1, 1000);
const inner = Trafo3d.rotation(new V3d(0, 0, 1), 0.3).mul(Trafo3d.translation(new V3d(0.2, 0.1, 0)));
const local = Trafo3d.scaling(new V3d(2, 2, 2)).mul(Trafo3d.rotation(new V3d(1, 1, 0).normalize(), 0.8));

/** Runs every rule of `kind` in the kernel and returns each result next to the interpreter's. */
async function both(device: GPUDevice, kind: AnchoredKind, view: Trafo3d, anchor: Trafo3d) {
  const scene = new DerivedUniformsScene(device);
  const heap = device.createBuffer({ size: 64 * ANCHORED_NAMES.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, ...ARENA_BUFFER });
  scene.setMainHeapForChunk(0, () => heap);
  const leaves: Record<string, Trafo3d> = { View: view, Proj: proj, BillboardAnchor: anchor, BillboardInner: inner, BillboardScale: scale };
  const viewC = cval(view);
  const req: RoDerivedRequest = {
    rules: anchoredTrafoRules(kind),
    trafoAvals: new Map(Object.entries(leaves).map(([n, t]) => [n, n === "View" ? viewC : AVal.constant(t)])),
    hostUniformOffset: () => undefined,
    outputOffset: (n) => { const i = ANCHORED_NAMES.indexOf(n); return i < 0 ? undefined : i * 64; },
    drawHeaderBaseByte: 0, chunkIdx: 0,
  };
  registerRoDerivations(scene, {}, req);
  const run = async (v: Trafo3d) => {
    transact(() => { viewC.value = v; });
    scene.routeInputChanged(viewC);   // (what the heap scene's inputChanged does)
    scene.uploadDirty(scene.pullDirty(AdaptiveToken.top));
    const enc = device.createCommandEncoder();
    scene.encode(enc);
    device.queue.submit([enc.finish()]);
    const got = await readFloats(device, heap, 16 * ANCHORED_NAMES.length);
    return ANCHORED_NAMES.map((name, i) => {
      const cpu = interpretExpr(anchoredTrafoRules(kind).get(name)!.ir, (n) => (n === "View" ? v : leaves[n])) as M44d | M33d;
      const cd = (cpu as never as { _data: Float64Array })._data;
      // a mat3 is stored as three rows of four floats
      const want = cd.length === 9 ? [0, 1, 2].flatMap(r => [cd[r * 3]!, cd[r * 3 + 1]!, cd[r * 3 + 2]!]) : [...cd];
      const have = cd.length === 9 ? [0, 1, 2].flatMap(r => [got[i * 16 + r * 4]!, got[i * 16 + r * 4 + 1]!, got[i * 16 + r * 4 + 2]!]) : [...got.subarray(i * 16, i * 16 + 16)];
      return { name, want, have };
    });
  };
  return { run, dispose: () => { scene.dispose(); heap.destroy(); } };
}

describe("anchored trafo rules (real GPU)", () => {
  for (const kind of ["face", "facePixel", "pixel"] as AnchoredKind[]) {
    it(`${kind}: the kernel agrees with the interpreter, and follows the camera`, async () => {
      const device = await requestRealDevice();
      const errors: string[] = [];
      device.onuncapturederror = (e) => errors.push(e.error.message);
      try {
        const anchor = local.mul(Trafo3d.translation(new V3d(1, -2, 0.5)));
        const t = await both(device, kind, lookAt(new V3d(3, 4, 5), new V3d(1, -2, 0.5)), anchor);
        for (const view of [lookAt(new V3d(3, 4, 5), new V3d(1, -2, 0.5)), lookAt(new V3d(-20, 3, 8), new V3d(0, 0, 0))]) {
          for (const r of await t.run(view)) {
            for (let i = 0; i < r.want.length; i++) {
              expect(Math.abs(r.have[i]! - r.want[i]!), `${r.name}[${i}] ${r.have[i]} vs ${r.want[i]}`).toBeLessThanOrEqual(2e-4 * (1 + Math.abs(r.want[i]!)));
            }
          }
        }
        t.dispose();
        expect(errors).toEqual([]);
      } finally { device.destroy(); }
    });

    it(`${kind}: 4.7e6 from the origin, the view-space trafos are right to a tenth of a millimetre`, async () => {
      const device = await requestRealDevice();
      try {
        // An ECEF-sized anchor and a camera 110 m from it: View · Anchor cancels
        // two 4.7e6 translations. In f32 that product is off by 0.25–0.5 m.
        const at = new V3d(4250557.25, 857436.5, 4662583.125);
        const anchor = local.mul(Trafo3d.translation(at));
        const view = lookAt(at.add(new V3d(80, -50, 60)), at);
        const t = await both(device, kind, view, anchor);
        for (const r of await t.run(view)) {
          // (ModelTrafo & co hold the world position itself: f32 cannot)
          if (!r.name.startsWith("ModelView")) continue;
          // 1e-4 units = 0.1 mm for the forward trafos (entries up to ~110); the inverses of the
          // pixel kinds have large entries (1 / a small scale), so relative there
          for (let i = 0; i < r.want.length; i++) {
            const size = r.name.endsWith("Inv") ? 1 + Math.abs(r.want[i]!) : 1;
            expect(Math.abs(r.have[i]! - r.want[i]!), `${r.name}[${i}] ${r.have[i]} vs ${r.want[i]}`).toBeLessThanOrEqual(1e-4 * size);
          }
        }
        t.dispose();
      } finally { device.destroy(); }
    });
  }
});
