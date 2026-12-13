// Real-WebGPU helpers for browser-mode tests.

import { durableOf, requestDurableDevice, MemoryStore } from "../packages/rendering/src/durable/index.js";
import { requestWebGL2Device } from "../packages/rendering/src/webgl2/index.js";

// VITE_DURABLE=1      every test's device is a durable one (the whole suite through its handles).
// VITE_DURABLE=chaos  as above, and before each readback the device is lost and restored, so what a
//                     test reads is what came back, and what it draws afterwards is drawn with handles
//                     that went through a loss.
const DURABLE = (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_DURABLE;
let losses = 0;

// VITE_BACKEND=webgl2  every test's device is the WebGL2 backend's (the whole suite on WebGL2).
const BACKEND = (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_BACKEND;
export const isWebGL2Run = BACKEND === "webgl2";

// A browser has a limit of WebGL contexts and takes the oldest away past it. A durable device then gets itself
// a new one, which takes the next one away: devices that tests left alive would take turns for ever.
const glDurables: GPUDevice[] = [];
function retireOld(device: GPUDevice): void {
  if (!isWebGL2Run) return;
  glDurables.push(device);
  while (glDurables.length > 6) glDurables.shift()!.destroy();
}

/** Durable options that make the devices underneath WebGL2 ones. */
const GL = isWebGL2Run ? { webgl2: true as const } : {};

export async function requestRealDevice(): Promise<GPUDevice> {
  if (isWebGL2Run && (DURABLE === undefined || DURABLE === "")) return requestWebGL2Device();
  if (!isWebGL2Run && !("gpu" in navigator)) {
    throw new Error("navigator.gpu unavailable — WebGPU not enabled in this browser");
  }
  if (DURABLE === "hard" || DURABLE === "hard-stored") return hardDevice(DURABLE === "hard-stored");
  if (DURABLE !== undefined && DURABLE !== "") {
    // "…-app": nothing the GPU wrote is kept, as in an application; a test that reads such a buffer or target
    // after a loss without drawing a frame first then finds it empty
    const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: !DURABLE.endsWith("-app"), ...GL });
    retireOld(device);
    if (DURABLE === "chaos-log") device.addEventListener("uncapturederror", (event) => console.log("GPUERR", (event as GPUUncapturedErrorEvent).error.message.slice(0, 600)));
    return device;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no GPUAdapter available");
  return adapter.requestDevice();
}

// VITE_DURABLE=hard         the device is lost in the middle of every frame: when an encoder begins its first
//                           pass. Nothing the GPU wrote is ever read back, so all of it comes from doing the
//                           log again.
// VITE_DURABLE=hard-stored  the same, with a checkpoint after every submit.
async function hardDevice(stored: boolean): Promise<GPUDevice> {
  const device = await requestDurableDevice({ store: new MemoryStore(), keepAll: true, checkpoints: stored, ...GL });
  retireOld(device);
  const durable = durableOf(device)!;
  device.addEventListener("uncapturederror", (event) => console.log("GPUERR", (event as GPUUncapturedErrorEvent).error.message.slice(0, 600)));
  const create = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor): GPUCommandEncoder => {
    const encoder = create(descriptor);
    let passes = 0;
    for (const name of ["beginRenderPass", "beginComputePass"] as const) {
      const begin = (encoder[name] as (d?: unknown) => unknown).bind(encoder);
      (encoder as unknown as Record<string, unknown>)[name] = (d?: unknown) => {
        if (passes++ === 0 && durable.live) durable.simulateLoss(true);
        return begin(d);
      };
    }
    return encoder;
  };
  return device;
}

/** In chaos mode: store what the GPU wrote, lose the device, wait for the next one. */
export async function chaos(device: GPUDevice): Promise<void> {
  if (DURABLE === undefined || !DURABLE.startsWith("chaos")) return;
  const durable = durableOf(device);
  if (durable === undefined) return;
  await durable.settle();
  const immediate = losses++ % 2 === 0;
  durable.simulateLoss(immediate);
  if (!immediate) await new Promise<void>((resolve) => { const off = durable.onLost(() => { off(); resolve(); }); });
  await durable.whenLive();
}

/**
 * Read every byte of a 2D texture back to the CPU. The texture must
 * have been created with `COPY_SRC` usage. Returns one `Uint8Array`
 * with rows tightly packed (no `bytesPerRow` padding).
 */
export async function readTexturePixels(
  device: GPUDevice,
  texture: GPUTexture,
  bytesPerPixel = 4,
): Promise<Uint8Array> {
  await chaos(device);
  const w = texture.width;
  const h = texture.height;
  const bytesPerRowAligned = Math.ceil((w * bytesPerPixel) / 256) * 256;
  const stagingSize = bytesPerRowAligned * h;
  const staging = device.createBuffer({
    size: stagingSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer(
    { texture },
    { buffer: staging, bytesPerRow: bytesPerRowAligned, rowsPerImage: h },
    { width: w, height: h, depthOrArrayLayers: 1 },
  );
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  // Strip row padding.
  const out = new Uint8Array(w * h * bytesPerPixel);
  for (let y = 0; y < h; y++) {
    out.set(
      padded.subarray(y * bytesPerRowAligned, y * bytesPerRowAligned + w * bytesPerPixel),
      y * w * bytesPerPixel,
    );
  }
  return out;
}
