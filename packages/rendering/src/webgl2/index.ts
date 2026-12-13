// The WebGL2 backend: a device with the GPUDevice interface over a WebGL2
// context. Hand it to `new Runtime({ device })` and `attachCanvas(device,
// canvas)` exactly as a WebGPU device.

import { GLDevice, type WebGL2DeviceOptions } from "./device.js";

export { GLDevice, GLBuffer, GLTexture, GLTextureView, GLSampler, GLCanvasContext, type WebGL2DeviceOptions } from "./device.js";
export { pragmaLines, parsePragmas, type ShaderPragmas, type UboPragma, type TexPragma, type StoragePragma, type GLStage } from "./shader.js";

export { installWebGPUConstants } from "../core/backend.js";
import { installWebGPUConstants } from "../core/backend.js";

/** A device that renders with WebGL2. */
export function requestWebGL2Device(options: WebGL2DeviceOptions = {}): GPUDevice {
  installWebGPUConstants();
  return new GLDevice(options) as unknown as GPUDevice;
}

/** Whether `device` is the WebGL2 backend's. */
export function isWebGL2Device(device: unknown): device is GLDevice {
  return (device as { __wombatBackend?: string } | null)?.__wombatBackend === "webgl2";
}

/** The WebGL2 device behind `device`, or undefined for a WebGPU device. */
export function webgl2Of(device: unknown): GLDevice | undefined {
  return isWebGL2Device(device) ? device : undefined;
}

/**
 * A device for this browser: WebGPU where there is one, else WebGL2.
 * `prefer: "webgl2"` takes WebGL2 even where WebGPU exists.
 */
export async function requestDevice(options: WebGL2DeviceOptions & { prefer?: "webgpu" | "webgl2"; adapter?: GPURequestAdapterOptions; descriptor?: GPUDeviceDescriptor } = {}): Promise<GPUDevice> {
  if (options.prefer !== "webgl2" && typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter(options.adapter);
      if (adapter !== null) return await adapter.requestDevice(options.descriptor);
    } catch { /* fall through to WebGL2 */ }
  }
  return requestWebGL2Device(options);
}
