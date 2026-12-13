// Which backend a device is. A WebGL2 device (see ../webgl2) carries a
// marker; everything else is WebGPU. Kept free of imports so any layer
// can ask.

export type Backend = "webgpu" | "webgl2";

export function backendOf(device: unknown): Backend {
  return (device as { __wombatBackend?: string } | null)?.__wombatBackend === "webgl2" ? "webgl2" : "webgpu";
}

/** Whether `device` is the WebGL2 backend's device. */
export function isGL(device: unknown): boolean {
  return backendOf(device) === "webgl2";
}

/** The wombat.shader target a device's shaders are compiled for. */
export function shaderTargetOf(device: unknown): "wgsl" | "glsl" {
  return isGL(device) ? "glsl" : "wgsl";
}

/** Texels per row of a storage buffer's texture on a WebGL2 device (log2). */
export function storageWidthLog2Of(device: unknown): number {
  return (device as { storageWidthLog2?: number }).storageWidthLog2 ?? 12;
}

/**
 * Descriptor members for a buffer that is bound as the heap's arena (the
 * main heap of the derived-uniform kernels, the megacall's data views):
 * `device.createBuffer({ size, usage, ...ARENA_BUFFER })`. On WebGL2 a
 * storage buffer is a texture, and the arena's has four words a texel
 * (it is read as vec4); on WebGPU this says nothing.
 */
export const ARENA_BUFFER: { readonly glTexel: "rgba" } = { glTexel: "rgba" };
