// Texture formats of the WebGL2 device: what a GPUTextureFormat is in GL.

const GL = {
  RED: 0x1903, RG: 0x8227, RGBA: 0x1908, RGB: 0x1907,
  RED_INTEGER: 0x8d94, RG_INTEGER: 0x8228, RGBA_INTEGER: 0x8d99,
  DEPTH_COMPONENT: 0x1902, DEPTH_STENCIL: 0x84f9,
  UNSIGNED_BYTE: 0x1401, BYTE: 0x1400, UNSIGNED_SHORT: 0x1403, SHORT: 0x1402,
  UNSIGNED_INT: 0x1405, INT: 0x1404, FLOAT: 0x1406, HALF_FLOAT: 0x140b,
  UNSIGNED_INT_24_8: 0x84fa, FLOAT_32_UNSIGNED_INT_24_8_REV: 0x8dad,
  UNSIGNED_INT_2_10_10_10_REV: 0x8368, UNSIGNED_INT_10F_11F_11F_REV: 0x8c3b,
  R8: 0x8229, RG8: 0x822b, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43,
  R8UI: 0x8232, RG8UI: 0x8238, RGBA8UI: 0x8d7c, R8I: 0x8231, RGBA8I: 0x8d8e,
  R8_SNORM: 0x8f94, RG8_SNORM: 0x8f95, RGBA8_SNORM: 0x8f97,
  R16UI: 0x8234, RG16UI: 0x823a, RGBA16UI: 0x8d76, R16I: 0x8233, RG16I: 0x8239, RGBA16I: 0x8d88,
  R16F: 0x822d, RG16F: 0x822f, RGBA16F: 0x881a,
  R32F: 0x822e, RG32F: 0x8230, RGBA32F: 0x8814,
  R32UI: 0x8236, RG32UI: 0x823c, RGBA32UI: 0x8d70,
  R32I: 0x8235, RG32I: 0x823b, RGBA32I: 0x8d82,
  RGB10_A2: 0x8059, R11F_G11F_B10F: 0x8c3a,
  DEPTH_COMPONENT16: 0x81a5, DEPTH_COMPONENT24: 0x81a6, DEPTH_COMPONENT32F: 0x8cac,
  DEPTH24_STENCIL8: 0x88f0, DEPTH32F_STENCIL8: 0x8cad,
} as const;

/** What the fragment shader's output has to be for a color format. */
export type FormatKind = "float" | "uint" | "sint" | "depth" | "depth-stencil";

export interface GLFormat {
  readonly internal: number;
  readonly format: number;
  readonly type: number;
  readonly kind: FormatKind;
  /** Bytes of one texel as writeTexture and the copies give and take it. */
  readonly bytes: number;
  readonly channels: number;
  /** The typed array texSubImage2D and readPixels take for `type`. */
  readonly array: "u8" | "i8" | "u16" | "i16" | "u32" | "i32" | "f32";
}

const f = (internal: number, format: number, type: number, kind: FormatKind, bytes: number, channels: number, array: GLFormat["array"]): GLFormat =>
  ({ internal, format, type, kind, bytes, channels, array });

const TABLE: Record<string, GLFormat> = {
  "r8unorm":      f(GL.R8, GL.RED, GL.UNSIGNED_BYTE, "float", 1, 1, "u8"),
  "r8snorm":      f(GL.R8_SNORM, GL.RED, GL.BYTE, "float", 1, 1, "i8"),
  "r8uint":       f(GL.R8UI, GL.RED_INTEGER, GL.UNSIGNED_BYTE, "uint", 1, 1, "u8"),
  "r8sint":       f(GL.R8I, GL.RED_INTEGER, GL.BYTE, "sint", 1, 1, "i8"),
  "rg8unorm":     f(GL.RG8, GL.RG, GL.UNSIGNED_BYTE, "float", 2, 2, "u8"),
  "rg8snorm":     f(GL.RG8_SNORM, GL.RG, GL.BYTE, "float", 2, 2, "i8"),
  "rg8uint":      f(GL.RG8UI, GL.RG_INTEGER, GL.UNSIGNED_BYTE, "uint", 2, 2, "u8"),
  "rgba8unorm":   f(GL.RGBA8, GL.RGBA, GL.UNSIGNED_BYTE, "float", 4, 4, "u8"),
  "rgba8unorm-srgb": f(GL.SRGB8_ALPHA8, GL.RGBA, GL.UNSIGNED_BYTE, "float", 4, 4, "u8"),
  "rgba8snorm":   f(GL.RGBA8_SNORM, GL.RGBA, GL.BYTE, "float", 4, 4, "i8"),
  "rgba8uint":    f(GL.RGBA8UI, GL.RGBA_INTEGER, GL.UNSIGNED_BYTE, "uint", 4, 4, "u8"),
  "rgba8sint":    f(GL.RGBA8I, GL.RGBA_INTEGER, GL.BYTE, "sint", 4, 4, "i8"),
  // WebGL2 has no BGRA storage: a "bgra" texture is stored RGBA. Its bytes come and go in RGBA order.
  "bgra8unorm":   f(GL.RGBA8, GL.RGBA, GL.UNSIGNED_BYTE, "float", 4, 4, "u8"),
  "bgra8unorm-srgb": f(GL.SRGB8_ALPHA8, GL.RGBA, GL.UNSIGNED_BYTE, "float", 4, 4, "u8"),
  "r16uint":      f(GL.R16UI, GL.RED_INTEGER, GL.UNSIGNED_SHORT, "uint", 2, 1, "u16"),
  "r16sint":      f(GL.R16I, GL.RED_INTEGER, GL.SHORT, "sint", 2, 1, "i16"),
  "r16float":     f(GL.R16F, GL.RED, GL.HALF_FLOAT, "float", 2, 1, "u16"),
  "rg16uint":     f(GL.RG16UI, GL.RG_INTEGER, GL.UNSIGNED_SHORT, "uint", 4, 2, "u16"),
  "rg16sint":     f(GL.RG16I, GL.RG_INTEGER, GL.SHORT, "sint", 4, 2, "i16"),
  "rg16float":    f(GL.RG16F, GL.RG, GL.HALF_FLOAT, "float", 4, 2, "u16"),
  "rgba16uint":   f(GL.RGBA16UI, GL.RGBA_INTEGER, GL.UNSIGNED_SHORT, "uint", 8, 4, "u16"),
  "rgba16sint":   f(GL.RGBA16I, GL.RGBA_INTEGER, GL.SHORT, "sint", 8, 4, "i16"),
  "rgba16float":  f(GL.RGBA16F, GL.RGBA, GL.HALF_FLOAT, "float", 8, 4, "u16"),
  "r32uint":      f(GL.R32UI, GL.RED_INTEGER, GL.UNSIGNED_INT, "uint", 4, 1, "u32"),
  "r32sint":      f(GL.R32I, GL.RED_INTEGER, GL.INT, "sint", 4, 1, "i32"),
  "r32float":     f(GL.R32F, GL.RED, GL.FLOAT, "float", 4, 1, "f32"),
  "rg32uint":     f(GL.RG32UI, GL.RG_INTEGER, GL.UNSIGNED_INT, "uint", 8, 2, "u32"),
  "rg32sint":     f(GL.RG32I, GL.RG_INTEGER, GL.INT, "sint", 8, 2, "i32"),
  "rg32float":    f(GL.RG32F, GL.RG, GL.FLOAT, "float", 8, 2, "f32"),
  "rgba32uint":   f(GL.RGBA32UI, GL.RGBA_INTEGER, GL.UNSIGNED_INT, "uint", 16, 4, "u32"),
  "rgba32sint":   f(GL.RGBA32I, GL.RGBA_INTEGER, GL.INT, "sint", 16, 4, "i32"),
  "rgba32float":  f(GL.RGBA32F, GL.RGBA, GL.FLOAT, "float", 16, 4, "f32"),
  "rgb10a2unorm": f(GL.RGB10_A2, GL.RGBA, GL.UNSIGNED_INT_2_10_10_10_REV, "float", 4, 4, "u32"),
  "rg11b10ufloat": f(GL.R11F_G11F_B10F, GL.RGB, GL.UNSIGNED_INT_10F_11F_11F_REV, "float", 4, 3, "u32"),
  "depth16unorm": f(GL.DEPTH_COMPONENT16, GL.DEPTH_COMPONENT, GL.UNSIGNED_SHORT, "depth", 2, 1, "u16"),
  "depth24plus":  f(GL.DEPTH_COMPONENT24, GL.DEPTH_COMPONENT, GL.UNSIGNED_INT, "depth", 4, 1, "u32"),
  "depth32float": f(GL.DEPTH_COMPONENT32F, GL.DEPTH_COMPONENT, GL.FLOAT, "depth", 4, 1, "f32"),
  "depth24plus-stencil8": f(GL.DEPTH24_STENCIL8, GL.DEPTH_STENCIL, GL.UNSIGNED_INT_24_8, "depth-stencil", 4, 2, "u32"),
  "depth32float-stencil8": f(GL.DEPTH32F_STENCIL8, GL.DEPTH_STENCIL, GL.FLOAT_32_UNSIGNED_INT_24_8_REV, "depth-stencil", 8, 2, "u32"),
};

export function glFormat(format: string): GLFormat {
  const g = TABLE[format];
  if (g === undefined) throw new Error(`webgl2: texture format "${format}" is not supported`);
  return g;
}

export function isDepthFormat(format: string): boolean {
  const k = TABLE[format]?.kind;
  return k === "depth" || k === "depth-stencil";
}

export function hasStencil(format: string): boolean {
  return TABLE[format]?.kind === "depth-stencil";
}

export function typedArrayOf(kind: GLFormat["array"], buffer: ArrayBufferLike, byteOffset: number, byteLength: number): ArrayBufferView {
  const aligned = (n: number): boolean => byteOffset % n === 0 && byteLength % n === 0;
  const copy = (): ArrayBuffer => (buffer as ArrayBuffer).slice(byteOffset, byteOffset + byteLength);
  switch (kind) {
    case "u8":  return new Uint8Array(buffer, byteOffset, byteLength);
    case "i8":  return new Int8Array(buffer, byteOffset, byteLength);
    case "u16": return aligned(2) ? new Uint16Array(buffer, byteOffset, byteLength / 2) : new Uint16Array(copy());
    case "i16": return aligned(2) ? new Int16Array(buffer, byteOffset, byteLength / 2) : new Int16Array(copy());
    case "u32": return aligned(4) ? new Uint32Array(buffer, byteOffset, byteLength / 4) : new Uint32Array(copy());
    case "i32": return aligned(4) ? new Int32Array(buffer, byteOffset, byteLength / 4) : new Int32Array(copy());
    case "f32": return aligned(4) ? new Float32Array(buffer, byteOffset, byteLength / 4) : new Float32Array(copy());
  }
}

/** GPUVertexFormat → how vertexAttrib(I)Pointer takes it. */
export interface GLVertexFormat { readonly size: number; readonly type: number; readonly normalized: boolean; readonly integer: boolean }

export function glVertexFormat(format: string): GLVertexFormat {
  const m = /^(float32|float16|uint32|sint32|uint16|sint16|uint8|sint8|unorm16|snorm16|unorm8|snorm8)(?:x([234]))?(-bgra)?$/.exec(format);
  if (m === null) {
    if (format === "unorm10-10-10-2") return { size: 4, type: GL.UNSIGNED_INT_2_10_10_10_REV, normalized: true, integer: false };
    throw new Error(`webgl2: vertex format "${format}" is not supported`);
  }
  const size = m[2] !== undefined ? Number(m[2]) : 1;
  switch (m[1]) {
    case "float32": return { size, type: GL.FLOAT, normalized: false, integer: false };
    case "float16": return { size, type: GL.HALF_FLOAT, normalized: false, integer: false };
    case "uint32":  return { size, type: GL.UNSIGNED_INT, normalized: false, integer: true };
    case "sint32":  return { size, type: GL.INT, normalized: false, integer: true };
    case "uint16":  return { size, type: GL.UNSIGNED_SHORT, normalized: false, integer: true };
    case "sint16":  return { size, type: GL.SHORT, normalized: false, integer: true };
    case "uint8":   return { size, type: GL.UNSIGNED_BYTE, normalized: false, integer: true };
    case "sint8":   return { size, type: GL.BYTE, normalized: false, integer: true };
    case "unorm16": return { size, type: GL.UNSIGNED_SHORT, normalized: true, integer: false };
    case "snorm16": return { size, type: GL.SHORT, normalized: true, integer: false };
    case "unorm8":  return { size, type: GL.UNSIGNED_BYTE, normalized: true, integer: false };
    default:        return { size, type: GL.BYTE, normalized: true, integer: false };
  }
}
