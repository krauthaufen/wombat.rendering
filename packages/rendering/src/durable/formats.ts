// Texel layout of the texture formats, as copies and writes see them: the
// bytes of one block and the block's size in texels, per aspect.

export interface BlockInfo {
  /** Bytes of one block. */
  readonly bytes: number;
  /** Texels a block covers. */
  readonly width: number;
  readonly height: number;
}

const plain = (bytes: number): BlockInfo => ({ bytes, width: 1, height: 1 });
const block = (bytes: number, width: number, height: number): BlockInfo => ({ bytes, width, height });

const COLOR: Record<string, BlockInfo> = {
  r8unorm: plain(1), r8snorm: plain(1), r8uint: plain(1), r8sint: plain(1),
  r16uint: plain(2), r16sint: plain(2), r16float: plain(2), r16unorm: plain(2), r16snorm: plain(2),
  rg8unorm: plain(2), rg8snorm: plain(2), rg8uint: plain(2), rg8sint: plain(2),
  r32uint: plain(4), r32sint: plain(4), r32float: plain(4),
  rg16uint: plain(4), rg16sint: plain(4), rg16float: plain(4), rg16unorm: plain(4), rg16snorm: plain(4),
  rgba8unorm: plain(4), "rgba8unorm-srgb": plain(4), rgba8snorm: plain(4), rgba8uint: plain(4), rgba8sint: plain(4),
  bgra8unorm: plain(4), "bgra8unorm-srgb": plain(4),
  rgb9e5ufloat: plain(4), rgb10a2uint: plain(4), rgb10a2unorm: plain(4), rg11b10ufloat: plain(4),
  rg32uint: plain(8), rg32sint: plain(8), rg32float: plain(8),
  rgba16uint: plain(8), rgba16sint: plain(8), rgba16float: plain(8), rgba16unorm: plain(8), rgba16snorm: plain(8),
  rgba32uint: plain(16), rgba32sint: plain(16), rgba32float: plain(16),
  "bc1-rgba-unorm": block(8, 4, 4), "bc1-rgba-unorm-srgb": block(8, 4, 4),
  "bc2-rgba-unorm": block(16, 4, 4), "bc2-rgba-unorm-srgb": block(16, 4, 4),
  "bc3-rgba-unorm": block(16, 4, 4), "bc3-rgba-unorm-srgb": block(16, 4, 4),
  "bc4-r-unorm": block(8, 4, 4), "bc4-r-snorm": block(8, 4, 4),
  "bc5-rg-unorm": block(16, 4, 4), "bc5-rg-snorm": block(16, 4, 4),
  "bc6h-rgb-ufloat": block(16, 4, 4), "bc6h-rgb-float": block(16, 4, 4),
  "bc7-rgba-unorm": block(16, 4, 4), "bc7-rgba-unorm-srgb": block(16, 4, 4),
  "etc2-rgb8unorm": block(8, 4, 4), "etc2-rgb8unorm-srgb": block(8, 4, 4),
  "etc2-rgb8a1unorm": block(8, 4, 4), "etc2-rgb8a1unorm-srgb": block(8, 4, 4),
  "etc2-rgba8unorm": block(16, 4, 4), "etc2-rgba8unorm-srgb": block(16, 4, 4),
  "eac-r11unorm": block(8, 4, 4), "eac-r11snorm": block(8, 4, 4),
  "eac-rg11unorm": block(16, 4, 4), "eac-rg11snorm": block(16, 4, 4),
};
for (const [w, h] of [[4, 4], [5, 4], [5, 5], [6, 5], [6, 6], [8, 5], [8, 6], [8, 8], [10, 5], [10, 6], [10, 8], [10, 10], [12, 10], [12, 12]] as const) {
  COLOR[`astc-${w}x${h}-unorm`] = block(16, w, h);
  COLOR[`astc-${w}x${h}-unorm-srgb`] = block(16, w, h);
}

export type Aspect = "all" | "depth-only" | "stencil-only";

/** The aspects a format has, as the keys its contents are stored under. */
export function aspectsOf(format: GPUTextureFormat): readonly Aspect[] {
  switch (format) {
    case "stencil8": return ["stencil-only"];
    case "depth16unorm": case "depth24plus": case "depth32float": return ["depth-only"];
    case "depth24plus-stencil8": case "depth32float-stencil8": return ["depth-only", "stencil-only"];
    default: return ["all"];
  }
}

/** What a destination's `aspect` names in `format` ("all" of a one-aspect format is that aspect). */
export function aspectOf(format: GPUTextureFormat, aspect: GPUTextureAspect | undefined): Aspect {
  const has = aspectsOf(format);
  if (aspect === undefined || aspect === "all") return has[0]!;
  return aspect;
}

/** The block layout of `format`'s aspect in copies; undefined where that aspect cannot be copied at all. */
export function blockInfo(format: GPUTextureFormat, aspect: Aspect): BlockInfo | undefined {
  if (aspect === "stencil-only") return plain(1);
  if (aspect === "depth-only") {
    if (format === "depth16unorm") return plain(2);
    if (format === "depth32float" || format === "depth32float-stencil8") return plain(4);
    return undefined;
  }
  return COLOR[format];
}

/** Whether the aspect can be read back with a copy to a buffer. */
export function canReadBack(format: GPUTextureFormat, aspect: Aspect): boolean {
  if (aspect === "depth-only") return format === "depth16unorm" || format === "depth32float" || format === "depth32float-stencil8";
  return blockInfo(format, aspect) !== undefined;
}

/** Whether the aspect can be written with `writeTexture`. */
export function canWrite(format: GPUTextureFormat, aspect: Aspect): boolean {
  if (aspect === "depth-only") return format === "depth16unorm";
  return blockInfo(format, aspect) !== undefined;
}

/** The size of a mip level: width, height and layers (a 3D texture's depth shrinks, an array's layers stay). */
export function levelSize(width: number, height: number, depthOrLayers: number, dimension: GPUTextureDimension, level: number): [number, number, number] {
  const w = Math.max(1, width >> level);
  const h = dimension === "1d" ? 1 : Math.max(1, height >> level);
  const d = dimension === "3d" ? Math.max(1, depthOrLayers >> level) : depthOrLayers;
  return [w, h, d];
}
