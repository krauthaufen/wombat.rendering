// attachCanvas — bind a `GPUDevice` to an `HTMLCanvasElement` /
// `OffscreenCanvas` and expose the swap-chain as an
// `aval<IFramebuffer>` so render tasks just plug it into a
// `Render` command's `output`.
//
// Each call to `framebuffer.getValue(token)` returns a fresh
// `IFramebuffer` whose color view is the current swap-chain
// texture (`context.getCurrentTexture().createView()`). Inside
// the render loop we mark the framebuffer aval outdated once per
// rAF tick so the runtime samples the new texture.
//
// The size aval is fed by a `ResizeObserver`; on size change we
// re-`configure()` the canvas context and bump a cval that the
// framebuffer aval depends on.
//
// MSAA: when `sampleCount > 1`, we allocate a hidden multisample
// color (and depth) texture sized to the canvas; the swap-chain
// texture becomes the resolve target. The render-pass descriptor
// builder in `@aardworx/wombat.rendering-commands` already wires
// `resolveTarget` based on the framebuffer's `resolveColors`.

import {
  type IFramebuffer,
  type FramebufferSignature,
} from "../core/index.js";
import { isGL } from "../core/backend.js";
import {
  HashMap,
  cval,
  transact,
  type aval,
  type ChangeableValue,
} from "@aardworx/wombat.adaptive";

export interface AttachCanvasOptions {
  /** Texture format for the swap-chain. Default: device's preferred format. */
  readonly format?: GPUTextureFormat;
  /** Optional depth/stencil format. When set, an off-screen depth texture is co-allocated. */
  readonly depthFormat?: GPUTextureFormat;
  /** Pre-multiplied / opaque alpha mode. Default `"premultiplied"`. */
  readonly alphaMode?: GPUCanvasAlphaMode;
  /** Logical → physical pixel scaling. Default: `window.devicePixelRatio`. */
  readonly devicePixelRatio?: number;
  /** Color attachment name in the resulting `FramebufferSignature`. Default `"color"`. */
  readonly colorAttachmentName?: string;
  /**
   * MSAA sample count. Default 1. With `> 1`, a hidden multisample
   * color texture (and depth, if `depthFormat` is set) is allocated
   * sized to the canvas; the swap-chain texture becomes the resolve
   * target. Common values: 1 (off), 4 (fast MSAA).
   */
  readonly sampleCount?: number;
}

export interface CanvasAttachment {
  /** Reactive framebuffer; bump per frame via `markFrame()`. */
  readonly framebuffer: aval<IFramebuffer>;
  /** Reactive `{ width, height }` driven by ResizeObserver. */
  readonly size: aval<{ readonly width: number; readonly height: number }>;
  /** The signature derived from the chosen formats. */
  readonly signature: FramebufferSignature;
  /** The device it renders with (frame errors are reported against it). */
  readonly device?: GPUDevice;
  /** Mark a new frame: invalidates the framebuffer aval so its next read produces a fresh swap-chain texture. */
  markFrame(): void;
  /** Disconnect the resize observer + clear the canvas context. Idempotent. */
  dispose(): void;
}

export function attachCanvas(
  device: GPUDevice,
  canvas: HTMLCanvasElement | OffscreenCanvas,
  opts: AttachCanvasOptions = {},
): CanvasAttachment {
  // A WebGL2 device presents through a context of its own (see ../webgl2).
  const gl = isGL(device);
  const ctx = gl
    ? (device as unknown as { canvasContext(c: HTMLCanvasElement | OffscreenCanvas): GPUCanvasContext }).canvasContext(canvas)
    : canvas.getContext("webgpu") as GPUCanvasContext | null;
  if (ctx === null) throw new Error("attachCanvas: getContext('webgpu') returned null");
  const colorName = opts.colorAttachmentName ?? "color";
  const format = opts.format ?? (gl ? "rgba8unorm" : navigator.gpu.getPreferredCanvasFormat());
  // WebGL2 cannot view a texture in another format: there the canvas has no sRGB views, and its framebuffer no
  // `linear` twin.
  const srgbViewOf = (f: GPUTextureFormat): GPUTextureFormat | undefined => gl ? undefined : srgbOf(f);
  const alphaMode = opts.alphaMode ?? "premultiplied";
  const sampleCount = opts.sampleCount ?? 1;

  const dpr = opts.devicePixelRatio ?? (typeof window !== "undefined" ? window.devicePixelRatio : 1);
  // At the window's own ratio the browser's device-pixel box is the canvas's size exactly: its CSS box is often a
  // fraction (837 + 21/64 CSS pixels for 1256 device pixels at 1.5), and that times the ratio, floored, was a pixel short,
  // the backing then stretched into the box and the whole frame resampled. At another ratio (one capped below the
  // window's) the CSS box times it, rounded.
  const ownRatio = opts.devicePixelRatio === undefined || (typeof window !== "undefined" && opts.devicePixelRatio === window.devicePixelRatio);
  // initial size from the canvas's CSS size (or its native dimensions for OffscreenCanvas).
  const initial = currentSize(canvas, dpr);
  const sizeC: ChangeableValue<{ width: number; height: number }> = cval({ width: initial.width, height: initial.height });
  const frameC: ChangeableValue<number> = cval(0);

  // Apply the initial configure. We re-configure on every size change.
  configure(ctx, device, format, alphaMode, srgbViewOf(format));
  applySize(canvas, initial.width, initial.height);

  // Hidden multisample color texture, present only when sampleCount > 1.
  let msaaColor: GPUTexture | undefined;
  const ensureMsaaColor = (w: number, h: number): GPUTexture | undefined => {
    if (sampleCount <= 1) return undefined;
    if (msaaColor !== undefined) msaaColor.destroy();
    msaaColor = device.createTexture({
      size: { width: w, height: h, depthOrArrayLayers: 1 },
      format,
      sampleCount,
      viewFormats: srgbViewOf(format) !== undefined ? [srgbViewOf(format)!] : [],
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
      label: "canvas.color.msaa",
    });
    return msaaColor;
  };
  ensureMsaaColor(initial.width, initial.height);

  // Optional shared depth texture re-allocated on size change.
  let depthTexture: GPUTexture | undefined;
  const ensureDepth = (w: number, h: number): GPUTexture | undefined => {
    if (opts.depthFormat === undefined) return undefined;
    if (depthTexture !== undefined) depthTexture.destroy();
    depthTexture = device.createTexture({
      size: { width: w, height: h, depthOrArrayLayers: 1 },
      format: opts.depthFormat,
      sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
      label: "canvas.depth",
    });
    return depthTexture;
  };
  ensureDepth(initial.width, initial.height);

  // ResizeObserver — only meaningful for HTMLCanvasElement. We defer
  // the actual resize work (canvas.width/height write, GPU texture
  // realloc, sizeC mutation) to the next animation frame so the RO
  // callback itself stays cheap and side-effect-free during layout.
  // Without this, Safari emits "ResizeObserver loop completed with
  // undelivered notifications" and silently drops the second-pass
  // notification — leaving the canvas at its initial (often pre-
  // layout 1×1) backing size, hence a blank render. Coalesce
  // multiple RO fires within a single frame so we only resize once
  // per rAF.
  let observer: ResizeObserver | undefined;
  let pending: { w: number; h: number } | undefined;
  let rafScheduled = false;
  const scheduleResize = (w: number, h: number): void => {
    pending = { w, h };
    if (rafScheduled) return;
    rafScheduled = true;
    const flush = (): void => {
      rafScheduled = false;
      if (pending === undefined) return;
      const { w: pw, h: ph } = pending;
      pending = undefined;
      if (pw === sizeC.value.width && ph === sizeC.value.height) return;
      applySize(canvas, pw, ph);
      ensureMsaaColor(pw, ph);
      ensureDepth(pw, ph);
      transact(() => { sizeC.value = { width: pw, height: ph }; });
    };
    if (typeof requestAnimationFrame !== "undefined") requestAnimationFrame(flush);
    else queueMicrotask(flush);
  };
  if (typeof ResizeObserver !== "undefined" && canvas instanceof (globalThis as unknown as { HTMLCanvasElement: typeof HTMLCanvasElement }).HTMLCanvasElement) {
    observer = new ResizeObserver((entries) => {
      for (const e of entries) {
        const device = ownRatio ? e.devicePixelContentBoxSize?.[0] : undefined;
        const cssWidth = e.contentBoxSize?.[0]?.inlineSize ?? canvas.clientWidth;
        const cssHeight = e.contentBoxSize?.[0]?.blockSize ?? canvas.clientHeight;
        const w = Math.max(1, device?.inlineSize ?? Math.round(cssWidth * dpr));
        const h = Math.max(1, device?.blockSize ?? Math.round(cssHeight * dpr));
        scheduleResize(w, h);
      }
    });
    // The device-pixel box can change while the CSS box stays (the canvas moved by a fraction of a pixel), so that is the
    // box observed at the window's own ratio; a browser without it (Safari) refuses the option.
    if (ownRatio) {
      try { observer.observe(canvas, { box: "device-pixel-content-box" }); }
      catch { observer.observe(canvas); }
    } else observer.observe(canvas);
  }

  const signature: FramebufferSignature = {
    colors: HashMap.empty<string, GPUTextureFormat>().add(colorName, format),
    colorNames: [colorName],
    sampleCount,
    ...(opts.depthFormat !== undefined
      ? { depthStencil: depthAttachmentSig(opts.depthFormat) }
      : {}),
  };

  // The framebuffer aval depends on (size, frame). Reading it pulls
  // a fresh swap-chain texture; the frameC bump after each markFrame()
  // is what re-fires the chain on the same size.
  const framebuffer: aval<IFramebuffer> = sizeC.bind((sz) =>
    frameC.map(() => makeFramebuffer(ctx, signature, sz, msaaColor, depthTexture, colorName, srgbViewOf(signature.colors.tryFind(colorName)!))),
  );

  return {
    framebuffer,
    size: sizeC,
    signature,
    device,
    markFrame() {
      transact(() => { frameC.value = frameC.value + 1; });
    },
    dispose() {
      if (observer !== undefined) observer.disconnect();
      if (msaaColor !== undefined) { msaaColor.destroy(); msaaColor = undefined; }
      if (depthTexture !== undefined) { depthTexture.destroy(); depthTexture = undefined; }
      try { ctx.unconfigure(); } catch { /* already gone */ }
    },
  };
}

function configure(
  ctx: GPUCanvasContext,
  device: GPUDevice,
  format: GPUTextureFormat,
  alphaMode: GPUCanvasAlphaMode,
  srgb: GPUTextureFormat | undefined,
): void {
  ctx.configure({
    device, format, alphaMode,
    viewFormats: srgb !== undefined ? [srgb] : [],
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
}

function currentSize(canvas: HTMLCanvasElement | OffscreenCanvas, dpr: number): { width: number; height: number } {
  if ((canvas as HTMLCanvasElement).clientWidth !== undefined) {
    const c = canvas as HTMLCanvasElement;
    return {
      width: Math.max(1, Math.round((c.clientWidth || c.width) * dpr)),
      height: Math.max(1, Math.round((c.clientHeight || c.height) * dpr)),
    };
  }
  const c = canvas as OffscreenCanvas;
  return { width: c.width, height: c.height };
}

function applySize(canvas: HTMLCanvasElement | OffscreenCanvas, w: number, h: number): void {
  if ((canvas as HTMLCanvasElement).clientWidth !== undefined) {
    const c = canvas as HTMLCanvasElement;
    c.width = w;
    c.height = h;
  } else {
    const c = canvas as OffscreenCanvas;
    c.width = w;
    c.height = h;
  }
}

function makeFramebuffer(
  ctx: GPUCanvasContext,
  signature: FramebufferSignature,
  size: { width: number; height: number },
  msaaColor: GPUTexture | undefined,
  depthTexture: GPUTexture | undefined,
  colorName: string,
  srgb: GPUTextureFormat | undefined,
): IFramebuffer {
  const swap = ctx.getCurrentTexture();
  const swapView = swap.createView();
  const msaa = signature.sampleCount > 1;
  // Pass attachment view: the multisample texture when MSAA is on,
  // otherwise the swap-chain texture directly.
  const passView = msaa
    ? (msaaColor ?? swap).createView()
    : swapView;
  const colors = HashMap.empty<string, GPUTextureView>().add(colorName, passView);
  const resolveColors = msaa
    ? HashMap.empty<string, GPUTextureView>().add(colorName, swapView)
    : undefined;
  // `colorTextures` exposes the *sampleable* texture (always the
  // swap-chain — multisample textures are not sampleable in the
  // normal sense).
  const colorTextures = HashMap.empty<string, GPUTexture>().add(colorName, swap);
  const depth = depthTexture !== undefined
    ? { depthStencil: depthTexture.createView(), depthStencilTexture: depthTexture }
    : {};
  // The same textures through their sRGB views: for commands that blend in linear light.
  let linear: IFramebuffer | undefined;
  if (srgb !== undefined) {
    const swapLinear = swap.createView({ format: srgb });
    const passLinear = msaa ? (msaaColor ?? swap).createView({ format: srgb }) : swapLinear;
    linear = {
      signature: { ...signature, colors: signature.colors.add(colorName, srgb) },
      colors: HashMap.empty<string, GPUTextureView>().add(colorName, passLinear),
      colorTextures,
      ...(msaa ? { resolveColors: HashMap.empty<string, GPUTextureView>().add(colorName, swapLinear) } : {}),
      width: size.width,
      height: size.height,
      ...depth,
    };
  }
  const fb: IFramebuffer = {
    signature,
    colors,
    colorTextures,
    ...(resolveColors !== undefined ? { resolveColors } : {}),
    ...(linear !== undefined ? { linear } : {}),
    width: size.width,
    height: size.height,
    ...depth,
  };
  return fb;
}

/** The sRGB format with a format's layout, for a view that encodes on write. */
export function srgbOf(format: GPUTextureFormat): GPUTextureFormat | undefined {
  return format === "bgra8unorm" ? "bgra8unorm-srgb" : format === "rgba8unorm" ? "rgba8unorm-srgb" : undefined;
}

function depthAttachmentSig(format: GPUTextureFormat) {
  const hasDepth = /^depth/.test(format) || format === "depth24plus-stencil8" || format === "depth32float-stencil8";
  const hasStencil = /stencil/.test(format);
  return { format, hasDepth, hasStencil };
}
