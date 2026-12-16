// Command — the per-frame primitive consumed by `runtime.compile`.
// Five kinds:
//   Render: encode a RenderTree into an FBO.
//   Passes: Render commands of which all but one are found while drawing.
//   Clear:  clear individual named attachments of an FBO.
//   Copy:   buffer↔buffer / texture↔texture transfers.
//   Custom: escape hatch — receives the raw GPUCommandEncoder.
//
// Compute and Upload are NOT commands; they live inside
// AdaptiveResource update logic and run implicitly when a Render
// command needs a dirty resource.

import type { ClearValues } from "./clear.js";
import type { RenderTree } from "./renderTree.js";

export interface BufferCopyRange {
  readonly srcOffset: number;
  readonly dstOffset: number;
  readonly size: number;
}

export interface BufferCopy {
  readonly kind: "buffer";
  readonly src: GPUBuffer;
  readonly dst: GPUBuffer;
  readonly range?: BufferCopyRange;
}

export interface TextureCopy {
  readonly kind: "texture";
  readonly src: GPUImageCopyTexture;
  readonly dst: GPUImageCopyTexture;
  readonly size: GPUExtent3DStrict;
}

export type CopySpec = BufferCopy | TextureCopy;

/**
 * `Render` and `Clear` no longer carry their own framebuffer — the
 * task is created against a fixed `FramebufferSignature`, and the
 * concrete `IFramebuffer` is supplied at `run`/`encode` time. All
 * Render/Clear commands in a task share that framebuffer; multi-
 * framebuffer scenes compose multiple tasks at the call site.
 *
 * `Copy` and `Custom` are framebuffer-agnostic and unchanged.
 */
/** One pass: a RenderTree encoded into the framebuffer. */
export interface RenderCommand {
  readonly kind: "Render"; readonly tree: RenderTree;
  /** Draws into the framebuffer's `linear` variant (sRGB views: linear
   *  colour out, blended in linear light), where it has one. */
  readonly linear?: boolean;
}

/**
 * Passes drawn one after another, of which only the base is known ahead:
 * evaluating the base (its scene's update) is what finds the others. The
 * task updates the base, THEN asks `passes` for all of them in draw order
 * (the base among them) and draws those. So a pass first met in a frame is
 * drawn in that frame; which passes exist is no adaptive value of its own,
 * it follows from the base's evaluation.
 */
export interface PassesCommand {
  readonly kind: "Passes";
  readonly base: RenderCommand;
  readonly passes: () => readonly RenderCommand[];
}

export type Command =
  | RenderCommand
  | PassesCommand
  | { readonly kind: "Clear"; readonly values: ClearValues }
  | { readonly kind: "Copy"; readonly copy: CopySpec }
  | { readonly kind: "Custom"; readonly encode: (cmd: GPUCommandEncoder) => void };
