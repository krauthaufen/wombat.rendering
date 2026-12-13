// WebGL2 has no compute shaders. What the heap's compute kernels do is
// done there by FRAGMENT shaders that render into a storage buffer: a
// storage buffer is an unsigned-integer texture on that device
// (../../webgl2/device.ts), one fragment is one of its elements, and a
// full-target triangle scissored to the rows that hold the first `count`
// elements runs the kernel over them. Nothing moves to the CPU.
//
// A kernel reads other storage buffers with the loaders of
// storageLowering.ts, and never the buffer it writes.

import { storageLoadersGlsl } from "./storageLowering.js";
import { storageWidthLog2Of } from "../../core/backend.js";

const KERNEL_VS = `#version 300 es
precision highp float;
void main() {
    gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0);
}
//#wgl stage vertex
`;

export interface GLKernelBinding {
  readonly binding: number;
  /** The GLSL name: a `usampler2D` for a storage buffer, the block name for a uniform buffer. */
  readonly name: string;
  readonly kind: "storage" | "uniform";
}

export interface GLKernel {
  /**
   * Run the kernel over elements `[0, count)` of `output`. `inputs`: the
   * buffer of every binding the kernel declared.
   */
  run(enc: GPUCommandEncoder, output: GPUBuffer, count: number, inputs: ReadonlyMap<number, GPUBuffer>): void;
}

/**
 * A kernel from the body of its fragment shader. The body defines
 * `uvec4 kernel(uint i)`: the value of element `i` of the output (`.r` for
 * a buffer of one u32 a texel). Declarations of its bindings (samplers,
 * uniform blocks) are part of the body.
 */
export function createGLKernel(
  device: GPUDevice, label: string, bindings: readonly GLKernelBinding[], body: string,
  texel: "r" | "rgba" = "r",
): GLKernel {
  const shift = storageWidthLog2Of(device);
  const mask = ((1 << shift) - 1) >>> 0;
  const width = 1 << shift;
  const fs = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
${storageLoadersGlsl(`${shift}u`, `${mask}u`)}
${body}
layout(location = 0) out uvec4 _wgl_out;
void main() {
    _wgl_out = kernel((uint(gl_FragCoord.y) << ${shift}u) | uint(gl_FragCoord.x));
}
//#wgl stage fragment
${bindings.map((b) => `//#wgl ${b.kind === "storage" ? "storage" : "ubo"} 0 ${b.binding} ${b.name}`).join("\n")}
`;
  const bgl = device.createBindGroupLayout({
    label: `${label}/bgl`,
    entries: bindings.map((b) => ({
      binding: b.binding, visibility: GPUShaderStage.FRAGMENT,
      buffer: { type: b.kind === "storage" ? "read-only-storage" as const : "uniform" as const },
    })),
  });
  const pipeline = device.createRenderPipeline({
    label,
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module: device.createShaderModule({ code: KERNEL_VS, label: `${label}/vs` }), entryPoint: "main", buffers: [] },
    fragment: {
      module: device.createShaderModule({ code: fs, label: `${label}/fs` }), entryPoint: "main",
      targets: [{ format: texel === "rgba" ? "rgba32uint" : "r32uint" }],
    },
    primitive: { topology: "triangle-list", cullMode: "none" },
  });
  const storageTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture.bind(device);
  return {
    run(enc, output, count, inputs) {
      if (count <= 0) return;
      const bg = device.createBindGroup({
        layout: bgl,
        entries: bindings.map((b) => {
          const buffer = inputs.get(b.binding);
          if (buffer === undefined) throw new Error(`${label}: no buffer for binding ${b.binding} (${b.name})`);
          if (buffer === output) throw new Error(`${label}: a kernel cannot read the buffer it writes (${b.name})`);
          return { binding: b.binding, resource: { buffer } };
        }),
      });
      const target = storageTexture(output);
      const pass = enc.beginRenderPass({
        label,
        colorAttachments: [{ view: target.createView(), loadOp: "load", storeOp: "store" }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      // whole rows: the elements past `count` in the last row are written as well (the kernel gives them a value)
      pass.setScissorRect(0, 0, width, Math.min(target.height, Math.ceil(count / width)));
      pass.draw(3);
      pass.end();
    },
  };
}
