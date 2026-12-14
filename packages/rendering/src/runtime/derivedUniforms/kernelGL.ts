// The runner of the derived-uniform kernels on WebGL2 (codegenGL.ts): the
// one place above the device that still writes GLSL by hand. Everything
// else there is WGSL that the device translates; this kernel as one WGSL
// compute shader is correct there too (it was run so), but NVIDIA's GLSL
// compiler needs 5 to 30 seconds to link what it becomes — every rule arm
// inlined, each with its own df32 matrix product. codegenGL.ts computes a
// ROW of a result a fragment instead, which is what keeps it small.
//
// A FRAGMENT shader renders into a storage buffer: a storage buffer is an
// unsigned-integer texture on that device (../../webgl2/device.ts), one
// fragment is one of its elements, and a full-target triangle scissored to
// the rows that hold the first `count` elements runs the kernel over them.
// A scatter kernel is a draw of points: the kernel says which element a
// point writes. Nothing moves to the CPU.

import { storageWidthLog2Of } from "../../core/backend.js";

/** The texel loaders. `shift` / `mask`: the row width (log2 of the texels a row, and that count minus one). */
function loaders(shift: string, mask: string): string {
  return `
ivec2 _wgl_at(uint t) { return ivec2(int(t & ${mask}), int(t >> ${shift})); }
uint _wgl_u1(highp usampler2D s, uint i) { return texelFetch(s, _wgl_at(i), 0).r; }
float _wgl_f1(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i), 0).r); }
uint _wgl_u4(highp usampler2D s, uint i) { return texelFetch(s, _wgl_at(i >> 2u), 0)[i & 3u]; }
float _wgl_f4(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i >> 2u), 0)[i & 3u]); }
vec4 _wgl_v4(highp usampler2D s, uint i) { return uintBitsToFloat(texelFetch(s, _wgl_at(i), 0)); }
`;
}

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
${loaders(`${shift}u`, `${mask}u`)}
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

export interface GLScatter {
  /**
   * Run the scatter over vertices `[0, count)`, writing into `output`.
   * `inputs`: the buffer of every binding the kernel declared.
   */
  run(enc: GPUCommandEncoder, output: GPUBuffer, count: number, inputs: ReadonlyMap<number, GPUBuffer>): void;
}

/** Binding of the block a scatter kernel learns its target's size from. */
const SCATTER_TARGET_BINDING = 63;

/**
 * A kernel that WRITES WHERE IT DECIDES: one point a vertex. The body
 * defines `uint target(uint v)`, the element of the output that vertex `v`
 * writes (0xFFFFFFFF: none), and `uvec4 value(uint v)`, what it writes. Two
 * vertices must not name the same element. As a fragment kernel it cannot
 * read the buffer it writes.
 */
export function createGLScatter(
  device: GPUDevice, label: string, bindings: readonly GLKernelBinding[], body: string,
  texel: "r" | "rgba" = "r",
): GLScatter {
  const shift = storageWidthLog2Of(device);
  const mask = ((1 << shift) - 1) >>> 0;
  const width = 1 << shift;
  const vs = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
${loaders(`${shift}u`, `${mask}u`)}
layout(std140) uniform WglTarget { uint rows; uint _p0; uint _p1; uint _p2; } _wgl_target;
${body}
flat out uvec4 _wgl_v;
void main() {
    uint v = uint(gl_VertexID);
    uint t = target(v);
    if (t == 0xFFFFFFFFu) {
        _wgl_v = uvec4(0u);
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    _wgl_v = value(v);
    ivec2 p = _wgl_at(t);
    // the centre of texel p; row 0 is the top row (the device draws in WebGPU's conventions)
    gl_Position = vec4((float(p.x) + 0.5) / ${width}.0 * 2.0 - 1.0, 1.0 - (float(p.y) + 0.5) / float(_wgl_target.rows) * 2.0, 0.0, 1.0);
}
//#wgl stage vertex
//#wgl ubo 0 ${SCATTER_TARGET_BINDING} WglTarget
${bindings.map((b) => `//#wgl ${b.kind === "storage" ? "storage" : "ubo"} 0 ${b.binding} ${b.name}`).join("\n")}
`;
  const fs = `#version 300 es
precision highp float;
precision highp int;
flat in uvec4 _wgl_v;
layout(location = 0) out uvec4 _wgl_out;
void main() { _wgl_out = _wgl_v; }
//#wgl stage fragment
`;
  const bgl = device.createBindGroupLayout({
    label: `${label}/bgl`,
    entries: [
      { binding: SCATTER_TARGET_BINDING, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" as const } },
      ...bindings.map((b) => ({
        binding: b.binding, visibility: GPUShaderStage.VERTEX,
        buffer: { type: b.kind === "storage" ? "read-only-storage" as const : "uniform" as const },
      })),
    ],
  });
  const pipeline = device.createRenderPipeline({
    label,
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module: device.createShaderModule({ code: vs, label: `${label}/vs` }), entryPoint: "main", buffers: [] },
    fragment: {
      module: device.createShaderModule({ code: fs, label: `${label}/fs` }), entryPoint: "main",
      targets: [{ format: texel === "rgba" ? "rgba32uint" : "r32uint" }],
    },
    primitive: { topology: "point-list" },
  });
  const storageTexture = (device as unknown as { storageTexture(b: GPUBuffer): GPUTexture }).storageTexture.bind(device);
  // one small block per target height (a buffer's height changes only when it grows)
  const targetBlocks = new Map<number, GPUBuffer>();
  const targetBlock = (rows: number): GPUBuffer => {
    let b = targetBlocks.get(rows);
    if (b === undefined) {
      b = device.createBuffer({ label: `${label}/target${rows}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, new Uint32Array([rows, 0, 0, 0]));
      targetBlocks.set(rows, b);
    }
    return b;
  };
  return {
    run(enc, output, count, inputs) {
      if (count <= 0) return;
      const target = storageTexture(output);
      const bg = device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: SCATTER_TARGET_BINDING, resource: { buffer: targetBlock(target.height) } },
          ...bindings.map((b) => {
            const buffer = inputs.get(b.binding);
            if (buffer === undefined) throw new Error(`${label}: no buffer for binding ${b.binding} (${b.name})`);
            if (buffer === output) throw new Error(`${label}: a kernel cannot read the buffer it writes (${b.name})`);
            return { binding: b.binding, resource: { buffer } };
          }),
        ],
      });
      const pass = enc.beginRenderPass({
        label,
        colorAttachments: [{ view: target.createView(), loadOp: "load", storeOp: "store" }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.draw(count);
      pass.end();
    },
  };
}
