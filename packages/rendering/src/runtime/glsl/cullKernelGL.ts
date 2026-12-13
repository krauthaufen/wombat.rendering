// Frustum culling on WebGL2: HEAP_CULL_WGSL (../heapScene/scanKernel.ts)
// as a fragment kernel. One fragment a draw-table record; it writes the
// record's entry of `visible`.

import { createGLKernel, type GLKernel } from "./kernel.js";
import { RECORD_U32 } from "../heapScene/scanKernel.js";

export function createGLCull(device: GPUDevice): GLKernel {
  return createGLKernel(device, "heapScene/cull", [
    { binding: 0, name: "drawTable", kind: "storage" },
    { binding: 1, name: "headers", kind: "storage" },
    { binding: 2, name: "heap", kind: "storage" },
    { binding: 4, name: "CullParams", kind: "uniform" },
  ], `
layout(std140) uniform CullParams {
    uint numRecords; uint strideU32; uint boundsField; uint m0;
    uint m1; uint m2; uint _pad0; uint _pad1;
} params;
uniform usampler2D drawTable;
uniform usampler2D headers;
uniform usampler2D heap;
const uint NONE = 0xffffffffu;

vec4 xform(uint h, uint field, vec4 p) {
    if (field == NONE) { return p; }
    // (a matrix lies at a 16-byte boundary: a row is a texel)
    uint t = (_wgl_u1(headers, h + field) + 16u) / 16u;
    return vec4(
        dot(_wgl_v4(heap, t), p), dot(_wgl_v4(heap, t + 1u), p),
        dot(_wgl_v4(heap, t + 2u), p), dot(_wgl_v4(heap, t + 3u), p));
}

uvec4 kernel(uint i) {
    if (i >= params.numRecords) { return uvec4(0u); }
    uint h = _wgl_u1(drawTable, i * ${RECORD_U32}u + 1u) * params.strideU32;
    uint bref = _wgl_u1(headers, h + params.boundsField);
    if (bref == 0u) { return uvec4(1u, 0u, 0u, 0u); }
    uint b = (bref + 16u) / 4u;
    vec3 lo = vec3(_wgl_f4(heap, b), _wgl_f4(heap, b + 1u), _wgl_f4(heap, b + 2u));
    vec3 hi = vec3(_wgl_f4(heap, b + 3u), _wgl_f4(heap, b + 4u), _wgl_f4(heap, b + 5u));
    // the clip planes EVERY corner is outside of
    uint outside = 63u;
    for (uint c = 0u; c < 8u; c++) {
        vec4 corner = vec4(
            (c & 1u) != 0u ? hi.x : lo.x,
            (c & 2u) != 0u ? hi.y : lo.y,
            (c & 4u) != 0u ? hi.z : lo.z,
            1.0);
        vec4 p = xform(h, params.m2, xform(h, params.m1, xform(h, params.m0, corner)));
        uint m = 0u;
        if (p.x < -p.w) { m |= 1u; }
        if (p.x >  p.w) { m |= 2u; }
        if (p.y < -p.w) { m |= 4u; }
        if (p.y >  p.w) { m |= 8u; }
        if (p.z <  0.0) { m |= 16u; }
        if (p.z >  p.w) { m |= 32u; }
        outside &= m;
    }
    return uvec4(outside != 0u ? 0u : 1u, 0u, 0u, 0u);
}`);
}
