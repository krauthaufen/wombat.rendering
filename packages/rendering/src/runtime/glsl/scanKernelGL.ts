// The megacall's prefix sum on WebGL2: four fragment kernels (./kernel.ts)
// in place of the compute scan of ../heapScene/scanKernel.ts.
//
// A fragment cannot write the draw table it reads, so the result lives in
// a buffer of its own, `prefix`:
//
//   prefix[0]     total emit count
//   prefix[1 + r] first emit of record r
//
// and the megacall shader reads `firstEmit` from there (heapIrBuilders'
// `heapPrefix`). A gather in three levels of 64, each a pass:
//
//   sums64[b]   = Σ emit(r),   r in block b of 64 records
//   sums4096[c] = Σ sums64[b], b in block c of 64 blocks
//   prefix      = Σ sums4096 below + Σ sums64 below + Σ emit below
//
// ≤ 64 reads a fragment in the first two, ≤ 192 (+ the record's own) in
// the third, whatever the record count up to SCAN_MAX_RECORDS. The fourth
// pass is the tile index, as on WebGPU.

import { createGLKernel, type GLKernel } from "./kernel.js";
import { RECORD_U32, TILE_K } from "../heapScene/scanKernel.js";

const PARAMS = `
layout(std140) uniform ScanParams { uint numRecords; uint _numBlocks; uint useVisible; uint _pad; } params;
`;

const EMIT = `
uniform usampler2D drawTable;
uniform usampler2D visible;
uint emitOf(uint r) {
    uint e = _wgl_u1(drawTable, r * ${RECORD_U32}u + 3u) * _wgl_u1(drawTable, r * ${RECORD_U32}u + 4u);
    if (params.useVisible != 0u) { e *= _wgl_u1(visible, r); }
    return e;
}
`;

export interface GLScanBuffers {
  readonly drawTable: GPUBuffer;
  /** Per-record visibility (any storage buffer while the bucket does not cull). */
  readonly visible: GPUBuffer;
  readonly params: GPUBuffer;
  readonly sums64: GPUBuffer;
  readonly sums4096: GPUBuffer;
  readonly prefix: GPUBuffer;
  readonly firstDrawInTile: GPUBuffer;
}

export interface GLScan {
  /** Encode the scan of one slot. `tiles`: an upper bound of its tile count. */
  encode(enc: GPUCommandEncoder, b: GLScanBuffers, numRecords: number, tiles: number): void;
}

/** Elements of the three scan buffers a slot of `records` records needs. */
export function glScanSizes(records: number): { sums64: number; sums4096: number; prefix: number } {
  return { sums64: Math.max(1, Math.ceil(records / 64)), sums4096: Math.max(1, Math.ceil(records / 4096)), prefix: records + 1 };
}

export function createGLScan(device: GPUDevice): GLScan {
  const sums64: GLKernel = createGLKernel(device, "heapScene/scan/sums64", [
    { binding: 0, name: "drawTable", kind: "storage" },
    { binding: 1, name: "visible", kind: "storage" },
    { binding: 2, name: "ScanParams", kind: "uniform" },
  ], `${PARAMS}${EMIT}
uvec4 kernel(uint b) {
    uint r0 = b * 64u;
    uint r1 = min(r0 + 64u, params.numRecords);
    uint s = 0u;
    for (uint r = r0; r < r1; r++) { s += emitOf(r); }
    return uvec4(s, 0u, 0u, 0u);
}`);
  const sums4096: GLKernel = createGLKernel(device, "heapScene/scan/sums4096", [
    { binding: 2, name: "ScanParams", kind: "uniform" },
    { binding: 3, name: "sums64", kind: "storage" },
  ], `${PARAMS}
uniform usampler2D sums64;
uvec4 kernel(uint c) {
    uint n = (params.numRecords + 63u) >> 6u;
    uint b0 = c * 64u;
    uint b1 = min(b0 + 64u, n);
    uint s = 0u;
    for (uint b = b0; b < b1; b++) { s += _wgl_u1(sums64, b); }
    return uvec4(s, 0u, 0u, 0u);
}`);
  const prefix: GLKernel = createGLKernel(device, "heapScene/scan/prefix", [
    { binding: 0, name: "drawTable", kind: "storage" },
    { binding: 1, name: "visible", kind: "storage" },
    { binding: 2, name: "ScanParams", kind: "uniform" },
    { binding: 3, name: "sums64", kind: "storage" },
    { binding: 4, name: "sums4096", kind: "storage" },
  ], `${PARAMS}${EMIT}
uniform usampler2D sums64;
uniform usampler2D sums4096;
uvec4 kernel(uint i) {
    // element 0 is the total: the prefix of a record one past the last
    uint r = i == 0u ? params.numRecords : i - 1u;
    if (r > params.numRecords) { return uvec4(0u); }
    uint s = 0u;
    uint c1 = r >> 12u;
    for (uint c = 0u; c < c1; c++) { s += _wgl_u1(sums4096, c); }
    uint b1 = r >> 6u;
    for (uint b = c1 << 6u; b < b1; b++) { s += _wgl_u1(sums64, b); }
    for (uint k = b1 << 6u; k < r; k++) { s += emitOf(k); }
    return uvec4(s, 0u, 0u, 0u);
}`);
  const tiles: GLKernel = createGLKernel(device, "heapScene/scan/tileIndex", [
    { binding: 2, name: "ScanParams", kind: "uniform" },
    { binding: 5, name: "prefix", kind: "storage" },
  ], `${PARAMS}
uniform usampler2D prefix;
uvec4 kernel(uint tileIdx) {
    uint n = params.numRecords;
    if (n == 0u) { return uvec4(0u); }
    uint totalEmit = _wgl_u1(prefix, 0u);
    uint numTiles = (totalEmit + ${TILE_K - 1}u) / ${TILE_K}u;
    // the open upper bound is the LAST VALID record (see buildTileIndex in scanKernel.ts)
    if (tileIdx >= numTiles) { return uvec4(n - 1u, 0u, 0u, 0u); }
    uint tileStart = tileIdx * ${TILE_K}u;
    uint lo = 0u;
    uint hi = n - 1u;
    while (lo < hi) {
        uint mid = (lo + hi + 1u) >> 1u;
        if (_wgl_u1(prefix, mid + 1u) <= tileStart) { lo = mid; } else { hi = mid - 1u; }
    }
    return uvec4(lo, 0u, 0u, 0u);
}`);
  return {
    encode(enc, b, numRecords, tileCount) {
      const sz = glScanSizes(numRecords);
      const m = (e: [number, GPUBuffer][]): Map<number, GPUBuffer> => new Map(e);
      sums64.run(enc, b.sums64, sz.sums64, m([[0, b.drawTable], [1, b.visible], [2, b.params]]));
      sums4096.run(enc, b.sums4096, sz.sums4096, m([[2, b.params], [3, b.sums64]]));
      prefix.run(enc, b.prefix, sz.prefix, m([[0, b.drawTable], [1, b.visible], [2, b.params], [3, b.sums64], [4, b.sums4096]]));
      tiles.run(enc, b.firstDrawInTile, tileCount + 1, m([[2, b.params], [5, b.prefix]]));
    },
  };
}
