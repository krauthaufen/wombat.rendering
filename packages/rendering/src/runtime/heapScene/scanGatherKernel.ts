// The megacall's prefix sum without workgroup-shared memory: a gather in
// three levels of 64, each a compute pass. It is what the WebGL2 device
// runs (the scan of ./scanKernel.ts shares an array between the
// invocations of a workgroup and waits on barriers, which a device that
// draws its compute passes cannot do); it is plain WGSL and would run on
// WebGPU as well.
//
// The result lives in a buffer of its own, `prefix`:
//
//   prefix[0]     total emit count
//   prefix[1 + r] first emit of record r
//
// and the megacall shader reads `firstEmit` from there (heapIrBuilders'
// `heapPrefix`).
//
//   sums64[b]   = Σ emit(r),   r in block b of 64 records
//   sums4096[c] = Σ sums64[b], b in block c of 64 blocks
//   prefix      = Σ sums4096 below + Σ sums64 below + Σ emit below
//
// ≤ 64 reads an invocation in the first two, ≤ 192 (+ the record's own) in
// the third, whatever the record count up to SCAN_MAX_RECORDS. The fourth
// pass is the tile index, as in ./scanKernel.ts.

import { TILE_K } from "./scanKernel.js";

const WG = 64;

export const HEAP_SCAN_GATHER_WGSL = /* wgsl */`
struct Record {
  firstEmit:     u32,
  drawIdx:       u32,
  indexStart:    u32,
  indexCount:    u32,
  instanceCount: u32,
};
struct Params {
  numRecords: u32,
  _numBlocks: u32,
  useVisible: u32,
  _pad:       u32,
};
@group(0) @binding(0) var<storage, read>       drawTable:       array<Record>;
@group(0) @binding(1) var<storage, read>       visible:         array<u32>;
@group(0) @binding(2) var<uniform>             params:          Params;
@group(0) @binding(3) var<storage, read_write> sums64:          array<u32>;
@group(0) @binding(4) var<storage, read_write> sums4096:        array<u32>;
@group(0) @binding(5) var<storage, read_write> prefix:          array<u32>;
@group(0) @binding(6) var<storage, read_write> firstDrawInTile: array<u32>;

const TILE_K: u32 = ${TILE_K}u;

fn emitOf(r: u32) -> u32 {
  var e = drawTable[r].indexCount * drawTable[r].instanceCount;
  if (params.useVisible != 0u) { e = e * visible[r]; }
  return e;
}

@compute @workgroup_size(${WG})
fn blockSums(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let n = params.numRecords;
  if (b >= max(1u, (n + 63u) >> 6u)) { return; }
  let r1 = min(b * 64u + 64u, n);
  var s = 0u;
  for (var r = b * 64u; r < r1; r = r + 1u) { s = s + emitOf(r); }
  sums64[b] = s;
}

@compute @workgroup_size(${WG})
fn superSums(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let blocks = (params.numRecords + 63u) >> 6u;
  if (c >= max(1u, (params.numRecords + 4095u) >> 12u)) { return; }
  let b1 = min(c * 64u + 64u, blocks);
  var s = 0u;
  for (var b = c * 64u; b < b1; b = b + 1u) { s = s + sums64[b]; }
  sums4096[c] = s;
}

@compute @workgroup_size(${WG})
fn prefixSums(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = params.numRecords;
  if (i > n) { return; }
  // element 0 is the total: the prefix of a record one past the last
  let r = select(i - 1u, n, i == 0u);
  var s = 0u;
  let c1 = r >> 12u;
  for (var c = 0u; c < c1; c = c + 1u) { s = s + sums4096[c]; }
  let b1 = r >> 6u;
  for (var b = c1 << 6u; b < b1; b = b + 1u) { s = s + sums64[b]; }
  for (var k = b1 << 6u; k < r; k = k + 1u) { s = s + emitOf(k); }
  prefix[i] = s;
}

@compute @workgroup_size(${WG})
fn tileIndex(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tileIdx = gid.x;
  let n = params.numRecords;
  if (n == 0u) { firstDrawInTile[tileIdx] = 0u; return; }
  let totalEmit = prefix[0];
  let numTiles = (totalEmit + TILE_K - 1u) / TILE_K;
  // the open upper bound is the LAST VALID record (see buildTileIndex in scanKernel.ts)
  if (tileIdx >= numTiles) { firstDrawInTile[tileIdx] = n - 1u; return; }
  let tileStart = tileIdx * TILE_K;
  var lo = 0u;
  var hi = n - 1u;
  while (lo < hi) {
    let mid = (lo + hi + 1u) >> 1u;
    if (prefix[mid + 1u] <= tileStart) { lo = mid; } else { hi = mid - 1u; }
  }
  firstDrawInTile[tileIdx] = lo;
}
`;

export interface GatherScanBuffers {
  readonly drawTable: GPUBuffer;
  /** Per-record visibility (any storage buffer while the bucket does not cull). */
  readonly visible: GPUBuffer;
  readonly params: GPUBuffer;
  readonly sums64: GPUBuffer;
  readonly sums4096: GPUBuffer;
  readonly prefix: GPUBuffer;
  readonly firstDrawInTile: GPUBuffer;
}

export interface GatherScan {
  /** Encode the scan of one slot. `tiles`: an upper bound of its tile count. */
  encode(enc: GPUCommandEncoder, b: GatherScanBuffers, numRecords: number, tiles: number): void;
}

/** Elements of the three scan buffers a slot of `records` records needs. */
export function gatherScanSizes(records: number): { sums64: number; sums4096: number; prefix: number } {
  return { sums64: Math.max(1, Math.ceil(records / 64)), sums4096: Math.max(1, Math.ceil(records / 4096)), prefix: records + 1 };
}

export function createGatherScan(device: GPUDevice): GatherScan {
  const module = device.createShaderModule({ code: HEAP_SCAN_GATHER_WGSL, label: "heapScene/scanGather" });
  const C = GPUShaderStage.COMPUTE;
  const ro = { type: "read-only-storage" as const }, rw = { type: "storage" as const };
  // A pass binds what its entry uses, the buffer it writes as the only writable one.
  const pass = (entryPoint: string, entries: [number, GPUBufferBindingLayout][]) => {
    const layout = device.createBindGroupLayout({
      label: `heapScene/scanGather/${entryPoint}/bgl`,
      entries: entries.map(([binding, buffer]) => ({ binding, visibility: C, buffer })),
    });
    const pipeline = device.createComputePipeline({
      label: `heapScene/scanGather/${entryPoint}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module, entryPoint },
    });
    return { layout, pipeline, bindings: entries.map(([b]) => b) };
  };
  const u = { type: "uniform" as const };
  const blockSums = pass("blockSums", [[0, ro], [1, ro], [2, u], [3, rw]]);
  const superSums = pass("superSums", [[2, u], [3, ro], [4, rw]]);
  const prefixSums = pass("prefixSums", [[0, ro], [1, ro], [2, u], [3, ro], [4, ro], [5, rw]]);
  const tileIndex = pass("tileIndex", [[2, u], [5, ro], [6, rw]]);
  return {
    encode(enc, b, numRecords, tileCount) {
      const sz = gatherScanSizes(numRecords);
      const buffers = [b.drawTable, b.visible, b.params, b.sums64, b.sums4096, b.prefix, b.firstDrawInTile];
      const run = (p: ReturnType<typeof pass>, count: number, label: string): void => {
        // (a pass each: what one writes the next reads)
        const cp = enc.beginComputePass({ label });
        cp.setPipeline(p.pipeline);
        cp.setBindGroup(0, device.createBindGroup({
          layout: p.layout, entries: p.bindings.map((binding) => ({ binding, resource: { buffer: buffers[binding]! } })),
        }));
        cp.dispatchWorkgroups(Math.ceil(count / WG));
        cp.end();
      };
      run(blockSums, sz.sums64, "heapScene/scanGather/blockSums");
      run(superSums, sz.sums4096, "heapScene/scanGather/superSums");
      run(prefixSums, sz.prefix, "heapScene/scanGather/prefixSums");
      run(tileIndex, tileCount + 1, "heapScene/scanGather/tileIndex");
    },
  };
}
