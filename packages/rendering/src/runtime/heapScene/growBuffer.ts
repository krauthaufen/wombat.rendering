// GrowBuffer — pow2-grown GPUBuffer with a high-water mark and
// resize-listener machinery for dependents (bind groups, mostly).
//
// On grow, a fresh buffer is created at the next pow2 capacity, the
// live tail is copied over via copyBufferToBuffer, and the listeners
// (registered via `onResize`) are invoked. The old buffer is
// destroyed once the frame being recorded has been submitted and done.

import type { IDisposable } from "@aardworx/wombat.adaptive";

export const MIN_BUFFER_BYTES = 64 * 1024;

export const POW2 = (n: number): number => {
  let p = 1; while (p < n) p <<= 1; return p;
};

export const ALIGN16 = (n: number) => (n + 15) & ~15;

/** Up to this size a buffer doubles when it grows; past it, it grows by half
 *  (in whole MB). A doubling of a large buffer overshoots by up to as much as
 *  it holds, and while the grow copy runs the old buffer is alive beside the
 *  new one: 64 MB growing to 128 MB holds 192 MB for a moment, where +50 %
 *  holds 160 MB and ends at 96 MB. */
export const GROW_DOUBLING_BYTES = 16 * 1024 * 1024;
const MB = 1024 * 1024;

/** The capacity a buffer of `cap` bytes grows to so that `bytes` fit. */
export function grownCapacity(cap: number, bytes: number): number {
  let c = Math.max(MIN_BUFFER_BYTES, cap);
  while (c < bytes) c = c < GROW_DOUBLING_BYTES ? c * 2 : Math.ceil((c * 1.5) / MB) * MB;
  return c;
}

/**
 * A GPUBuffer that can grow to next power-of-two on demand. On grow,
 * a fresh buffer is created at the new size, the live tail copied
 * over via copyBufferToBuffer, and dependents (bind groups, mostly)
 * are notified to rebuild via the `onResize` callback.
 *
 * `usedBytes` is the high-water mark — the runtime advances this as
 * it allocates, and `ensureCapacity` grows when required. This
 * separates allocation policy from grow policy.
 */
/**
 * Default chunk capacity cap when none is provided. We pick 256 MB as
 * a safety ceiling that's well within typical adapter
 * `maxStorageBufferBindingSize` (WebGPU spec minimum is 128 MB; most
 * desktop GPUs expose 2 GiB+, mobile/integrated ≥ 256 MB). Callers
 * that know the adapter limit should pass it explicitly so chunks
 * can grow to whatever the hardware supports — see §3 in
 * `docs/heap-future-work.md` and `runtime/heapScene.ts`'s scene
 * factory where the device limit is threaded in.
 */
export const DEFAULT_MAX_BUFFER_BYTES = 256 * 1024 * 1024;

/**
 * Destroy a buffer (or texture) a grow replaced, but not before the frame being recorded
 * is submitted and done. A grow can come in the middle of a frame: a render
 * task of several commands updates and records them in turn into ONE
 * encoder, and heap scenes sharing a `HeapStorage` grow the same arena, so a
 * later command's grow replaces the buffer an earlier command's pass is
 * already bound to. Destroyed right away, that pass fails the whole submit
 * ("used in submit while destroyed") and the frame is lost. A frame is
 * recorded and submitted within one task; the next task is after its
 * submit, and the work done after that is the frame's too.
 */
/**
 * Counts the heap's encodes into a command encoder (a scene's compute prep
 * and its pass). A buffer replaced again before any encode since it was made
 * cannot be in a command buffer yet to be submitted: it goes at once. Several
 * grows within one update (a camera's nodes streaming in, each allocation a
 * little more) otherwise kept every step alive to the frame's end: an arena
 * growing 16 → 24 → 36 → 54 MB held 130 MB at its peak.
 */
let encodes = 0;
/** True from a heap encode to the end of the task it ran in (see `heapFrameOpen`). */
let frameOpen = false;
export function noteHeapEncode(): void {
  encodes++;
  if (!frameOpen) {
    frameOpen = true;
    // A frame is recorded and submitted within one task: the microtasks after it run once it is.
    queueMicrotask(() => { frameOpen = false; });
  }
}
/**
 * Whether a frame is being recorded: a heap pass or compute prep was encoded
 * in this task, and its command buffer may not be submitted yet. What such a
 * pass reads (draw headers, arena offsets) must not move until it is.
 */
export function heapFrameOpen(): boolean { return frameOpen; }
export function heapEncodesNow(): number { return encodes; }

/** `old` replaced: destroyed now when nothing was encoded since it was made (`bornAt`), else after the frame. */
export function retire(device: GPUDevice, old: { destroy(): void }, bornAt: number): void {
  if (bornAt === encodes) old.destroy();
  else retireAfterFrame(device, old);
}

export function retireAfterFrame(device: GPUDevice, old: { destroy(): void }): void {
  setTimeout(() => {
    // (a queue without it, a test's mock: the frame is submitted by now, which is all it can tell)
    const done = device.queue.onSubmittedWorkDone?.();
    if (done === undefined) old.destroy();
    else done.then(() => old.destroy(), () => old.destroy());
  }, 0);
}

export class GrowBuffer {
  private buf: GPUBuffer;
  private cap: number;
  private used = 0;
  private readonly listeners = new Set<() => void>();
  private readonly maxBytes: number;
  /** What the buffer started with (a caller's hint): it never shrinks below it. */
  private readonly initialCap: number;
  /** `heapEncodesNow()` when the current buffer was made. */
  private bornAt = encodes;
  constructor(
    private readonly device: GPUDevice,
    private readonly label: string,
    private readonly usage: GPUBufferUsageFlags,
    initialBytes: number,
    maxBytes: number = DEFAULT_MAX_BUFFER_BYTES,
    /** WebGL2 only (a storage buffer is a texture there): u32 per texel. "rgba" for a buffer read as vec4. */
    private readonly glTexel: "r" | "rgba" = "r",
  ) {
    this.cap = Math.max(MIN_BUFFER_BYTES, POW2(initialBytes));
    this.initialCap = this.cap;
    this.maxBytes = Math.max(this.cap, maxBytes);
    if (this.cap > this.maxBytes) {
      throw new Error(
        `GrowBuffer '${label}': initial capacity ${this.cap} exceeds maxBytes ${this.maxBytes}`,
      );
    }
    // What the heap's compute passes write into its buffers is not read back on a durable device (../../durable):
    // the scene runs them all again after a restore (heapScene's `redoGpuWork`). CPU writes and grow copies are kept.
    this.buf = device.createBuffer({
      size: this.cap,
      usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label,
      glTexel: this.glTexel,
    } as GPUBufferDescriptor);
  }
  get buffer(): GPUBuffer { return this.buf; }
  get capacity(): number { return this.cap; }
  get maxCapacity(): number { return this.maxBytes; }
  get usedBytes(): number { return this.used; }
  setUsed(n: number): void { this.used = n; }
  onResize(cb: () => void): IDisposable {
    this.listeners.add(cb);
    return { dispose: () => { this.listeners.delete(cb); } };
  }
  /**
   * Ensure the buffer is at least `bytes` capacity. Grows by pow2 +
   * copies live tail. Throws if `bytes` exceeds the configured
   * `maxBytes` cap — caller is expected to either open a new chunk
   * (full §3 multi-draw-call path, deferred) or reject the
   * allocation upstream (see `isHeapEligible`'s §2 large-object
   * eject, which keeps multi-MB single ROs out of the heap arena
   * entirely).
   */
  ensureCapacity(bytes: number): void {
    if (bytes <= this.cap) return;
    if (bytes > this.maxBytes) {
      throw new Error(
        `GrowBuffer '${this.label}': requested ${bytes} bytes exceeds maxBytes ${this.maxBytes}. ` +
        `This is the adapter's per-binding storage limit — landing larger workloads needs the ` +
        `multi-chunk path (§3 in docs/heap-future-work.md) or upstream eviction via §2.`,
      );
    }
    let newCap = grownCapacity(this.cap, bytes);
    if (newCap > this.maxBytes) newCap = this.maxBytes;
    const newBuf = this.device.createBuffer({
      size: newCap,
      usage: this.usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label: this.label,
      glTexel: this.glTexel,
    } as GPUBufferDescriptor);
    if (this.used > 0) {
      const enc = this.device.createCommandEncoder({ label: `${this.label}: grow-copy` });
      enc.copyBufferToBuffer(this.buf, 0, newBuf, 0, ALIGN16(this.used));
      this.device.queue.submit([enc.finish()]);
    }
    retire(this.device, this.buf, this.bornAt);
    this.buf = newBuf;
    this.bornAt = encodes;
    this.cap = newCap;
    for (const cb of this.listeners) cb();
  }
  /**
   * Give back room the buffer no longer needs: when the size a growth from
   * its initial size would reach for what is used (`usedBytes`) and a quarter
   * more (so the next allocations do not grow it again at once) is at most half
   * the capacity, the buffer is replaced by one of that size, the used part
   * copied across. As a growth: dependents are told (`onResize`), the old buffer
   * goes after the frame. False when it keeps its size.
   */
  shrinkToFit(): boolean {
    const want = grownCapacity(this.initialCap, Math.ceil(ALIGN16(Math.max(1, this.used)) * 1.25));
    if (want * 2 > this.cap) return false;
    const newBuf = this.device.createBuffer({
      size: want,
      usage: this.usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label: this.label,
      glTexel: this.glTexel,
    } as GPUBufferDescriptor);
    if (this.used > 0) {
      const enc = this.device.createCommandEncoder({ label: `${this.label}: shrink-copy` });
      enc.copyBufferToBuffer(this.buf, 0, newBuf, 0, ALIGN16(this.used));
      this.device.queue.submit([enc.finish()]);
    }
    retire(this.device, this.buf, this.bornAt);
    this.buf = newBuf;
    this.bornAt = encodes;
    this.cap = want;
    for (const cb of this.listeners) cb();
    return true;
  }
  destroy(): void { this.buf.destroy(); }
}
