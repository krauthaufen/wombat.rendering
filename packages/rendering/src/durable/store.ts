// Where a durable device keeps what was written to its buffers and
// textures, so they can be filled again on the next device.
//
// A store holds byte images by key: a buffer's contents, or one mip level
// of one aspect of a texture, rows tightly packed. Two stores:
//
//   MemoryStore  keeps the images in memory.
//   FileStore    keeps them in the origin private file system, written by
//                a worker; the rendering thread only hands the bytes over.

/** A box of a level image: origin and size in blocks, and the image's own size in blocks. */
export interface Region {
  readonly x: number; readonly y: number; readonly z: number;
  readonly width: number; readonly height: number; readonly depth: number;
  /** The level's width and height in blocks. */
  readonly levelWidth: number; readonly levelHeight: number;
  readonly blockBytes: number;
}

export interface ContentStore {
  /** Write `data` at `offset` of the image `key`, whose full size is `size`. `data` is only valid during the call. */
  write(key: string, size: number, offset: number, data: Uint8Array): void;
  /** Write a tightly packed box into the level image `key` of `size` bytes. `data` is only valid during the call. */
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void;
  /** The image of `key` as written so far (unwritten bytes are zero); undefined if nothing was written. */
  read(key: string): Promise<Uint8Array | undefined>;
  /** Forget the image. */
  delete(key: string): void;
  /** Resolves when everything handed over so far is stored. */
  flush(): Promise<void>;
  /** Forget everything and release what the store holds. */
  dispose(): void;
}

function applyRegion(image: Uint8Array, region: Region, data: Uint8Array): void {
  const row = region.width * region.blockBytes;
  const levelRow = region.levelWidth * region.blockBytes;
  const slice = levelRow * region.levelHeight;
  if (region.x === 0 && region.width === region.levelWidth && region.y === 0 && region.height === region.levelHeight) {
    image.set(data.subarray(0, slice * region.depth), region.z * slice);
    return;
  }
  let source = 0;
  for (let z = 0; z < region.depth; z++) {
    for (let y = 0; y < region.height; y++) {
      image.set(data.subarray(source, source + row), (region.z + z) * slice + (region.y + y) * levelRow + region.x * region.blockBytes);
      source += row;
    }
  }
}

export class MemoryStore implements ContentStore {
  private readonly images = new Map<string, Uint8Array>();

  private image(key: string, size: number): Uint8Array {
    let image = this.images.get(key);
    if (image === undefined || image.byteLength !== size) {
      const next = new Uint8Array(size);
      if (image !== undefined) next.set(image.subarray(0, Math.min(size, image.byteLength)));
      image = next;
      this.images.set(key, image);
    }
    return image;
  }

  write(key: string, size: number, offset: number, data: Uint8Array): void {
    this.image(key, size).set(data, offset);
  }
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void {
    applyRegion(this.image(key, size), region, data);
  }
  read(key: string): Promise<Uint8Array | undefined> {
    const image = this.images.get(key);
    return Promise.resolve(image === undefined ? undefined : image.slice());
  }
  delete(key: string): void { this.images.delete(key); }
  flush(): Promise<void> { return Promise.resolve(); }
  dispose(): void { this.images.clear(); }
  /** Images held. */
  get count(): number { return this.images.size; }
  /** Bytes held. */
  get bytes(): number { let n = 0; for (const image of this.images.values()) n += image.byteLength; return n; }
}

// ── the file store ──────────────────────────────────────────────────────

// The worker: one file per key in a folder of its own, written through
// synchronous access handles. Messages are batches of operations in order.
const WORKER_SOURCE = `
let folder = null;
const handles = new Map();
const open = async (key, size) => {
  let entry = handles.get(key);
  if (entry === undefined) {
    const file = await folder.getFileHandle(key, { create: true });
    const access = await file.createSyncAccessHandle();
    entry = { access, size: -1 };
    handles.set(key, entry);
  }
  if (size >= 0 && entry.size !== size) { entry.access.truncate(size); entry.size = size; }
  return entry.access;
};
const drop = async (key) => {
  const entry = handles.get(key);
  if (entry !== undefined) { try { entry.access.close(); } catch {} handles.delete(key); }
  try { await folder.removeEntry(key); } catch {}
};
const region = (access, r, data) => {
  const row = r.width * r.blockBytes, levelRow = r.levelWidth * r.blockBytes, slice = levelRow * r.levelHeight;
  if (r.x === 0 && r.width === r.levelWidth && r.y === 0 && r.height === r.levelHeight) { access.write(data.subarray(0, slice * r.depth), { at: r.z * slice }); return; }
  let source = 0;
  for (let z = 0; z < r.depth; z++) for (let y = 0; y < r.height; y++) {
    access.write(data.subarray(source, source + row), { at: (r.z + z) * slice + (r.y + y) * levelRow + r.x * r.blockBytes });
    source += row;
  }
};
let chain = Promise.resolve();
const run = async (message) => {
  if (message.kind === "open") {
    const root = await navigator.storage.getDirectory();
    const parent = await root.getDirectoryHandle("wombat-durable", { create: true });
    // A session holds a lock for as long as its worker lives, and the worker ends with its page. A folder whose
    // lock is free belongs to a page that is gone: it is removed.
    if (navigator.locks !== undefined) {
      await new Promise((held) => { navigator.locks.request("wombat-durable/" + message.session, () => { held(); return new Promise(() => {}); }); });
      const names = [];
      for await (const name of parent.keys()) names.push(name);
      for (const name of names) {
        if (name === message.session) continue;
        await navigator.locks.request("wombat-durable/" + name, { ifAvailable: true }, async (lock) => {
          if (lock !== null) { try { await parent.removeEntry(name, { recursive: true }); } catch {} }
        });
      }
    }
    folder = await parent.getDirectoryHandle(message.session, { create: true });
    return;
  }
  if (message.kind === "batch") {
    const ops = message.ops;
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (op.kind === "delete") { await drop(op.key); continue; }
      const access = handles.get(op.key)?.size === op.size ? handles.get(op.key).access : await open(op.key, op.size);
      if (op.kind === "region") { region(access, op.region, new Uint8Array(message.bytes, op.at, op.length)); continue; }
      // many small writes to one image in a row: the span they cover is read, changed and written once
      let end = i + 1, low = op.offset, high = op.offset + op.length;
      while (end < ops.length && ops[end].kind === "write" && ops[end].key === op.key && ops[end].size === op.size) {
        low = Math.min(low, ops[end].offset); high = Math.max(high, ops[end].offset + ops[end].length); end++;
      }
      if (end - i < 8 || high - low > (64 << 20)) { access.write(new Uint8Array(message.bytes, op.at, op.length), { at: op.offset }); continue; }
      const span = new Uint8Array(high - low);
      access.read(span, { at: low });
      for (let k = i; k < end; k++) span.set(new Uint8Array(message.bytes, ops[k].at, ops[k].length), ops[k].offset - low);
      access.write(span, { at: low });
      i = end - 1;
    }
    return;
  }
  if (message.kind === "read") {
    const entry = handles.get(message.key);
    if (entry === undefined) { postMessage({ id: message.id, data: null }); return; }
    const data = new Uint8Array(entry.access.getSize());
    entry.access.read(data, { at: 0 });
    postMessage({ id: message.id, data }, [data.buffer]);
    return;
  }
  if (message.kind === "flush") { for (const entry of handles.values()) entry.access.flush(); postMessage({ id: message.id }); return; }
  if (message.kind === "dispose") {
    for (const entry of handles.values()) { try { entry.access.close(); } catch {} }
    handles.clear();
    try { const root = await navigator.storage.getDirectory(); const parent = await root.getDirectoryHandle("wombat-durable"); await parent.removeEntry(message.session, { recursive: true }); } catch {}
    postMessage({ id: message.id });
    return;
  }
};
onmessage = (event) => {
  const message = event.data;
  // a batch is answered once it is stored (or failed), so the page hands over the next one
  chain = chain.then(() => run(message)).catch((error) => postMessage({ id: message.id, error: String(error) }))
    .then(() => { if (message.kind === "batch") postMessage({ kind: "stored" }); });
};
`;

// The bytes of a batch's operations lie one after the other in one buffer, which is handed over whole.
type Op =
  | { kind: "write"; key: string; size: number; offset: number; at: number; length: number }
  | { kind: "region"; key: string; size: number; region: Region; at: number; length: number }
  | { kind: "delete"; key: string };

// Operations held on the calling thread until they are handed over, each with its own copy of the bytes; `gone` once a
// later write or a delete made it needless.
type HeldWrite = { kind: "write"; key: string; size: number; offset: number; data: Uint8Array; gone: boolean };
type HeldRegion = { kind: "region"; key: string; size: number; region: Region; data: Uint8Array; gone: boolean };
type Held = HeldWrite | HeldRegion | { kind: "delete"; key: string; gone: boolean };
const NOTHING = new Uint8Array(0);

/** Whether this context can keep a file store (workers and the origin private file system). */
export function fileStoreAvailable(): boolean {
  return typeof Worker !== "undefined" && typeof navigator !== "undefined" && navigator.storage !== undefined && typeof navigator.storage.getDirectory === "function";
}

export interface FileStoreOptions {
  /** How long an image is held before it is handed to the worker, in milliseconds (default 4000). */
  readonly youngMs?: number;
  /**
   * How much memory young images and the memory kept for reuse may take beside the other held copies, in bytes
   * (default 512 MiB). Applied when a send runs: while a batch is in flight, young copies can pass it.
   */
  readonly limitBytes?: number;
  /** How many bytes a batch handed to the worker carries at most, but for one image larger than that (default 64 MiB). */
  readonly batchBytes?: number;
  /** How long at least between two sends nobody asked for, in milliseconds (default 250). */
  readonly intervalMs?: number;
  /** How much memory is kept for reuse even while held copies take the whole limit, in bytes (default 64 MiB). */
  readonly reserveBytes?: number;
}

/** The memory a copy of `length` bytes is held in: the next power of two, at least 16 bytes (beyond 1 GiB, the length). */
function capacityOf(length: number): number {
  return length <= 16 ? 16 : length <= 2 ** 30 ? 2 ** (32 - Math.clz32(length - 1)) : length;
}

/**
 * The store in the origin private file system. Writes are copied on the
 * calling thread and held there until the worker has stored the batch
 * before; then what is held goes to the worker in one message, at the end
 * of the task. While held, a write keeps only what later writes to the
 * same image leave of it, and a delete drops the image's writes (an image
 * the worker never had is never sent): what is held for a buffer is never
 * more than its size, however far the worker is behind.
 *
 * The copies are made into memory used again: a copy no longer needed
 * (written over, deleted, or handed over) gives its memory back for the
 * next copy of the same size class, so an image written again and again
 * takes no new memory. Each copy's memory is less than twice its length,
 * and at least 16 bytes. What is kept for reuse is let go of once a send
 * finds nothing held.
 *
 * An image is handed to the worker only once it has lived `youngMs`:
 * most buffers an application streams live a second or two, and one
 * deleted before then never costs a file. Young images stay held while
 * they fit within `limitBytes`, the youngest first; past it the oldest
 * go. The limit is applied when a send runs, and a send waits for the
 * batch in flight to be stored: meanwhile young copies can pass it.
 * Memory kept for reuse takes what `limitBytes` leaves beside the held
 * copies, but at least `reserveBytes`, so that a burst of writes past
 * the limit still reuses what each batch gives back; it is trimmed once
 * a send, not by a copy. What waits for a batch in flight is at most
 * each image's size. A batch carries at most `batchBytes` (one image larger
 * than that goes alone); the rest goes with the next ones. `flush`, `read`
 * and `dispose` hand over everything, young or not, at once.
 *
 * The store does not outlive its page: the next page's store removes the
 * folder of a page that was closed or crashed. A device loss is restored
 * through `read`, which hands over everything held first, so holding
 * young images back loses nothing that the store would have kept.
 */
export class FileStore implements ContentStore {
  private readonly worker: Worker;
  private readonly session: string;
  /** What is held, in order. */
  private held: Held[] = [];
  /** Each image's held writes of one size, in order of offset and disjoint. */
  private readonly writes = new Map<string, HeldWrite[]>();
  /** Each image's held writes of the sizes it had before. */
  private readonly earlier = new Map<string, HeldWrite[]>();
  /** Each image's held boxes. */
  private readonly regions = new Map<string, HeldRegion[]>();
  /** Images the worker was handed writes of, and no delete since. */
  private readonly handed = new Set<string>();
  /** Batches handed over and not stored yet. */
  private inFlight = 0;
  /** Held operations made needless since `held` was last cleared of them. */
  private dropped = 0;
  private scheduled = false;
  private nextId = 1;
  private readonly waiting = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();
  private disposed = false;
  /** Bytes handed to the worker. */
  bytesWritten = 0;
  /** Bytes of memory taken for held copies. */
  bytesAllocated = 0;
  /** Memory for copies, free, by its size class. */
  private readonly pool = new Map<number, ArrayBuffer[]>();
  /** Bytes of memory kept for the next copies. */
  pooledBytes = 0;
  /** Bytes of memory the held copies take. */
  heldBytes = 0;
  private readonly youngMs: number;
  private readonly limitBytes: number;
  private readonly batchBytes: number;
  private readonly intervalMs: number;
  private readonly reserveBytes: number;
  /** Images the worker has not been handed yet, oldest first: when each was first held, and the memory of its held copies. */
  private readonly born = new Map<string, { at: number; bytes: number }>();
  /** A send nobody asked for: when the oldest young image has come of age, or when the interval is over. */
  private timer: ReturnType<typeof setTimeout> | null = null;
  private timerAt = Infinity;
  /** No send nobody asked for before then. */
  private quietUntil = 0;
  private readonly keys = new Set<string>();
  /** Images held. */
  get count(): number { return this.keys.size; }

  constructor(options: FileStoreOptions = {}) {
    this.youngMs = options.youngMs ?? 4000;
    this.limitBytes = options.limitBytes ?? 512 * 2 ** 20;
    this.batchBytes = options.batchBytes ?? 64 * 2 ** 20;
    this.intervalMs = options.intervalMs ?? 250;
    this.reserveBytes = options.reserveBytes ?? 64 * 2 ** 20;
    const url = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: "text/javascript" }));
    this.worker = new Worker(url);
    URL.revokeObjectURL(url);
    this.session = `s${Date.now().toString(36)}${Math.floor(Math.random() * 1e9).toString(36)}`;
    this.worker.onmessage = (event: MessageEvent) => {
      const message = event.data as { id?: number; kind?: string; error?: string; data?: Uint8Array | null };
      if (message.kind === "stored") { this.inFlight--; this.send(); return; }
      if (message.id === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      const waiting = this.waiting.get(message.id);
      if (waiting === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      this.waiting.delete(message.id);
      if (message.error !== undefined) waiting.reject(new Error(message.error)); else waiting.resolve(message);
    };
    // What a closed page left behind is removed here, by the next store opened in this origin (see the worker).
    this.worker.postMessage({ kind: "open", session: this.session });
  }

  private hold(op: Held): void {
    this.held.push(op);
    // while the worker is behind, what went is let go of here too
    if (this.dropped > 1024 && this.dropped * 2 > this.held.length) { this.held = this.held.filter((other) => !other.gone); this.dropped = 0; }
    if (!this.scheduled) { this.scheduled = true; queueMicrotask(() => { this.scheduled = false; this.send(); }); }
  }
  /** A held operation made needless: its bytes are let go of now, the operation when it would be handed over. */
  private drop(op: HeldWrite | HeldRegion): void {
    this.heldBytes -= op.data.buffer.byteLength;
    const born = this.born.get(op.key);
    if (born !== undefined) born.bytes -= op.data.buffer.byteLength;
    this.release(op.data);
    op.gone = true;
    op.data = NOTHING;
    this.dropped++;
  }
  /** A held copy of `data` in memory from the pool, or in new memory. */
  private copy(data: Uint8Array): Uint8Array {
    const capacity = capacityOf(data.byteLength);
    let memory = this.pool.get(capacity)?.pop();
    if (memory === undefined) { memory = new ArrayBuffer(capacity); this.bytesAllocated += capacity; }
    else this.pooledBytes -= capacity;
    this.heldBytes += capacity;
    const copy = new Uint8Array(memory, 0, data.byteLength);
    copy.set(data);
    return copy;
  }
  /** How much memory may be kept for reuse: what the limit leaves beside the held copies, but at least `reserveBytes`. */
  private room(): number { return Math.max(this.reserveBytes, this.limitBytes - this.heldBytes); }
  /** The memory of a copy no longer held, kept for the next copies while there is room for it. */
  private release(copy: Uint8Array): void {
    const memory = copy.buffer as ArrayBuffer;
    if (this.pooledBytes + memory.byteLength > this.room()) return;
    const free = this.pool.get(memory.byteLength);
    if (free === undefined) this.pool.set(memory.byteLength, [memory]); else free.push(memory);
    this.pooledBytes += memory.byteLength;
  }
  /** Lets go of the memory kept for reuse beyond its room, the largest first (once a send, not on a copy: a burst of copies uses it first). */
  private trimPool(): void {
    const room = this.room();
    if (this.pooledBytes <= room) return;
    for (const capacity of [...this.pool.keys()].sort((a, b) => b - a)) {
      const free = this.pool.get(capacity)!;
      while (free.length > 0 && this.pooledBytes > room) { free.pop(); this.pooledBytes -= capacity; }
      if (free.length === 0) this.pool.delete(capacity);
      if (this.pooledBytes <= room) return;
    }
  }
  /** Lets go of the memory kept for reuse. */
  private emptyPool(): void {
    this.pool.clear();
    this.pooledBytes = 0;
  }
  /** The images to keep back: not handed over yet and younger than `youngMs`, the youngest first while they fit within the limit. */
  private young(): Set<string> {
    const stay = new Set<string>();
    if (this.born.size === 0 || !(this.youngMs > 0)) return stay;
    const t = performance.now();
    // in the order first held: those come of age come first, the young ones after them
    const young: string[] = [];
    let total = 0;
    for (const [key, born] of this.born) if (t - born.at < this.youngMs) { young.push(key); total += born.bytes; }
    // past the limit, the oldest go
    let i = 0;
    while (total > this.limitBytes && i < young.length) total -= this.born.get(young[i++]!)!.bytes;
    for (; i < young.length; i++) stay.add(young[i]!);
    return stay;
  }
  /** Keeps back for the next batches the images beyond what one batch carries (`batchBytes`): the first not to fit and all held after it. */
  private later(stay: Set<string>): void {
    if (!(this.batchBytes < Infinity)) return;
    // the images in the order they were first held, with the bytes each would hand over
    const bytes = new Map<string, number>();
    for (const op of this.held) if (!op.gone && !stay.has(op.key)) bytes.set(op.key, (bytes.get(op.key) ?? 0) + (op.kind === "delete" ? 0 : op.data.byteLength));
    let taken = 0, full = false;
    for (const [key, n] of bytes) {
      if (!full && (taken === 0 || taken + n <= this.batchBytes)) { taken += n; continue; }
      full = true;
      stay.add(key);
    }
  }
  /** A send nobody asked for, at `at` or, while young images are held, once the oldest has come of age, whichever is sooner, and not before the interval is over. */
  private wake(at = Infinity): void {
    if (this.disposed) return;
    let due = at;
    if (this.born.size > 0) {
      const oldest = this.born.values().next().value!.at;
      due = Math.min(due, Math.max(oldest + this.youngMs, this.quietUntil));
    }
    if (due === Infinity) return;
    if (this.timer !== null) { if (this.timerAt <= due) return; clearTimeout(this.timer); }
    this.timerAt = due;
    this.timer = setTimeout(() => { this.timer = null; this.timerAt = Infinity; this.send(); }, Math.max(0, due - performance.now()));
  }
  /** Hands what is held to the worker, young images apart unless `now`: once the batch before is stored, or `now`. */
  private send(now = false): void {
    if (this.disposed || (this.inFlight > 0 && !now)) return;
    // a send nobody asked for comes at most every intervalMs
    if (!now && this.intervalMs > 0) {
      const t = performance.now();
      if (t < this.quietUntil) { this.wake(this.quietUntil); return; }
      this.quietUntil = t + this.intervalMs;
    }
    const stay = now ? null : this.young();
    if (stay !== null) this.later(stay);
    const ops: Held[] = [], kept: Held[] = [];
    for (const op of this.held) if (!op.gone) (stay !== null && stay.has(op.key) ? kept : ops).push(op);
    let size = 0;
    for (const op of ops) if (op.kind !== "delete") size += op.data.byteLength;
    // made before anything held is let go of: if there is no room for it, everything stays held
    const bytes = new Uint8Array(size);
    this.held = kept;
    this.dropped = 0;
    for (const op of ops) { this.writes.delete(op.key); this.earlier.delete(op.key); this.regions.delete(op.key); this.born.delete(op.key); }
    if (ops.length === 0) { if (kept.length === 0) this.emptyPool(); this.trimPool(); this.wake(); return; }
    const batch: Op[] = [];
    let at = 0;
    for (const op of ops) {
      if (op.kind === "delete") { batch.push({ kind: "delete", key: op.key }); continue; }
      bytes.set(op.data, at);
      const length = op.data.byteLength;
      batch.push(op.kind === "write"
        ? { kind: "write", key: op.key, size: op.size, offset: op.offset, at, length }
        : { kind: "region", key: op.key, size: op.size, region: op.region, at, length });
      this.handed.add(op.key);
      at += length;
    }
    this.bytesWritten += size;
    this.inFlight++;
    this.worker.postMessage({ kind: "batch", ops: batch, bytes: bytes.buffer }, [bytes.buffer]);
    // the memory of the copies this batch took is kept for reuse, as far as the limit leaves room for it
    for (const op of ops) if (op.kind !== "delete") this.heldBytes -= op.data.buffer.byteLength;
    for (const op of ops) if (op.kind !== "delete") { this.release(op.data); op.data = NOTHING; }
    this.trimPool();
    this.wake();
  }
  private ask<T>(message: Record<string, unknown>): Promise<T> {
    this.send(true);
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id });
    });
  }

  write(key: string, size: number, offset: number, data: Uint8Array): void {
    if (this.disposed) return;
    this.keys.add(key);
    if (!this.handed.has(key) && !this.born.has(key)) this.born.set(key, { at: performance.now(), bytes: 0 });
    const list = this.writes.get(key);
    if (list === undefined || list[0]!.size !== size) {
      // writes held before a change of the image's size stay as they came, before it, where a delete still finds them
      if (list !== undefined) { const before = this.earlier.get(key); if (before === undefined) this.earlier.set(key, list); else before.push(...list); }
      this.writes.set(key, [this.holdWrite(key, size, offset, data)]);
      return;
    }
    // The held writes the new one overlaps, [first, last), lie next to each other. They go; what the first has before
    // the new one and what the last has after it are held again, copied before their memory goes back for the new one.
    const end = offset + data.byteLength;
    let first = 0, last = list.length;
    while (first < last) { const mid = (first + last) >> 1; const p = list[mid]!; if (p.offset + p.data.byteLength <= offset) first = mid + 1; else last = mid; }
    last = first;
    while (last < list.length && list[last]!.offset < end) last++;
    let before: HeldWrite | null = null, after: HeldWrite | null = null;
    if (first < last) {
      const head = list[first]!, tail = list[last - 1]!, tailEnd = tail.offset + tail.data.byteLength;
      if (head.offset < offset) before = this.part(head, head.offset, offset);
      if (end < tailEnd) after = this.part(tail, end, tailEnd);
      for (let i = first; i < last; i++) this.drop(list[i]!);
    }
    const placed = [this.holdWrite(key, size, offset, data)];
    if (before !== null) placed.unshift(before);
    if (after !== null) placed.push(after);
    list.splice(first, last - first, ...placed);
  }
  private holdWrite(key: string, size: number, offset: number, data: Uint8Array): HeldWrite {
    const op: HeldWrite = { kind: "write", key, size, offset, data: this.copy(data), gone: false };
    const born = this.born.get(key);
    if (born !== undefined) born.bytes += op.data.buffer.byteLength;
    this.hold(op);
    return op;
  }
  /** Holds the bytes [from, to) of a held write as a write of their own. */
  private part(op: HeldWrite, from: number, to: number): HeldWrite {
    return this.holdWrite(op.key, op.size, from, op.data.subarray(from - op.offset, to - op.offset));
  }
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void {
    if (this.disposed) return;
    this.keys.add(key);
    if (!this.handed.has(key) && !this.born.has(key)) this.born.set(key, { at: performance.now(), bytes: 0 });
    const list = this.regions.get(key);
    // a box that is the whole image makes the boxes held before it needless
    const whole = region.x === 0 && region.y === 0 && region.z === 0 && region.width === region.levelWidth
      && region.height === region.levelHeight && region.depth * region.levelWidth * region.levelHeight * region.blockBytes === size;
    const replaces = list === undefined || (whole && list.every((p) => p.size === size));
    if (replaces) for (const p of list ?? []) this.drop(p);
    const op: HeldRegion = { kind: "region", key, size, region, data: this.copy(data), gone: false };
    const born = this.born.get(key);
    if (born !== undefined) born.bytes += op.data.buffer.byteLength;
    this.hold(op);
    if (replaces) this.regions.set(key, [op]); else list!.push(op);
  }
  async read(key: string): Promise<Uint8Array | undefined> {
    const answer = await this.ask<{ data: Uint8Array | null }>({ kind: "read", key });
    return answer.data ?? undefined;
  }
  delete(key: string): void {
    if (this.disposed || !this.keys.delete(key)) return;
    for (const p of this.writes.get(key) ?? []) this.drop(p);
    for (const p of this.earlier.get(key) ?? []) this.drop(p);
    for (const p of this.regions.get(key) ?? []) this.drop(p);
    this.writes.delete(key);
    this.earlier.delete(key);
    this.regions.delete(key);
    this.born.delete(key);
    // the worker hears of it only if it had the image
    if (this.handed.delete(key)) this.hold({ kind: "delete", key, gone: false });
  }
  async flush(): Promise<void> { await this.ask({ kind: "flush" }); }
  dispose(): void {
    if (this.disposed) return;
    this.send(true);
    this.emptyPool();
    if (this.timer !== null) { clearTimeout(this.timer); this.timer = null; this.timerAt = Infinity; }
    this.disposed = true;
    const id = this.nextId++;
    this.waiting.set(id, { resolve: () => this.worker.terminate(), reject: () => this.worker.terminate() });
    this.worker.postMessage({ kind: "dispose", session: this.session, id });
  }
}

/**
 * The folders in the origin private file system that file stores of pages now closed left behind, removed.
 * A file store does this when it is made; an application that no longer makes one can call it once.
 */
export async function clearAbandonedStores(): Promise<number> {
  if (!fileStoreAvailable() || navigator.locks === undefined) return 0;
  const root = await navigator.storage.getDirectory();
  let parent: FileSystemDirectoryHandle;
  try { parent = await root.getDirectoryHandle("wombat-durable"); } catch { return 0; }
  const names: string[] = [];
  for await (const name of (parent as any).keys()) names.push(name as string);
  let removed = 0;
  for (const name of names) {
    await navigator.locks.request("wombat-durable/" + name, { ifAvailable: true }, async (lock) => {
      if (lock !== null) { try { await parent.removeEntry(name, { recursive: true }); removed++; } catch { /* in use */ } }
    });
  }
  return removed;
}
