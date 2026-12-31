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
  /**
   * Copy a box of the level image `from` into the level image `to` (`toSize` bytes); the boxes have one size.
   * What `from` never had written is zero. A store without it has every such copy read back from the GPU.
   */
  copyRegion?(from: string, fromSize: number, fromRegion: Region, to: string, toSize: number, toRegion: Region): void;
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
  copyRegion(from: string, _fromSize: number, a: Region, to: string, toSize: number, b: Region): void {
    const source = this.images.get(from);
    const image = this.image(to, toSize);
    const row = a.width * a.blockBytes;
    const aRow = a.levelWidth * a.blockBytes, aSlice = aRow * a.levelHeight, bRow = b.levelWidth * b.blockBytes, bSlice = bRow * b.levelHeight;
    for (let z = 0; z < a.depth; z++) for (let y = 0; y < a.height; y++) {
      const at = (a.z + z) * aSlice + (a.y + y) * aRow + a.x * a.blockBytes;
      const out = (b.z + z) * bSlice + (b.y + y) * bRow + b.x * b.blockBytes;
      if (source === undefined || at + row > source.byteLength) image.fill(0, out, out + row);
      else image.set(source.subarray(at, at + row), out);
    }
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
// A box of one image into another, a few MB at a time. A source that was never written is zeros.
const copy = (src, a, dst, b) => {
  const row = a.width * a.blockBytes;
  const aRow = a.levelWidth * a.blockBytes, aSlice = aRow * a.levelHeight, bRow = b.levelWidth * b.blockBytes, bSlice = bRow * b.levelHeight;
  const whole = a.x === 0 && a.width === a.levelWidth && b.x === 0 && b.width === b.levelWidth;
  const rows = whole ? Math.max(1, Math.min(a.height, Math.floor((4 << 20) / row))) : 1;
  const buffer = new Uint8Array(rows * row);
  for (let z = 0; z < a.depth; z++) for (let y = 0; y < a.height; y += rows) {
    const part = buffer.subarray(0, Math.min(rows, a.height - y) * row);
    if (src !== null) { const got = src.read(part, { at: (a.z + z) * aSlice + (a.y + y) * aRow + a.x * a.blockBytes }); if (got < part.length) part.fill(0, got); }
    dst.write(part, { at: (b.z + z) * bSlice + (b.y + y) * bRow + b.x * b.blockBytes });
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
    // (a file system that hands out folders and no access handles is found here, not at the first image)
    const probe = await folder.getFileHandle("probe", { create: true });
    (await probe.createSyncAccessHandle()).close();
    await folder.removeEntry("probe");
    postMessage({ kind: "opened" });
    return;
  }
  if (message.kind === "batch") {
    const ops = message.ops;
    // an operation's bytes: in the batch's buffer, or (large ones) in a buffer of their own
    const bytes = (op) => new Uint8Array(op.own === undefined ? message.bytes : message.own[op.own], op.at, op.length);
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (op.kind === "delete") { await drop(op.key); continue; }
      const access = handles.get(op.key)?.size === op.size ? handles.get(op.key).access : await open(op.key, op.size);
      if (op.kind === "copy") { copy(handles.get(op.from)?.access ?? null, op.fromRegion, access, op.region); continue; }
      if (op.kind === "region") { region(access, op.region, bytes(op)); continue; }
      // many small writes to one image in a row: the span they cover is read, changed and written once
      let end = i + 1, low = op.offset, high = op.offset + op.length;
      while (end < ops.length && ops[end].kind === "write" && ops[end].key === op.key && ops[end].size === op.size) {
        low = Math.min(low, ops[end].offset); high = Math.max(high, ops[end].offset + ops[end].length); end++;
      }
      if (end - i < 8 || high - low > (64 << 20)) { access.write(bytes(op), { at: op.offset }); continue; }
      const span = new Uint8Array(high - low);
      access.read(span, { at: low });
      for (let k = i; k < end; k++) span.set(bytes(ops[k]), ops[k].offset - low);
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
  chain = chain.then(() => run(message)).catch((error) => postMessage(message.kind === "open" ? { kind: "refused", error: String(error) } : { id: message.id, error: String(error) }))
    .then(() => { if (message.kind === "batch") postMessage({ kind: "stored" }); });
};
`;

// The bytes of a batch's operations lie one after the other in one buffer, which is handed over whole.
type Op =
  | { kind: "write"; key: string; size: number; offset: number; at: number; length: number; own?: number }
  | { kind: "region"; key: string; size: number; region: Region; at: number; length: number; own?: number }
  | { kind: "copy"; from: string; fromRegion: Region; key: string; size: number; region: Region }
  | { kind: "delete"; key: string };

/** Bytes from which a held operation's copy is handed over as it is, not copied once more into the batch's buffer. */
const OWN_BUFFER_BYTES = 64 * 1024;

// Operations held on the calling thread until they are handed over, each with its own copy of the bytes; `gone` once a
// later write or a delete made it needless.
type HeldWrite = { kind: "write"; key: string; size: number; offset: number; data: Uint8Array; gone: boolean };
type HeldRegion = { kind: "region"; key: string; size: number; region: Region; data: Uint8Array; gone: boolean };
type HeldCopy = { kind: "copy"; from: string; fromSize: number; fromRegion: Region; key: string; size: number; region: Region; gone: boolean };
type Held = HeldWrite | HeldRegion | HeldCopy | { kind: "delete"; key: string; gone: boolean };
const NOTHING = new Uint8Array(0);

/** Whether this context can keep a file store (workers and the origin private file system). */
export function fileStoreAvailable(): boolean {
  return typeof Worker !== "undefined" && typeof navigator !== "undefined" && navigator.storage !== undefined && typeof navigator.storage.getDirectory === "function";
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
 * Where there is no worker or no file system after all (a sandboxed frame:
 * the functions exist and refuse), the images are kept in memory, as a
 * `MemoryStore` does; `backing` says which. Nothing is handed to the worker
 * before it has said that it can store.
 */
export class FileStore implements ContentStore {
  private worker: Worker | null = null;
  /** The images, where the file system was refused. */
  private memory: MemoryStore | null = null;
  private opened = false;
  private readonly ready: Promise<void>;
  private resolveReady!: () => void;
  /** Where the images are: "memory" once the worker or the file system was refused. */
  get backing(): "file" | "memory" { return this.memory === null ? "file" : "memory"; }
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
  /** Batches handed over and not stored yet (and one for the worker's answer that it can store). */
  private inFlight = 1;
  /** Held operations made needless since `held` was last cleared of them. */
  private dropped = 0;
  private scheduled = false;
  private nextId = 1;
  private readonly waiting = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();
  private disposed = false;
  /** Bytes handed to the worker. */
  bytesWritten = 0;
  private readonly keys = new Set<string>();
  /** Images held. */
  get count(): number { return this.keys.size; }

  constructor() {
    this.ready = new Promise((resolve) => { this.resolveReady = resolve; });
    this.session = `s${Date.now().toString(36)}${Math.floor(Math.random() * 1e9).toString(36)}`;
    let worker: Worker;
    try {
      const url = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: "text/javascript" }));
      worker = new Worker(url);
      URL.revokeObjectURL(url);
    } catch (error) { this.toMemory(String(error)); return; }
    this.worker = worker;
    worker.onerror = (event: ErrorEvent) => {
      event.preventDefault?.();
      if (!this.opened) { this.toMemory(event.message || "the worker did not start"); return; }
      console.error("[durable] store: the worker failed:", event.message);
      for (const waiting of this.waiting.values()) waiting.reject(new Error(event.message || "the store's worker failed"));
      this.waiting.clear();
    };
    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as { id?: number; kind?: string; error?: string; data?: Uint8Array | null };
      if (message.kind === "opened") { this.opened = true; this.inFlight--; this.resolveReady(); this.send(); return; }
      if (message.kind === "refused") { this.toMemory(message.error ?? ""); return; }
      if (message.kind === "stored") { this.inFlight--; this.send(); return; }
      if (message.id === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      const waiting = this.waiting.get(message.id);
      if (waiting === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      this.waiting.delete(message.id);
      if (message.error !== undefined) waiting.reject(new Error(message.error)); else waiting.resolve(message);
    };
    // What a closed page left behind is removed here, by the next store opened in this origin (see the worker).
    worker.postMessage({ kind: "open", session: this.session });
  }

  /** No worker or no file system: the images are kept in memory from here on. Nothing was handed over yet. */
  private toMemory(reason: string): void {
    if (this.memory !== null || this.opened) return;
    console.warn(`[durable] store: no file store here (${reason.split("\n")[0]}); contents are kept in memory.`);
    const memory = new MemoryStore();
    for (const op of this.held) {
      if (op.gone) continue;
      if (op.kind === "write") memory.write(op.key, op.size, op.offset, op.data);
      else if (op.kind === "region") memory.writeRegion(op.key, op.size, op.region, op.data);
      else if (op.kind === "copy") memory.copyRegion(op.from, op.fromSize, op.fromRegion, op.key, op.size, op.region);
      else memory.delete(op.key);
    }
    this.held = [];
    this.writes.clear(); this.earlier.clear(); this.regions.clear(); this.handed.clear();
    this.memory = memory;
    try { this.worker?.terminate(); } catch { /* gone */ }
    this.worker = null;
    this.resolveReady();
  }

  private hold(op: Held): void {
    this.held.push(op);
    // while the worker is behind, what went is let go of here too
    if (this.dropped > 1024 && this.dropped * 2 > this.held.length) { this.held = this.held.filter((other) => !other.gone); this.dropped = 0; }
    if (!this.scheduled) { this.scheduled = true; queueMicrotask(() => { this.scheduled = false; this.send(); }); }
  }
  /** A held operation made needless: its bytes are let go of now, the operation when it would be handed over. */
  private drop(op: HeldWrite | HeldRegion): void {
    op.gone = true;
    op.data = NOTHING;
    this.dropped++;
  }
  /** Hands what is held to the worker: once the batch before is stored, or `now`. */
  private send(now = false): void {
    if (this.disposed || this.worker === null || !this.opened || (this.inFlight > 0 && !now)) return;
    const ops = this.held.filter((op) => !op.gone);
    // a large operation's copy is handed over as it is; the small ones lie one after the other in one buffer
    const own = (op: HeldWrite | HeldRegion): boolean => op.data.byteLength >= OWN_BUFFER_BYTES && op.data.byteOffset === 0 && op.data.byteLength === op.data.buffer.byteLength;
    let size = 0;
    for (const op of ops) if ((op.kind === "write" || op.kind === "region") && !own(op)) size += op.data.byteLength;
    // made before anything held is let go of: if there is no room for it, everything stays held
    const bytes = new Uint8Array(size);
    this.held = [];
    this.dropped = 0;
    this.writes.clear();
    this.earlier.clear();
    this.regions.clear();
    if (ops.length === 0) return;
    const batch: Op[] = [];
    const owned: ArrayBuffer[] = [];
    let at = 0;
    for (const op of ops) {
      if (op.kind === "delete") { batch.push({ kind: "delete", key: op.key }); continue; }
      this.handed.add(op.key);
      if (op.kind === "copy") { batch.push({ kind: "copy", from: op.from, fromRegion: op.fromRegion, key: op.key, size: op.size, region: op.region }); continue; }
      const length = op.data.byteLength;
      this.bytesWritten += length;
      const where = own(op) ? { at: 0, length, own: owned.push(op.data.buffer as ArrayBuffer) - 1 } : { at, length };
      if (where.own === undefined) { bytes.set(op.data, at); at += length; }
      batch.push(op.kind === "write"
        ? { kind: "write", key: op.key, size: op.size, offset: op.offset, ...where }
        : { kind: "region", key: op.key, size: op.size, region: op.region, ...where });
    }
    this.inFlight++;
    this.worker.postMessage({ kind: "batch", ops: batch, bytes: bytes.buffer, own: owned }, [bytes.buffer, ...owned]);
  }
  private async ask<T>(message: Record<string, unknown>): Promise<T | undefined> {
    if (!this.opened && this.memory === null) await this.ready;
    const worker = this.worker;
    if (worker === null) return undefined;
    this.send(true);
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      worker.postMessage({ ...message, id });
    });
  }

  write(key: string, size: number, offset: number, data: Uint8Array): void {
    if (this.disposed) return;
    if (this.memory !== null) { this.memory.write(key, size, offset, data); return; }
    this.keys.add(key);
    const op: HeldWrite = { kind: "write", key, size, offset, data: data.slice(), gone: false };
    this.hold(op);
    const list = this.writes.get(key);
    if (list === undefined || list[0]!.size !== size) {
      // writes held before a change of the image's size stay as they came, before it, where a delete still finds them
      if (list !== undefined) { const before = this.earlier.get(key); if (before === undefined) this.earlier.set(key, list); else before.push(...list); }
      this.writes.set(key, [op]);
      return;
    }
    // The held writes the new one overlaps, [first, last), lie next to each other. They go; what the first has before
    // the new one and what the last has after it are held again.
    const end = offset + op.data.byteLength;
    let first = 0, last = list.length;
    while (first < last) { const mid = (first + last) >> 1; const p = list[mid]!; if (p.offset + p.data.byteLength <= offset) first = mid + 1; else last = mid; }
    last = first;
    while (last < list.length && list[last]!.offset < end) last++;
    const placed: HeldWrite[] = [op];
    if (first < last) {
      const head = list[first]!, tail = list[last - 1]!, tailEnd = tail.offset + tail.data.byteLength;
      if (head.offset < offset) placed.unshift(this.part(head, head.offset, offset));
      if (end < tailEnd) placed.push(this.part(tail, end, tailEnd));
      for (let i = first; i < last; i++) this.drop(list[i]!);
    }
    list.splice(first, last - first, ...placed);
  }
  /** Holds the bytes [from, to) of a held write as a write of their own. */
  private part(op: HeldWrite, from: number, to: number): HeldWrite {
    const part: HeldWrite = { kind: "write", key: op.key, size: op.size, offset: from, data: op.data.slice(from - op.offset, to - op.offset), gone: false };
    this.hold(part);
    return part;
  }
  copyRegion(from: string, fromSize: number, fromRegion: Region, to: string, toSize: number, toRegion: Region): void {
    if (this.disposed) return;
    if (this.memory !== null) { this.memory.copyRegion(from, fromSize, fromRegion, to, toSize, toRegion); return; }
    this.keys.add(to);
    // The copy takes the source as the writes held so far leave it, and later writes to the destination come
    // after it: from here on no held operation of either image is made needless by a later one. They are
    // handed over as they are, in order, and so the worker has both images when a delete comes.
    for (const key of [from, to]) { this.writes.delete(key); this.earlier.delete(key); this.regions.delete(key); }
    if (this.keys.has(from)) this.handed.add(from);
    this.handed.add(to);
    this.hold({ kind: "copy", from, fromSize, fromRegion, key: to, size: toSize, region: toRegion, gone: false });
  }
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void {
    if (this.disposed) return;
    if (this.memory !== null) { this.memory.writeRegion(key, size, region, data); return; }
    this.keys.add(key);
    const op: HeldRegion = { kind: "region", key, size, region, data: data.slice(), gone: false };
    this.hold(op);
    const list = this.regions.get(key);
    // a box that is the whole image makes the boxes held before it needless
    const whole = region.x === 0 && region.y === 0 && region.z === 0 && region.width === region.levelWidth
      && region.height === region.levelHeight && region.depth * region.levelWidth * region.levelHeight * region.blockBytes === size;
    if (list === undefined || (whole && list.every((p) => p.size === size))) { for (const p of list ?? []) this.drop(p); this.regions.set(key, [op]); }
    else list.push(op);
  }
  async read(key: string): Promise<Uint8Array | undefined> {
    const answer = await this.ask<{ data: Uint8Array | null }>({ kind: "read", key });
    if (this.memory !== null) return this.memory.read(key);
    return answer?.data ?? undefined;
  }
  delete(key: string): void {
    if (this.disposed) return;
    if (this.memory !== null) { this.memory.delete(key); return; }
    if (!this.keys.delete(key)) return;
    for (const p of this.writes.get(key) ?? []) this.drop(p);
    for (const p of this.earlier.get(key) ?? []) this.drop(p);
    for (const p of this.regions.get(key) ?? []) this.drop(p);
    this.writes.delete(key);
    this.earlier.delete(key);
    this.regions.delete(key);
    // the worker hears of it only if it had the image
    if (this.handed.delete(key)) this.hold({ kind: "delete", key, gone: false });
  }
  async flush(): Promise<void> { await this.ask({ kind: "flush" }); }
  dispose(): void {
    if (this.disposed) return;
    const end = (): void => {
      const worker = this.worker;
      if (worker === null) { this.memory?.dispose(); return; }
      const id = this.nextId++;
      this.waiting.set(id, { resolve: () => worker.terminate(), reject: () => worker.terminate() });
      worker.postMessage({ kind: "dispose", session: this.session, id });
    };
    if (this.opened) { this.send(true); this.disposed = true; end(); return; }
    this.disposed = true;
    if (this.memory !== null) end(); else void this.ready.then(end);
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
