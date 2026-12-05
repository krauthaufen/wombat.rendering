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
  chain = chain.then(() => run(event.data)).catch((error) => postMessage({ id: event.data.id, error: String(error) }));
};
`;

// The bytes of a batch's operations lie one after the other in one buffer, which is handed over whole.
type Op =
  | { kind: "write"; key: string; size: number; offset: number; at: number; length: number }
  | { kind: "region"; key: string; size: number; region: Region; at: number; length: number }
  | { kind: "delete"; key: string };

/** Whether this context can keep a file store (workers and the origin private file system). */
export function fileStoreAvailable(): boolean {
  return typeof Worker !== "undefined" && typeof navigator !== "undefined" && navigator.storage !== undefined && typeof navigator.storage.getDirectory === "function";
}

/**
 * The store in the origin private file system. Writes are copied once on
 * the calling thread, gathered until the end of the task and handed to the
 * worker in one message; nothing else happens on the calling thread.
 */
export class FileStore implements ContentStore {
  private readonly worker: Worker;
  private readonly session: string;
  private ops: Op[] = [];
  private bytes = new Uint8Array(1 << 16);
  private used = 0;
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
    const url = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: "text/javascript" }));
    this.worker = new Worker(url);
    URL.revokeObjectURL(url);
    this.session = `s${Date.now().toString(36)}${Math.floor(Math.random() * 1e9).toString(36)}`;
    this.worker.onmessage = (event: MessageEvent) => {
      const message = event.data as { id?: number; error?: string; data?: Uint8Array | null };
      if (message.id === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      const waiting = this.waiting.get(message.id);
      if (waiting === undefined) { if (message.error !== undefined) console.error("[durable] store:", message.error); return; }
      this.waiting.delete(message.id);
      if (message.error !== undefined) waiting.reject(new Error(message.error)); else waiting.resolve(message);
    };
    // What a closed page left behind is removed here, by the next store opened in this origin (see the worker).
    this.worker.postMessage({ kind: "open", session: this.session });
  }

  private push(op: Op): void {
    if (this.disposed) return;
    this.ops.push(op);
    if (!this.scheduled) { this.scheduled = true; queueMicrotask(() => this.send()); }
  }
  /** Copy `data` into the batch; where it lies. */
  private take(data: Uint8Array): number {
    const at = this.used, end = at + data.byteLength;
    if (end > this.bytes.byteLength) {
      const grown = new Uint8Array(Math.max(end, this.bytes.byteLength * 2));
      grown.set(this.bytes.subarray(0, at));
      this.bytes = grown;
    }
    this.bytes.set(data, at);
    this.used = end;
    this.bytesWritten += data.byteLength;
    return at;
  }
  private send(): void {
    this.scheduled = false;
    if (this.ops.length === 0 || this.disposed) return;
    const ops = this.ops, bytes = this.bytes.buffer as ArrayBuffer, used = this.used;
    this.ops = [];
    // the next batch starts with room for one like this
    this.bytes = new Uint8Array(Math.max(1 << 16, Math.min(used, 16 << 20)));
    this.used = 0;
    this.worker.postMessage({ kind: "batch", ops, bytes }, [bytes]);
  }
  private ask<T>(message: Record<string, unknown>): Promise<T> {
    this.send();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id });
    });
  }

  write(key: string, size: number, offset: number, data: Uint8Array): void {
    if (this.disposed) return;
    this.keys.add(key);
    this.push({ kind: "write", key, size, offset, at: this.take(data), length: data.byteLength });
  }
  writeRegion(key: string, size: number, region: Region, data: Uint8Array): void {
    if (this.disposed) return;
    this.keys.add(key);
    this.push({ kind: "region", key, size, region, at: this.take(data), length: data.byteLength });
  }
  async read(key: string): Promise<Uint8Array | undefined> {
    const answer = await this.ask<{ data: Uint8Array | null }>({ kind: "read", key });
    return answer.data ?? undefined;
  }
  delete(key: string): void { if (this.keys.delete(key)) this.push({ kind: "delete", key }); }
  async flush(): Promise<void> { await this.ask({ kind: "flush" }); }
  dispose(): void {
    if (this.disposed) return;
    this.send();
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
