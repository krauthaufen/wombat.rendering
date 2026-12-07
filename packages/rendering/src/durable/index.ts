// A WebGPU device that survives its loss (see device.ts).
export { requestDurableDevice, durableOf, keep, Durable, DurableDevice, type DurableOptions, type RestoreInfo } from "./device.js";
export { MemoryStore, FileStore, fileStoreAvailable, clearAbandonedStores, type ContentStore, type FileStoreOptions, type Region } from "./store.js";
