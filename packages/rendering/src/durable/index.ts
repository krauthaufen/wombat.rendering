// A WebGPU device that survives its loss (see device.ts).
export { requestDurableDevice, durableOf, Durable, DurableDevice, type DurableOptions, type RestoreInfo } from "./device.js";
export { MemoryStore, FileStore, fileStoreAvailable, type ContentStore, type Region } from "./store.js";
