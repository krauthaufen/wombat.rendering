// An atlas upload batch is opened and flushed around every frame's uploads (hybridScene), and most frames upload
// nothing. Such a batch must not create a command encoder: WebKit counts command buffers that were created and never
// submitted and destroys the device at 1000 of them (Queue::commandBufferWithDescriptor), so an encoder finished
// without a submit, once per frame, loses the device after seconds in Safari.

import { describe, expect, it } from "vitest";
import { beginMipGutterBatch, submitMipGutterBatch } from "../packages/rendering/src/runtime/textureAtlas/atlasMipGutterKernel.js";

function fakeDevice() {
  const seen = { created: 0, finished: 0, submitted: 0 };
  const device = {
    createCommandEncoder: () => { seen.created++; return { finish: () => { seen.finished++; return {}; } }; },
    queue: { submit: (buffers: unknown[]) => { seen.submitted += buffers.length; }, onSubmittedWorkDone: () => Promise.resolve() },
  } as unknown as GPUDevice;
  return { device, seen };
}

describe("atlas upload batch", () => {
  it("creates no command encoder when nothing is encoded", () => {
    const { device, seen } = fakeDevice();
    for (let frame = 0; frame < 3; frame++) submitMipGutterBatch(device, beginMipGutterBatch(device));
    expect(seen).toEqual({ created: 0, finished: 0, submitted: 0 });
  });

  it("submits the one encoder its jobs encoded into", () => {
    const { device, seen } = fakeDevice();
    const batch = beginMipGutterBatch(device);
    expect(batch.enc).toBe(batch.enc);
    batch.jobs++;
    submitMipGutterBatch(device, batch);
    expect(seen).toEqual({ created: 1, finished: 1, submitted: 1 });
  });
});
