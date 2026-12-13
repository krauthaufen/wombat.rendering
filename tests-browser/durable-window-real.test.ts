// A durable device under the frame loop (real GPU): an idle canvas is
// drawn again after a loss, and the scene stays reactive.

// (first: on a browser without WebGPU this defines the GPU… constants the file uses)
import { isWebGL2Run } from "./_realGpu.js";
import { describe, expect, it } from "vitest";
import { AList, AdaptiveToken, HashMap, cval, transact } from "@aardworx/wombat.adaptive";
import { V4f } from "@aardworx/wombat.base";
import type { ClearValues, Command } from "@aardworx/wombat.rendering/core";
import { Runtime } from "@aardworx/wombat.rendering/runtime";
import { attachCanvas, runFrame } from "@aardworx/wombat.rendering/window";
import { MemoryStore, durableOf, requestDurableDevice } from "../packages/rendering/src/durable/index.js";

const until = async (what: string, done: () => boolean): Promise<void> => {
  for (let i = 0; i < 400 && !done(); i++) await new Promise((resolve) => setTimeout(resolve, 10));
  if (!done()) throw new Error(`timed out: ${what}`);
};
const idle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 150));

describe.skipIf(isWebGL2Run)("durable device: the frame loop", () => {
  it("draws an idle canvas again after a loss, and later changes still draw", async () => {
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const errors: string[] = [];
    device.onuncapturederror = (e) => errors.push(e.error.message);
    const canvas = document.createElement("canvas");
    canvas.width = 8; canvas.height = 8;
    document.body.appendChild(canvas);
    const window_ = attachCanvas(device, canvas, { colorAttachmentName: "color", format: "rgba8unorm" });
    const runtime = new Runtime({ device });
    const color = cval(new V4f(1, 0, 0, 1));
    let frames = 0;
    const loop = runFrame(window_, (token) => {
      const c = color.getValue(token);
      runtime.compile(window_.signature, AList.ofArray<Command>([
        { kind: "Clear", values: { colors: HashMap.empty<string, V4f>().add("color", c) } as ClearValues },
      ])).run(window_.framebuffer.getValue(token), token);
      frames++;
    }, { pacer: () => device.queue.onSubmittedWorkDone() });

    await until("the first frame", () => frames === 1);
    await idle();
    expect(frames).toBe(1);

    for (const immediate of [true, false]) {
      const before = frames, restores = durable.stats.restores;
      durable.simulateLoss(immediate);
      await until("the restore", () => durable.stats.restores === restores + 1);
      await until("the frame after the restore", () => frames > before);
      await idle();
      const settled = frames;
      transact(() => { color.value = new V4f(0, immediate ? 1 : 0.5, 0, 1); });
      await until("the frame after a change", () => frames === settled + 1);
    }
    // the runtime did not take the loss for the end of its device
    expect(errors).toEqual([]);
    loop.stop();
    window_.dispose();
    canvas.remove();
    device.destroy();
  }, 30000);
});

describe.skipIf(isWebGL2Run)("durable device: a framebuffer", () => {
  it("counts as changed after a loss, also when it was only read and never acquired", async () => {
    const { allocateFramebuffer } = await import("../packages/rendering/src/resources/framebuffer.js");
    const { createFramebufferSignature } = await import("../packages/rendering/src/resources/framebufferSignature.js");
    const device = await requestDurableDevice({ store: new MemoryStore() });
    const durable = durableOf(device)!;
    const signature = createFramebufferSignature({ colors: { outColor: "rgba8unorm" } });
    const framebuffer = allocateFramebuffer(device, signature, cval({ width: 4, height: 4 }));
    let draws = 0;
    const drawn = framebuffer.derive((value) => { draws++; return value; });
    drawn.getValue(AdaptiveToken.top);
    drawn.getValue(AdaptiveToken.top);
    expect(draws).toBe(1);
    durable.simulateLoss(true);
    await durable.whenLive();
    drawn.getValue(AdaptiveToken.top);
    expect(draws).toBe(2);
    device.destroy();
  }, 30000);
});
