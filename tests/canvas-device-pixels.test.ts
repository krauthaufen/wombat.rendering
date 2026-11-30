// attachCanvas sizes the swap chain at the canvas's device pixels. At a ratio above 1 a CSS box is often a fraction (a
// canvas 1256 device pixels high at 1.5 lays out 837 + 21/64 CSS pixels high), and that times the ratio, floored, is a
// device pixel short: the browser then stretches the backing into the box and resamples the whole frame.

import "./_mockGpu.js";
import { afterEach, describe, expect, it } from "vitest";
import { attachCanvas } from "../packages/rendering/src/window/canvas.js";

class FakeCanvas {
  width = 300;
  height = 150;
  clientWidth = 1426;
  clientHeight = 837;
  getContext() { return { configure() {}, unconfigure() {} }; }
}

const g = globalThis as Record<string, unknown>;
const saved = { HTMLCanvasElement: g.HTMLCanvasElement, ResizeObserver: g.ResizeObserver, window: g.window };
afterEach(() => {
  for (const [name, value] of Object.entries(saved)) {
    if (value === undefined) delete g[name];
    else g[name] = value;
  }
});

// The canvas attached with the window at `windowRatio`, `option` the ratio attachCanvas is given, and the size the
// browser's ResizeObserver reports for it: its CSS box and, where the browser has it, its device-pixel box.
let observed: unknown[] = [];
async function backing(windowRatio: number, option: number | undefined, css: [number, number], device?: [number, number], refusesBox = false) {
  observed = [];
  let report: ((entries: unknown[]) => void) | undefined;
  g.HTMLCanvasElement = FakeCanvas;
  g.ResizeObserver = class {
    constructor(callback: (entries: unknown[]) => void) { report = callback; }
    observe(_target: unknown, options?: { box?: string }) {
      if (refusesBox && options?.box === "device-pixel-content-box") throw new TypeError("unknown box");
      observed.push(options?.box);
    }
    disconnect() {}
  };
  g.window = { devicePixelRatio: windowRatio };
  const canvas = new FakeCanvas();
  const attachment = attachCanvas({} as GPUDevice, canvas as unknown as HTMLCanvasElement,
    { format: "bgra8unorm", ...(option === undefined ? {} : { devicePixelRatio: option }) });
  report!([{
    contentBoxSize: [{ inlineSize: css[0], blockSize: css[1] }],
    ...(device === undefined ? {} : { devicePixelContentBoxSize: [{ inlineSize: device[0], blockSize: device[1] }] }),
  }]);
  // Without requestAnimationFrame (Node) the resize runs as a microtask.
  await Promise.resolve();
  const size = (attachment.size as unknown as { force(): { width: number; height: number } }).force();
  attachment.dispose();
  return { canvas: [canvas.width, canvas.height], size: [size.width, size.height] };
}

describe("attachCanvas's backing at a device pixel ratio above 1", () => {
  it("is the canvas's device-pixel box at the window's own ratio", async () => {
    const result = await backing(1.5, undefined, [1426, 837 + 21 / 64], [2139, 1256]);
    expect(result.canvas).toEqual([2139, 1256]);
    expect(result.size).toEqual([2139, 1256]);
  });

  it("is the device-pixel box when the ratio given is the window's", async () => {
    const result = await backing(1.5, 1.5, [1426, 837 + 21 / 64], [2139, 1256]);
    expect(result.canvas).toEqual([2139, 1256]);
  });

  it("is the CSS box times the ratio, rounded, at a ratio other than the window's", async () => {
    // A ratio capped below the window's (2 here): the device-pixel box counts the window's pixels, not these.
    const result = await backing(2, 1.5, [1426, 837 + 21 / 64], [2852, 1675]);
    expect(result.canvas).toEqual([2139, 1256]);
  });

  it("is the CSS box times the ratio, rounded, where the browser has no device-pixel box", async () => {
    const result = await backing(1.5, undefined, [1426, 837 + 21 / 64]);
    expect(result.canvas).toEqual([2139, 1256]);
  });

  it("observes the device-pixel box at the window's own ratio, which can change while the CSS box stays", async () => {
    await backing(1.5, undefined, [1426, 837 + 21 / 64], [2139, 1256]);
    expect(observed).toEqual(["device-pixel-content-box"]);
  });

  it("observes the CSS box at another ratio, and where the browser refuses the device-pixel box", async () => {
    await backing(2, 1.5, [1426, 837 + 21 / 64], [2852, 1675]);
    expect(observed).toEqual([undefined]);
    const result = await backing(1.5, undefined, [1426, 837 + 21 / 64], undefined, true);
    expect(observed).toEqual([undefined]);
    expect(result.canvas).toEqual([2139, 1256]);
  });
});
