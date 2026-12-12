// An AdaptiveResource's value belongs to one stretch of being acquired.
// What a read computed while nobody held it, or before the last release,
// is not served afterwards: the first read after an acquire, and after a
// last release, computes again. Derived resources follow their parent.

import { describe, expect, it } from "vitest";
import { AdaptiveToken } from "@aardworx/wombat.adaptive";
import { AdaptiveResource } from "../packages/rendering/src/core/adaptiveResource.js";

class Counted extends AdaptiveResource<string> {
  generation = 0;
  computes = 0;
  protected create(): void { this.generation++; }
  protected destroy(): void { /* nothing to free */ }
  compute(_t: AdaptiveToken): string { this.computes++; return this.isActive ? `live ${this.generation}` : "idle"; }
}

const top = AdaptiveToken.top;

describe("AdaptiveResource — the value across acquire and release", () => {
  it("a read before the acquire is not served after it", () => {
    const r = new Counted();
    expect(r.getValue(top)).toBe("idle");
    r.acquire();
    expect(r.getValue(top)).toBe("live 1");
  });

  it("a read before the last release is not served after it, nor after the next acquire", () => {
    const r = new Counted();
    r.acquire();
    expect(r.getValue(top)).toBe("live 1");
    r.release();
    expect(r.getValue(top)).toBe("idle");
    r.acquire();
    expect(r.getValue(top)).toBe("live 2");
  });

  it("a second acquire and a release that is not the last leave the value alone", () => {
    const r = new Counted();
    r.acquire();
    r.getValue(top);
    r.acquire();
    r.release();
    r.getValue(top);
    expect(r.computes).toBe(1);
  });

  it("a derived resource follows its parent", () => {
    const r = new Counted();
    const d = r.derive((v) => `<${v}>`);
    expect(d.getValue(top)).toBe("<idle>");
    d.acquire();
    expect(d.getValue(top)).toBe("<live 1>");
    d.release();
    expect(d.getValue(top)).toBe("<idle>");
    d.acquire();
    expect(d.getValue(top)).toBe("<live 2>");
  });
});
