// Shader-compile-error reporting on real GPU. Inject deliberately
// invalid WGSL via createShaderModule + installShaderDiagnostics
// and confirm we capture the compilation messages.

import { describe, expect, it } from "vitest";
import { installShaderDiagnostics } from "@aardworx/wombat.rendering/resources";
import { requestRealDevice, isWebGL2Run } from "./_realGpu.js";

describe("shader diagnostics — real GPU", () => {
  it("captures and forwards getCompilationInfo() errors", async () => {
    const device = await requestRealDevice();
    try {
      const errors: string[] = [];
      const warns: string[] = [];
      const logger = {
        error: (...a: unknown[]) => errors.push(a.map(String).join(" ")),
        warn:  (...a: unknown[]) => warns.push(a.map(String).join(" ")),
      };
      const bad = isWebGL2Run
        ? `#version 300 es\nprecision highp float;\nvoid main() {\n    not_a_real_function();\n    gl_Position = vec4(0.0);\n}\n//#wgl stage vertex\n`
        : `@vertex fn main() -> @builtin(position) vec4<f32> { not_a_real_function(); return vec4<f32>(); }`;
      const m = device.createShaderModule({ code: bad });
      installShaderDiagnostics(m, bad, { label: "bad", logger });

      // getCompilationInfo is async — wait for it to settle.
      const info = await m.getCompilationInfo();
      // (the message names the line of the code the error is on)
      const at = info.messages.find(x => x.type === "error")!;
      expect(bad.split("\n")[at.lineNum - 1]).toMatch(/not_a_real_function/);
      // Give the .then() in installShaderDiagnostics a microtask to flush.
      await new Promise(r => setTimeout(r, 0));

      expect(errors.length).toBeGreaterThan(0);
      expect(errors.join("\n")).toMatch(/bad/);
    } finally {
      device.destroy();
    }
  });
});
