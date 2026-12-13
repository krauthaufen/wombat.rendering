// The browser suite on the WebGL2 backend in Firefox (Playwright's build, headed, so that it has the GPU):
//   VITE_BACKEND=webgl2 DISPLAY=:0 npx vitest run --config vitest.browser.firefox.config.ts
// Firefox has its own WebGL implementation (Chromium's is ANGLE), and no WebGPU on Linux by default.

import { defineConfig, mergeConfig } from "vitest/config";
import base from "./vitest.browser.config.js";

const merged = mergeConfig(base, defineConfig({}));
merged.test.browser = {
  enabled: true,
  provider: "playwright",
  name: "firefox",
  headless: process.env.FF_HEADED ? false : true,
  // (its own port: vitest takes 5173 without noticing another dev server that holds it on the other address family)
  api: { host: "127.0.0.1", port: 63390, strictPort: true },
};
merged.test.include = process.env.WOMBAT_BENCH ? ["tests-browser/**/*.bench.ts"] : ["tests-browser/**/*.test.ts"];
merged.test.testTimeout = 120000;
export default merged;
