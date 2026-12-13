// The backend benchmark (tests-browser/backends.bench.ts) in a Chromium reached over CDP:
//   WOMBAT_CDP_URL=http://127.0.0.1:9222 npx vitest run --config vitest.bench.cdp.config.ts
// For a browser on another machine, forward its CDP port here and this server's port
// (WOMBAT_BENCH_PORT, default 63400) there, so that the page is `localhost` on both sides.

import { defineConfig, mergeConfig } from "vitest/config";
import base from "./vitest.browser.cdp.config.js";

const merged = mergeConfig(base, defineConfig({
  test: {
    testTimeout: 600000,
    browser: { api: { host: "127.0.0.1", port: Number(process.env.WOMBAT_BENCH_PORT ?? "63400"), strictPort: true } },
  },
}));
if (process.env.WOMBAT_PW_WS) merged.test.browser.name = "firefox";
merged.test.include = (process.env.WOMBAT_BENCH_SUITE ? ["tests-browser/**/*.test.ts"] : ["tests-browser/**/*.bench.ts"]);
export default merged;
