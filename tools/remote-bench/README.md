# Benchmark and browser suite on another machine's GPU

Start a browser on the machine with its CDP port open, then run from here through ssh forwards:

    ssh zephyrus '/tmp/wb-chrome.sh amd 9333 --ozone-platform=wayland'      # wb-chrome.sh copied there first
    tools/remote-bench/remote-run.sh zephyrus 9333 zephyrus-890m bench
    tools/remote-bench/remote-run.sh zephyrus 9333 zephyrus-890m suite-webgl2     # or suite-webgpu

Browser per GPU (2026-12):

- zephyrus (Linux), Radeon 890M: `wb-chrome.sh amd PORT --ozone-platform=wayland` (both APIs).
- zephyrus, RTX 4070: WebGPU `WB_VK_ONLY=1 wb-chrome.sh nvidia PORT --ozone-platform=wayland`,
  WebGL2 `wb-chrome.sh nvidia PORT --ozone-platform=x11` (in that one WebGPU is SwiftShader). Run the
  benchmark with `VITE_BENCH_BACKENDS=webgpu` and `=webgl2` respectively.
- ripperl (Windows, headless Edge over ssh): `wb-edge.ps1 -mode a -port PORT` is the Arc B580,
  `-extra "--force_low_power_gpu"` the RX 9060 XT.

`probe.cjs PORT` prints which GPU each API of the browser behind a forwarded port uses.

Firefox (no CDP): a Playwright browser server on the machine (`node serve.cjs PORT`, same Playwright
version as here, see serve.cjs), then `PW=1 tools/remote-bench/remote-run.sh zephyrus PORT zephyrus-firefox suite-webgl2`.
A Chromium without WebGPU (default flags on Linux): `NOGPU=1` skips the wait for an adapter.
Locally in Firefox: `VITE_BACKEND=webgl2 npx vitest run --config vitest.browser.firefox.config.ts`.
