# wombat.rendering

WebGPU rendering layer for the Wombat TypeScript stack. Port of
Aardvark.Rendering's lower layers (RenderObject / RenderTask /
runtime / window) on top of WebGPU + wombat.shader. One published
package: `@aardworx/wombat.rendering`.

The scenegraph layer (declarative scene → RenderObjects) lives
**outside** this repo. This package stops at the RenderObject /
ScenePass / Runtime boundary.

Production-ready (`0.19.3`). On top of the base render layer it
ships a heap renderer fast-path: megacall encode (`O(buckets)` not
`O(draws)`), a single **paged `HeapStorage`** — one chunked GPU arena
holding ALL heap data (per-draw uniforms, attributes, AND index
arrays; the VS storage-decodes indices, so there is no separate index
buffer) with a best-fit freelist + pooled allocation + waste-triggered
compaction. A draw's whole group is placed on ONE page; scenes larger
than a single storage-buffer cap spread across pages (one sub-draw per
page, plain single-buffer gather — no shader-side chunk switch). A
`HeapStorage` can be **shared across heaps** (`createHeapStorage` +
`buildHeapScene({ storage })`) so e.g. a shadow pass and a color pass
dedupe common geometry once; compaction is store-owned and re-seats
every sharing scene. Plus: value-keyed multi-pipeline buckets, GPU
derived uniforms (registry / rule IR; inverses are CPU-precomputed
backward halves composed in reverse — the GPU never inverts) + derived
modes (pipeline-state as a function of uniforms, via a GPU partition
kernel), texture atlasing (tiers S/M/L, reactive residency), and
per-RenderObject instancing, and **heap-managed storage buffers**: a
RenderObject's host-backed `storageBuffers` that its effect declares
read-only (a baked bone table, a lookup table) live in the arena like
an attribute — one allocation per distinct aval, a `storage-ref` in the
draw header — and the shader's `Name[i]` / `Name[i].field` reads are
rewritten into arena loads in the vertex and the fragment stage (WGSL
element layout, bytes verbatim). GPU-backed or `read_write` storage
keeps the RO on the classic path; the scene-level `injectedStorage`
(OIT node pool) stays a real bucket binding.
**Uniform columns / tables** (`core/uniformColumn.ts`: `uniformColumn`,
`uniformTable`) batch uniforms that change together: one array behind
one aval holds a value (or a struct of several fields) per row, and a
draw supplies `column.at(i)` / `table.row(i)` as its uniform values.
A cell is an ordinary aval, so it works everywhere (classic path,
derived-uniform rules); the heap recognises it, stores the whole array
once in the arena and makes the draw's header point at its row — the
ref plus a per-draw byte offset (`localRefDeltas`), read by the
unchanged uniform loader. So effects stay untouched, column-backed and
plain draws share a bucket, and changing every value is one upload
with no aval evaluated or marked per draw.
**Frustum culling**: a RenderObject may carry `bounds` (an aval of a
box in the space of its Positions). That also declares that the shader
places it with the standard transforms only. Each frame a GPU pass
(`HEAP_CULL_WGSL`, in front of the scan) takes the box through the
draw's own ModelTrafo/ViewProjTrafo (or ModelViewProjTrafo) — read
through the header refs, so table-backed and derived matrices both
work — and the scan lets records outside the frustum emit nothing. The
draw stays resident. No `bounds` ⇒ always drawn; GPU-routed
(derived-modes) buckets are not culled yet.
**Atlas uploads of a frame** (`AtlasPool.beginUploadBatch` … `flushUploadBatch`, opened by the hybrid scene
around the heap update): writes to the pages are held and done at the flush, so each format's array grows once
however many pages the frame added, and the mip kernel's scratch is submitted and released in parts of
`ATLAS_UPLOAD_PART_BYTES` (32 MB). Scratch buffers and staging textures are destroyed right after their submit.
Open items live in `TODO.md`; the larger architectural threads are
tracked in `/mnt/box/notes/aardvark-wombat/wombat-todo.md`.

## Repository layout

```
packages/
└── rendering/   @aardworx/wombat.rendering
                 src/
                 ├── core/        types only — RenderObject, RenderTree,
                 │                Command, IBuffer/ITexture/ISampler,
                 │                AdaptiveResource, FramebufferSignature,
                 │                RenderContext, shader re-exports
                 ├── resources/   per-device preparers — prepareAdaptiveBuffer/
                 │                Texture/Sampler, prepareUniformBuffer,
                 │                compileRenderPipeline, prepareRenderObject,
                 │                prepareComputeShader, allocateFramebuffer,
                 │                generateMips, installShaderDiagnostics,
                 │                sourceMapDecoder
                 ├── commands/    per-encoder — clear, render, renderMany,
                 │                beginPassDescriptor
                 ├── runtime/     Runtime, compileRenderTask, ScenePass
                 │                (delta-driven walker), renderTo, copy;
                 │                heap renderer (heapScene/, derivedModes/,
                 │                derivedUniforms/, textureAtlas/, heap*.ts)
                 ├── window/      attachCanvas + runFrame
                 └── index.ts     re-exports everything

tests/         57 mock-GPU tests — invariants, cache hits, ordering, lifecycle
tests-browser/ 17 real-GPU tests — pixel correctness via copyTextureToBuffer
examples/
└── hello-triangle/   Vite + the wombat.shader plugin's inline marker workflow
```

Originally split into 5 packages (core / resources / commands /
runtime / window) — collapsed to 1 in 0.1.0. Internal imports inside
`packages/rendering/src/<sub>/` use relative paths
(`../core/index.js` etc.); the package's subpath exports surface
each subdir.

## Tooling

- `npm test` — vitest, 57 mock-GPU tests, ~2s.
- `npm run test:browser` — vitest browser mode, 17 real-GPU tests,
  ~4s. Needs Vulkan + system Chromium (configured in
  `vitest.browser.config.ts` with `executablePath: "/usr/bin/chromium"`).
  Playwright's bundled headless shell falls back to SwiftShader
  because it lacks a compositor.
- `npx vitest run --config vitest.browser.cdp.config.ts` — the same
  browser tests in an already running Chromium reached over CDP
  (`WOMBAT_CDP_URL`, default `http://127.0.0.1:9222`) instead of a
  launched headless one.
- `npm run test:all` — both.
- `npm run typecheck` — `tsc -b --noEmit`.
- `npm run build` — `tsc -b`.

The real-GPU tests are validated on NVIDIA RTX 5060 / Blackwell via
Vulkan. `probe-webgpu.test.ts` dumps the adapter info on every
browser-test run.

## Architecture

```
RenderObject ──► prepareRenderObject ──► PreparedRenderObject (cached on
   alist<…>                          (resources)   (effect.id, signature))
       │
       │ wrapped in RenderTree (Leaf/Ordered/Unordered/…)
       ▼
   Command (Render/Passes/Clear/Copy/Custom)
       │
   alist<Command> ──► Runtime.compile ──► RenderTask
                            (runtime)             (delta-driven walker)
                            │
                            ▼
                       per-frame: walk deltas, encode pass(es), submit
```

- **core types**: pure interfaces. No WebGPU calls.
- **resources**: per-`GPUDevice` preparers. Each lifts an
  `aval<source>` into an `AdaptiveResource<GPU…>` with explicit
  `acquire`/`release` ref-counting (Aardvark's `IResourceLocation<T>`
  story). Pipeline / module / bind-group caches keyed on
  `(effectId, signature)` and resolved handle identity.
- **commands**: stateless functions on a `GPUCommandEncoder`. Used
  by both the runtime walker and `renderTo`.
- **runtime**: `Runtime` wraps a device + caches; `compileRenderTask`
  builds a `ScenePass` per `Render` command (persistent walker —
  per-frame cost is O(deltas) + O(emitted-leaves), not O(tree)).
- **window**: canvas + rAF loop integrated with adaptive
  transactions via `markFrame()`.

- **Passes command**: `{ kind: "Passes", base, passes }` holds Render
  commands of which only the base is known ahead. The task updates the
  base's scene, then asks `passes()` for all of them in draw order and
  draws those, so a pass found while the base is evaluated is drawn in
  that frame (wombat.dom's `Sg.pass` behind adaptive containers). The
  scene of a pass no longer listed is disposed.

## ScenePass walker

Each `Render` command holds a persistent `ScenePass`. The walker
hierarchy mirrors the `RenderTree` shape:

- `EmptyWalker`, `LeafWalker`, `OrderedWalker`, `UnorderedWalker`
- `AdaptiveWalker` — subscribes to `aval<RenderTree>` and splices
  in a child node-walker on change.
- `OrderedFromListWalker` — subscribes to `alist<RenderTree>`,
  uses `MapExt<Index, NodeWalker>` so deltas in any position cost
  O(log n).
- `UnorderedFromSetWalker` — subscribes to `aset<RenderTree>`,
  emits leaves in arbitrary order (for the state-aware sort).

## Compute primitive

`prepareComputeShader(device, shader)` is **separate** from the
adaptive walker — Aardvark.GPGPU's pattern. The returned
`PreparedComputeShader` exposes `createInputBinding()` →
`ComputeInputBinding`, which is mutable and name-keyed:
`setUniform`, `setBuffer`, `setTexture`, `setStorageTexture`,
`setSampler`. Then `dispatch(binding, groups)` opens an encoder,
encodes the compute pass, submits, awaits — or `encode(encoder, …)`
for batched submission.

For many dispatches with different small uniforms, `ComputeBatch`
records them into few command buffers: each `dispatch(shader, binding,
groups)` snapshots the binding's uniform blocks into its own slot of
a per-batch uniform arena, so `setUniform` between dispatches works;
`submit()` cuts a command buffer, `read(buffer)` copies + submits +
maps, `writeBuffer` is ordered after the recorded work.

No `Compute` command in the alist. The runtime is rendering-only.

## In-place resources

`MutableTexture` / `MutableBuffer` (resources/gpuResources.ts) own a
GPUTexture / GPUBuffer that is written region by region
(`writeTextureRegion` / `writeBufferRange`) and are themselves
`aval<ITexture>` / `aval<IBuffer>`, so they bind like any texture or
buffer aval. Writes mark the aval in a microtask (pass
`notify: false` from inside a frame eval); `MutableBuffer.resize` /
`ensureCapacity` reallocate (contents kept) and change the value.
`readBuffer` / `readTextureRegion` read back to an `ArrayBuffer`.

## MSAA

`signature.sampleCount > 1` triggers the multisample path in
`allocateFramebuffer`: each color attachment becomes a multisample
texture (RENDER_ATTACHMENT only) plus a single-sample resolve
target (RENDER_ATTACHMENT | TEXTURE_BINDING). `IFramebuffer.colors`
is the multisample view, `IFramebuffer.resolveColors` is the
resolve view. `beginPassDescriptor` wires `resolveTarget`
automatically.

`attachCanvas({ sampleCount: 4 })` does the same for the canvas
swap chain — hidden multisample target, swap-chain texture as
resolve.

## Source maps

Stage compile errors are forwarded by `installShaderDiagnostics`
(via `getCompilationInfo()`) and decoded against
wombat.shader's v3 source maps via `decodePosition(map, line, col)`.
Multi-segment maps from the WGSL emitter give per-Expr granularity
inside lines.

## Durable device

`requestDurableDevice` (`@aardworx/wombat.rendering/durable`, `src/durable/`) hands out an object used as a
GPUDevice that survives the loss of the device underneath: every buffer, texture, pipeline etc. made from it is
a handle that gets its GPU object again on the next device, and the device object stays the same. The rule for
contents: what the CPU wrote is kept (a store plus an ordered log of queue writes); what the GPU wrote is not
read back and is empty after a loss, and `restored` (`durableOf(device).onRestored`) makes its owner draw
again. The frame loop, the heap scene and framebuffers do that by themselves. `keep(resource)` declares what
its owner cannot produce again (atlas pages, generated mips): then the written box is read back after every
write. `supply(buffer, contents)` declares the opposite for CPU writes: the owner still has the data, nothing
is copied or stored, and after a loss the buffer is filled from `contents()` before the log is done again;
`prepareAdaptiveBuffer` (host data) and `prepareUniformBuffer` do that, so streamed geometry costs nothing
extra. `forget(resource)` keeps nothing and leaves it empty until its owner writes again. What was written of a
level is tracked as boxes (up to 16, not one bounding box). A `copyTextureToTexture` into a kept texture is done
again in the store (`ContentStore.copyRegion`) when its entry leaves the log, not read back, where the store
stands for the source (not stale); what of the source is still unread goes on to the destination as unread. So
an atlas array that grows by copying is read back only where something new was written. `FileStore` hands
nothing to its worker before that has said it can store, and keeps the images in memory where the worker or the
file system is refused (`backing`). Tests:
`tests-browser/durable-*.test.ts`; `VITE_DURABLE=chaos|hard|hard-stored` runs the whole real-GPU
suite on a durable device with losses.

## WebGL2 backend

`requestWebGL2Device` (`@aardworx/wombat.rendering/webgl2`, `src/webgl2/`) hands out an object used as a
GPUDevice that draws with a WebGL2 context: for browsers without WebGPU (Linux in default configuration,
Firefox). Everything above it is the same code; `isGL(device)` / `shaderTargetOf(device)` (`core/backend.ts`)
are the few places that ask. Shader modules are WGSL, and the device translates them with wombat.shader
(WGSL front end → IR → GLSL ES 3.00 emitter; `webgl2/wgsl.ts`). One kernel is still GLSL written by hand: the
derived uniforms (`derivedUniforms/codegenGL.ts`, run by `kernelGL.ts`), see below.
Effects compile to GLSL with the same emitter (`//#wgl` pragma lines say what `@group/@binding` say,
`webgl2/shader.ts`).

- A STORAGE buffer is an unsigned-integer texture 4096 texels wide, read with texelFetch
  (`device.storageTexture(buffer)`; `ARENA_BUFFER` for four words a texel).
  One that is VERTEX or UNIFORM too also has a GL buffer, filled from the texture by transform feedback
  before a draw reads it when the GPU wrote the texture since (`GLDevice._refreshGl`). Not with INDEX.
- Compute pipelines and passes exist (`webgl2/compute.ts`): a compute shader is drawn. wombat.shader's
  `computeAsPoints` makes vertex + fragment modules on the IR, a draw of points for every place the shader
  writes (a write inside a loop is drawn once for every time it may run: from the loop's bounds, or the
  descriptor's extra member `maxLoopWrites`). An invocation reads back its own buffer writes (a log in the
  shader); what other invocations write in the same dispatch is not seen, nor own writes to storage textures.
  No atomics, no `var<workgroup>`.
- A buffer written inside FUNCTIONS of the shader is deferred: the kernel runs as a fragment pass that leaves
  its writes in scratch textures (address + word; for a buffer with four words a texel, texel + written-mask +
  its words), and points scatter them. Extra member `deferredWrites`: the entries an invocation may write, a
  number or one a buffer (default 64; 0 = this pipeline never writes that buffer). Only such a buffer may
  have four words a texel; nothing is copied for it.
- So `prepareComputeShader` / `ComputeBatch` and culling run their WebGPU code. The derived-uniform kernel does
  too when asked (it was run so, results equal), but is not used: as one shader NVIDIA's GLSL compiler takes
  5 to 30 s to link it (every rule arm inlined with its own df32 product) and a frame of 20k records took 2.7×
  as long on a Radeon 890M. `codegenGL.ts` (a row of a result a fragment, then a scatter) stays until the
  WGSL kernel shares the chain evaluation between its arms. Kernels that need atomics or workgroup memory on WebGPU have a second, gather form in WGSL that the
  WebGL2 path runs: the scan (`heapScene/scanGatherKernel.ts`, result in a `prefix` buffer of its own) and
  the derived-modes partition (`emitPartitionGatherKernel`). Mips and the atlas pyramid are drawn as
  triangles there (WGSL render shaders in `resources/mipGen.ts`, `textureAtlas/atlasMipGutterKernel.ts`).
- Heap effects: storage reads become texel fetches on the IR (`runtime/heapStorageLowering.ts`), the atlas
  and cube preludes are the WGSL ones through `wgslLibraryToGlsl`, and the megacall's vertex count is the
  device's `//#wgl limit` pragma (no indirect draw: the count stays on the GPU).
- Texture views: the sRGB twin of a 2D texture's format (a second storage, taken over byte for byte), and
  views of another dimension or of a part of the layers (a copy in that shape, `GLDevice._shape`).
- The durable device runs over it (`requestDurableDevice({ webgl2: … })`): a lost context is a lost device.
- A fragment stage that stores to a storage texture at its own pixel is drawn once without the stores and once
  onto each such texture (wombat.shader's `splitFragmentStores`; wombat.dom's fill passes). `layout: "auto"`
  pipelines give their bind group layouts from the shader.
- Not there: a fragment shader that WRITES a storage buffer (per-pixel lists for exact OIT, `injectedStorage`
  declared read_write). GLSL ES 3.00 has no such write. Cube-array views.

Tests: `VITE_BACKEND=webgl2 npx vitest run --config vitest.browser.cdp.config.ts` runs the real-GPU suite on
it, `--config vitest.browser.firefox.config.ts` in Firefox; `VITE_DURABLE=…` combines. Other machines' GPUs:
`tools/remote-bench/README.md`.

## Lifecycle

- `Runtime` auto-disposes when `device.lost` resolves; user-level
  avals (`cval`/`clist`/`cset`) survive. Recovery = construct a
  new Runtime from a new device and re-compile the same
  `alist<Command>`. Per-device caches use `WeakMap<GPUDevice, …>`
  so they re-key naturally.
- `MockGPU.simulateLost(...)` exposes a manually-resolvable
  `device.lost` for the auto-dispose test.
- `AdaptiveResource<T>.acquire()`/`release()` — ref-counted; first
  acquire calls `create()`, last release calls `destroy()`. The
  `derive()` helper produces a child resource that forwards
  acquire/release to its parent.

## Test imports

Tests import from one of two namespaces depending on what they need:

- **Public API tests** (e.g. `tests/render-attribute-reactivity.test.ts`):
  import from `@aardworx/wombat.rendering` (note the
  `.experimental` suffix — this is the workspace alias defined in
  `package.json`'s `dependencies`/`exports` map). Only symbols
  re-exported via the package's subpath exports are reachable.
  Subpaths: `/core`, `/resources`, `/commands`, `/runtime`, `/window`.
- **Internal tests** that need symbols not yet on the public surface
  (e.g. `tests/heap-atlas-mip.test.ts` importing `AtlasPool`,
  `tests/heap-eligibility.test.ts` importing `isHeapEligible`):
  import via direct relative paths from the test file:
  `../packages/rendering/src/core/<file>.js`,
  `../packages/rendering/src/runtime/<file>.js`. Use the `.js`
  extension; the TS resolver maps it back to the `.ts` source.

For browser-mode tests in `tests-browser/`, the same rules apply
relative to that directory.

When adding a new test, prefer the public-API path if the symbol
is exported. Otherwise reach into `../packages/rendering/src/...`
directly. Don't try to import from `@aardworx/wombat.rendering`
without the `.experimental` suffix — that resolves to the published
npm package, which is older than the workspace source and missing
work-in-progress symbols.

The internal-import convention is also why `bunx vitest run` works
without npm-publishing the workspace: vitest picks up the relative
paths via TypeScript's path resolution.

## Don'ts

- Don't add new packages or split this one. Subpath exports cover
  the granularity needs.
- Don't introduce a `Compute` command in the alist or wire
  `prepareComputeShader` into the walker. Compute is imperative on
  purpose (Aardvark.GPGPU shape).
- Don't change `Effect.id` semantics — the pipeline cache key
  depends on `(effect.id, signature)` being stable for unchanged
  shaders.
- Don't bypass `RenderContext.encoder` from inside an
  `AdaptiveResource.compute(token)` — that's the channel the
  runtime uses to thread the active encoder into resource
  preparation (e.g. mip generation, renderTo's inner pass).
- Don't `npm publish` from a dirty tree.
