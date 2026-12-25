---
name: typegpu-kit
description: >-
  Use when building a WebGPU game, 3D scene or demo with @typegpu/kit, or changing code that imports it or one of its subpaths: frames and surfaces, scenes and hosts, passes and drawings, tables, lists, cameras, lighting and shadows, instances, glTF, post-processing, particles, text, the neighbour grid, picking, readback, testing. TypeGPU Kit is a set of GPU modules on TypeGPU that borrow the caller's root and record into the caller's encoder or passes, on the web and React Native. Use it alongside the typegpu skill, which covers TypeGPU itself.
metadata:
  library: '@typegpu/kit'
---

# Building on TypeGPU Kit

Read this file before writing GPU code and after compaction. Before each feature, read [Find it before you build it](#find-it-before-you-build-it). Links are relative to this file.

- Docs: Markdown in [docs](../../docs/index.md). Open each module's page under `../../docs/kit/` before using it; its card lists every option and member. [modules.md](../../docs/modules.md) gives each module's import, factories, options, ownership, recording methods and bindings; search it before the kit's source. Each declaration in `dist/` opens with its page and examples.
- Examples: [docs/examples](../../docs/examples/README.md) holds every example's source; each exports `createScene` for a host. The harness files its README names are the docs site's, not kit API. Copy an example's modules, frame and file layout, not its look: each picks techniques for its own scene. Before calling a look done, compare it with [the finished look](../../docs/recipes/lit-models.md) and try each stage it adds.
- TypeGPU itself: the `typegpu` skill, at `node_modules/typegpu/skills/typegpu/SKILL.md` in the project. It ships with TypeGPU and matches the installed version.
- Versions: [Versions](../../docs/setup.md#versions). On 0.x, patches are non-breaking and minors may change any API.

## Find it before you build it

Look up each feature here before writing it. Each line names its modules and a file to start from.

- Start
  - A project, a scene on a page: [set up a project](../../docs/setup.md#setting-up-a-project), [host a scene](../../docs/kit/web.md#hosting).
  - A scene on React Native: `useScene`, or `host` without React. For a callback result, pass a worklet or use `on: 'js'`; [on React Native](../../docs/kit/native.md#hosting-a-scene).
  - GPU work on a React Native worker, and values between runtimes: `runtimes`; [the runtime pieces](../../docs/kit/runtimes.md).
  - A host of your own: `hosting`; [a host of your own](../../docs/kit/web.md#a-host-of-your-own).
  - A submitted or discarded encoder: `frame.onSettle`; a completed tick, even idle: `frame.afterSubmit`; [after the submit](../../docs/kit/frames.md#after-the-submit).
  - Recording into an encoder you own without `frames.create`: `frames.manual()`; [an encoder you own](../../docs/kit/frames.md#an-encoder-you-own).
  - A frame-rate cap, such as a 30/60/max setting: `maxRate` on `frames.animate` or a host; [running the loop](../../docs/kit/frames.md#running-the-loop).
- Look
  - Many models, finished: shadows, occlusion, TAA and bloom in one file to copy, [look.ts](../../docs/recipes/lit-models/look.ts), which [the finished look](../../docs/recipes/lit-models.md) explains.
  - Sun shadows: `lighting` with `shadow`, or `lighting.sunShadow` alone, for any pipeline; [without a lighting](../../docs/kit/lighting.md#a-shadow-without-a-lighting).
  - Lamp shadows: `lighting.pointShadow`, given to `lighting.points` or read with `shading.lampShadowed`; [robot-arm](../../docs/examples/robot-arm/).
  - A still lamp's shadow layers, kept while no caster near it moves: [`redraw`](../../docs/kit/lighting.md).
  - Darker sky light in corners and creases, smooth without TAA (`ao.normal`, `reset()`): `ao`, shared with the lit pass; [ao](../../docs/kit/ao.md), [robot-arm](../../docs/examples/robot-arm/).
  - `ao` under an MSAA scene: it reads a single-sampled depth prepass you draw; [dominoes](../../docs/examples/dominoes/).
  - Smooth edges: `taa`; [survey-model](../../docs/examples/survey-model/).
  - TAA with packed history, a five-tap clamp, sharpening or an HDR ceiling: [choosing the resolve](../../docs/kit/taa.md#choosing-the-resolve).
  - TAA trails on newly visible surfaces or particles: `taa` with `disocclusion` or `reactive`, including source alpha; [newly visible surfaces](../../docs/kit/taa.md#newly-visible-surfaces).
  - Smooth edges for less work: `post.fxaa`; [fxaa](../../docs/kit/post.md#fxaa), [robot-arm](../../docs/examples/robot-arm/).
  - Glow, tone, colour and `beforeTone`: `bloom`, `tone`, `finish` and its `grade`; [finish](../../docs/kit/finish.md).
  - Light that adapts to the picture: `finish.exposure`; [adapting exposure](../../docs/kit/finish.md#adapting-exposure).
  - An effect of your own between them: `post.create` with `post.sample` and `post.texel`; [post](../../docs/kit/post.md).
  - What surfaces are made of: `materials`, from colours or a model's textures.
  - Sky, stars, light from the surroundings, pure `environment.sky`: `environment`, `environment.sunShown`; [kinetic](../../docs/examples/kinetic/).
  - Lamps, headlights and many small lights, also in a shader without a lighting: `lighting.points`; [night-market](../../docs/examples/night-market/), [dark scenes](../../docs/recipes/dark-scenes.md).
  - Screens, windows, softboxes and other glowing rectangles, with soft shadows from up to 4: `areaLights` in `lighting`'s `lights`, on `ao.normal`'s prepass; [area-lights](../../docs/examples/area-lights/).
  - Pure GPU shading helpers (`octEncode`, `octDecode`, `reconstructWorldPos`, `ggx`): `shading`; [shading](../../docs/kit/shading.md).
  - A lighting hook for only the renderers that read it: `things.renderer().pipe((cfg) => cfg.with(shading.fog, fog))`.
  - Depth of field: `dof`, or `dof.gather` folded into `finish.create` via `beforeTone`; [a single final pass](../../docs/kit/dof.md#a-single-final-pass), [hex-isle](../../docs/examples/hex-isle/).
  - Water: [fireworks/lake.ts](../../docs/examples/fireworks/lake.ts).
- Things in the scene
  - Many models with per-object colour or state: `meshPool`, `instances` with a kind; [hex-isle/isle.ts](../../docs/examples/hex-isle/isle.ts).
  - Per-vertex colours or other attributes: read `pool.extra` directly and pass them through `carry`; [mesh pool](../../docs/kit/meshes.md#mesh-pool).
  - An impostor, lace or traced surface of your own: `pool.add(shape, { surface })`; [a surface](../../docs/kit/meshes.md#a-surface-of-your-own).
  - Fewer triangles in the distance: `pool.lod(model, coarse, { from, fade })` with `cull: true`; [less detail with distance](../../docs/kit/instances.md#by-distance).
  - An instance hidden: a scale of 0; freed: `remove`.
  - Meshes that grow, sway or topple: a kind's `deform`, with `bounds` when culling; [forest/trees.ts](../../docs/examples/forest/trees.ts).
  - Thousands of objects, most off screen: `renderer({ cull: true })`; [forest](../../docs/examples/forest/).
  - Distant trees, crowds or props as cards: `impostors` (`@typegpu/kit/impostors`), as a level of `pool.lod`; [impostors](../../docs/kit/impostors.md), [quiver-trees](../../docs/examples/quiver-trees/).
  - Gaussian splats (SOG v2/v3, PLY, SPZ, `.splat`, `splats.from`, `splats.group`, GPU `edit`/`shade`): `splats` (`@typegpu/kit/splats`); [splats](../../docs/kit/splats.md), [turntable](../../docs/examples/turntable/).
  - Streamed multi-LOD Gaussian splats (`lod-meta.json`): `splats.readLod`, `splats.stream`; [streaming multi-LOD](../../docs/kit/splats.md#streaming-multi-lod-scenes), [splat-world](../../docs/examples/splat-world/).
  - A model whose files sit beside it: `gltf.load` (`@typegpu/kit/gltf`); [models in several files](../../docs/kit/gltf.md#models-in-several-files).
  - People, animals, walking characters, and a joint's place on the CPU or GPU: `poses` (`@typegpu/kit/poses`); [poses](../../docs/kit/poses.md), [night-market/people.ts](../../docs/examples/night-market/people.ts).
  - One animation from a file, on the CPU: `clips` with `named`, `sample`, `shift`, `mirror`, `lean`; [adapting clips](../../docs/kit/poses.md#adapting-clips).
  - A sword in a hand, one skeleton for many characters: `skins` with `attach`, `rebind`; [things held](../../docs/kit/poses.md#things-held), [skeletons/horde.ts](../../docs/examples/skeletons/horde.ts).
  - An arm that reaches, feet on the ground, inverse kinematics: `poses` with `solve`, `poses.placed` and `poses.place`; [joints of your own](../../docs/kit/poses.md#joints-of-your-own).
  - Wires, cables, outlines, paths: `lines`; [survey-model/contours.ts](../../docs/examples/survey-model/contours.ts).
  - Lines, joins and circles in a shader (`@typegpu/kit/geometry`): `polylineVariableWidth`, `lineVariableWidth`, `circle`; [lines](../../docs/kit/lines.md).
  - Trails: `trails`; [trails](../../docs/kit/trails.md), [solar-system/comets.ts](../../docs/examples/solar-system/comets.ts).
  - Smoke, sparks, dust, rain: `particles`, or `particles.sprites` over a list of some; [night-market/rain.ts](../../docs/examples/night-market/rain.ts).
  - Lit, soft or sorted particles: `shade` piped with `light.inject()`, `soft` or `order`; [particles](../../docs/kit/particles.md).
  - Labels in the world and CPU text layout: `text` (`text.font`, `text.read`, `text.typesetter`); [star-map/label.ts](../../docs/examples/star-map/label.ts).
  - A font baked at build time: `bake` from `@typegpu/kit/fontBaker`; [baking a font](../../docs/kit/text.md#baking-a-font).
  - A mesh or shader of your own: `meshes` (`@typegpu/kit/geometry`) and [passes](../../docs/kit/passes.md).
  - Pipelines of your own with `...pass.state`, or `depthReadOnly` with sampled depth: [passes](../../docs/kit/passes.md).
  - Flat target sets (`screen.hdr`, `hdr.$`, `targets.pair`), shared `bindings` and `images`: [targets](../../docs/kit/targets.md), [bindings](../../docs/kit/bindings.md).
  - A texture baked from a function of position: `images.baker`; [baker](../../docs/kit/images.md#baker).
  - A texture's mip levels and conservative odd-edge depth mips: `mipmaps`; [mipmaps](../../docs/kit/images.md#mipmaps).
  - A camera feed: `video` (`@typegpu/kit/video`); [video](../../docs/kit/video.md), [ember-mirror](../../docs/examples/ember-mirror/).
- Input
  - Turn, pan and zoom: `cameras.orbit` and `web.orbitControls`, or `cameras.turn` and `cameras.pan` from any drag.
  - Custom camera projection or zero-root view: `cameras.define` and `cameras.project`; [a view for a pass](../../docs/kit/cameras.md#a-view-for-a-pass).
  - Click, hover or exact-shape pick an object: `picker` (`pick`); [picker](../../docs/kit/picker.md), [dominoes/topple.ts](../../docs/examples/dominoes/topple.ts).
  - Rays through an off-axis or sheared projection: `cameras.custom`, `view.rayAt` and `cameras.rayOf`; [a camera of your own](../../docs/kit/cameras.md#a-camera-of-your-own).
  - The ground under the pointer: `web.pointer`, then `view.rayAt` and `cameras.hitHeight`.
  - DOM over a world point: `view.projectAt`, 0 to 1 across the surface, +y down, as `view.rayAt` takes.
- Simulation
  - Fixed steps and easing: `clock.fixedStep`, `clock.ease`, `clock.spring`; [clock](../../docs/kit/clock.md), [slime-mould](../../docs/examples/slime-mould/).
  - A sequence over frames: `coroutines` (`@typegpu/kit/coroutines`); [coroutines](../../docs/kit/coroutines.md).
  - Meshes moved by kernels: `instances`; [dominoes/dominoes.ts](../../docs/examples/dominoes/dominoes.ts).
  - Rows of your own on the GPU, or borrowed buffers via `table.view`: `table`; [platformer/critters.ts](../../docs/examples/platformer/critters.ts).
  - A kernel over live rows of a table, list, grid or buffer (`rows.each`, `rows.Live`): `rows`; [stampede/herd.ts](../../docs/examples/stampede/herd.ts).
  - Live rows gathered on the GPU, by group, with their indirect draws and dispatches: `lists`; [platformer/coins.ts](../../docs/examples/platformer/coins.ts).
  - States and transitions, stepped in a row of yours (`machines.step`, `machines.Row`) or on the CPU: `machines`; [skeletons/horde.ts](../../docs/examples/skeletons/horde.ts).
  - Neighbours, flocks, crowds (`sorted` rows): `grid`; [fishtank/school.ts](../../docs/examples/fishtank/school.ts).
  - Results and counters on the CPU (`readback.create`, `readback.batch`, `readback.counters`): `readback`; [readback](../../docs/kit/readback.md).
  - Sums, bounds or packed offsets across a workgroup's invocations: `workgroup`; [workgroup](../../docs/kit/workgroup.md).
  - Keys sorted with a payload, such as splats back to front: `sorter`; [sorter](../../docs/kit/sorter.md).
  - An effect you can scrub: compute it from seed and age, as in [scrubbed effects](../../docs/recipes/scrubbed-effects.md).
- Running well
  - WGSL by pipeline label: `log.shadersOf?.(label)` on `recordingRoot()`; [the log](../../docs/kit/testing.md#the-log).
  - A loading screen and scoped concurrency cap: `pipelines.compile`; [compiling](../../docs/kit/pipelines.md#compiling).
  - Device and portable binding limits: `pipelines.bindingsOf(pipeline, { limits: root.device.limits })`, `over` and `overPortable`; [bindings per stage](../../docs/kit/pipelines.md#bindings-per-stage).
  - A frame budget and dynamic render scale: `targets.resolution`; [resolution scale](../../docs/kit/targets.md#resolution-scale), [jelly-world](../../docs/examples/jelly-world/).
  - A value cached per key: `memo`.
  - Part of a large array uploaded: `buffer.write(typed.buffer, { endOffset })`.
  - Optional collection of many resources: [`owner`](../../docs/concepts/modules.md#collecting-with-an-owner).
  - GPU time per pass (`timer.writes(frame)`): `profiler`; [profiler](../../docs/kit/profiler.md).
  - Every pass and dispatch timed on the page or RN: `gpuDebug` (`@typegpu/kit/debug`), `GpuDebugPanel` (`@typegpu/kit/debug/gpuDebugPanel`); [GPU debug](../../docs/kit/gpu-debug.md).
  - Modules, pipelines, resources, frames and errors streamed to a tool: `observe` (`@typegpu/kit/debug/recording`); [observing](../../docs/kit/gpu-debug.md#observing-devices).
  - Frames timed from code (`@typegpu/kit/debug/recording`): `instrument`, `createRecorder`, `watchFrames`; [without the panel](../../docs/kit/gpu-debug.md#without-the-panel).
  - Pipelines, their bindings per stage and late compiles, counted: `census` (`@typegpu/kit/debug`); [census](../../docs/kit/pipelines.md#census).
  - Previous-frame transforms and vertex state for motion vectors: `history`; [history](../../docs/kit/history.md).

## The shape of a program

A program owns a root, a surface (`web.surface` or `native.surface`), a loop (`frames.create`) and `frames.animate`, which runs it:

```ts
const root = await tgpu.init();
const surface = web.surface(root, canvas);
// modules, buffers and pipelines: made once, here
const loop = frames.create(root, (frame) => {
  // passes and modules' recording methods, in order
  const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: surface.view(frame) } });
  pass.end();
});
frames.animate(loop);
```

The loop submits once. Modules take the pass, encoder or frame their methods name and never submit. When you manage your own encoder, wrap it in `frames.manual()` so `readback`, `profiler` and temporal modules settle on the same `Frame` protocol.

Export `createScene(root, surface, options)` for `web.host` or `useScene`. Return `frame`, drawing into `surface.view(frame)`, and optional `destroy`. DOM and input stay in the host. Use one `pipelines.compile([...])` list and one `for (const made of [...]) made.destroy()` loop for your textures, non-uniform buffers and modules.

Leave uniforms, samplers, bind groups, layouts and pipelines to the garbage collector.

## Structure your program

Split by system into files of 100 to 400 lines, as the examples do.

- `scene.ts` makes the shared pieces, such as the mesh pool, camera, lighting, passes and post-processing, adds each system's drawings and records the frame in order.
- Give each system, such as roads, lamps, traffic or water, its own file: a factory `create(root, …)` that takes the shared pieces it reads and returns its renderers or drawings, an `update` for the frame, and `destroy` if needed.
- Keep simulation and game rules free of GPU imports. A system writes instance rows and buffers when its state changes, not every frame.
- Put things that shade alike in one instance set, with per-object values in its kind's fields.
- Type a fill that several renderers share as `Inject`: `const fill: Inject = (cfg) => cfg.with(dayTime, timeUniform)`.

A module others reuse borrows the root, asks for the smallest protocol (`Produces<T>`, `Frame`, `cameras.View`, `rows.Live`, `Compile`), and frees only what it made. Accessors made in `create` close over the instance's own resources; `inject()` fills placeholders with `unfilled` defaults; swappable resources go in `bindings.layout(entries).bind(resources)` parts or sampled targets' own `$` and `part`. [Write a module](../../docs/tutorials/write-a-module.md) builds one.

## GPU code

- Write kernels as `tgpu.computeFn` with `workgroupSize` and a bounds check, then `createComputePipeline` and `dispatchWorkgroups`, rather than guarded compute pipelines.
- Your recording methods read `frame.encoder` on each call.
- Factories allocate, `pipelines.compile` compiles (thread `compile` through `initAsync(compile)`), frames record.
- Pass live textures as `Produces<T>` (`screen.hdr`, `pair.write`, `{ output: tex }`), never functions; hold the target, never its `output` or `view`, which a resize replaces.
- Take randomness and noise from `@typegpu/noise` (`randf`, `perlin2d`, `perlin3d`); never hand-write a hash.
- Store per-object values in buffers; captured constants create separate pipelines.
- Split uniforms by update rate and write settings only when they change. Keep evolving state on the GPU.
- An instance's members, such as `enemies.gpu`, `emit` or `add`, read it in any pipeline, two tables of one definition in one kernel. Pipe fills only into placeholders, hooks such as the camera and a definition's members: `root.pipe(module.inject())`, `passes.create(root, { color, camera: view }).pipe(light.inject())`, `tgpu.fn(f).pipe(other.inject())`.
- Describe a pass once with `passes.create(root, plan)` and `add` drawings to it. `pipe` returns a new pass or drawing; the last fill wins. Use `...pass.state` for pipelines of your own, and `only: 'color'` to leave motion and outputs alone.
- Keep vertex-moving state in `history`, or give its table or instances `history: true`; outputs reading last frame's vertices use `history.previously`.
- Read vertex-stage storage read-only: `buffer.as('readonly')`, table members like `boids.gpu.position(i)`, or `byStage(buffer)`.
- For portability, use at most 8 storage and 12 uniform buffers per stage. The device may allow more.
- A `grid` search that starts in a corner and stops early biases dense groups toward it.
- Write vector arithmetic as `a * b`, not `std.mul` and the like. Operators work only in `'use gpu'` functions; on the CPU, convert colours with `srgbToLinear` from `@typegpu/color`.
- Shift `u32` right with `>>>`; wrap a left-hand literal in `d.u32`: `d.u32(0x32) >>> corner`.
- Take `fwidth`, `dpdx`, `dpdy` before a per-pixel branch or `return`.
- Far from the origin, interpolate eye-relative positions for derivatives and noise.
- Write GPU methods as properties, `alive: (i) => { 'use gpu'; ... }`, not shorthand methods.
- `tsc` accepts three mistakes that resolving a shader reports. Copy a named vector, matrix or struct when you assign or return it: `agent.velocity = d.vec3f(velocity)`. Write a struct literal's fields in its schema's order. Hold constants a shader indexes in `tgpu.const(d.arrayOf(d.f32, n), values)`, as [solar-system/planets.ts](../../docs/examples/solar-system/planets.ts) does.

## Platforms

Before writing code for Safari, Firefox or React Native, read [platforms](../../docs/platforms.md). On React Native, import subpaths such as `@typegpu/kit/frames`, and flat helpers from theirs, such as `@typegpu/kit/inject`. Specialist modules live on subpaths: `@typegpu/kit/gltf`, `@typegpu/kit/video`, `@typegpu/kit/impostors`, `@typegpu/kit/splats`, `@typegpu/kit/coroutines`, `@typegpu/kit/poses`, `@typegpu/kit/geometry`, `@typegpu/kit/debug`.

## Testing

- Check shaders, bindings, variant fan-out and leaks without a GPU using `tgpu-inspect check <entry>` (from `typegpu-inspector`). Use `tgpu-inspect shot [--vs <ref>]`, `measure --vs <ref|variant>` (2560x1440 uncapped under `gpu-lock`), `peek [<target|buffer...>|--all]` (numeric stats, NaN%, auto-decoded buffers) and `dev` + `live` before writing throwaway browser or Dawn scripts.
- On `recordingRoot()` with `offscreenSurface()`, pin passes and pipelines, check that steady frames create nothing and compare `log.alive({ uniforms: false })` before creation and after `destroy()`.
- Run the frames a host or `animate` requests one at a time with `steppedSchedule()`.
- Compile WGSL on dawn.node with `gpuRoot()` from `@typegpu/kit/testing/dawn` (or `createDawnRoot()` and `settleDevice()` from `@typegpu/kit/testing/dawn-node` outside Vitest); fail on TypeGPU warnings with the `@typegpu/kit/testing/warnings` setup file.
