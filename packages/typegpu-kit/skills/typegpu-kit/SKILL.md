---
name: typegpu-kit
description: >-
  Use when building a WebGPU game, 3D scene or demo with @typegpu/kit, or changing code that imports it or one of its subpaths: frames and surfaces, scenes and hosts, passes and drawings, tables, lists, cameras, lighting and shadows, instances, glTF, post-processing, particles, text, the neighbour grid, picking, readback, testing. TypeGPU Kit is a set of GPU modules on TypeGPU that borrow the caller's root and record into the caller's encoder or passes, on the web and React Native. Use it alongside the typegpu skill, which covers TypeGPU itself.
metadata:
  library: '@typegpu/kit'
---

# Building on TypeGPU Kit

Read this file before writing GPU code and after compaction. Paths here start at the kit's docs, `../../docs/` from this file. Read in this order and stop when you can write the code:

1. The whole program nearest your task, in `programs/`. Each is one file under 150 lines, tested, that exports `createScene` for a host. Copy it and change it.
2. The index line for each feature you add, and the part of the guide it names. A guide page lists its parts, a file each.
3. The module's card, `api/instances.md`: the module joined to a shader or pass of your own, then every option, member and default as TypeScript, with what it records and binds. `modules.md` lists them all.
4. An example, `examples/`, for technique at full size. Copy its modules and frame, not its look.

Search `docs/` for a word you know from elsewhere, such as skybox or raycast, before the kit's source. TypeGPU itself: the `typegpu` skill, `node_modules/typegpu/skills/typegpu/SKILL.md`. On 0.x, patches are non-breaking and minors may change any API.

## Find it before you build it

- Programs
  - A full-screen shader: `programs/full-screen-shader.ts`. A lit mesh with a sun shadow: `programs/lit-box.ts`.
  - The frame to grow, HDR with shadow, bloom and `finish`: `programs/finished.ts`. With occlusion and TAA too: `recipes/lit-models/look.ts`.
  - Click, hover or raycast to select an object: `programs/click-to-select.ts`.
  - A glTF character, skeletal animation clips and their crossfade: `programs/character.ts`.
  - A first-person (FPS) camera that walks: `programs/first-person.ts`.
  - A HUD score in the corner of the screen, a name label (billboard) over each thing: `programs/labels-and-hud.ts`.
  - Glass and transparent things, an HDRI or baked sky as skybox and light: `programs/glass-and-sky.ts`.
  - Glass that bends and blurs what is behind it (refraction, transmission): `programs/frosted-glass.ts`.
  - A spot light with a cone, a moving lamp, their shadows, night: `programs/lamps-at-night.ts`.
  - Meshes moved by a compute shader that reads its neighbours (boids, crowd): `programs/flock.ts`.
  - Particles that swirl: `programs/swirl.ts`. Bursts of sparks that bounce and leave trails: `programs/sparks.ts`.
  - A colour grade, vignette and a PNG screenshot of the frame: `programs/grade-and-screenshot.ts`.
- Start
  - A project: `setup/setting-up-a-project.md`. A scene on a page: `web.host`; `kit/web/hosting.md`.
  - A scene in a React Native component: `useScene`, or `host` without React; `kit/native/hosting-a-scene.md`. For a callback result, pass a worklet or use `on: 'js'`.
  - GPU work on a React Native worker, values between runtimes: `runtimes`; `kit/runtimes.md`.
  - A host of your own: `hosting`; `kit/web/a-host-of-your-own.md`.
  - Work after the submit: `frame.onSettle` for a submitted or discarded encoder, `frame.afterSubmit` for a completed one; `kit/frames/after-the-submit.md`.
  - An encoder you own, without `frames.create`: `frames.manual()`; `kit/frames/an-encoder-you-own.md`.
  - Pause, step, or cap the frame rate with `maxRate` on `frames.animate` or a host: `kit/frames/running-the-loop.md`.
- Look
  - Sun shadows, near and far with `cascades`: `lighting` with `shadow`; `kit/lighting/shadows.md`, `kit/lighting/cascades-fitted-to-the-view.md`.
  - Shadow edges that soften with distance: `shading.softSun`. A sun shadow for a pipeline without a lighting: `lighting.sunShadow`; `kit/lighting/your-own-sun-shadow.md`.
  - Lamps from a table: `lighting.points` in `lights`; `kit/lighting/point-lights.md`, `examples/night-market/`. Their shadows: `lighting.pointShadow`; `kit/lighting/point-and-spot-shadows.md`.
  - Lamps in a shader of your own, without a lighting: `lighting.points`; `kit/lighting/lamps-in-a-shader-without-a-lighting.md`.
  - Many small lights: the `candidates` of `lighting.points`; `kit/lighting/only-the-lights-that-reach.md`, `recipes/dark-scenes.md`. A still lamp's shadow, kept: `redraw`; `kit/lighting/caching-still-shadows.md`.
  - Fog in one colour, by direction or into the sky, daylight: `lighting` settings, `shading.fogIn` and `sky.fog`; `kit/lighting/daylight-fog-and-fixed-options.md`.
  - Glowing rectangles that light the room, such as screens, windows and neon: `areaLights` in `lights`; `kit/area-lights.md`, `examples/area-lights/`.
  - Reflections and soft light from an `.hdr`, six images, a sky or a studio: `environment`; `kit/environment.md`, `examples/kinetic/`.
  - A sky behind the scene, sun by the hour, stars, or a studio without a file: `skies`; `kit/skies.md`, `examples/skeletons/`.
  - Dark corners and creases (SSAO): `ao`; `kit/ao.md`, `examples/robot-arm/`. Under MSAA it reads a depth prepass you draw: `examples/dominoes/`.
  - Smooth edges: MSAA is `samples: 4` in `targets.create`; `taa` for shading too; `kit/taa.md`, `examples/survey-model/`; `post.fxaa` for less work; `kit/post.md`.
  - Ghost trails behind moving things under `taa`: `motion`, `reactive`; `kit/taa/translucent-and-dithered-drawings.md`.
  - Glow: `bloom`; `kit/finish/how-bloom-blurs.md`. Tone curves, ACES or AgX: `tone`, `finish`; `kit/finish/tone-curves.md`. A grade: `finish` with `grade`; `kit/finish.md`.
  - Auto exposure: `finish.exposure`; `kit/finish/adapting-exposure.md`. Depth of field: `dof`; `kit/dof.md`, `examples/hex-isle/`.
  - An effect of your own, such as motion blur, outlines, sharpening or grain: `post.picture` keeps a picture others read, `post.create` draws where you say, `finish`'s `grade` comes last; `kit/post.md`, `programs/screen-effects.ts`.
  - A surface's colours or a model's textures: `materials`; `kit/lighting/what-a-surface-is-made-of.md`. Your own lighting model, `octEncode`, `ggx`: `shading`; `kit/shading.md`.
  - A lighting hook for one renderer: `renderer.pipe((cfg) => cfg.with(shading.fog, fog))`; `kit/shading/your-own-shading.md`.
  - Water: `examples/fireworks/lake.ts`.
- Things in the scene
  - Many meshes, each with its own colour or state: `meshPool`, `instances`; `kit/instances.md`, `kit/instances/rows.md`, `examples/hex-isle/isle.ts`.
  - An instance hidden: a scale of 0; freed: `remove`. Fields, motion or material of your own per instance, swaying meshes: `instances.define`; `kit/instances/kinds.md`, `examples/forest/trees.ts`.
  - Instances moved from a compute shader (`transform: 'device'`): `instances`; `kit/instances/rows-driven-by-your-kernels.md`.
  - Objects outside the camera skipped: `renderer({ cull: true })`; `kit/instances/culling.md`. Simpler meshes with distance (LOD): `pool.lod`, with `cull`; `kit/instances/by-distance.md`.
  - Distant trees and crowds as cards: `impostors` (`@typegpu/kit/impostors`), a level of `pool.lod`; `kit/impostors.md`, `examples/quiver-trees/`.
  - Sprites, sprite sheets, billboards, 2D cards, tiles, health bars, HUD panels: `quads` in `passes.drawing`; `kit/quads.md`, `programs/cards-2d.ts`, `programs/sprite-crowd.ts`.
  - Rounded corners, circles, borders and other 2D shapes with smooth edges: `quads.fill` and `quads.stroke` over a distance from `@typegpu/sdf`; `kit/quads.md`.
  - Cut-out cards with depth and shadows, such as trees: `quads.along` with `cutout`; `programs/tree-cards.ts`.
  - Triangles that change, such as a terrain chunk: a drawing over a buffer your kernel writes; `kit/meshes/standalone-shapes-baking-and-sprites.md`. Vertex attributes of your own: a buffer in the pool's order; `kit/meshes/extra-vertex-attributes.md`.
  - A traced, lace or billboard surface of your own on some meshes of a pool: `pool.add(shape, { surface })`; `kit/meshes/a-surface-of-your-own.md`.
  - A `.glb` or `.gltf` file: `gltf.load` (`@typegpu/kit/gltf`); `kit/gltf.md`. Draco: `gltf.draco`; `kit/gltf/draco-meshes.md`.
  - Animation layers, where a joint is: `poses` (`@typegpu/kit/poses`); `kit/poses.md`, `kit/poses/where-a-joint-is.md`, `examples/night-market/people.ts`.
  - One animation from a file, sampled, trimmed or mirrored without a GPU: `clips`; `kit/poses/adapting-clips.md`.
  - A sword in a hand, one skeleton for many characters: `skins` with `attach`, `rebind`; `kit/poses.md`, `examples/skeletons/horde.ts`.
  - Feet on uneven ground, an arm that reaches (IK), a head that looks: `poses` with `solve`, `poses.reach`, `poses.aim`; `kit/poses/joints-of-your-own.md`.
  - A Gaussian splat capture: `splats` (`@typegpu/kit/splats`); `kit/splats.md`, `examples/turntable/`. Streamed: `splats.stream`; `kit/splats/streaming-multi-lod-scenes.md`.
  - Smoke, sparks, dust, rain: `particles`; `kit/particles.md`, `examples/night-market/rain.ts`. Only some, or drawn by your own shader: `kit/particles/the-pool.md`. Lit, soft or sorted: `kit/particles/lit-by-the-scene.md`.
  - Ribbons behind moving things: `trails`; `kit/trails.md`, `examples/solar-system/comets.ts`.
  - Wires, outlines, paths: `lines`; `kit/lines.md`, `examples/survey-model/contours.ts`. In a shader: `lineVariableWidth`, `polylineVariableWidth` (`@typegpu/kit/geometry`).
  - Text: `text`; `kit/text.md`, `examples/star-map/label.ts`. A font baked from a TTF: `bake` (`@typegpu/kit/fontBaker`); `kit/text/baking-a-font.md`.
  - A web or system font without a build step, or characters the shipped font lacks: `text.canvas`, `text.bake`; `kit/text/a-font-without-a-build-step.md`.
  - A texture from an image file: `images`; `kit/images.md`. Tiling and cube maps: `kit/images/colour-or-data.md`. Baked from a function: `images.baker`; `kit/images/baker.md`. Mip levels: `mipmaps`; `kit/images/mipmaps.md`.
  - A webcam or video texture: `video` (`@typegpu/kit/video`); `kit/video.md`, `examples/ember-mirror/`.
  - Your own vertex and fragment functions in the scene pass: `passes.drawing`; a pipeline of your own there: `...pass.state`; `kit/passes/drawings.md`, `kit/passes/compound-drawings.md`.
  - Render targets that follow the canvas size, in pairs or per level: `targets`; `kit/targets.md`. Resources that are swapped: `bindings`; `kit/bindings.md`.
- Input
  - Orbit, pan and zoom with the mouse or fingers: `cameras.orbit`, `web.orbitControls`; `kit/cameras/orbit-controls.md`.
  - Held keys (WASD, arrows) and on-screen buttons: `web.keys`; `kit/web/keys.md`. A follow camera, a cutscene's shot, a switch between views: `cameras.aim`; `kit/cameras/orbiting-and-moving.md`.
  - A projection of your own, such as orthographic: `cameras.custom`, `cameras.define`; `kit/cameras/a-camera-of-your-own.md`.
  - The object under the pointer: `picker`; `kit/picker.md`, `examples/dominoes/topple.ts`.
  - The ground under the pointer: `web.pointer`, `view.rayAt`, `cameras.hitHeight`; `kit/cameras/on-the-cpu.md`. HTML such as a tooltip over a world point: `view.projectAt`.
- Simulation
  - Physics at a fixed timestep: `clock.fixedStep`; `kit/clock.md`, `examples/slime-mould/`. Easing and springs: `clock.ease`, `clock.spring`; `kit/clock/a-value-per-step.md`.
  - A tween, timeline, cutscene or sequence that waits: `coroutines` (`@typegpu/kit/coroutines`); `kit/coroutines.md`. Pause and slow motion: `kit/clock/a-game-loop.md`.
  - Rows of your own on the GPU, or borrowed with `table.view`: `table`; `kit/table.md`, `examples/platformer/critters.ts`.
  - A kernel that runs once per live row of a table, list, grid or particle system: `rows.each`; `kit/rows.md`, `examples/stampede/herd.ts`.
  - Lists a kernel fills (`append` gives the entry), drawn or dispatched indirectly: `lists`; `kit/lists.md`, `examples/platformer/coins.ts`. States such as idle and chase per row: `machines`; `kit/machines.md`, `examples/skeletons/horde.ts`.
  - Neighbours within a radius: `grid`; `kit/grid.md`, `examples/fishtank/school.ts`. Keys sorted with a payload: `sorter`; `kit/sorter.md`.
  - GPU results, counts and scores on the CPU: `readback`, `readback.counters`; `kit/readback.md`, `kit/readback/counters.md`.
  - Sums and offsets across a workgroup: `workgroup`; `kit/workgroup.md`. An effect you can scrub: `recipes/scrubbed-effects.md`.
- Running well
  - A loading bar while pipelines compile: `pipelines.compile`; `kit/pipelines/compiling.md`. Too many buffers in a stage: `pipelines.bindingsOf`; `kit/pipelines/bindings-per-stage.md`.
  - A scene, level or part compiled and freed in one call each: `scope`, the root a host gives a scene; `kit/pipelines/scope.md`.
  - Targets a pass leaves unstored, to save a phone's bandwidth: `passes`, with `record(frame, { discard: ['depth'] })`; `kit/passes.md`, `kit/targets/transient-targets.md`.
  - Dynamic resolution, a lower render scale when the GPU is slow: `targets.resolution`; `kit/targets/resolution-scale.md`, `examples/jelly-world/`.
  - GPU time per pass on the page: `gpuDebug` (`@typegpu/kit/debug`), on React Native `GpuDebugPanel`; `kit/gpu-debug.md`. In code: `profiler`; `kit/profiler.md`.
  - Pipelines and late compiles counted: `census` (`@typegpu/kit/debug`); `kit/pipelines/census.md`. Frames and devices recorded for a tool: `observe`, `createRecorder` (`@typegpu/kit/debug/recording`); `kit/gpu-debug/observing-devices.md`.
  - Last frame's vertices for motion vectors: `history`; `kit/history.md`. A value per key: `memo`.
  - A shader or scene tested in Vitest without a browser: `@typegpu/kit/testing`; `kit/testing.md`. A missing fill and other errors: `concepts/modules/errors-and-their-causes.md`; `cameras.current` wants `camera: view` or `view.inject()`.

## Join modules to your own code

A module is a piece of your frame. Join it first, as the start of its card does, then set options. It joins in three places:

- Your shader calls its `'use gpu'` members, such as `occlusion.at(position)` of an `ao`, with its `inject()` in your pipeline.
- Your function fills its hook: `material` of a kind, `grade`, `ambient`, `attenuation`, `shade`.
- Your pass or `passes.drawing` stands beside its `record` or `drawing` in the frame.

When no option fits, write the function or pass.

## The shape of a program

A host such as `web.host(createScene, { canvas, options })`, or your own page, owns the root, surface and loop; DOM and input stay there. `createScene(root, surface, options)` makes everything once from its `root`, a `Scope`, awaits `root.compile()` and returns `frame`. Record a frame in this order, leaving out what you lack:

```ts
frame(frame: Frame) {
  view.update(frame.dt);
  const compute = frame.encoder.beginComputePass();
  // figures.animate, simulation steps, cells.sort, hits.pick
  compute.end();
  light.shadow.record(frame); // everything added to it
  prepass.record(frame);
  occlusion.record(frame);
  scene.record(frame); // in the order added: opaque, sky, translucent
  smooth.record(frame); // taa
  glow.record(frame);
  final.record(frame, surface.view(frame));
}
```

The loop submits once. Modules take the pass, encoder or frame their methods name and never submit. The host frees what `root` made: write no compile list and no `destroy`. Give it anything else with `root.add(item)`, and make a part you replace or free early from its own `scope(root)`. With a plain root, use `pipelines.compile([...])` and each module's `destroy`.

## Structure your program

Split by system into files of 100 to 400 lines, as the examples do.

- `scene.ts` makes the shared pieces, such as the mesh pool, camera, lighting, passes and post-processing, adds each system's drawings and records the frame in order.
- Give each system, such as roads, lamps, traffic or water, its own file: a factory `create(root, …)` that takes the shared pieces it reads and returns its renderers or drawings, and an `update` for the frame.
- Keep simulation and game rules free of GPU imports. A system writes instance rows and buffers when its state changes, not every frame.
- Put things that shade alike in one instance set, with per-object values in its kind's fields.
- Type a fill that several renderers share as `Inject`: `const fill: Inject = (cfg) => cfg.with(dayTime, timeUniform)`.

A module others reuse borrows the root, asks for the smallest protocol (`Produces<T>`, `Frame`, `cameras.View`, `rows.Live`, `Compile`), and frees only what it made: `concepts/modules/writing-a-module.md`.

## GPU code

- Write a kernel over live rows with `rows.each`, and others as `tgpu.computeFn` with `workgroupSize` and a bounds check, not as guarded compute pipelines.
- Your recording methods read `frame.encoder` on each call.
- Factories allocate, `root.compile` compiles (in a module, thread `compile` through `initAsync(compile)`), frames record.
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
- `tsc` accepts three mistakes that resolving a shader reports. Copy a named vector, matrix or struct when you assign or return it: `agent.velocity = d.vec3f(velocity)`. Write a struct literal's fields in its schema's order. Hold constants a shader indexes in `tgpu.const(d.arrayOf(d.f32, n), values)`, as `examples/solar-system/planets.ts` does.

## Platforms

Before writing code for Safari, Firefox or React Native, read `platforms.md`. On React Native, import subpaths such as `@typegpu/kit/frames`, and flat helpers from theirs, such as `@typegpu/kit/inject`. Specialist modules live on subpaths: `@typegpu/kit/gltf`, `@typegpu/kit/video`, `@typegpu/kit/impostors`, `@typegpu/kit/splats`, `@typegpu/kit/coroutines`, `@typegpu/kit/poses`, `@typegpu/kit/geometry`, `@typegpu/kit/debug`.

## Testing

- Check shaders, bindings, variant fan-out and leaks without a GPU using `tgpu-inspect check <entry>` (from `typegpu-inspector`). Use `tgpu-inspect shot [--vs <ref>]`, `measure --vs <ref|variant>` (2560x1440 uncapped under `gpu-lock`), `peek [<target|buffer...>|--all]` (numeric stats, NaN%, auto-decoded buffers) and `dev` + `live` before writing throwaway browser or Dawn scripts.
- On `recordingRoot()` with `offscreenSurface()`, pin passes and pipelines, check that steady frames create nothing and compare `log.alive({ uniforms: false })` before creation and after `destroy()`.
- Run the frames a host or `animate` requests one at a time with `steppedSchedule()`.
- Compile WGSL on dawn.node with `gpuRoot()` from `@typegpu/kit/testing/dawn` (or `createDawnRoot()` and `settleDevice()` from `@typegpu/kit/testing/dawn-node` outside Vitest); fail on TypeGPU warnings with the `@typegpu/kit/testing/warnings` setup file.
