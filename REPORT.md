# Lane `passes`

**Result.** The eight pass-core files went from 2,682 to 1,730 lines of code (-35%), 66 throws to 10, and 14 of the 24 type names you listed are gone. All 38 examples and every kit module that draws are converted, with generated WGSL 1.5% smaller, no example larger, and all tests passing. Callers get clearer, not shorter: examples shrank only 0.4%.

Branch `lab/passes` on `87a7528f2`: 224 files, +3,807 -6,635 before this report. Ready to merge once the owner takes the `AGENTS.md` wording below.

## What passes are asked for

Occurrences across 38 examples: `beneath` lighting 26 (22 examples), blending 38 (19), MSAA 30 (15), shared groups 16 (13), jitter in 7, translucency 4, native state 4, cutouts 3, `without` 1. `instead`, `Compound`, `enabled`, `depthTest`, layers outside shadows and render bundles: 0. Every drawing wrote `color: passes.shaded`. Every blended drawing wrote no depth. Both uses of `without`, one of them in the kit, meant "colour only".

## Designs

| Idea                                                                   | Kill test                                                  | Outcome                                                                                                                       |
| ---------------------------------------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| A. A drawing is a function of its pass, a pass is targets plus `fills` | Port everything                                            | **Built**                                                                                                                     |
| B. Wrap TypeGPU's shell-less vertex and fragment functions             | Add jitter and motion to someone else's stage              | Died: "Spread elements are not supported in TGSL." The fragment side works, but floats can't be flat and unread varyings stay |
| C. No drawing layer; authors write whole stages                        | One drawing into scene, motion, normal, prepass and shadow | 54 lines against 14. Survives as the escape hatch, `pass.state` and `pass.inject()`                                           |
| D. The fragment returns a record keyed by output                       | Omit one key                                               | Died: "Missing property id in object literal", so each drawing must know every pass's outputs                                 |
| E. Targets as plain textures                                           | Resize                                                     | Died: about 132 places keep a target given once. A handle that follows its size on read was built instead                     |
| F. Derived views by string key                                         | Replace `without`                                          | Died: one real use, served by composition                                                                                     |

## What was built

From hex-isle, before:

```ts
const scene = passes
  .create(root, {
    camera: view,
    color: screen.color,
    depth: screen.depth,
    resolve: screen.hdr,
    clearColor: sky.horizon,
  })
  .beneath(light.inject());
const shown = scene.add(isle.renderer);
const casters = [light.shadow.add(isle.renderer)];
// each frame
screen.fit();
light.shadow.record(frame, casters);
scene.record(frame, shown);
```

After:

```ts
const scene = passes.create(root, {
  camera: view,
  color: screen.color,
  depth: screen.depth,
  resolve: screen.hdr,
  clearColor: sky.horizon,
  fills: [light],
});
scene.add(isle.renderer);
light.shadow.add(isle.renderer);
// each frame
light.shadow.record(frame);
scene.record(frame);
```

- **Drawing**: `(pass) => ({ draw, initAsync, destroy? })`. `passes.drawing({ Vertex, at, pixelOf, … })` makes one from a description. It replaces the old `Drawing`, `Compound`, `Built` and `Description`.
- **Fills**: one word at pass, drawing and renderer. Order is camera, pass, drawing; the last wins. `pipe`, `beneath` and derived views are gone.
- **Outputs**: plain `{ target, write }`, so modules export spreads (`...ao.normal`). `motion` is a plan field.
- **Targets** reallocate on the first read after a resize. Examples call `fit()` 6 times, from 58, only to learn that the size changed.

## Measured

|                                                               | Before         | After           |
| ------------------------------------------------------------- | -------------- | --------------- |
| Pass core, code / total lines                                 | 2,682 / 3,651  | 1,730 / 2,450   |
| Exports of `passes`, `passPlan`, `passShaders`                | 43             | 29              |
| Kit source, code lines                                        | 37,098         | 35,959          |
| All examples                                                  | 41,682         | 41,518          |
| The six named examples                                        | 3,775          | 3,763           |
| Core tests, code lines                                        | 2,368          | about 1,595     |
| `tsc` instantiations, kit                                     | 813,484        | 743,319 (-8.6%) |
| `tsc` instantiations, examples                                | 814,817        | 767,983 (-5.7%) |
| WGSL, 38 examples, characters                                 | 4,269,850      | 4,206,041       |
| CPU per `record` (and `fit` before), 4 drawings, stub encoder | 686 ns, 570 B  | 479 ns, 458 B   |
| Hover on `scene`                                              | 932 characters | 244             |

`tsc` time and GPU frame time did not change beyond noise on this shared Mac. Pipeline counts and state match, except one label in falling-sand.

**Type errors.** Better: `detph` now gives "Did you mean to write 'depth'?" instead of "not assignable to '"detph is not an option here"'"; a `pixelOf` returning `vec3f` takes 3 lines instead of 4. Same: a vertex without `uv`; `bend` suggesting `blend`. **Worse**: a depth target as colour takes 4 lines, where the old one ended "color needs a color format". A drawing lacking a field that an output reads is still a chain of 10 lines (7 before), though it now ends in the cause: "Property 'id' is missing in type '{ position: v4f; }'".

**Runtime checks.** WebGPU repeats most of the removed ones and names the target, such as "The depth stencil attachment [TextureView of Texture "z"] size (width: 16, height: 16) does not match…". Kept, because WebGPU is silent or vaguer: no target, nothing to write, a destroyed target, a target read but not shared, and loading a transient target.

**Tests.** Unit 1,116 of 1,116. GPU 380 passed, 1 expected failure, 77 skipped. Lint, format and types are clean, apart from `astro:content` errors in the docs' `tsc` that this branch did not cause. The docs site builds, with every snippet typechecked and every link resolved. The examples' own tests needed no edits. I deleted the tests of removed structure: writers, `without` and `instead`, compounds, clear lists, `entries`, `memoryless`, `revision`, runtime spec errors.

**Images.** I compared 37 examples with the old build, before the last lint and transient fixes. All match within its own run-to-run noise except fireworks (at most 6 of 255), survey-model (thin line edges, mean 0.02) and cloister and jellies (at most 1).

```sh
cd /Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/passes
node_modules/.bin/vitest run --project='!*(gpu)' --maxWorkers=3
gpu-lock load run passes-gpu -- node_modules/.bin/vitest run --project='*(gpu)' --maxWorkers=3
node_modules/.bin/tsc -p packages/typegpu-kit/tsconfig.json --noEmit --extendedDiagnostics
pnpm build
```

Probes, image pairs and the line counter are in `/private/tmp/claude-501/-Users-konradreczko-Projects-TypeGPU-Benthos/9f739fc3-e1eb-4fc1-b95d-e48befa18e06/scratchpad/lane-passes` (`lab/`, `shots/`, `loc.mjs`), which a reboot can clear.

## What broke under attack

- Fixed: hex-isle's sky went black, because clear colours were copied at creation. Loading a transient target went silent on devices without transient attachments, such as React Native.
- Resizing **inside** a frame, after a target was read, loses that frame: "Destroyed texture used in a submit". The kit's surfaces only resize between frames.
- A drawing made anew each frame builds and keeps a pipeline each frame.
- Now silent: a layered depth beside a single-layer colour, a `cameras.layered` count unlike the target's layers, a target scale or resolution of 0, and one part shared twice.
- WebGPU's errors arrive asynchronously without your call's stack, and Safari and Firefox word them less well.

Not verified: a React Native device, splat-world's image (its captures are not on disk), and Safari. No 0.2 to 0.3 migration page is written, and the 0.2 page's pass snippet is no longer typechecked.

## Merge advice

**Adopt**, and merge before the lanes that edit the same files. Expect conflicts with frame and scope (`passes`, `targets`, `instances`, `lighting`, `shadow`), models (`passes`, `instances`), light (`lighting`, `shadow`) and rows (`inject`, `instances`). Weakest part: the 10-line error for a missing vertex field.

**`AGENTS.md` is unchanged**, because its rules are the owner's to edit, so three of its sentences are now out of date: rule 7 ("a `Drawing` or a `Compound`"), "the lighting given to `beneath`" and "outputs such as `passes.shaded`". Proposed wording: `git show f421ab2ec -- AGENTS.md`.

**Question for the owner:** may the kit leave mistakes that WebGPU already reports to WebGPU? Yes keeps this branch as it is. No means restoring checks at `create` for sizes, sample counts and resolve targets, which give a stack at your call but bring back part of the deleted plan code.
