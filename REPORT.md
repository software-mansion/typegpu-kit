# Lane `models`: one row per model

Branch `lab/models`, from `87a7528f2`. Timings are from an Apple GPU through dawn.node at 2560×1440, old and new interleaved. Other agents kept the CPU at a load average of about 50, so read CPU times as ratios.

## Result

`instances`, `meshPool`, `impostors` and `culling` were rebuilt around one row per model. The four went from 3,698 to 2,524 code lines (4,676 to 3,127 with TSDoc), a kind from 9 hooks and a flag to 5 hooks, and a renderer from 11 options to 4.
Moving 4,096 five-mesh characters costs 0.85 ms of CPU a frame against 1.94, in a quarter of the memory. GPU time is equal except for culling without a shadow, which rose 0.065 ms (6 %).

The path from a glTF file to a crowd is clearer, not much shorter: 45 lines became 35. The bet's "50 lines" are mostly the view, targets, light and frame, which this lane does not own.

## What each concept is for

| Concept                                          | Need that breaks without it                        | Verdict                                              |
| ------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------- |
| A row per mesh                                   | none; `capacity` counted meshes                    | deleted: a row shows a model                         |
| Pool capacity, `roomFor`, `refill`, `source`     | none; every caller computed it from what it added  | deleted: the pool allocates at its first compile     |
| Kind over a table definition                     | hooks need the row's type and one shader per pass  | kept, 5 hooks                                        |
| `transform: 'device'`                            | kernels place rows (dominoes, fishtank, skeletons) | kept                                                 |
| `carry`                                          | an interpolated varying (afterimage, blockfall)    | kept                                                 |
| Pool `extra`                                     | vertex data of your own (open-roads, blockfall)    | kept                                                 |
| `instances.from`, borrowed rows, a second batch  | no example                                         | deleted                                              |
| `filled`, `visible`                              | hiding a row                                       | deleted: scale 0 hides it                            |
| Impostor kind, card mesh, second set             | a card far away                                    | deleted: `pool.lod(model, atlas.model, { from })`    |
| `flush()`, `renderer.cull(pass)`                 | none: two calls to forget                          | deleted: `record` does both                          |
| Fallback tiers without `indirect-first-instance` | 0.22 % of Android, 0.01 % of macOS (web3dsurvey)   | deleted: those devices draw every row, nearest level |

## Designs and kill tests

| Design                                                        | Kill test                                                                                  | Outcome                                                                                                            |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| **B. One row per model**, part in `firstInstance`'s high bits | read it back in a shader, direct and indirect                                              | **built**                                                                                                          |
| A. A renderer over any table, lists grouped on the GPU        | time the grouping: 0.011 ms at most for up to 40,960 rows                                  | cheap, but dead: a compute pass per set even when nothing moved, unstable order, and no change signal from `table` |
| C. Indirect draws always                                      | CPU of 8 / 64 / 256 draws: direct 0.016 / 0.034 / 0.101 ms, indirect 0.025 / 0.047 / 0.125 | dead for plain sets, used when culling                                                                             |
| D. One material table, one draw per set                       | census of example materials                                                                | dead: textures differ per mesh and need a bind group each                                                          |
| **E. Impostors as a level of the same renderer**              | port quiver-trees and stampede                                                             | **built**; pipelines 92 to 56 and 55 to 51                                                                         |
| **G. Every list in one dispatch**                             | six culls: 0.0241 ms together, 0.0251 split                                                | **built**, for the simpler code                                                                                    |
| P. Vertices pulled by cluster, one draw                       | 13.11 ms against 5.90 for an indexed draw per mesh                                         | dead                                                                                                               |
| Q. Hook fields and private links for cards and poses          | the owner's modularity test                                                                | dead after being built: replaced by functions, slots and `Surface`                                                 |

## What was built

`tests/lab/path.ts` holds both versions of the whole path, compiled. The parts that differ, before:

```ts
const pool = oldPool.create(root, oldPool.roomFor([data]));
const knight = pool.add(data);
const Knight = oldInstances.define('Knight', {
  host: { pose: d.u32 },
  pose: (row) => {
    'use gpu';
    return row.pose;
  },
});
const capacity = 1024 * knight.meshes.length;
const crowd = oldInstances.create(root, pool, { kind: Knight, capacity });
// each frame
crowd.flush();
const pass = frame.encoder.beginComputePass();
figures.animate(pass, frame.time);
renderer.cull(pass);
pass.end();
```

After:

```ts
const pool = meshPool.create(root);
const knight = pool.add(data);
const crowd = instances.create(root, pool, { kind: poses.Posed, capacity: 1024 });
// each frame
const pass = frame.encoder.beginComputePass();
figures.animate(pass, frame.time);
pass.end();
```

quiver-trees kept a set of cards per model, a renderer per set and a list of what to cull. Now:

```ts
const atlas = impostors.create(root, pool, model, { views: 8, size, roughness: CARD_ROUGHNESS });
pool.lod(model, atlas.model, { from: NEAR, fade: FADE });
// …
const distant = things.renderer({ cull: true, eye: view, prepass: true });
```

All 21 examples that use the modules are ported, with the docs, figures, starter scenes and skill.

## Modularity

The first build of this lane failed this test: 11 hooks, and private `~covered`, `~card`, `~boxes` and `~hooks` links between instances, meshPool and impostors. It was reworked in `b4991d604`.

### 1. Can an author write their own impostor, LOD or surface?

Yes, with public API only. The private links are gone, and `impostors` is itself a caller of the same protocol:

```ts
export interface Surface {
  deform?: (vertex: Vertex, where: Placement, row: number) => Vertex;
  show: (point: Point, where: Placement, base: Material, row: number) => Shaded;
  solid?: boolean;
}
pool.lod(ball, pool.add(meshes.plane(), { surface: traced }), { from: 40 });
```

`impostors.test.gpu.ts`, "draws a program's own impostor from a distance on, lit and shadowed as its mesh is", writes a traced ball in 20 lines this way and compares it with the mesh. meshes.mdx teaches the same ball. `pool.enclose(mesh, low, high)`, a `'use gpu'` function, replaces the private boxes. What is left is `Kind['~kind']`, which holds a kind's shaders, and `table`'s own `'~parts'`; neither joins two modules here except `instances` to `table`.

### 2. Is each module usable alone?

| Module     | Shown by                                                                                                                                                                                                                                                            |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `meshPool` | open-roads draws a pool with its own table, `lists`, vertex function and pipelines, without instances. meshes.mdx has a compiled snippet                                                                                                                            |
| `poses`    | `poses.test.ts`, "pose a vertex through the joints and the clock": `poses.skinned(i, vertex, id)` in a hand-written vertex function                                                                                                                                 |
| `table`    | unchanged by this lane                                                                                                                                                                                                                                              |
| `culling`  | internal before and now. `createCulling` no longer takes `pool`, `levels` or `modelOf`; it takes `groupOf`, `seen` and `found` functions, and its test has no pool. The public route is `lists.create({ alive })` with `cameras.sees`, as in the meshes.mdx snippet |

### 3. Hooks against functions and slots

"Examples" counts example directories, from source.

| Hook       | Examples | Replaced by composition?                                                                         |
| ---------- | -------- | ------------------------------------------------------------------------------------------------ |
| `material` | 14       | no: it differs per kind and gets the row. Kept                                                   |
| `deform`   | 6        | no. Kept; it now returns the whole `Vertex`, so posing, wind and normals compose in one function |
| `place`    | 3        | no: colour, depth, shadow and culling must agree on it. Kept                                     |
| `bounds`   | 3        | no: culling needs it when `deform` leaves the box. Kept                                          |
| `carry`    | 2        | no: only a vertex stage can fill a varying. Kept                                                 |
| `pose`     | 4        | yes: `poses.skinned(i, vertex, row.pose)` inside `deform`                                        |
| `distance` | 1        | yes: slot `instances.distance`                                                                   |
| `phase`    | 1        | yes: slot `impostors.phase`                                                                      |
| `surface`  | 1        | yes: `Surface` on the mesh                                                                       |
| `visible`  | 1        | yes: scale 0 in `place`                                                                          |
| `coverage` | 0        | yes: `Shaded.coverage`                                                                           |

The renderer's `shade` option (1 example) is the slot `instances.shade`. The remaining options are `blend` (1), `cull` (3), `eye` (2) and `prepass` (1).

### 4. What a caller could do before and cannot now

"None" means no example or docs page used it.

| Gone                                     | Users | Way back                                                                   |
| ---------------------------------------- | ----- | -------------------------------------------------------------------------- |
| `transmit`                               | none  | your own drawing with blending over the pool                               |
| `specularAntialiasing: false`            | none  | **lost**                                                                   |
| `textured: false`                        | none  | a `material` that ignores `base`                                           |
| `from`, `to`, `fade` between two sets    | 2     | `pool.lod`, or scale 0 past a distance in `place`                          |
| Meshes drawn without their level         | 1     | `pool.group([model])` has none; or fill `instances.distance` with 0        |
| `renderer.cull(pass)` in a pass of yours | all   | `drawn.prepare(frame)` picks when, but the compute pass is its own         |
| `capacity`, `roomFor`                    | all   | automatic; `room` reserves for what is added later                         |
| `pool.refill`                            | none  | **lost** for instances; a mesh of your own takes `updateVertices`          |
| `instances.from`, `meshPool.source`      | none  | a drawing over `meshPool.vertexAt` and the table's getters, about 40 lines |
| `deformShadow: false`                    | none  | **lost**; branch on the camera in `deform`                                 |
| Values per mesh from a function in `add` | 3     | edit the data before `pool.add`, or branch on `pixel.mesh`                 |
| `filled`                                 | none  | scale 0                                                                    |

## Measured

4,096 characters of five meshes, 288 triangles each. `tests/lab/versus.test.gpu.ts` holds the old modules in `tests/lab/old/`.

| Scene                  | CPU ms old → new | GPU ms old → new | Buffers                 | Pipelines |
| ---------------------- | ---------------- | ---------------- | ----------------------- | --------- |
| moving, culled, shadow | 1.943 → 0.854    | 2.851 → 2.851    | 22, 2.09 → 0.49 MB      | 6 → 6     |
| still, culled, shadow  | 0.346 → 0.317    | 2.867 → 2.867    | the same                | 6 → 6     |
| still, culled          | 0.246 → 0.245    | 1.147 → 1.212    | 17, 1.92 → 0.45 MB      | 3 → 3     |
| still, unculled        | 0.200 → 0.182    | 1.458 → 1.458    | 13 → 14, 1.76 → 0.41 MB | 1 → 1     |
| 16 close up, unculled  | 0.186 → 0.187    | 0.194 → 0.209    | 13 → 14, 0.04 → 0.06 MB | 1 → 1     |

Draws are equal: five a pass. On an idle CPU, before the modularity rework, the moving scene took 1.199 → 0.507 ms. The +0.065 ms of culling and the +0.015 ms close up appeared in both runs, so they are real.

Whole example frames, three alternating runs each:

| Example      | Frame ms old       | Frame ms new       | Recording ms old   | Recording ms new   |
| ------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| stampede     | 4.23 / 3.99 / 4.10 | 4.07 / 3.95 / 3.86 | 1.03 / 0.84 / 0.76 | 0.79 / 0.77 / 0.78 |
| quiver-trees | 3.69 / 3.96 / 3.30 | 3.84 / 3.56 / 3.19 | 0.54 / 0.60 / 0.63 | 0.43 / 0.42 / 0.40 |
| skeletons    | 3.64 / 3.72 / 3.59 | 3.63 / 3.66 / 3.52 | 0.55 / 0.67 / 0.64 | 0.54 / 0.53 / 0.55 |
| forest       | 1.77 / 1.74 / 1.77 | 1.76 / 1.81 / 1.81 | 0.31 / 0.30 / 0.43 | 0.31 / 0.32 / 0.95 |

No example moved beyond its own spread. night-market, hex-isle and dominoes were level too, timed before the rework and not since.

| Lines, code / TSDoc and comments | Before        | After         |
| -------------------------------- | ------------- | ------------- |
| instances                        | 1,692 / 491   | 879 / 214     |
| meshPool                         | 895 / 265     | 769 / 246     |
| impostors                        | 858 / 176     | 737 / 120     |
| culling                          | 253 / 46      | 139 / 23      |
| Kit source, all 11 touched files | 6,609 / 2,088 | 5,460 / 1,723 |
| Kit tests touched                | 4,412 / 251   | 3,760 / 233   |
| Examples touched                 | 8,886 / 1,185 | 8,692 / 1,171 |

Exports: instances 39 → 27, meshPool 30 → 36, impostors 13 → 7, poses 33 → 35. Throws: 25 → 4, 33 → 10, 11 → 9. New concepts: `Model`, `lod`, `group`, `Surface` and three slots.

Silent mistakes removed: a forgotten `flush`, a forgotten or late `cull`, a capacity that counts characters, cards culled by the light's view. Silent mistakes left: a kind's `deform` does nothing on a mesh with a `surface`; `uvs1` or joints first added after the pool allocates are missing; without `eye`, shadows draw every level nearest.

## Images

Before and after pairs of 21 examples are in `lab-images/before` and `lab-images/after`, at 1280×800, 2 s and 4 s, git-ignored. Largest channel difference out of 255, all on the final code:

- **0:** forest, hex-isle, dominoes, blockfall, solar-system, area-lights, cloister, spider, robot-arm, turntable, afterimage, survey-model, kinetic
- **1 to 5:** skeletons, fireworks
- **Single pixels at edges:** quiver-trees 107 and night-market 28 (under 0.02 % of pixels over 8), classroom 60 (0.002 %), open-roads 19 (0.005 %)
- **Not comparable:** stampede and fishtank differ between two runs of the same code. They look the same by eye, but nobody else has judged them.

## Checks

On `2d4c7799f`: types, lint, format and the docs build are clean. The unit suite passes 1,112 of 1,112. The GPU suite has 368 passed, 1 expected failure and 77 skipped.

```sh
cd /Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/models
VT=/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt
$VT npx vitest run --maxWorkers=3 --project '!*(gpu)'
$VT gpu-lock load run lab-models -- npx vitest run --maxWorkers=1 --project '*(gpu)' --exclude '**/tests/lab/**'
pnpm build
# old against new, then the design probes
LAB_OUT=/tmp/versus.txt $VT gpu-lock time run --max-wait 120s lab-models -- npx vitest run --maxWorkers=1 --project 'typegpu-kit (gpu)' tests/lab/versus
LAB_OUT=/tmp/designs.txt $VT gpu-lock time run --max-wait 120s lab-models -- npx vitest run --maxWorkers=1 --project 'typegpu-kit (gpu)' tests/lab/designs
# whole examples; checks out both commits, so commit first
$VT gpu-lock time run --max-wait 120s lab-models -- lab-images/tools/abex.sh stampede,quiver-trees,skeletons,forest 87a7528f2 lab/models
# images
lab-images/tools/shoot.sh after forest hex-isle && python3 lab-images/tools/diff.py forest hex-isle
```

Tests deleted with what they covered: filled culling, borrowed rows, the caster hand-off callback, bundle replay and culls without the feature, `transmit`, `cull()` and range refusals, per-mesh `add` values, refill, `source`, the reserved card mesh, the posed kind's refusals.

## Attack

- **Found and fixed:** the pool's index buffer stayed bound for the next drawing in a pass; a culling renderer's buffers outlived its set; stampede's cards took 6 samples instead of 2.
- **Held:** resize, MSAA, shadow layers, two pools in one frame, a thrown and discarded frame, a second description added later, no GPU objects in a steady frame.
- **Lazy allocation:** a shape's inputs must live until the pool's first compile. An atlas created after that needs `room`, and the pool's error says how much.
- **Cost of `deform` returning a whole `Vertex`:** a posed shadow vertex reads 20 or 28 bytes where it read the position alone. No example shows it in its frame time.
- **Cost of looks living in the pool:** a set compiles every look its pool holds. quiver-trees' comparison set compiles a card pipeline it never draws.
- **Leftover:** a destroyed atlas keeps one of the pool's 256 mesh slots.
- **TypeScript messages:** `add(mesh)` says "Argument of type 'Mesh' is not assignable to parameter of type 'Model'", `colour` suggests `color`, `{ capacity }` on a pool names the property. `scene.add(things)` in place of its renderer is still a long overload error ending in "Property 'build' is missing".

Weakest parts: `instances.ts` is still one file of 879 lines. `poses` was barely touched: the split into a GPU player and clip data was not tried, and about 185 lines of CPU `jointAt` serve only tests. `gltf/read` was read, not changed.

Not verified: any phone or browser, React Native, a real device without `indirect-first-instance` (the GPU tests run on dawn with and without it), and timings on an idle Mac after the rework.

## Merge advice

**Adopt**, after deleting `packages/typegpu-kit/tests/lab` (3,534 code lines of old modules and probes). Without it the branch is 99 files, +3,085 −5,703.

Files that conflict in a trial merge:

| Lane    | Files | How to resolve                                                                                                            |
| ------- | ----- | ------------------------------------------------------------------------------------------------------------------------- |
| rows    | 12    | keep this lane's `render/` files and port them to `Live`. Its `instances-pull.patch` is not needed: `record` flushes      |
| passes  | 33    | its drawings are functions of a pass; `renderer` needs a `prepare` step there, about 12 lines in `record`                 |
| scope   | 31    | keep this lane's `render/` files, then remove their `destroy` methods its way                                             |
| frame   | 33    | mostly removed `flush` and `cull` calls, which both lanes delete                                                          |
| tooling | 6     | text and pinned counts                                                                                                    |
| light   | 2     | text. Its `shadow.prepare`, `points.prepare` and area-shadow `prepare` have no caller now that `record` culls, and can go |
| vision  | 0     |                                                                                                                           |

Order: rows, then models, then passes, then scope and frame.

Wanted from `table`: a version or change signal, which would revive design A and drop the separate set type; a model index per row on the CPU; and a public row schema in place of `'~parts'`.

Question for the owner: "On devices without `indirect-first-instance` (0.22 % of Android, 0.01 % of macOS), `cull: true` now draws every instance at its nearest level, so correct but slow and without impostors. The old code kept fallback tiers for them. Is that acceptable?" I recommend yes. Saying no brings back a draw path for each model.
