# Tooling: tests, agent docs, hosts and debug

An agent now reads a median of 2.6 KB instead of 14.7 KB to answer a question about the kit, and finds an answer to all 60 test questions instead of 54. The tests catch 95 of 150 seeded bugs instead of 80, in 29 fewer files, and both hosts mount scenes through one core. The debug rebuild is a proposal only.

Base `87a7528f2`, 19 commits of work, 198 files, +2777 −1399. The kit's source is 37 lines shorter.

## Designs

| Part  | Design                                               | Kill test                                 | Outcome                                                                                 |
| ----- | ---------------------------------------------------- | ----------------------------------------- | --------------------------------------------------------------------------------------- |
| Docs  | Drop the API cards, let agents read `.d.ts`          | bytes to the answer                       | Dead: 847 KB of declarations                                                            |
| Docs  | Split long pages only                                | reading exactly the right page answers it | Dead: 48 of 60                                                                          |
| Docs  | Ship no concept pages                                | same                                      | Dead: 52 of 60                                                                          |
| Docs  | Card at the end of a page                            | mean bytes                                | Dead: no effect                                                                         |
| Docs  | Card per module, pages split by task, whole programs | 60 questions, then 22 written afterwards  | Built                                                                                   |
| Tests | Delete every test that caught nothing alone          | 1,394 dense mutants                       | Dead: 178 of 568 tests keep every kill, but the others describe behaviour nobody seeded |
| Tests | A small picture of every scene                       | bugs only a picture catches               | Built: 5 of 150                                                                         |
| Tests | One table of example setups                          | same kills                                | Built: 33 files became one                                                              |
| Hosts | One core, `mount`, with web and native adapters      | every option of both still works          | Built                                                                                   |
| Debug | One `session` for the web and React Native panels    | fewer lines                               | Dead alone: 263 lines against 237                                                       |

## Tests

Two sets of plausible bugs ran against the whole suite, unit and GPU: A (90) to design with and B (60) held out.

| Suite                                | A         | B         | Both      |
| ------------------------------------ | --------- | --------- | --------- |
| Before                               | 47 (52 %) | 33 (55 %) | 80 (53 %) |
| With a picture of every scene        | 48 (53 %) | 37 (62 %) | 85 (57 %) |
| With tests written for the survivors | 53 (59 %) | 42 (70 %) | 95 (63 %) |

The last row is in-sample: I wrote those tests after seeing the survivors. The pictures are the fair gain. I judged 21 of the 150 to change nothing observable; without them the rates are 62 % before and 74 % after.

What each kind of test caught before the aimed tests, of the 85:

| Tests       | Caught | Alone |
| ----------- | ------ | ----- |
| Kit unit    | 51     | 21    |
| Kit GPU     | 48     | 7     |
| Pictures    | 40     | 5     |
| Examples    | 18     | 2     |
| Conformance | 15     | 0     |
| Docs        | 5      | 0     |

A third set asks which tests earn their place: 1,394 bugs in 36 modules, each run against only its module's unit tests. 715 were caught (51 %), 727 with the new tests. 154 of 568 tests caught nothing and 264 never caught anything alone. Unit tests are strong where code is logic (`frames` 37 of 40, `coroutines` 35, `readback` 33) and weak where it is shader maths (`post/dof` 3, `post/finish` 3, `render/environment` 4). Of 60 random survivors from the 12 weakest modules, the GPU tests caught 25 and the pictures 4 more, so 31 passed everything; the new tests now catch 3 of those.

Deleted: 33 per-example unit files (now `tests/scenes.test.ts`), `censer.test.gpu.ts`, 37 of 47 runs in `compile.test.gpu.ts`, and three steady-frame tests that conformance repeats, each checked by seeding the leak. Test files fall from 188 to 159, and the example tests from 38 s to 20 s of CPU. I did not delete the other silent tests, because silence under these mutants is no proof.

Added or sharpened, each checked to fail on its bug:

- `environment.clip`, a public function, had no test. Now what a clip takes from a panorama must equal the sun it returns.
- `meshPool.roomFor`, a full pool and `anisotropy`; a depth of field resized on one axis; packed occlusion, roughness and metalness.
- Sorter, clock spring, paced frames, splat bounds, cascades, additive poses, tone curves, pointer, pinch, native resize and a camera's ray.

The study also led to a bug in the debug tools: `measure` dropped frames whose passes all read zero on a coarse GPU clock, so small scenes measured too slow or "untimed". Fixed.

## Agent docs

Questions an author would ask, answered by following SKILL.md's index and then searching by likely words. The figure is the KB read up to the answer, SKILL.md aside.

| Questions             | Answered      | Median      | Mean        | p90         |
| --------------------- | ------------- | ----------- | ----------- | ----------- |
| All 60                | 54 → 60       | 14.7 → 2.6  | 23.8 → 4.0  | 40.8 → 8.1  |
| 20 of them held out   | 17 → 20 of 20 | 18.8 → 1.9  | 23.9 → 2.5  | 55.8 → 4.7  |
| 22 written after      | 20 → 22 of 22 | 17.6 → 4.4  | 23.6 → 7.9  | 38.8 → 21.3 |
| All 60, index alone   | 31 → 58       | 8.0 → 2.6   | 7.6 → 3.4   | 20.7 → 6.2  |
| 22 after, index alone | 8 → 10 of 22  |             | 6.2 → 3.3   | 20.7 → 8.0  |
| All 60, search alone  | 53 → 57       | 26.4 → 11.8 | 34.0 → 15.9 | 81.3 → 30.0 |

I had read the 20 held-out questions before the redesign, so the 22 written afterwards are the fairer test. The index fits the questions I knew. On new ones it answers 10 of 22 and search does the rest. SKILL.md went from 20.5 to 18.5 KB.

What an agent now gets, all generated from the source by `src/contracts/agents.ts`:

- **`docs/api/<module>.md`**: 60 cards of about 4.5 KB. Each opens with the module joined to the author's own code, then its signatures and options with defaults.
- **`docs/programs`**: nine whole programs of about 100 lines, such as `first-person.ts` and `click-to-select.ts`. They are type-checked, run and compared with a picture. My own first drafts, written from the docs, held 8 type errors and one runtime error, so untested snippets are not enough.
- **Guide pages split by heading**, with search words from other engines, such as "raycast".

This is a proxy: a script checks that the text read holds the names an answer needs. No agent wrote code from the new docs, because the brief rules out subagents.

## Hosts

`hosting.mount` makes the root, surface, scene and loop, and frees them. `web.host` and the native `host` only supply a canvas and what watches it. All host option fields remain. A caller in the native app, before and after:

```ts
const NO_OPTIONS = {};
useScene(createBanner, NO_OPTIONS, { device, on: 'ui', paused });
useScene(createVeil, { poster }, { device, on: 'ui', maxRate });
```

```ts
useScene(createBanner, { device, on: 'ui', paused });
useScene(createVeil, { options: { poster }, device, on: 'ui', maxRate });
```

`web.host(createScene, { canvas, options })` has the same shape. It passes unit tests with fake worklets and React; it has not run on a phone.

## Debug: a proposal

`src/debug` is 20 files and 5,418 lines. The browser panel, the React Native panel and typegpu-inspector together use all of it, so I found no large part to drop. I expect 400 to 600 fewer lines, not a radical cut. In order:

1. **Write its tests first.** Unit tests catch 5 of 40 seeded bugs in `instrument.ts`, and the GPU tests 1 of 5 of the rest. Missing: the warm-up and duration window of a drive, dropped timestamps, and split compute passes.
2. **One encoder state in `commands.ts`.** Render bundles repeat the pass code for bindings, buffers and draws, about 90 lines.
3. **Split `instrument.ts`** (943 lines) into the command seam, the query sets that time passes, and the source of frames (`animate` or `requestAnimationFrame`).
4. **Then share one `session`** between `gpuDebug.ts` and `profiling.ts`. Before step 3 it only adds lines.
5. **Five entry points instead of eight:** `debug` with today's `debug/recording`, `debug/gpuDebugPanel`, `testing`, `testing/dawn` with `dawn-node`, and `testing/failOnWarnings` with `warnings`.

Kill it if step 3 does not shrink the total.

## Modularity

- **Optional pieces.** `layering.test.ts` fails when a module imports `hosting`, `web`, `native`, `debug` or `testing` at run time, and lint fails when an example does. I planted an import of each kind to check.
- **No large options object.** `mount` takes the scene, the shared host options and four fields of its own. The shared options kept their 9 fields.
- **Composition first.** 49 of 60 cards open with a join, 31 with the author's own `'use gpu'` code and 18 with a pass or frame. The other 11, such as `testing` and `memo`, have no example to join. SKILL.md has a section "Join modules to your own code".
- **Options growth.** `contracts.test.ts` pins the 19 options types with more than ten fields, led by `instances.FromOptions` with 25. Across the kit there are 127 options types with 737 fields, median 4.

## Reproduce

`git show 434767521` holds both studies' scripts, questions, bugs and results; the next commit removes them.

```sh
../vt npx vitest run --project '!*(gpu)' --maxWorkers=3          # 1136 passed
../vt gpu-lock load run --max-wait 300s lab -- npx vitest run --project '*(gpu)' --maxWorkers=3   # 391 passed
pnpm test:types && pnpm test:style && pnpm build && pnpm test:pack
LOOKS=record npx vitest run --project 'typegpu-kit-examples (gpu)' looks   # writes the pictures again
```

## Broke, unsolved, not verified

- **Pictures drift.** Four scenes race on the GPU (`fishtank`, `open-roads`, `slime-mould`, `stampede`) and get a 10 % tolerance, so a small bug in them passes. The others get 1 %. All pictures come from one Mac; another GPU may need its own.
- **Bugs that still pass everything:** among others, splat streaming (B049, B119), the frame a slice of occlusion is traced in (B059), a line cap (B089), the history edge of occlusion (D0356), and a cascade's offset in culled instances (D0895).
- **Not run:** a phone, and the debug panels in a browser.

## Merge

**Adopt all of it, after the other lanes.** Conflicts with `audit/combined`: 4 files, `audit/combined-passes`: 9, `audit/combined-models`: 8.

- **Example tests** conflict on pipeline counts. Keep my deletions and run `scenes.test.ts` with `-u`.
- **Old names** matter in the nine programs: 18 type errors against passes (`beneath`, `renderer().pipe`, `record`) and 15 against models (`capacity`, `pose`, `roomFor`, `transmit`), as measured in a trial merge earlier. New tests for `roomFor` and `anisotropy` in `meshPool.test.ts` use the old options too.
- **The docs generator** reads the source and ran unchanged on both. Afterwards refresh SKILL.md's index words, the options snapshot and the pictures.

**Question for the owner:** may I delete the contract snapshot, `api/contract.api.md` with its test, 503 lines? It caught none of the 150 bugs and every moved type has to update it, but `AGENTS.md` asks for it. Deleting it means a changed protocol shows only in the diff of its source; keeping it leaves a second place to edit.
