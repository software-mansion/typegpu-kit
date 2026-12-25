# Lane `rows`: one description of live rows

Branch `lab/rows`, from `87a7528f2`. All numbers are from an Apple GPU through dawn.node or from `recordingRoot()`.

## Result

`rows.Live` describes live rows and `rows.each` runs a function over them. Table, lists, grid, particles, trails and machines are now built on those two, and the seven modules went from 4 101 to 2 605 code lines (5 925 to 3 941 with TSDoc), `rows.ts` included.
Compute time per frame fell 2 to 14 % in eight of nine timed examples and rose 0.012 ms (12 %) in open-roads.

## What each concept is for

| Concept                              | Need that breaks without it             | Verdict                        |
| ------------------------------------ | --------------------------------------- | ------------------------------ |
| Slot and generation from CPU `add`   | 72 call sites need an id at once        | kept                           |
| Live bits and span                   | kernels skip holes and size a dispatch  | kept, behind `Live`            |
| Compaction                           | indirect draws, sparse work             | kept, one form: `lists.append` |
| Host and device parts                | CPU mirror and kernel writes in one row | kept                           |
| Last frame's rows                    | motion vectors                          | kept, without staged buffers   |
| Machine storage, mail, starts, ticks | none: a row already has storage         | deleted                        |
| Grid blocks, margin, radix, binning  | one example, which composes them        | deleted                        |
| `history.create`                     | one example, lattice                    | deleted                        |

## Designs and kill tests

| Design                                                 | Kill test                                                                                                                                                                                        | Outcome                                                                                                                       |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| **One `Live`, one visit** (built)                      | port 15 examples, equal pictures                                                                                                                                                                 | survived                                                                                                                      |
| One `append` replaces scan and append modes            | 1 atomic a row against workgroup reservation: 4 096 rows 0.0076 against 0.0097 ms, 65 536 rows equal, 1 M rows in 1 group 0.090 to 0.166 against 0.176, 1 M rows in 8 groups 0.244 against 0.208 | survived; loses only the last case                                                                                            |
| One GPU command queue for every CPU write              | 1 000 scattered of 65 536 rows: 0.79 ms CPU against 0.016 CPU + 0.006 GPU                                                                                                                        | faster, but dead: needs a pass before every reader and a resend after a discarded frame. Examples upload 1 to 24 runs a frame |
| One arena buffer for all rows                          | validation, then 262 144 rows                                                                                                                                                                    | dead: writable aliasing is a validation error, and word reads cost 0.069 against 0.060 ms                                     |
| One buffer per column (residency as a column property) | count bindings                                                                                                                                                                                   | dead: 8 storage buffers per stage                                                                                             |
| GPU allocates every row                                | call sites that use the id                                                                                                                                                                       | dead: the CPU needs it at once. Only particles use a GPU ring                                                                 |
| Fuse stepping and listing; step over a list            | time compaction alone                                                                                                                                                                            | dead: compaction is 0.0076 ms at 4 096 rows                                                                                   |
| First reader flushes                                   | 20 examples, pictures against old                                                                                                                                                                | survived for dispatches (built); for instance draws it is a patch, below                                                      |

Numbers for `append`, the queue and the arena were taken under `gpu-lock time`, 00:48 to 00:52.

## What was built

- **`rows`** (58 code lines): `Live { capacity, alive?, span?, count?, slot?, dispatch? }`, `List`, `each(root, live, body)`, `dispatch(live, pass)`.
- **`lists.create(root, live, { group?, draws?, groups?, threads? })`** gives `groups[]`, each a `Live` that can also `draw`. `append` works from any branch.
- **`table`**: a dispatch over `live()` uploads what waits. Last frame's host rows come from the CPU mirror, device rows from one copy a frame.
- **`machines`**: `machines.Row` is a field of your row, `machines.step(def, dt)` returns `(i, row, events) => row`. A start is a value written in the row, so a later event cannot erase it. This is the bug in `kit-0.3-audit/data.md`; `tests/machines.test.gpu.ts` pins it for CPU and kernel starts.
- **`grid.create(root, live, options)`**: 5 kernels, was 7. `sorted` is a `List`.
- **`particles`, `trails`**: one `create` each; `pool`, `span`, `setAhead`, `history` and `ribbon` gone.
- **`history`**: `epoch`, `temporal`, `previously`.

platformer/critters.ts, before:

```ts
const stepKernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const i = gid.x;
  if (!critter.alive(i)) return;
  // …
});
const stepPipeline = root.pipe(options.avatar.inject()).createComputePipeline({ compute: stepKernel });
// per frame: critters.table.flush();
step(pass: TgpuComputePass) {
  const workgroups = Math.ceil(critters.span / WORKGROUP);
  if (workgroups > 0) {
    pass.setPipeline(stepPipeline);
    pass.dispatchWorkgroups(workgroups);
  }
},
```

After:

```ts
const stepping = rows.each(root.pipe(options.avatar.inject()), critters.live(), (i) => {
  'use gpu';
  // …
});
step: stepping.dispatch,
```

## Comparison

|                                                 | Before        | After                      |
| ----------------------------------------------- | ------------- | -------------------------- |
| Seven modules, code lines (all lines)           | 4 101 (5 925) | 2 605 (3 941), with `rows` |
| Their tests, code lines (all lines)             | 4 009 (4 464) | 2 978 (3 339)              |
| 25 ported example files, code lines (all lines) | 5 809 (7 252) | 5 671 (7 107)              |
| Exports / interface members                     | 113 / 280     | 95 / 198                   |
| Docs pages of these modules, lines              | 1 386         | 1 385, with `rows`         |

Per steady frame on `recordingRoot()`, mean of 60 frames, before → after. GPU columns: median of 400 interleaved frames at 2560 × 1440, stamp `rows-gpu had the GPU alone 01:59:25-02:00:19`.

| Example      | Uploads     | KB        | Dispatches  | Copies    | Storage buffers | Pipelines | Compute ms    | Render ms (sum of passes) |
| ------------ | ----------- | --------- | ----------- | --------- | --------------- | --------- | ------------- | ------------------------- |
| platformer   | 3.0 → 3.0   | 0         | 22.4 → 22.4 | 1 → 1     | 32 → 28         | 23 → 23   | 0.078 → 0.073 | 2.173 → 2.177             |
| fishtank     | 4.4 → 4.4   | 0         | 29.2 → 24.4 | 0.4 → 0.4 | 52 → 45         | 34 → 32   | 0.272 → 0.239 | 29.06 → 28.34             |
| night-market | 23.3 → 24.3 | 3.8 → 4.4 | 11.8 → 11.8 | 8 → 2     | 48 → 42         | 38 → 38   | 0.049 → 0.047 | 91.56 → 91.16             |
| stampede     | 11.0 → 11.0 | 0.8       | 43.4 → 36.2 | 1.6 → 1.6 | 91 → 83         | 55 → 52   | 0.195 → 0.181 | 27.75 → 27.87             |
| skeletons    | 7.4 → 7.4   | 1.4       | 25.4 → 19.4 | 0 → 0     | 59 → 48         | 53 → 51   | 0.081 → 0.070 | 28.22 → 28.26             |
| fireworks    | 7.2 → 7.2   | 0.1       | 27.9 → 27.9 | 0.2 → 0.2 | 62 → 57         | 56 → 56   | 0.099 → 0.096 | 13.07 → 13.24             |
| falling-sand | 1.0 → 1.0   | 0         | 114 → 114   | 0.2 → 0.2 | 29 → 28         | 69 → 69   | 0.774 → 0.762 | 9.19 → 9.16               |
| sph-sculpt   | 2.0 → 2.0   | 0         | 31 → 27     | 0.2 → 0.2 | 29 → 22         | 34 → 34   | 1.623 → 1.584 | 3.53 → 3.45               |
| open-roads   | 4.0 → 4.0   | 0.1       | 18 → 18     | 3.3 → 3.3 | 74 → 68         | 68 → 68   | 0.098 → 0.110 | 24.74 → 25.06             |

## Correctness against the old kit

One seed, 180 frames, 640 × 360, old against new, with old against old as the noise floor (`lab/looks.probe.ts`).

- Equal to the noise floor: platformer, night-market, fireworks, falling-sand, sph-sculpt, open-roads, lattice, dominoes, solar-system, flow-field, ember-mirror, survey-model.
- fishtank and stampede differ as much between two old runs as between old and new.
- skeletons draws other random numbers, so it matches early (0.8/255) and diverges after. The share of time in each state agrees over three seeds of 4 000 skeletons (walking, idling, … falling 0.74 to 0.78 % against 0.72 to 0.76 %).

The picture check found a bug that every test had passed: a dispatch over an instance set uploaded its rows but not its mesh lists, so skeletons drew nobody. Fixed in `instances.live()` with a test.

## What broke under attack, and what is weak

- **CPU events replace a word.** A CPU write to a row's event field overwrites a bit a kernel set there and has not consumed. Two fields joined with `|` avoid it. The page says so; no type does.
- **CPU writes to a device field have no motion.** Last frame's copy starts where the write lands. Host fields keep motion.
- **The pull sees only dispatches.** A table that is drawn and never visited still needs `flush()`, and forgetting it is silent, as before.
- **History tables** still take the frame: a copy cannot be recorded inside a pass.
- **One pipeline over several groups** through `firstInstance` is gone. No example used it.
- **lattice grew** 9 lines without `history.create`.
- **night-market** uploads 0.6 KB a frame more, in place of 6 copies.
- **`rows` is a common variable name.** It forced renames in 2 files here, `skeletons/horde.ts` and the docs' conformance fixtures.
- **sph-sculpt grew** 28 lines, because it now composes the tiles that only it used.

Type errors for the likeliest mistakes: options merged into the rows (`'draws' does not exist in type 'Live'`), a step without its events (`Expected 3 arguments, but got 2`), a table in place of `live()` (`Type 'number' is not assignable to type '() => number'`, the least clear of the three).

## For `instances` (lane `models`)

- `live()` keeps its shape. `from({ list | draws })` can collapse to `draws`, since a list's group is both.
- `lab/instances-pull.patch` makes a set's draw and cull upload first: 5 lines added, 40 removed, 39 of them `flush` calls in 28 files. Pictures of 20 examples and all 285 example tests are unchanged. One set still needs `flush()`: jelly-world's props, which another module draws. It is not applied here.

## Tests deleted

`history.create` (unit and GPU file), grid blocks, margin, radix and binning, list scan and append modes, `firstInstance`, `setDraw` and overflow, `machines.create` and `transition`. They pinned options that no longer exist.

## Reproduce

From the worktree root:

```sh
npx vitest run --project='!*(gpu)' --maxWorkers=3                                  # 1 099 pass
gpu-lock load run rows-kit-gpu -- npx vitest run --project='typegpu-kit (gpu)' --project='typegpu-kit-docs (gpu)' --maxWorkers=3   # 295 pass
gpu-lock load run rows-compile -- npx vitest run --project='typegpu-kit-examples (gpu)' packages/typegpu-kit-examples/tests/compile.test.gpu.ts   # 47 pass
pnpm test:types && pnpm build
```

From `packages/typegpu-kit-examples`, after `sh lab/old.sh`:

```sh
npx vitest run --config lab/vitest.config.mts metrics
gpu-lock load run rows-looks -- npx vitest run --config lab/vitest.config.mts looks
gpu-lock load run rows-states -- npx vitest run --config lab/vitest.config.mts states
FRAMES=400 gpu-lock time run --max-wait 120s rows-gpu -- npx vitest run --config lab/vitest.config.mts gpu
```

## Not verified

React Native on a device, mobile and non-Apple GPUs (the `append` result may differ there), Safari, `pnpm test:pack`, and timings of the other ported examples after the final commit.

## Merge

Adopt whole. `AGENTS.md` rule 8 still names `table.List`, `lists.Draws` and `lists.Dispatches`; it should name `rows.Live`. I left it for the owner.

Trial merges conflict most with `lab/scope` (36 files) and `lab/frame` (23, with `table.ts`, `lists.ts`, `grid.ts`, `history.ts`), then `lab/passes` (13), `lab/models` (9, `instances.ts` small) and `lab/light` (3, it extends `history.ts`). Merge this lane before `scope` and `frame`.
