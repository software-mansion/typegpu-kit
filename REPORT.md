# Lane `light`: one history, one shadow engine, one list of lights

The lighting and post area is rewritten on three shared pieces. The kit files it touches went from 7 259 to 6 316 lines of code (-13%; 10 541 to 9 420 with comments), the pictures match the baseline, and GPU time falls 0.8 to 6.2% a scene.

## Designs

| Idea                                                                        | Kill test                                                                 | Outcome                                                                                                                              |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| One kept picture, `history.texture`: fit, turn, valid, turn back on discard | Run ao, area shadows and taa on it and compare consecutive frames         | Adopted. It also replaced the afterimage example's own pair                                                                          |
| Trace occlusion in world space through the camera matrix                    | A corner seen through a lens shifted off its axis                         | Adopted. Baseline crease 0.478 against 0.389 on axis, and it darkens open floor to 0.961. New 0.419 against 0.405. Deletes `ao.from` |
| One shadow engine over groups of layers                                     | Sun cascades, cube faces, spots and panels through one map, with `redraw` | Adopted (`shadowMap.ts`)                                                                                                             |
| Lights as a list of sources                                                 | Compare WGSL with separate slots                                          | Adopted for points, spots, panels and your own. The only added characters are `// unrolled iteration` comments                       |
| Every source gives direction, radiance and visibility                       | Write area lights that way                                                | Dead. A panel is integrated over its face and has no one direction. A source gives `reflected` and optionally `arriving`             |
| Sun and environment in the list too                                         | Keep the `sunShadow`, `reflect` and `ambient` hooks                       | Dead. The sun needs its hooks and the environment needs the occlusion                                                                |
| Occlusion as a slot that sharing fills                                      | Delete the pasted hook everywhere                                         | Adopted                                                                                                                              |
| One screen-space denoise for occlusion and panels                           | Argued, not built                                                         | Dead. 3 x 3 pairs against 4 x 4 means and a wide blur                                                                                |
| One atlas for all shadows                                                   | Argued, not built                                                         | Dead. Formats and sizes differ, so memory grows                                                                                      |
| One `enabled` option on every effect                                        | Port every example that switches one                                      | Adopted                                                                                                                              |

## What a caller sees

robot-arm, before and after:

```ts
const occludedSky = (material: shading.Material, point: shading.Point) => {
  'use gpu';
  const open = shading.Material(material);
  open.occlusion *= ao.at(point.position);
  return shading.hemisphere(open, point);
};
// shading: { ambient: occludedSky }, pointShadow: lighting.pointShadow({ count: 1, filter: 4, size: 1024 })
```

```ts
// nothing: the scene pass already has `shared: [occlusion]`
// pointShadow: { count: 1, filter: 4, size: 1024 }
```

- `lighting.create(root, { lights: [areas] })` replaces `.beneath(areas.inject())`. Two sets of panels now add up; before, the second silently replaced the first.
- `enabled: () => menu.taa` works on taa, bloom, dof, ao and shadows, and replaces `aa.enable()`.
- `effect.record(frame, target)` replaces the `target` option of `post.create`.

Exports removed: 14 (`ao.at`, `ao.from`, `ao.FromOptions`; `lighting.local`, `sunShadow`, `pointShadow` and four of their types; `environment.occluded`; three `post` types), with the members `occlusion.sampleAt`, `areas.inject`, `aa.enable` and the `distanceAt` option of dof. Added: 5 (`shading.occlusion`, `history.texture`, `history.HistoryTexture`, `lighting.Lights`, `cameras.fromEye`).

## Lines

| Code lines without comments       | Before | After |
| --------------------------------- | ------ | ----- |
| Kit source, 20 files              | 7 259  | 6 316 |
| Kit tests, 13 files               | 3 733  | 3 592 |
| Examples, 12 files                | 2 710  | 2 664 |
| Docs pages and figures, 18 files  | 3 427  | 3 360 |
| Lab harness, new, not for merging | 0      | 457   |

Occlusion 709 to 303 and area smoothing 411 to 272, on a shared `screen.ts` of 152. Lighting, sun and point shadows 1 544 to 881, on `shadowMap.ts` of 312, which `areaShadow.ts` (295 to 291) also uses. taa 586 to 487, dof 616 to 494, post 388 to 296.

Tests removed for old structure: camera uniform deduplication in `ao.at`, `ao.from` (unit and GPU), and `temporal: false` command order. Rewritten for new behaviour: discarded frames, panels in a lighting, bare encoders and `post` targets.

## Pictures

14 shots, four consecutive frames each at 2560 x 1440, are in `lab-images/` as before, after and difference x 8. I looked at all of them.

- Mean difference is at most 0.046 of 255. Frame to frame flicker matches to 0.001.
- lattice, classroom and night-market differ as much as two runs of the baseline do.
- One difference shows only in the dominoes' occlusion view: about 160 pixels within 8 of the left edge differ by up to 73, because creases now reach the edge where they used to fade.

## WGSL, characters without comments

| Kernel                      | Before               | After                |
| --------------------------- | -------------------- | -------------------- |
| Occlusion trace             | 10 426               | 9 793                |
| Occlusion denoise           | 9 477                | 6 940                |
| Panel rays, average, smooth | 12 056, 6 372, 7 530 | 12 193, 6 441, 7 583 |
| taa (night-market)          | 8 183                | 8 331                |
| dof gather                  | 8 694                | 8 658                |
| Scene, robot-arm bench      | 26 378               | 25 814               |
| Scene, dominoes floor       | 22 190               | 21 690               |
| Scene, area-lights person   | 30 779               | 30 801               |

## GPU time

2560 x 1440, one process, 160 interleaved rounds, alone on the GPU. ms, standard error at most 0.015 unless given. Pass names are inferred from their order.

| Scene                     | Before        | After         | Where                                         |
| ------------------------- | ------------- | ------------- | --------------------------------------------- |
| robot-arm                 | 3.139         | 3.058         | trace 0.321 to 0.287, denoise 0.092 to 0.070  |
| dominoes                  | 2.260         | 2.120         | trace 0.338 to 0.302, scene 1.189 to 1.115    |
| lit-models                | 1.354         | 1.305         | trace 0.153 to 0.134, denoise 0.049 to 0.039  |
| area-lights               | 4.904         | 4.866         | average 0.276 to 0.246, smooth 0.390 to 0.367 |
| night-market, earlier run | 4.815 ± 0.100 | 4.782 ± 0.095 | within noise                                  |

CPU time a frame is level: within 0.007 ms on a recording root.

## Attack

- Resizing, discarding a frame and switching every effect off and on, old against new, in eight scenes. This found one regression: history restarted after a discarded frame, so taa lost its smoothing for several frames. `history.texture` now turns back to the last submitted picture, which also spares ao and panel shadows the restart they had before.
- Two copies of each of five scenes at once match one copy alone.
- MSAA is covered by dominoes. Steady frames create no GPU objects in any example test.
- Type errors for unsampled depth, `ao.at`, `areas.inject`, `aa.enable` and `enabled: true` each name the problem at the literal or call.

## Weak points

- Leaving out `shared: [occlusion]` draws undimmed with no error. Before, forgetting the hook was as silent, but forgetting the share threw.
- With `redraw`, a shadow layer recorded into a bare encoder counts as drawn at once, as elsewhere in the kit. If that encoder is dropped, the layer stays stale. Before, it was drawn again.
- After a discarded frame, reprojection is off by that frame's camera motion for one frame.
- Not verified: phones, React Native, Safari, `ao` under `cameras.layered`.

## Checks

Types, lint and the docs build with twoslash and links pass. The one full unit run gave 1 117 of 1 120. Its three failures were two `@owns` tags and the example line counts, fixed since, and those projects pass 223 of 223. GPU tests: 371 pass, 91 skipped (the lab runs among them).

```sh
sh packages/typegpu-kit-examples/tests/lab/base.sh 87a7528f2
LAB_SIDE=base gpu-lock load run lab-light -- pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/shots
LAB_SIDE=new gpu-lock load run lab-light -- pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/shots
node packages/typegpu-kit-examples/tests/lab/compare.ts
LAB_TIME=robot-arm,dominoes,lit-models,area-lights gpu-lock time run --max-wait 120s lab-light -- pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/time --silent=false --disable-console-intercept
LAB_ATTACK=robot-arm,night-market gpu-lock load run lab-light -- pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/attack --silent=false --disable-console-intercept
```

## Merge advice

Adopt, without `lab-images/`, `tests/lab/` and this report. The lanes `frame`, `passes` and `scope` edit the same ao, taa, dof, bloom, lighting and shadow files, so merge this one first and reapply their mechanical changes on it. `rows` and `frame` also edit `history.ts`.
