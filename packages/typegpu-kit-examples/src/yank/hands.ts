// What takes the cloth and puts it somewhere: a hand that grips it, and the two ways it is laid out

import { d, std, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { CLOTH_SIZE, PHONE } from './stage.ts';
import { at, COLUMNS, flatOf, kernelOf, laidAt, over, Points, ROWS, SPACING } from './weave.ts';

/** A grab: the point of the hand and the ray it came along, or the particle it takes. */
const Grab = d.struct({
  origin: d.vec3f,
  /** The particle to take, or -1 for the one nearest the ray. */
  chosen: d.i32,
  direction: d.vec3f,
  /** How far along the hem the grip reaches, in metres. */
  wide: d.f32,
  hand: d.vec3f,
  /** How far into the cloth the grip reaches. */
  deep: d.f32,
  /** How far to each side of it two hands hold, or 0 for one. */
  aside: d.f32,
  /** How far apart they stay, as a share of the cloth between them. */
  apart: d.f32,
});

type Sheet = TgpuMutable<typeof Points>;

export function createHands(
  root: TgpuRoot,
  sheet: { main: Sheet; velocities: Sheet; holds: Sheet; normals: Sheet },
) {
  const { main, velocities, holds, normals } = sheet;
  const nearest = root.createMutable(d.atomic(d.u32));
  /** The particle last taken hold of. */
  const held = root.createMutable(d.u32);
  const grab = root.createUniform(Grab);

  const seeking = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const ray = grab.$;
    if (ray.chosen >= 0) {
      if (i === d.u32(ray.chosen)) std.atomicStore(nearest.$, i);
      return;
    }
    const sight = main.$[i].xyz - ray.origin;
    const along = std.dot(sight, ray.direction);
    const off = std.length(sight - ray.direction * along);
    // The nearest to the eye among those on the ray, else the nearest to the ray
    const score = std.saturate(off * 0.4 + along * 0.02) * 65535;
    std.atomicMin(nearest.$, (d.u32(score) << 16) | i);
  });

  const holding = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const middle = std.atomicLoad(nearest.$) & 0xffff;
    if (i === middle) held.$ = i;
    const off =
      d.vec2f(
        d.f32(gid.x) - d.f32(middle % COLUMNS),
        d.f32(gid.y) - d.f32(std.intdiv(middle, COLUMNS)),
      ) * SPACING;
    const beside = d.vec2f(std.abs(off.x) - grab.$.aside, off.y);
    const reach = std.length(beside / d.vec2f(grab.$.wide, grab.$.deep));
    const firm = 1 - std.smoothstep(0.4, 1, reach);
    const from = main.$[i].xyz - grab.$.hand;
    holds.$[i] = d.vec4f(from * d.vec3f(grab.$.apart, 1, 1), firm);
  });

  /** Lays the cloth over the phone, its margins straight down, for the steps to settle. */
  const draping = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    main.$[i] = d.vec4f(laidAt(flatOf(gid.xy)), 1);
    velocities.$[i] = d.vec4f();
    holds.$[i] = d.vec4f();
    normals.$[i] = d.vec4f(0, 1, 0, 0);
  });

  /** Stacks the cloth in pleats under the phone, which hides them, with its front hem on top. */
  const stacking = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const along = d.f32(gid.y) * SPACING;
    const pleat = std.abs(std.fract(along / 0.5) - 0.5) * 2;
    main.$[i] = d.vec4f(
      d.f32(gid.x) * SPACING - CLOTH_SIZE[0] * 0.5,
      -0.13 - along * 0.1,
      -PHONE.half[1] + 0.3 - pleat * 0.24,
      1,
    );
    velocities.$[i] = d.vec4f();
    normals.$[i] = d.vec4f(0, 1, 0, 0);
    holds.$[i] = d.vec4f();
  });

  return {
    held,
    /**
     * Lays the cloth down flat at once. Runs the other kernels before it, as each makes its bindings
     * on its first run, which would be in the middle of a pull.
     */
    drape(pass: TgpuComputePass) {
      nearest.write(0);
      for (const kernel of [seeking, holding, stacking, draping]) over(pass, kernel);
    },
    /** Folds it away behind the phone, for a hand to draw out. */
    stack: (pass: TgpuComputePass) => over(pass, stacking),

    /** Takes hold of the cloth where a ray meets it, or at `chosen`, with the hand at `hand`. */
    take(pass: TgpuComputePass, how: d.InferInput<typeof Grab>) {
      grab.write(how);
      nearest.write(0xffffffff);
      over(pass, seeking);
      over(pass, holding);
    },
  };
}
