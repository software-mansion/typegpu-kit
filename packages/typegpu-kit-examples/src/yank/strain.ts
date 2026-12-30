// What keeps the cloth its size: every particle is pulled towards its neighbours at several strides

import { d, std, tgpu, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { at, COLUMNS, kernelOf, Points, ROWS, SPACING, type Moment } from './weave.ts';

/** The strides one step pulls taut, in particles, coarse first: long ones carry a yank across. */
const STRIDES = [48, 16, 5, 1] as const;
/**
 * How much its threads give as it bends and shears, stiff and draped, in metres of stretch per newton
 * for a particle of 1 kg. The stretch along them gives nothing.
 */
const GIVES = { shear: d.vec2f(0.56e-6, 3.9e-6), bend: d.vec2f(4.2e-6, 2.36e-5) };
/** How far one pass moves a particle, over the mean of its corrections. At 1.55 hems buckle into shreds. */
const RELAX = 1.2;

/** The kernels that take the strain out of `points`, from the first to the second and back again. */
export function createStrain(
  root: TgpuRoot,
  points: readonly [TgpuMutable<typeof Points>, TgpuMutable<typeof Points>],
  given: {
    /** How far folds that touch push a particle, found in even steps. */
    parted: TgpuMutable<typeof Points>;
    tick: TgpuMutable<d.U32>;
    moment: TgpuUniform<typeof Moment>;
  },
) {
  const { parted, tick, moment } = given;
  /**
   * Pulls the cloth straight between particles `stride` apart, from one buffer into the other. Each
   * short step meets a constraint once, so its multiplier starts at 0 and the compliance over the
   * step squared is all that softens it.
   */
  return STRIDES.map((stride, pass) => {
    const from = points[pass % 2];
    const to = points[(pass + 1) % 2];
    const rest = stride * SPACING;

    /** The correction towards a neighbour in `xyz`, and in `w` whether there is one. */
    const pulled = tgpu.fn(
      [d.vec4f, d.i32, d.i32, d.f32, d.f32, d.f32],
      d.vec4f,
    )((p, column, row, length, give, press) => {
      'use gpu';
      if (column < 0 || row < 0 || column >= COLUMNS || row >= ROWS) return d.vec4f();
      const q = from.$[at(d.u32(column), d.u32(row))];
      const apart = q.xyz - p.xyz;
      const far = std.max(std.length(apart), 1e-6);
      const error = far - length;
      const share = p.w / (p.w + q.w + give + 1e-5);
      // Cloth resists a pull and hardly a push
      const push = std.select(press, d.f32(1), error > 0);
      if (push === 0) return d.vec4f();
      return d.vec4f((apart / far) * (error * share * push), 1);
    });

    return kernelOf(root, ({ gid }) => {
      'use gpu';
      if (gid.x >= COLUMNS || gid.y >= ROWS) return;
      const i = at(gid.x, gid.y);
      const p = d.vec4f(from.$[i]);
      const x = d.i32(gid.x);
      const y = d.i32(gid.y);
      const press = d.f32(stride === 1 ? 0.6 : 0);
      let sum = pulled(p, x - stride, y, rest, 0, press);
      sum += pulled(p, x + stride, y, rest, 0, press);
      sum += pulled(p, x, y - stride, rest, 0, press);
      sum += pulled(p, x, y + stride, rest, 0, press);
      if (stride === 1) {
        const drape = moment.$.drape;
        const square = moment.$.dt * moment.$.dt;
        const give = std.mix(GIVES.shear.x, GIVES.shear.y, drape) / square;
        const cross = rest * Math.SQRT2;
        sum += pulled(p, x - 1, y - 1, cross, give, 0.5);
        sum += pulled(p, x + 1, y - 1, cross, give, 0.5);
        sum += pulled(p, x - 1, y + 1, cross, give, 0.5);
        sum += pulled(p, x + 1, y + 1, cross, give, 0.5);
        const bend = std.mix(GIVES.bend.x, GIVES.bend.y, drape) / square;
        sum += pulled(p, x - 3, y, rest * 3, bend, 1);
        sum += pulled(p, x + 3, y, rest * 3, bend, 1);
        sum += pulled(p, x, y - 3, rest * 3, bend, 1);
        sum += pulled(p, x, y + 3, rest * 3, bend, 1);
      }
      let next = p.xyz + sum.xyz * (RELAX / std.max(sum.w, 1));
      if (stride === 1) {
        // Its thickness keeps it from creasing as finely as its particles could, along a hem too
        const inX = x > 0 && x < COLUMNS - 1;
        const inY = y > 0 && y < ROWS - 1;
        let around = d.vec3f();
        if (inX) around += (from.$[i - 1].xyz + from.$[i + 1].xyz) * 0.5 - p.xyz;
        if (inY) around += (from.$[i - COLUMNS].xyz + from.$[i + COLUMNS].xyz) * 0.5 - p.xyz;
        const share = std.select(d.f32(1), 0.5, inX && inY);
        next += around * (share * moment.$.body * p.w);
      }
      // Not while the cloth is being laid, so that no crumple holds itself shut
      if (pass === 0 && (tick.$ + moment.$.odd) % 2 === 0 && moment.$.cling === 0)
        next += parted.$[i].xyz * p.w;
      to.$[i] = d.vec4f(next, p.w);
    });
  });
}
