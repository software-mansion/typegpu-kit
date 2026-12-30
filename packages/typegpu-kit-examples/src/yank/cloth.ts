// The wallpaper: an XPBD cloth stepped in compute. Every step predicts, lets the bodies feel the
// cloth under them, pulls the strain out at several strides, coarse to fine, then collides

import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import {
  Bodies,
  COUNT,
  DOCK,
  FLOOR,
  GRAVITY,
  PHONE,
  PHONE_HALF,
  PLINTH,
  plateOut,
  roundRect,
  Shapes,
  slabOut,
  turned,
  unturned,
} from './stage.ts';
import { createHands } from './hands.ts';
import { createLayers } from './layers.ts';
import { createStrain } from './strain.ts';
import {
  at,
  COLUMNS,
  flatOf,
  kernelOf,
  laidAt,
  Moment,
  over,
  Points,
  ROWS,
  SPACING,
  THICK,
} from './weave.ts';

/** The cells that gather the cloth lying on the glass, for the bodies' feet to read. */
export const CELL = SPACING * 2;
const CELLS_X = Math.ceil((PHONE.half[0] * 2 + 0.06) / CELL);
const CELLS_Z = Math.ceil((PHONE.half[1] * 2 + 0.06) / CELL);
const CELLS = CELLS_X * CELLS_Z;
/** Steps of a fixed-point velocity a metre per second takes in a cell. */
const FINE = 512;
/** Cloth higher than this over the glass is not underfoot. */
const UNDERFOOT = 0.022;
/** Acceleration a newton gives one particle, softened, as the solver shares it out unevenly. */
const LOADED = 1 / (0.28 * SPACING * SPACING) / 6;
/** The fastest a particle moves, in metres per second. */
const FASTEST = 26;

const cellOf = (p: d.v3f) => {
  'use gpu';
  const cell = d.vec2i(std.floor(p.xz / CELL + d.vec2f(CELLS_X, CELLS_Z) * 0.5));
  return cell;
};

export function createCloth(root: TgpuRoot, bodies: TgpuMutable<typeof Bodies>) {
  /** Position, and in `w` 1 for a free particle down to 0 for one the hand holds. */
  const points = [root.createMutable(Points), root.createMutable(Points)] as const;
  const before = root.createMutable(Points);
  const velocities = root.createMutable(Points);
  /** Where the hand holds each particle, from the hand, and how firmly. */
  const holds = root.createMutable(Points);
  /** The unit normal, and how folded the cloth is there. */
  const normals = root.createMutable(Points);
  /** The same before they are evened out. */
  const facings = root.createMutable(Points);
  const map = root.createMutable(d.arrayOf(d.atomic(d.i32), CELLS * 3));
  /** Steps run since the frame began. */
  const tick = root.createMutable(d.u32);
  /** Particles lying over the glass. */
  const covering = root.createMutable(d.atomic(d.u32));
  const moment = root.createUniform(Moment);
  const shapes = root.createReadonly(Shapes);
  const [main] = points;

  const hands = createHands(root, { main, velocities, holds, normals });
  /** 1 in every other step, which goes on from one frame to the next. */
  let odd = 0;
  const layers = createLayers(root, main);
  const straining = createStrain(root, points, { parted: layers.parted, tick, moment });

  const predicting = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const now = moment.$;
    let start = main.$[i].xyz;
    const normal = normals.$[i].xyz;
    let velocity = velocities.$[i].xyz;

    const through = velocity - now.gust;
    velocity -= normal * std.dot(through, normal) * std.min(now.air * now.dt, 0.5);
    velocity *= 1 - std.min(now.calm * now.dt, 0.5);
    velocity.y -= GRAVITY * now.dt;

    let next = start + velocity * now.dt;
    if (now.cling > 0) {
      const flat = flatOf(gid.xy);
      const inside = std.smoothstep(0.1, -0.05, roundRect(flat, PHONE_HALF, PHONE.corner));
      const drawn = std.min(now.cling * now.dt, 0.2) * (0.4 + 0.6 * inside);
      next += (laidAt(flat) - start) * drawn;
      // Whatever slipped into the phone comes out on the side it belongs to
      const sunk = roundRect(next.xz, PHONE_HALF, PHONE.corner);
      if (sunk < 0 && next.y < 0) {
        const core = PHONE_HALF - PHONE.corner;
        const outward = flat - std.clamp(flat, core * -1, core);
        const past = roundRect(flat, PHONE_HALF, PHONE.corner);
        if (past < -PHONE.rim && next.y < -0.005) {
          next.y = THICK * 0.5;
          start = d.vec3f(next);
        } else if (past > -PHONE.rim && sunk < -PHONE.rim - 0.004) {
          const out = std.normalize(outward + d.vec2f(0, 1e-5)) * std.min(THICK * 0.5 - sunk, 0.02);
          next += d.vec3f(out.x, 0, out.y);
          start = d.vec3f(next);
        }
      }
    }
    const hold = holds.$[i];
    const firm = hold.w * now.grip;
    const hand = now.hand + now.pull * (now.dt * d.f32(tick.$ + 1));
    next = std.mix(next, hand + hold.xyz, firm);
    before.$[i] = d.vec4f(start, 0);
    main.$[i] = d.vec4f(next, 1 - std.smoothstep(0, 0.6, firm));
  });

  const clearing = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= CELLS * 3) return;
      std.atomicStore(map.$[gid.x], 0);
    }),
  });

  /** Leaves each particle on the glass in its cell. */
  const mapping = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const p = main.$[i].xyz;
    if (p.y > UNDERFOOT || p.y < -UNDERFOOT) return;
    const cell = cellOf(p);
    if (std.any(std.lt(cell, d.vec2i())) || cell.x >= CELLS_X || cell.y >= CELLS_Z) return;
    const slot = (cell.y * CELLS_X + cell.x) * 3;
    const velocity = (p - before.$[i].xyz) / moment.$.dt;
    std.atomicAdd(map.$[slot], 1);
    std.atomicAdd(map.$[slot + 1], d.i32(velocity.x * FINE));
    std.atomicAdd(map.$[slot + 2], d.i32(velocity.z * FINE));
  });

  /**
   * What lies under a point: the cloth's velocity along x and z in `xy`, its height over the glass
   * in `z`, and in `w` whether there is any.
   */
  const underfoot = (p: d.v3f) => {
    'use gpu';
    const corner = d.vec2i(std.floor(p.xz / CELL + d.vec2f(CELLS_X, CELLS_Z) * 0.5 - 0.5));
    let count = d.f32(0);
    let sum = d.vec2f();
    for (const k of tgpu.unroll(std.range(4))) {
      const cell = corner + d.vec2i(k % 2, k >> 1);
      if (cell.x >= 0 && cell.y >= 0 && cell.x < CELLS_X && cell.y < CELLS_Z) {
        const slot = (cell.y * CELLS_X + cell.x) * 3;
        count += d.f32(std.atomicLoad(map.$[slot]));
        sum += d.vec2f(
          d.f32(std.atomicLoad(map.$[slot + 1])),
          d.f32(std.atomicLoad(map.$[slot + 2])),
        );
      }
    }
    if (count < 2) return d.vec4f();
    // One layer leaves 4 particles a cell; a fold lifts what stands on it
    const deep = std.clamp((count - 22) / 16 + 1, 1, 3.5);
    return d.vec4f(sum / (count * FINE), deep * THICK, 1);
  };

  /**
   * Moves a point out of a surface it is `deep` inside, along `normal`, and holds it by friction
   * against that surface's own `drift` this step, as hard as it presses: by its depth, plus
   * `weight` from a thing standing on it.
   */
  const rubbed = tgpu.fn(
    [d.vec3f, d.vec3f, d.vec3f, d.f32, d.vec3f, d.f32],
    d.vec3f,
  )((p, from, normal, deep, drift, weight) => {
    'use gpu';
    const out = p + normal * deep;
    const moved = out - from - drift;
    const along = moved - normal * std.dot(moved, normal);
    const far = std.length(along);
    const held = std.min((moment.$.slip * (deep + weight)) / std.max(far, 1e-7), 1);
    return out - along * held;
  });

  const settling = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const now = moment.$;
    const from = before.$[i].xyz;
    const point = main.$[i];
    let p = d.vec3f(point.xyz);
    let pressed = d.f32(0);

    for (let k = d.u32(0); k < COUNT; k++) {
      const body = bodies.$[k];
      const shape = shapes.$[k];
      const away = p - body.position;
      if (std.dot(away, away) > std.dot(shape.half, shape.half) + 0.01) continue;
      let half = d.vec3f(shape.half);
      if (k === DOCK && now.hover < 0 && body.upright > 0.97 && from.y > body.position.y) {
        // A flap that flips up beside the low tray slides under it, and is not dragged across it
        half = d.vec3f(half.x, 1, half.z);
      }
      const out = slabOut(unturned(body.turn, away), half, shape.corner);
      let deep = THICK * 0.5 - out.w;
      if (deep <= -THICK) continue;
      let normal = turned(body.turn, out.xyz);
      if (out.w < 0 && normal.y > 0.5 && from.y < body.position.y) {
        // It came from below, so it goes back there and not up through a thin thing
        const height = std.abs(std.dot(shape.half, std.abs(unturned(body.turn, normal))));
        deep = height * 2 - deep + THICK;
        normal = normal * -1;
      }
      const drift = (body.velocity + std.cross(body.spin, away)) * now.dt;
      let weight = d.f32(0);
      if (normal.y < -0.7 && p.y < UNDERFOOT) {
        // Its weight, shared by the particles under it, against the weight of one of them
        const under = (4 * shape.half.x * shape.half.z) / (SPACING * SPACING);
        weight = std.min((body.load / under) * LOADED * now.dt * now.dt, 0.004);
        pressed = weight;
      }
      p = rubbed(p, from, normal, std.max(deep, 0), drift, weight);
    }

    // What the hand holds goes where the hand goes, though not into the phone
    p = std.mix(d.vec3f(point.xyz), p, point.w);
    pressed *= point.w;
    const still = d.vec3f();
    const plinth = plateOut(
      p - d.vec3f(0, (FLOOR - PHONE.thick) * 0.5, 0),
      d.vec3f(PLINTH.half[0], (-FLOOR - PHONE.thick) * 0.5, PLINTH.half[1]),
      PLINTH.corner,
    );
    if (plinth.w < THICK) p = rubbed(p, from, plinth.xyz, THICK - plinth.w, still, 0);
    const slab = plateOut(
      p + d.vec3f(0, PHONE.thick * 0.5, 0),
      d.vec3f(PHONE.half[0], PHONE.thick * 0.5, PHONE.half[1]) - PHONE.rim,
      PHONE.corner - PHONE.rim,
    );
    const above = slab.w - PHONE.rim;
    if (above < THICK * 0.9) {
      p = rubbed(p, from, slab.xyz, THICK * 0.9 - above, still, pressed);
    }
    if (p.y < FLOOR + THICK) {
      p = rubbed(p, from, d.vec3f(0, 1, 0), FLOOR + THICK - p.y, still, 0);
    }

    let velocity = (p - from) / now.dt;
    const speed = std.length(velocity);
    velocity *= std.min(1, FASTEST / std.max(speed, 1e-4));
    velocities.$[i] = d.vec4f(velocity, 0);
    main.$[i] = d.vec4f(from + velocity * now.dt, point.w);
  });

  const counting = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      tick.$ += 1;
    }),
  });

  const pointAt = (column: number, row: number) => {
    'use gpu';
    const x = std.clamp(column, 0, COLUMNS - 1);
    const y = std.clamp(row, 0, ROWS - 1);
    return main.$[at(d.u32(x), d.u32(y))].xyz;
  };

  /** Normals over two particles each way, and what still covers the glass. */
  const surveying = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    const p = pointAt(x, y);
    // Over two particles each way, so the shading runs smooth over what the solver leaves
    const right = pointAt(x + 2, y);
    const left = pointAt(x - 2, y);
    const ahead = pointAt(x, y + 2);
    const back = pointAt(x, y - 2);
    const across = (right - left) * 2 + pointAt(x + 2, y + 2) - pointAt(x - 2, y + 2);
    const along = (ahead - back) * 2 + pointAt(x + 2, y + 2) - pointAt(x + 2, y - 2);
    const facing = std.cross(across, along);
    const normal = facing / std.max(std.length(facing), 1e-9);
    // Above 0 in a hollow and below 0 on a ridge, over a spacing
    const hollow = std.dot((right + left + ahead + back) * 0.25 - p, normal) / (SPACING * 2);
    facings.$[at(gid.x, gid.y)] = d.vec4f(normal, hollow);
    if (p.y > -0.01 && roundRect(p.xz, PHONE_HALF, PHONE.corner) < 0) {
      std.atomicAdd(covering.$, 1);
    }
  });

  const facingAt = (column: number, row: number) => {
    'use gpu';
    const x = std.clamp(column, 0, COLUMNS - 1);
    const y = std.clamp(row, 0, ROWS - 1);
    return d.vec4f(facings.$[at(d.u32(x), d.u32(y))]);
  };
  /** Evens the normals out, as the threads of a real cloth bend no finer. */
  const evening = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    let sum = facingAt(x, y) * 2;
    for (const k of tgpu.unroll([1, 3])) {
      sum += facingAt(x - k, y) + facingAt(x + k, y) + facingAt(x, y - k) + facingAt(x, y + k);
    }
    const normal = sum.xyz / std.max(std.length(sum.xyz), 1e-6);
    normals.$[at(gid.x, gid.y)] = d.vec4f(normal, sum.w / 10);
  });

  return {
    moment,
    shapes,
    points: main,
    normals,
    covering,
    underfoot,
    /** Steps run since the frame began. */
    tick,
    ...hands,

    /** Starts a frame's steps, under what `now` says. */
    begin(now: Omit<d.InferInput<typeof Moment>, 'odd'>) {
      moment.write({ ...now, odd });
      tick.write(0);
      covering.write(0);
    },

    /** Steps the cloth, with `between` stepping the bodies on it, its folds kept apart if `folds`. */
    step(pass: TgpuComputePass, folds: boolean, between: () => void) {
      over(pass, predicting);
      pass.setPipeline(clearing);
      pass.dispatchWorkgroups(Math.ceil((CELLS * 3) / 64));
      over(pass, mapping);
      between();
      // Folds drift slowly against each other, so every other step finds them
      if (odd === 0 && folds) layers.part(pass);
      odd = 1 - odd;
      for (const strain of straining) over(pass, strain);
      over(pass, settling);
      pass.setPipeline(counting);
      pass.dispatchWorkgroups(1);
    },

    /** Finds the normals once the steps are done. */
    survey(pass: TgpuComputePass) {
      over(pass, surveying);
      over(pass, evening);
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
