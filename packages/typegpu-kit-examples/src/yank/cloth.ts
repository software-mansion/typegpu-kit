// The wallpaper: an XPBD cloth stepped in compute. Every step predicts, lets the bodies feel the
// cloth under them, pulls the strain out at several strides, coarse to fine, then collides

import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import {
  Bodies,
  CLOTH,
  CLOTH_SIZE,
  COUNT,
  FLOOR,
  GRAVITY,
  PARTICLES,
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

const { columns: COLUMNS, rows: ROWS, spacing: SPACING, thick: THICK } = CLOTH;
const GROUP = 8;

/** The strides one step pulls taut, in particles, coarse first: long ones carry a yank across. */
const STRIDES = [48, 16, 5, 1] as const;
/** How far one pass moves a particle, over the mean of its corrections. */
const RELAX = 1.55;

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

/** What changes from frame to frame. */
export const Moment = d.struct({
  /** Where the hand is as the frame starts. */
  hand: d.vec3f,
  /** Seconds one step moves the simulation. */
  dt: d.f32,
  pull: d.vec3f,
  /** 1 while the hand holds the cloth. */
  grip: d.f32,
  /** Friction between the cloth and what touches it. */
  slip: d.f32,
  /** How hard the air holds a sheet moving flat against it, per second. */
  air: d.f32,
  /** How easily it bends and shears, 0 for stiff. */
  drape: d.f32,
  /** How firmly its thickness smooths fine creases, from 0 to 1. */
  body: d.f32,
  /** Height the things hover at, below 0 while they stand. */
  hover: d.f32,
  time: d.f32,
  /** The gust under a sheet being laid. */
  gust: d.vec3f,
  /** How strongly the glass draws the cloth to where it belongs on it, per second. */
  cling: d.f32,
  /** Share of its speed the cloth loses, per second. */
  calm: d.f32,
  /** 1 while a yank may set the coin spinning. */
  twist: d.f32,
});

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
});

const Points = d.arrayOf(d.vec4f, PARTICLES);
const at = (column: number, row: number) => {
  'use gpu';
  return row * COLUMNS + column;
};

/** Where a particle belongs on the glass, in metres right and towards the viewer. */
const flatOf = (cell: d.v2u) => {
  'use gpu';
  const middle = d.vec2f(CLOTH_SIZE[0], CLOTH_SIZE[1]) * 0.5;
  return (d.vec2f(cell) * SPACING - middle) * d.vec2f(1, -1);
};

/** Where a particle that belongs at `flat` lies on the phone, its margins straight down. */
const laidAt = (flat: d.v2f) => {
  'use gpu';
  const half = d.vec2f(PHONE_HALF);
  const over = std.max(roundRect(flat, half, PHONE.corner), 0);
  const outer = std.max(std.abs(flat) - half + PHONE.corner, d.vec2f());
  const side = std.select(d.vec2f(-1), d.vec2f(1), std.ge(flat, d.vec2f()));
  const out = (outer / std.max(std.length(outer), 1e-6)) * side;
  const place = flat - out * (over * 0.96 - 0.004);
  return d.vec3f(place.x, THICK * 0.5 - over, place.y);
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
  const map = root.createMutable(d.arrayOf(d.atomic(d.i32), CELLS * 3));
  const nearest = root.createMutable(d.atomic(d.u32));
  /** Steps run since the frame began. */
  const tick = root.createMutable(d.u32);
  /** Particles lying over the glass. */
  const covering = root.createMutable(d.atomic(d.u32));
  const moment = root.createUniform(Moment);
  const grab = root.createUniform(Grab);
  const shapes = root.createReadonly(Shapes);
  const [main] = points;

  const kernel = (
    run: (input: { gid: d.v3u }) => undefined,
  ) =>
    root.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [GROUP, GROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(run),
    });

  const predicting = kernel(({ gid }) => {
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
      const drawn = std.min(now.cling * now.dt, 0.2) * (0.25 + 0.75 * inside);
      next += (laidAt(flat) - start) * drawn;
      // Whatever slipped into the phone comes out on the side it belongs to
      const sunk = roundRect(next.xz, PHONE_HALF, PHONE.corner);
      if (sunk < 0 && next.y < 0) {
        const core = PHONE_HALF - PHONE.corner;
        const outward = flat - std.clamp(flat, core * -1, core);
        const over = roundRect(flat, PHONE_HALF, PHONE.corner);
        if (over < -PHONE.rim && next.y < -0.005) {
          next.y = THICK * 0.5;
          start = d.vec3f(next);
        } else if (over > 0 && next.y < -PHONE.rim && next.y > -PHONE.thick) {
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

  const cellOf = (p: d.v3f) => {
    'use gpu';
    const cell = d.vec2i(std.floor(p.xz / CELL + d.vec2f(CELLS_X, CELLS_Z) * 0.5));
    return cell;
  };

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
  const mapping = kernel(({ gid }) => {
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
    const corner = d.vec2i(
      std.floor(p.xz / CELL + d.vec2f(CELLS_X, CELLS_Z) * 0.5 - 0.5),
    );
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
    const layers = std.clamp((count - 22) / 16 + 1, 1, 3.5);
    return d.vec4f(sum / (count * FINE), layers * THICK, 1);
  };

  /** Pulls the cloth straight between particles `stride` apart, from one buffer into the other. */
  const straining = STRIDES.map((stride, pass) => {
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

    return kernel(({ gid }) => {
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
        const give = 1.2 * moment.$.drape + 0.2;
        const cross = rest * Math.SQRT2;
        sum += pulled(p, x - 1, y - 1, cross, give, 0.5);
        sum += pulled(p, x + 1, y - 1, cross, give, 0.5);
        sum += pulled(p, x - 1, y + 1, cross, give, 0.5);
        sum += pulled(p, x + 1, y + 1, cross, give, 0.5);
        const bend = 7 * moment.$.drape + 1.5;
        sum += pulled(p, x - 3, y, rest * 3, bend, 1);
        sum += pulled(p, x + 3, y, rest * 3, bend, 1);
        sum += pulled(p, x, y - 3, rest * 3, bend, 1);
        sum += pulled(p, x, y + 3, rest * 3, bend, 1);
      }
      let next = p.xyz + sum.xyz * (RELAX / std.max(sum.w, 1));
      if (stride === 1 && x > 0 && y > 0 && x < COLUMNS - 1 && y < ROWS - 1) {
        // Its thickness keeps it from creasing as finely as its particles could
        const around =
          from.$[i - 1].xyz + from.$[i + 1].xyz + from.$[i - COLUMNS].xyz + from.$[i + COLUMNS].xyz;
        next += (around * 0.25 - p.xyz) * (moment.$.body * p.w);
      }
      to.$[i] = d.vec4f(next, p.w);
    });
  });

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

  const settling = kernel(({ gid }) => {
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
      const out = slabOut(unturned(body.turn, away), shape.half, shape.corner);
      const deep = THICK * 0.5 - out.w;
      if (deep <= -THICK) continue;
      const normal = turned(body.turn, out.xyz);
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
    if (above < THICK * 0.5) {
      p = rubbed(p, from, slab.xyz, THICK * 0.5 - above, still, pressed);
    }
    if (p.y < FLOOR + THICK) {
      p = rubbed(p, from, d.vec3f(0, 1, 0), FLOOR + THICK - p.y, still, 0);
    }

    // What the hand holds goes where the hand goes
    p = std.mix(d.vec3f(point.xyz), p, point.w);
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
  const surveying = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    const p = pointAt(x, y);
    const right = pointAt(x + 1, y);
    const left = pointAt(x - 1, y);
    const ahead = pointAt(x, y + 1);
    const back = pointAt(x, y - 1);
    const across = (right - left) * 2 + pointAt(x + 1, y + 1) - pointAt(x - 1, y + 1);
    const along = (ahead - back) * 2 + pointAt(x + 1, y + 1) - pointAt(x + 1, y - 1);
    const facing = std.cross(across, along);
    const normal = facing / std.max(std.length(facing), 1e-9);
    // Above 0 in a hollow and below 0 on a ridge, over a spacing
    const hollow = std.dot((right + left + ahead + back) * 0.25 - p, normal) / SPACING;
    normals.$[at(gid.x, gid.y)] = d.vec4f(normal, hollow);
    if (p.y > -0.01 && roundRect(p.xz, PHONE_HALF, PHONE.corner) < 0) {
      std.atomicAdd(covering.$, 1);
    }
  });

  const seeking = kernel(({ gid }) => {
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

  const holding = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const middle = std.atomicLoad(nearest.$) & 0xffff;
    const off =
      d.vec2f(
        d.f32(gid.x) - d.f32(middle % COLUMNS),
        d.f32(gid.y) - d.f32(std.intdiv(middle, COLUMNS)),
      ) * SPACING;
    const reach = std.length(off / d.vec2f(grab.$.wide, grab.$.deep));
    const firm = 1 - std.smoothstep(0.4, 1, reach);
    holds.$[i] = d.vec4f(main.$[i].xyz - grab.$.hand, firm);
  });

  /** Lays the cloth over the phone, its margins straight down, for the steps to settle. */
  const draping = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    main.$[i] = d.vec4f(laidAt(flatOf(gid.xy)), 1);
    velocities.$[i] = d.vec4f();
    holds.$[i] = d.vec4f();
    normals.$[i] = d.vec4f(0, 1, 0, 0);
  });

  /** Stacks the cloth in pleats behind the phone, out of sight, with its front hem on top. */
  const stacking = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const along = d.f32(gid.y) * SPACING;
    const pleat = std.abs(std.fract(along / 0.5) - 0.5) * 2;
    main.$[i] = d.vec4f(
      d.f32(gid.x) * SPACING - CLOTH_SIZE[0] * 0.5,
      -0.06 - along * 0.14,
      -PHONE.half[1] - 0.08 - pleat * 0.24,
      1,
    );
    velocities.$[i] = d.vec4f();
    normals.$[i] = d.vec4f(0, 1, 0, 0);
    holds.$[i] = d.vec4f();
  });

  const over = (pass: TgpuComputePass, pipeline: ReturnType<typeof kernel>) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(COLUMNS / GROUP), Math.ceil(ROWS / GROUP));
  };

  return {
    moment,
    shapes,
    points: main,
    normals,
    covering,
    underfoot,
    /** Seconds since the frame began at the step being run. */
    tick,

    /** Lays the cloth down flat at once. */
    drape: (pass: TgpuComputePass) => over(pass, draping),
    /** Folds it away behind the phone, for a hand to draw out. */
    stack: (pass: TgpuComputePass) => over(pass, stacking),

    /** Takes hold of the cloth where a ray meets it, or at `chosen`, with the hand at `hand`. */
    take(pass: TgpuComputePass, how: d.InferInput<typeof Grab>) {
      grab.write(how);
      nearest.write(0xffffffff);
      over(pass, seeking);
      over(pass, holding);
    },

    /** Steps the cloth, with `between` stepping the bodies on it. */
    step(pass: TgpuComputePass, between: () => void) {
      over(pass, predicting);
      pass.setPipeline(clearing);
      pass.dispatchWorkgroups(Math.ceil((CELLS * 3) / 64));
      over(pass, mapping);
      between();
      for (const strain of straining) over(pass, strain);
      over(pass, settling);
      pass.setPipeline(counting);
      pass.dispatchWorkgroups(1);
    },

    /** Finds the normals once the steps are done. */
    survey: (pass: TgpuComputePass) => over(pass, surveying),
  };
}

/** The row the handle is sewn to, a little up from the front hem. */
export const HANDLE_ROW = 8;
/** The particle at the middle of the front hem, which the handle is sewn to. */
export const HANDLE = Math.floor(COLUMNS / 2) + COLUMNS * HANDLE_ROW;

export type Cloth = ReturnType<typeof createCloth>;
