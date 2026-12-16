// The cars, which prove the roads by driving them. A car holds half of one lane of a cell, and
// moves into the next half once it is free, so queues form and no two share a place. Where three
// roads or more meet, the two directions take turns. A car whose road is gone starts on another

import { pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { bitOf, CELLS, crosses, opposite, STEPS, type Grid } from './grid.ts';
import { optionOf } from './options.ts';
import { Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import { SAMPLES, type Roads } from './roads.ts';
import { SIDES } from './rules.ts';
import type { Display } from './shown.ts';

export const MOST_CARS = 4096;
const WORKGROUP = 64;
/** Places a car can hold in a cell: the near and far half of the lane from each side. */
const HALVES = 2;
const PLACES = SIDES * HALVES;
/** Bits of a place that name the car there, under those that count frames. */
const CAR_BITS = 12;

/** How far right of the middle of the road cars keep, in tiles. */
const LANE = 0.125;
/** Tiles a second, at least and at most, and how fast a car gets there. */
const CRUISE = { least: 0.9, most: 1.5, gain: 1.6 };
/** Seconds each direction has a junction to itself. */
const TURN_TAKES = 2.2;
/** Seconds a car waits before it starts again elsewhere, which clears jams that can't move. */
const PATIENCE = 9;
/** How far ahead and behind a car its wheels stand, in tiles, and how fast it comes and goes. */
const AXLE = 0.12;
const COMES = 3;
/** Cells a second tried by a car without a road. */
const TRIES = 16;

const Car = d.struct({
  cell: d.u32,
  enter: d.u32,
  leave: d.u32,
  /** Share of the way through the cell. */
  along: d.f32,
  speed: d.f32,
  /** Seconds since it last moved. */
  waited: d.f32,
  /** When it started, in seconds, or 0 while it has no road. */
  born: d.f32,
  /** From 0 to 1 as it comes, and back as its road goes. */
  size: d.f32,
  /** Where it was last frame. */
  was: d.vec3f,
});

const Frame = d.struct({
  /** Seconds since the last one, but no more than a car can drive within its cell. */
  dt: d.f32,
  /** Counts frames from 1, so places marked in earlier ones read as free. */
  stamp: d.u32,
  cars: d.u32,
});

/** One of the sides a road crosses but the one a car came from, unless the road ends there. */
const wayFrom = (sides: number, enter: number) => {
  'use gpu';
  const ahead = opposite(enter);
  const others = sides & ~bitOf(enter);
  if (others === 0) return enter;
  if (crosses(others, ahead) && randf.sample() < 0.55) return ahead;
  return optionOf(d.vec2u(others, 0), d.u32(randf.sample() * d.f32(std.countOneBits(others))));
};

/** Tiles driven through a cell, by the sides crossed. */
const lengthOf = (enter: number, leave: number) => {
  'use gpu';
  const turn = (leave - enter) & 3;
  if (turn === 2) return d.f32(1);
  if (turn === 0) return d.f32(1.3);
  return std.select(d.f32(0.98), 0.59, turn === 3);
};

const rightOf = (heading: d.v2f) => {
  'use gpu';
  return d.vec2f(-heading.y, heading.x);
};

/** Where a car is in its cell, and the way it heads there. */
const wayAt = (enter: number, leave: number, t: number) => {
  'use gpu';
  const inward = d.vec2f(STEPS.$[opposite(enter)]);
  const outward = d.vec2f(STEPS.$[leave]);
  const a = inward * -0.5 + rightOf(inward) * LANE;
  const b = outward * 0.5 + rightOf(outward) * LANE;
  // A cubic that leaves and arrives along the road, as near a circle as its pull allows
  const turn = (leave - enter) & 3;
  let pull = d.f32(1);
  if (turn === 0) pull = 2;
  else if (turn === 3) pull = 0.62;
  else if (turn === 1) pull = 1.04;
  const t2 = t * t;
  const t3 = t2 * t;
  const at =
    a * (2 * t3 - 3 * t2 + 1) +
    inward * (pull * (t3 - 2 * t2 + t)) +
    b * (3 * t2 - 2 * t3) +
    outward * (pull * (t3 - t2));
  const heading =
    (b - a) * (6 * (t - t2)) +
    inward * (pull * (3 * t2 - 4 * t + 1)) +
    outward * (pull * (3 * t2 - 2 * t));
  return d.vec4f(at, std.normalize(heading));
};

export interface TrafficOptions {
  readonly grid: Grid;
  readonly display: Display;
  readonly relief: Relief;
  readonly roads: Roads;
  /** Where each car's row goes, from its first on. */
  readonly rows: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
  /** The first car's model, and how many kinds there are. */
  readonly model: number;
  readonly kinds: number;
}

export function createTraffic(
  root: TgpuRoot,
  { grid, display, relief, roads, rows: rowsBuffer, model, kinds }: TrafficOptions,
) {
  const carsBuffer = root.createBuffer(d.arrayOf(Car, MOST_CARS)).$usage('storage').$name('cars');
  const places = (name: string) =>
    root
      .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS * PLACES))
      .$usage('storage')
      .$name(name);
  const takenBuffer = places('places taken');
  const claimedBuffer = places('places claimed');
  const frame = root.createUniform(Frame);
  const { now, inside, indexOf, cellAt } = grid;
  const sidesOf = display.openAt;

  const cars = carsBuffer.as('mutable');
  const taken = takenBuffer.as('mutable');
  const claimed = claimedBuffer.as('mutable');
  const rows = rowsBuffer.as('mutable');

  const placeOf = (car: d.Infer<typeof Car>) => {
    'use gpu';
    return car.cell * PLACES + car.enter * HALVES + std.select(d.u32(0), 1, car.along >= 0.5);
  };

  /** The place ahead of a car, or the one it holds where its road is closed. */
  const aheadOf = (car: d.Infer<typeof Car>) => {
    'use gpu';
    const here = placeOf(car);
    if (car.along < 0.5) return here + 1;
    const beside = cellAt(car.cell) + STEPS.$[car.leave];
    if (!inside(beside)) return here;
    const next = indexOf(beside);
    const enter = opposite(car.leave);
    const sides = sidesOf(next);
    if (!crosses(sides, enter)) return here;
    if (std.countOneBits(sides) > 2) {
      const turn = d.u32(now.$.time / TURN_TAKES + std.fract(d.f32(next) * 0.618));
      if (((turn ^ enter) & 1) !== 0) return here;
    }
    return next * PLACES + enter * HALVES;
  };

  const stamped = (id: number) => {
    'use gpu';
    return (frame.$.stamp << CAR_BITS) | id;
  };

  const kernel = (name: string, body: (id: number) => void) =>
    root
      .createComputePipeline({
        compute: tgpu.computeFn({
          workgroupSize: [WORKGROUP],
          in: { gid: d.builtin.globalInvocationId },
        })(({ gid }) => {
          'use gpu';
          if (gid.x >= MOST_CARS) return;
          body(gid.x);
        }),
      })
      .$name(name);

  const mark = kernel('mark cars', (id) => {
    'use gpu';
    const car = Car(cars.$[id]);
    if (id >= frame.$.cars || car.born <= 0) return;
    std.atomicMax(taken.$[placeOf(car)], stamped(id));
  });

  const seed = (id: number) => {
    'use gpu';
    randf.seed2(d.vec2f(d.f32(id) * 0.37, d.f32(frame.$.stamp % 65536) * 0.013));
  };

  // A car without a road claims a place to start from, so that it meets nobody there either
  const claim = kernel('claim places', (id) => {
    'use gpu';
    if (id >= frame.$.cars) return;
    const car = Car(cars.$[id]);
    if (car.born > 0) {
      std.atomicMax(claimed.$[aheadOf(car)], stamped(id));
      return;
    }
    seed(id);
    if (car.size > 0 || randf.sample() >= frame.$.dt * TRIES) return;
    const cell = d.u32(randf.sample() * d.f32(now.$.size * now.$.size));
    const sides = sidesOf(cell);
    if (std.countOneBits(sides) !== 2) return;
    car.cell = cell;
    car.enter = std.firstTrailingBit(sides);
    if (randf.sample() > 0.5) car.enter = std.firstLeadingBit(sides);
    car.leave = wayFrom(sides, car.enter);
    car.along = 0.25;
    car.speed = 0;
    car.waited = 0;
    cars.$[id] = Car(car);
    std.atomicMax(claimed.$[placeOf(car)], stamped(id));
  });

  /** Whether a place is empty and this car's to enter. */
  const wins = (id: number, place: number) => {
    'use gpu';
    return (
      std.atomicLoad(taken.$[place]) >>> CAR_BITS !== frame.$.stamp &&
      std.atomicLoad(claimed.$[place]) === stamped(id)
    );
  };

  /** A road's height at a share of the way through its cell. */
  const heightAt = (variant: number, enter: number, t: number) => {
    'use gpu';
    const u = std.select(1 - t, t, enter < 2) * (SAMPLES - 1);
    const low = d.u32(std.clamp(std.floor(u), 0, SAMPLES - 2));
    const from = roads.$[variant].heights[low];
    return std.mix(from, roads.$[variant].heights[low + 1], std.saturate(u - d.f32(low)));
  };

  const drive = kernel('drive cars', (id) => {
    'use gpu';
    const car = Car(cars.$[id]);
    const row = Piece();
    row.model = d.u32(model + kinds);
    seed(id);

    const here = sidesOf(car.cell);
    const holds = crosses(here, car.enter) && crosses(here, car.leave);
    if (id >= frame.$.cars || !holds || car.cell >= now.$.size * now.$.size) car.born = 0;
    else if (car.born <= 0) {
      if (wins(id, placeOf(car))) car.born = now.$.time;
    } else {
      const place = aheadOf(car);
      const free = place !== placeOf(car) && wins(id, place);
      const cruise = std.mix(CRUISE.least, CRUISE.most, std.fract(d.f32(id) * 0.618));
      car.speed = std.min(car.speed + CRUISE.gain * frame.$.dt, cruise);
      const edge = std.select(d.f32(1), 0.5, car.along < 0.5);
      let next = car.along + (car.speed * frame.$.dt) / lengthOf(car.enter, car.leave);
      car.waited += frame.$.dt;
      if (!free && next >= edge) {
        next = std.max(car.along, edge - 0.001);
        car.speed = 0;
      } else car.waited = 0;
      if (next >= 1) {
        car.cell = indexOf(cellAt(car.cell) + STEPS.$[car.leave]);
        car.enter = opposite(car.leave);
        car.leave = wayFrom(sidesOf(car.cell), car.enter);
        next -= 1;
      }
      car.along = next;
      if (car.waited > PATIENCE) car.born = 0;
    }

    const grows = std.select(d.f32(-COMES), COMES, car.born > 0);
    car.size = std.saturate(car.size + grows * frame.$.dt);
    if (car.size > 0) {
      const way = wayAt(car.enter, car.leave, car.along);
      const variant = display.shown.$[car.cell].look & 255;
      const at = grid.worldAt(d.vec2f(cellAt(car.cell)) + 0.5) + way.xy;
      const nose =
        relief.surfaceAt(at + way.zw * AXLE).x + heightAt(variant, car.enter, car.along + AXLE);
      const tail =
        relief.surfaceAt(at - way.zw * AXLE).x + heightAt(variant, car.enter, car.along - AXLE);
      row.position = d.vec3f(at.x, (nose + tail) / 2, at.y);
      row.model = d.u32(model) + (id % d.u32(kinds));
      // One that has just started has not come from anywhere
      row.moved = std.select(d.vec3f(), row.position - car.was, now.$.time > car.born);
      car.was = d.vec3f(row.position);
      row.yaw = std.atan2(-way.z, way.w);
      row.pitch = std.atan2(nose - tail, AXLE * 2);
      row.across = car.size;
      row.up = car.size;
      row.tint = d.vec3f(1);
    }
    cars.$[id] = Car(car);
    rows.$[id] = Piece(row);
  });

  let stamp = 0;

  return {
    buffer: carsBuffer,

    initAsync: () => pipelines.compile([mark, claim, drive]),

    /** Drives the first `count` cars on for a frame. */
    step(pass: TgpuComputePass, dt: number, count: number) {
      // Past this, a stamp no longer fits beside a car's number
      stamp = (stamp % (2 ** (32 - CAR_BITS) - 1)) + 1;
      if (stamp === 1) for (const marks of [takenBuffer, claimedBuffer]) marks.clear();
      frame.write({ dt: Math.min(dt, 0.05), stamp, cars: count });
      for (const pipeline of [mark, claim, drive]) {
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(MOST_CARS / WORKGROUP);
      }
    },

    destroy() {
      for (const made of [carsBuffer, takenBuffer, claimedBuffer]) made.destroy();
    },
  };
}
