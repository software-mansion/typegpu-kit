// The cars: each holds half a lane and advances when the next half is free, with timed junctions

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
import { CELLS, crosses, STEPS, type Grid } from './grid.ts';
import { optionOf } from './options.ts';
import { modelOf, nothing, Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import { ROAD, SIDES } from './rules.ts';
import type { Display } from './shown.ts';
import { CARS } from './tiles.ts';

export const MOST_CARS = 4096;
export const FIRST_CAR = modelOf(CARS[0]);
const PLACES = SIDES * 2;
const CAR_BITS = 12;

const Car = d.struct({
  cell: d.u32,
  enter: d.u32,
  leave: d.u32,
  along: d.f32,
  speed: d.f32,
  waited: d.f32,
  born: d.f32,
  size: d.f32,
  was: d.vec3f,
});

const Frame = d.struct({ dt: d.f32, stamp: d.u32, cars: d.u32 });

export const carKernel = (grid: Grid, name: string, visit: (id: number) => void) =>
  grid.kernel(name, visit, { count: MOST_CARS });

const wayFrom = (sides: number, enter: number) => {
  'use gpu';
  const ahead = enter ^ 2;
  const others = sides & ~(d.u32(1) << enter);
  if (others === 0) return enter;
  if (crosses(others, ahead) && randf.sample() < 0.55) return ahead;
  return optionOf(d.vec2u(others, 0), d.u32(randf.sample() * d.f32(std.countOneBits(others))));
};

/** Arc length (x) and Bézier handle length (y) by quarter turns (0 = U-turn, 1 = left, 2 = straight, 3 = right). */
const TURNS = tgpu.const(d.arrayOf(d.vec2f, 4), [
  d.vec2f(1.3, 2),
  d.vec2f(0.98, 1.04),
  d.vec2f(1, 1),
  d.vec2f(0.59, 0.62),
]);

const wayAt = (enter: number, leave: number, t: number) => {
  'use gpu';
  const inward = d.vec2f(STEPS.$[enter ^ 2]);
  const outward = d.vec2f(STEPS.$[leave]);
  const pull = TURNS.$[(leave - enter) & 3].y / 3;
  const a = inward * -0.5 + d.vec2f(-inward.y, inward.x) * 0.125;
  const b = outward * 0.5 + d.vec2f(-outward.y, outward.x) * 0.125;
  const c = a + inward * pull;
  const e = b - outward * pull;
  const m = std.mix(c, e, t);
  const p = std.mix(std.mix(a, c, t), m, t);
  const q = std.mix(m, std.mix(e, b, t), t);
  return d.vec4f(std.mix(p, q, t), std.normalize(q - p));
};

export interface TrafficOptions {
  readonly grid: Grid;
  readonly display: Display;
  readonly relief: Relief;
  readonly rows: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
}

export function createTraffic(
  root: TgpuRoot,
  { grid, display, relief, rows: rowsBuffer }: TrafficOptions,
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
    return car.cell * PLACES + car.enter * 2 + std.select(d.u32(0), 1, car.along >= 0.5);
  };

  const aheadOf = (car: d.Infer<typeof Car>) => {
    'use gpu';
    const here = placeOf(car);
    if (car.along < 0.5) return here + 1;
    const p = cellAt(car.cell) + STEPS.$[car.leave];
    if (!inside(p)) return here;
    const next = indexOf(p);
    const enter = car.leave ^ 2;
    const sides = sidesOf(next);
    if (!crosses(sides, enter)) return here;
    if (std.countOneBits(sides) > 2) {
      const turn = d.u32(now.$.time / 2.2 + std.fract(d.f32(next) * 0.618));
      if (((turn ^ enter) & 1) !== 0) return here;
    }
    return next * PLACES + enter * 2;
  };

  // Marks occupied lanes and claims the next lane (or spawns an idle car) in one pass
  const prepare = carKernel(grid, 'claim places', (id) => {
    'use gpu';
    if (id >= frame.$.cars) return;
    const car = Car(cars.$[id]);
    const tag = (frame.$.stamp << CAR_BITS) | id;
    if (car.born > 0) {
      std.atomicMax(taken.$[placeOf(car)], tag);
      std.atomicMax(claimed.$[aheadOf(car)], tag);
      return;
    }
    randf.seed2(d.vec2f(d.f32(id) * 0.37, d.f32(frame.$.stamp % 65536) * 0.013));
    if (car.size > 0 || randf.sample() >= frame.$.dt * 16) return;
    const cell = d.u32(randf.sample() * d.f32(now.$.size * now.$.size));
    const sides = sidesOf(cell);
    if (std.countOneBits(sides) !== 2) return;
    car.cell = cell;
    car.enter = std.select(
      std.firstTrailingBit(sides),
      std.firstLeadingBit(sides),
      randf.sample() > 0.5,
    );
    car.leave = wayFrom(sides, car.enter);
    car.along = 0.25;
    car.speed = 0;
    car.waited = 0;
    cars.$[id] = Car(car);
    std.atomicMax(claimed.$[placeOf(car)], tag);
  });

  const drive = carKernel(grid, 'drive cars', (id) => {
    'use gpu';
    const car = Car(cars.$[id]);
    const row = nothing();
    randf.seed2(d.vec2f(d.f32(id) * 0.37, d.f32(frame.$.stamp % 65536) * 0.013));
    const tag = (frame.$.stamp << CAR_BITS) | id;
    const here = sidesOf(car.cell);
    const holds = crosses(here, car.enter) && crosses(here, car.leave);
    if (id >= frame.$.cars || !holds || car.cell >= now.$.size * now.$.size) car.born = 0;
    else if (car.born <= 0) {
      const p = placeOf(car);
      if (
        std.atomicLoad(taken.$[p]) >>> CAR_BITS !== frame.$.stamp &&
        std.atomicLoad(claimed.$[p]) === tag
      ) {
        car.born = now.$.time;
      }
    } else {
      const p = aheadOf(car);
      const free =
        p !== placeOf(car) &&
        std.atomicLoad(taken.$[p]) >>> CAR_BITS !== frame.$.stamp &&
        std.atomicLoad(claimed.$[p]) === tag;
      const cruise = std.mix(0.9, 1.5, std.fract(d.f32(id) * 0.618));
      car.speed = std.min(car.speed + 1.6 * frame.$.dt, cruise);
      const edge = std.select(d.f32(1), 0.5, car.along < 0.5);
      let next = car.along + (car.speed * frame.$.dt) / TURNS.$[(car.leave - car.enter) & 3].x;
      car.waited += frame.$.dt;
      if (!free && next >= edge) {
        next = std.max(car.along, edge - 0.001);
        car.speed = 0;
      } else car.waited = 0;
      if (next >= 1) {
        car.cell = indexOf(cellAt(car.cell) + STEPS.$[car.leave]);
        car.enter = car.leave ^ 2;
        car.leave = wayFrom(sidesOf(car.cell), car.enter);
        next -= 1;
      }
      car.along = next;
      if (car.waited > 9) car.born = 0;
    }

    car.size = std.saturate(car.size + std.select(d.f32(-3), 3, car.born > 0) * frame.$.dt);
    if (car.size > 0) {
      const way = wayAt(car.enter, car.leave, car.along);
      const at = grid.worldAt(d.vec2f(cellAt(car.cell)) + 0.5) + way.xy;
      const nose = relief.surfaceAt(at + way.zw * 0.12).x;
      const tail = relief.surfaceAt(at - way.zw * 0.12).x;
      row.position = d.vec3f(at.x, (nose + tail) * 0.5 + ROAD, at.y);
      row.model = FIRST_CAR + (id % CARS.length);
      row.moved = std.select(d.vec3f(), row.position - car.was, now.$.time > car.born);
      car.was = d.vec3f(row.position);
      row.forward = std.normalize(d.vec3f(way.z * 0.24, nose - tail, way.w * 0.24));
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

    initAsync: () => pipelines.compile([prepare, drive]),

    step(pass: TgpuComputePass, dt: number, count: number) {
      stamp = (stamp % (2 ** (32 - CAR_BITS) - 1)) + 1;
      if (stamp === 1) for (const marks of [takenBuffer, claimedBuffer]) marks.clear();
      frame.write({ dt: Math.min(dt, 0.05), stamp, cars: count });
      prepare.run(pass);
      drive.run(pass);
    },

    destroy() {
      for (const made of [carsBuffer, takenBuffer, claimedBuffer]) made.destroy();
    },
  };
}
