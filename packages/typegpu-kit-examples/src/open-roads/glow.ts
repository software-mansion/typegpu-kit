// Night lighting grid: street lamps and car headlights summed onto a 4x4 subcell grid

import { pipelines } from '@typegpu/kit';
import {
  d,
  std,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { dusk } from './palette.ts';
import type { Piece } from './piece.ts';
import type { Display } from './shown.ts';
import { carKernel } from './traffic.ts';

const FINE = 4;
const POINTS = CELLS * FINE * FINE;
const LAMP_LIGHT = d.vec3f(2.4, 1.44, 0.576);
const BEAM_LIGHT = d.vec3f(1, 0.9, 0.7);

export interface GlowOptions {
  readonly grid: Grid;
  readonly display: Display;
  readonly cars: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
}

/** Where a cell's lamp stands from its middle, and 1 if it has one. */
export const lampOf = (display: Display) => (i: number, cell: d.v2i) => {
  'use gpu';
  const road = display.openAt(i);
  const along = road === 5;
  const stands =
    (along || road === 10) && display.shown.$[i].site.town > 0.3 && ((cell.x + cell.y) & 1) === 0;
  const off = d.vec2f(STEPS.$[std.select(d.u32(0), 1, along)]) * 0.32;
  return d.vec3f(off, std.select(d.f32(0), 1, stands));
};

export function createGlow(root: TgpuRoot, { grid, display, cars }: GlowOptions) {
  const lampsBuffer = root.createBuffer(d.arrayOf(d.f32, POINTS)).$usage('storage').$name('lamps');
  const beamsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), POINTS))
    .$usage('storage')
    .$name('beams');
  const gatheredBuffer = root
    .createBuffer(d.arrayOf(d.u32, POINTS))
    .$usage('storage')
    .$name('gathered light');
  const gathered = gatheredBuffer.as('mutable');
  const driving = root.createUniform(d.u32);
  const { now, inside, indexOf } = grid;
  const lampAt = lampOf(display);

  const pointIn = (at: d.v2i) => {
    'use gpu';
    const across = now.$.size * FINE;
    const c = std.clamp(at, d.vec2i(0), d.vec2i(d.i32(across) - 1));
    return d.u32(c.y) * across + d.u32(c.x);
  };

  const lamps = lampsBuffer.as('mutable');
  const shine = grid.kernel(
    'light lamps',
    (i) => {
      'use gpu';
      const across = now.$.size * FINE;
      const at = (d.vec2f(d.f32(i % across), d.f32(std.intdiv(i, across))) + 0.5) / FINE;
      const cell = d.vec2i(std.floor(at));
      let light = d.f32(0);
      for (let y = -1; y <= 1; y++) {
        for (let x = -1; x <= 1; x++) {
          const p = cell + d.vec2i(x, y);
          if (!inside(p)) continue;
          const lamp = lampAt(indexOf(p), p);
          const diff = at - (d.vec2f(p) + 0.5 + lamp.xy * 0.45);
          const falls = std.saturate(1 - std.dot(diff, diff) / (1.15 * 1.15));
          light += falls * falls * lamp.z;
        }
      }
      lamps.$[i] = light;
    },
    { fine: FINE },
  );

  const beams = beamsBuffer.as('mutable');
  const rows = cars.as('readonly');
  const beam = carKernel(grid, 'light beams', (id) => {
    'use gpu';
    const size = d.f32(rows.$[id].across);
    if (id >= driving.$ || size <= 0) return;
    const ahead = std.normalize(rows.$[id].forward.xz);
    const side = d.vec2f(-ahead.y, ahead.x);
    const nose = grid.cellsAt(rows.$[id].position.xz) + ahead * 0.16;
    const middle = d.vec2i(std.floor(nose * FINE));
    for (let y = -6; y <= 6; y++) {
      for (let x = -6; x <= 6; x++) {
        const at = middle + d.vec2i(x, y);
        const pt = (d.vec2f(at) + 0.5) / FINE;
        const apart = pt - nose;
        const along = std.dot(apart, ahead);
        if (along < -0.05 || along > 1.5 || !inside(d.vec2i(std.floor(pt)))) continue;
        const cross = std.dot(apart, side);
        const w = 0.1 + along * 0.42;
        const fades = 1 - along / 1.5;
        const light = std.saturate(1 - (cross * cross) / (w * w)) * fades * fades * 1.6 * size;
        if (light > 0) std.atomicAdd(beams.$[pointIn(at)], d.u32(light * 1024));
      }
    }
  });

  const gather = grid.kernel(
    'gather light',
    (i) => {
      'use gpu';
      gathered.$[i] = std.pack2x16float(
        d.vec2f(lamps.$[i], d.f32(std.atomicLoad(beams.$[i])) / 1024),
      );
      std.atomicStore(beams.$[i], 0);
    },
    { fine: FINE },
  );

  const light = gatheredBuffer.as('readonly');
  const litAt = (at: d.v2i) => {
    'use gpu';
    const both = std.unpack2x16float(light.$[pointIn(at)]);
    return LAMP_LIGHT * both.x + BEAM_LIGHT * both.y;
  };

  return {
    at: (world: d.v3f) => {
      'use gpu';
      if (dusk.$ <= 0) return d.vec3f();
      const at = grid.cellsAt(world.xz) * FINE - 0.5;
      const c = d.vec2i(std.floor(at));
      const s = at - std.floor(at);
      const a = std.mix(litAt(c), litAt(c + d.vec2i(1, 0)), s.x);
      const b = std.mix(litAt(c + d.vec2i(0, 1)), litAt(c + d.vec2i(1, 1)), s.x);
      return std.mix(a, b, s.y) * dusk.$;
    },

    initAsync: () => pipelines.compile([shine, beam, gather]),
    shine: shine.run,

    beam(pass: TgpuComputePass, count: number) {
      driving.write(count);
      beam.run(pass);
      gather.run(pass);
    },

    destroy() {
      for (const made of [lampsBuffer, beamsBuffer, gatheredBuffer]) made.destroy();
    },
  };
}
