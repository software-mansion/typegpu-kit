// What lights the land at night: the street lamps and the headlights of every car. Each adds its
// light to a fine grid over the map, so the ground reads thousands of them in one place

import { pipelines } from '@typegpu/kit';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { dusk } from './palette.ts';
import type { Piece } from './piece.ts';
import type { Display } from './shown.ts';
import { MOST_CARS } from './traffic.ts';

const WORKGROUP = 64;
/** Points of the grid along each side of a cell. */
const FINE = 4;
const POINTS = CELLS * FINE * FINE;
/** Beams are summed in steps this fine. */
const STEPS_OF_LIGHT = 1024;

/** How far from the middle of the road its lamps stand, and how far their light reaches. */
const KERB = 0.32;
const REACH = 1.15;
const LAMP_LIGHT = d.vec3f(1, 0.6, 0.24).mul(2.4);
/** How far a headlight reaches, and how fast its beam widens. */
const BEAM = { reach: 1.5, spread: 0.42, power: 1.6 };
const BEAM_LIGHT = d.vec3f(1, 0.9, 0.7);

const Cars = d.struct({ count: d.u32 });

export interface GlowOptions {
  readonly grid: Grid;
  readonly display: Display;
  readonly cars: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
}

/** Where the lamp of a cell stands from its middle, and 1 if it has one: every other straight. */
export const lampOf = (display: Display) => (i: number, cell: d.v2i) => {
  'use gpu';
  const road = display.openAt(i);
  const along = road === 5;
  const straight = along || road === 10;
  const stands = straight && display.shown.$[i].town > 0.3 && ((cell.x + cell.y) & 1) === 0;
  const off = d.vec2f(STEPS.$[std.select(d.u32(0), 1, along)]) * KERB;
  return d.vec3f(off, std.select(d.f32(0), 1, stands));
};

export function createGlow(root: TgpuRoot, { grid, display, cars }: GlowOptions) {
  const lampsBuffer = root.createBuffer(d.arrayOf(d.f32, POINTS)).$usage('storage').$name('lamps');
  const beamsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), POINTS))
    .$usage('storage')
    .$name('beams');
  /** Both, as two halves. */
  const gatheredBuffer = root
    .createBuffer(d.arrayOf(d.u32, POINTS))
    .$usage('storage')
    .$name('gathered light');
  const gathered = gatheredBuffer.as('mutable');
  const driving = root.createUniform(Cars);
  const { now, inside, indexOf } = grid;
  const lampAt = lampOf(display);

  const pointIn = (at: d.v2i) => {
    'use gpu';
    const across = now.$.size * FINE;
    const c = std.clamp(at, d.vec2i(0), d.vec2i(d.i32(across) - 1));
    return d.u32(c.y) * across + d.u32(c.x);
  };

  const lamps = lampsBuffer.as('mutable');
  const shine = root
    .createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        const across = now.$.size * FINE;
        if (gid.x >= across || gid.y >= across) return;
        const at = (d.vec2f(gid.xy) + 0.5) / FINE;
        const cell = d.vec2i(std.floor(at));
        let light = d.f32(0);
        for (let y = -1; y <= 1; y++) {
          for (let x = -1; x <= 1; x++) {
            const beside = cell + d.vec2i(x, y);
            if (!inside(beside)) continue;
            const lamp = lampAt(indexOf(beside), beside);
            // It hangs over the road rather than over its post
            const away = std.distance(at, d.vec2f(beside) + 0.5 + lamp.xy * 0.45) / REACH;
            const falls = std.saturate(1 - away * away);
            light += falls * falls * lamp.z;
          }
        }
        lamps.$[pointIn(d.vec2i(gid.xy))] = light;
      }),
    })
    .$name('light lamps');

  const beams = beamsBuffer.as('mutable');
  const rows = cars.as('readonly');
  const beam = root
    .createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        if (gid.x >= driving.$.count) return;
        const size = d.f32(rows.$[gid.x].across);
        if (size <= 0) return;
        const yaw = rows.$[gid.x].yaw;
        const ahead = d.vec2f(-std.sin(yaw), std.cos(yaw));
        const nose = grid.cellsAt(rows.$[gid.x].position.xz) + ahead * 0.16;
        const reach = d.i32(Math.ceil(BEAM.reach * FINE));
        const middle = d.vec2i(std.floor(nose * FINE));
        for (let y = -reach; y <= reach; y++) {
          for (let x = -reach; x <= reach; x++) {
            const at = middle + d.vec2i(x, y);
            const apart = (d.vec2f(at) + 0.5) / FINE - nose;
            const along = std.dot(apart, ahead);
            if (along < -0.05 || along > BEAM.reach) continue;
            if (!inside(d.vec2i(std.floor((d.vec2f(at) + 0.5) / FINE)))) continue;
            const aside = std.length(apart - ahead * along) / (0.1 + along * BEAM.spread);
            const fades = 1 - along / BEAM.reach;
            const light = std.saturate(1 - aside * aside) * fades * fades * BEAM.power * size;
            if (light > 0) std.atomicAdd(beams.$[pointIn(at)], d.u32(light * STEPS_OF_LIGHT));
          }
        }
      }),
    })
    .$name('light beams');

  const gather = root
    .createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        const across = now.$.size * FINE;
        if (gid.x >= across || gid.y >= across) return;
        const i = pointIn(d.vec2i(gid.xy));
        const beamed = d.f32(std.atomicLoad(beams.$[i])) / STEPS_OF_LIGHT;
        gathered.$[i] = std.pack2x16float(d.vec2f(lamps.$[i], beamed));
        std.atomicStore(beams.$[i], 0);
      }),
    })
    .$name('gather light');

  const light = gatheredBuffer.as('readonly');
  const litAt = (at: d.v2i) => {
    'use gpu';
    const both = std.unpack2x16float(light.$[pointIn(at)]);
    return LAMP_LIGHT * both.x + BEAM_LIGHT * both.y;
  };

  return {
    /** The light of lamps and cars over a point of the world. */
    at: (world: d.v3f) => {
      'use gpu';
      if (dusk.$ <= 0) return d.vec3f();
      const at = grid.cellsAt(world.xz) * FINE - 0.5;
      const corner = d.vec2i(std.floor(at));
      const share = at - std.floor(at);
      const near = std.mix(litAt(corner), litAt(corner + d.vec2i(1, 0)), share.x);
      const far = std.mix(litAt(corner + d.vec2i(0, 1)), litAt(corner + d.vec2i(1, 1)), share.x);
      return std.mix(near, far, share.y) * dusk.$;
    },

    initAsync: () => pipelines.compile([shine, beam, gather]),

    /** Lights the lamps of a map that changes. */
    shine(pass: TgpuComputePass, size: number) {
      pass.setPipeline(shine);
      pass.dispatchWorkgroups(Math.ceil((size * FINE) / WORKGROUP), size * FINE);
    },

    /** Lights the road ahead of the first `count` cars, and gathers all the light there is. */
    beam(pass: TgpuComputePass, size: number, count: number) {
      driving.write({ count });
      pass.setPipeline(beam);
      pass.dispatchWorkgroups(MOST_CARS / WORKGROUP);
      pass.setPipeline(gather);
      pass.dispatchWorkgroups(Math.ceil((size * FINE) / WORKGROUP), size * FINE);
    },

    destroy() {
      for (const made of [lampsBuffer, beamsBuffer, gatheredBuffer]) made.destroy();
    },
  };
}
