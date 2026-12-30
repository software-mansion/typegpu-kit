// The ground: a flat chat bubble that rises into a canyon, one bar of the waveform after another

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  bars,
  bubble,
  CELL,
  CELLS,
  Column,
  columns,
  FLAT,
  HALF,
  PITCH,
  PLATEAU,
  WAVE,
} from './layout.ts';
import { BARS } from './voice.ts';

export const COUNT = CELLS.x * CELLS.z;
export const WORKGROUP = 8;
export const GROUPS = { x: CELLS.x / WORKGROUP, z: CELLS.z / WORKGROUP };

/** A kernel with one thread per cell of the bubble's grid, whose sides `WORKGROUP` divides. */
export const cellKernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP, WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});

export const cellAt = (x: number, z: number) => {
  'use gpu';
  const inside = std.clamp(d.vec2i(x, z), d.vec2i(0), d.vec2i(CELLS.x - 1, CELLS.z - 1));
  return d.u32(inside.y * CELLS.x + inside.x);
};

/** Where the middle of a cell lies. */
export const placeOf = (gid: d.v3u) => {
  'use gpu';
  return (d.vec2f(gid.xy) + 0.5) * CELL - HALF;
};

/** The ledges of the rock: harder beds stand out, `STEP` apart along the bedding. */
const STEP = 0.17;
/** How far the falls turn from across the river. */
const FACE = 0.8;

/** How the bedding tilts, so strata, ledges and stains agree. */
export const bedding = (p: d.v3f) => {
  'use gpu';
  return p.y + p.x * 0.035 - p.z * 0.05;
};

/** Ledges: the rock climbs in steps, sheer below each hard bed and sloping above it. */
const ledged = (height: number, p: d.v2f, amount: number) => {
  'use gpu';
  const tilt = bedding(d.vec3f(p.x, 0, p.y));
  const bed = (height + tilt) / STEP;
  const climb = std.smoothstep(0.3, 0.72, std.fract(bed));
  return std.mix(height, (std.floor(bed) + climb) * STEP - tilt, amount);
};

const Rising = d.struct({
  /** How far each bar has risen: 0 flat, 1 risen, with a spring's overshoot between. */
  bars: d.arrayOf(d.vec4f, Math.ceil((BARS + 2) / 4)),
});

/**
 * Bakes the canyon once, then blends the ground between the flat bubble and the canyon by how far
 * each bar has risen. `ground` holds the height of each cell; outside the bubble there is none.
 */
export function createRelief(root: TgpuRoot) {
  const column = root.createReadonly(d.arrayOf(Column, CELLS.x), columns());
  const loud = root.createReadonly(d.arrayOf(d.f32, BARS), bars);
  const canyon = root.createMutable(d.arrayOf(d.f32, COUNT));
  const ground = root.createMutable(d.arrayOf(d.f32, COUNT));
  const rising = root.createUniform(Rising);

  const loudOf = (bar: number) => {
    'use gpu';
    return loud.$[d.u32(std.clamp(bar, 0, BARS - 1))];
  };

  const carve = cellKernel(function carveCanyon({ gid }) {
    'use gpu';
    const p = placeOf(gid);
    const river = column.$[gid.x];
    // The falls turn towards the reader: a point nearer them is farther down the river
    const said = (p.x - WAVE.from) / (WAVE.to - WAVE.from);
    const last = std.smoothstep(0.7, 0.73, said) * (1 - std.smoothstep(0.84, 0.88, said));
    const skew = std.clamp((p.y - river.middle) * (FACE + last * 0.5), -0.3, 0.3);
    const down = column.$[cellAt(d.i32(gid.x) + d.i32(std.round(skew / CELL)), 0)];
    const rough = perlin2d.sample(p * 3.1) * 0.6 + perlin2d.sample(p * 8.3 + 4) * 0.4;
    const fine = perlin2d.sample(p * 21 + 9);

    const along = (p.x - WAVE.from) / PITCH + rough * 0.13;
    const bar = std.floor(along);
    const u = std.fract(along) - 0.5;
    const next = bar + std.select(d.f32(-1), d.f32(1), u > 0);
    const tall = loudOf(bar);
    const gap = std.min(tall, loudOf(next));
    const inWave =
      std.smoothstep(-0.05, 0.1, p.x - WAVE.from) * (1 - std.smoothstep(-0.1, 0.05, p.x - WAVE.to));
    const pillar = std.smoothstep(0.47, 0.27, std.abs(u) + fine * 0.03);

    const across = p.y - river.middle + rough * 0.05;
    const bank = std.abs(across) - river.half;
    const bed = down.bed + rough * 0.018 + std.smoothstep(-0.16, 0, bank) * 0.05 + fine * 0.006;

    // Behind the river the bars stand as high as they are loud; the gaps are side slots
    const top = PLATEAU - 0.06 + 1.45 * tall + rough * 0.05;
    const slot = std.mix(down.lip + 0.16, PLATEAU - 0.1 + 1.45 * gap, 0.52);
    let wall = std.mix(slot, top, pillar);
    const back = 0.24 + 1.12 * tall + rough * 0.09;
    const behind = std.smoothstep(-0.02, 0.24, back + p.y);
    wall = std.mix(PLATEAU + rough * 0.04 + fine * 0.012, wall, behind);
    const far = ledged(wall, p, 0.75 * behind);

    // Before it only stumps, so the water shows
    const stump = down.lip + 0.28 + 0.2 * tall * (1 - last) + rough * 0.05;
    const low = std.mix(down.lip + 0.25, stump, pillar);
    const reach = std.smoothstep(-0.03, 0.12, 0.62 + 0.62 * tall - p.y);
    const near = std.mix(
      down.lip + 0.29 + 0.12 * std.saturate(bank) + rough * 0.04 + fine * 0.008,
      ledged(low, p, 0.6),
      reach,
    );

    const side = std.select(near, far, across < 0);
    const cliff = std.smoothstep(
      -0.015,
      std.select(d.f32(0.1), d.f32(0.13), across < 0),
      bank + fine * 0.02,
    );
    let height = std.mix(bed, side, cliff);

    // Boulders make the laugh a set of rapids
    const laugh = std.smoothstep(0.41, 0.43, said) * (1 - std.smoothstep(0.56, 0.58, said));
    const stones = std.smoothstep(0.24, 0.5, perlin2d.sample(p * 6.7 + 31));
    height += laugh * stones * 0.1 * (1 - cliff);

    // The plateau at both ends holds the play button and the speed chip
    const flatAhead = PLATEAU + rough * 0.03 + fine * 0.008;
    const answer = std.smoothstep(-0.12, 0.06, p.y) * std.smoothstep(0, 0.2, p.x);
    const shelf = std.mix(flatAhead, down.lip + 0.34 + rough * 0.03, answer);
    // The last pool spills into a channel that leaves by the far end
    const mouth = std.abs(across) - 0.15;
    const leaves = std.step(0, p.x) * (1 - std.smoothstep(-0.02, 0.12, mouth));
    const end = std.mix(shelf, down.lip - 0.03 + rough * 0.02, leaves);
    height = std.mix(end, height, inWave);

    // A rounded brow round the cut keeps the water in
    const edge = -bubble(p);
    const brow = std.smoothstep(0.24, 0.02, edge) * (1 - leaves) * 0.035;
    height = std.max(height, std.min(height + brow, down.lip + 0.38));
    canyon.$[gid.y * CELLS.x + gid.x] = height;
  });

  const barAt = (bar: number) => {
    'use gpu';
    return rising.$.bars[bar >>> 2][bar & 3];
  };

  /** How far the ground at `x` has risen: 0 for the flat bubble, 1 for the canyon. */
  const risenAt = (x: number) => {
    'use gpu';
    const along = std.clamp((x - WAVE.from) / PITCH + 0.5, 0, BARS + 1);
    const low = d.u32(std.min(along, BARS));
    return std.mix(barAt(low), barAt(low + 1), std.smoothstep(0.35, 0.65, along - d.f32(low)));
  };

  const lift = cellKernel(function liftGround({ gid }) {
    'use gpu';
    const index = gid.y * CELLS.x + gid.x;
    const up = risenAt(placeOf(gid).x);
    ground.$[index] = std.max(std.mix(FLAT, canyon.$[index], up), 0.02);
  });

  const carving = root.createComputePipeline({ compute: carve });
  const lifting = root.createComputePipeline({ compute: lift });
  let carved = false;

  return {
    ground,
    loud,
    risenAt,
    /** Raises each bar, and the plateaus before the first and after the last, by its share. */
    raise(pass: TgpuComputePass, risen: number[]) {
      rising.write({
        bars: Array.from({ length: Math.ceil(risen.length / 4) }, (_, i) =>
          d.vec4f(risen[i * 4]!, risen[i * 4 + 1]!, risen[i * 4 + 2]!, risen[i * 4 + 3]!),
        ),
      });
      if (!carved) {
        carving.with(pass).dispatchWorkgroups(GROUPS.x, GROUPS.z);
        carved = true;
      }
      lifting.with(pass).dispatchWorkgroups(GROUPS.x, GROUPS.z);
    },
  };
}

export type Relief = ReturnType<typeof createRelief>;
