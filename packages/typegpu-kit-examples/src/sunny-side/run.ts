import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { mapUv, PAN, REACH, type Shot, YOLK } from './shot.ts';

const FORMAT = 'rgba16float';
/** Cells across the grid. */
export const RUN_SIZE = 128;
const SIZE = RUN_SIZE;
/** Texels across the map of what it runs over. */
export const BED_SIZE = 1024;
const RATIO = BED_SIZE / SIZE;
const WORKGROUP = 8;
/** Steps a second, and the share of its way that a channel is worn down in one. */
const RATE = 1200;
const WEAR = 0.006;
/**
 * The most of a difference in level that flows in a step, below the quarter at which a grid starts
 * to ring, and how much of that a unit of depth sets free.
 */
const FLOW = { most: 0.23, free: 16 };
/** Yolk that wells up from the wound in a step, in units of floor. */
const WELL = 0.0013;
/** Where the wound is, before the yolk's middle, and how wide. */
const WOUND = { at: d.vec2f(-0.05, YOLK.radius * 0.72), wide: 0.13 };

/**
 * The broken yolk running out over the white: a thick, slow liquid on a grid, which moves between
 * neighbours by the difference of their levels and the more freely the deeper it is.
 */
export function createRun(root: TgpuRoot, shot: TgpuUniform<typeof Shot>) {
  const map = () => {
    const texture = root
      .createTexture({ size: [SIZE, SIZE], format: FORMAT })
      .$usage('storage', 'sampled');
    return {
      texture,
      read: texture.createView(d.texture2d(d.f32)),
      write: texture.createView(d.textureStorage2d(FORMAT, 'write-only')),
    };
  };
  /** Height of the white and the iron, which the white's own kernel writes. */
  const ground = root
    .createTexture({ size: [BED_SIZE, BED_SIZE], format: 'r32float' })
    .$usage('storage', 'sampled');
  const groundRead = ground.createView(d.texture2d(d.f32), { sampleType: 'unfilterable-float' });
  const now = map();
  const spare = map();
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const layout = tgpu.bindGroupLayout({
    from: { texture: d.texture2d(d.f32) },
    into: { storageTexture: d.textureStorage2d(FORMAT, 'write-only') },
  });

  /** Yolk at a place: how deep it lies, how fresh it is, and how far it has worn the white down. */
  const at = (place: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(now.read.$, smooth.$, mapUv(place), 0).xyz;
  };

  /** The same without the grid's corners, for its shore. */
  const smoothAt = (place: d.v2f) => {
    'use gpu';
    const e = REACH / SIZE;
    return (
      (at(place + d.vec2f(e, e * 0.4)) +
        at(place + d.vec2f(-e * 0.4, e)) +
        at(place - d.vec2f(e, e * 0.4)) +
        at(place - d.vec2f(-e * 0.4, e))) *
      0.25
    );
  };

  const bed = (cell: d.v2i) => {
    'use gpu';
    return std.textureLoad(groundRead.$, cell * RATIO + std.intdiv(RATIO, 2), 0).x;
  };

  const flow = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    const place = ((d.vec2f(gid.xy) + 0.5) / SIZE - 0.5) * (2 * REACH) + PAN.middle;
    const here = std.textureLoad(layout.$.from, cell, 0);
    const level = bed(cell) + here.x;
    // It sets as it cools
    const runny = std.saturate(shot.$.heat * 1.8 - 0.8);
    let gain = d.f32(0);
    let youth = d.f32(here.y);
    for (const k of tgpu.unroll([0, 1, 2, 3])) {
      const side = d.vec2i(k < 2 ? k * 2 - 1 : 0, k < 2 ? 0 : k * 2 - 5);
      const next = std.clamp(cell + side, d.vec2i(0), d.vec2i(SIZE - 1));
      const there = std.textureLoad(layout.$.from, next, 0);
      const other = bed(next) + there.x;
      const deep = std.select(here.x, there.x, other > level);
      const moves = (other - level) * std.min(deep * FLOW.free, FLOW.most) * runny;
      const share = std.clamp(moves, -here.x * 0.24, there.x * 0.24);
      gain += share;
      if (share > 0.00004) {
        youth = std.max(youth, there.y - 0.002);
      }
    }
    const wound = std.smoothstep(0, 1, 1 - std.distance(place, WOUND.at) / WOUND.wide);
    const wells = wound * WELL * shot.$.wound;
    if (wells > 0.0001) {
      youth = 1;
    }
    const deep = std.max(0, here.x + gain + wells);
    const worn = std.max(here.z, std.mix(here.z, std.smoothstep(0.002, 0.012, deep), WEAR));
    std.textureStore(layout.$.into, gid.xy, d.vec4f(deep, std.max(0, youth - 0.0005), worn, 1));
  });
  const pipeline = root.createComputePipeline({ compute: flow });

  const there = root.createBindGroup(layout, { from: now.read, into: spare.write });
  const back = root.createBindGroup(layout, { from: spare.read, into: now.write });
  let owed = 0;

  return {
    at,
    smoothAt,

    /** Where to write the heights it runs over. */
    bed: ground.createView(d.textureStorage2d('r32float', 'write-only')),

    record(pass: TgpuComputePass, dt: number) {
      owed += dt * RATE;
      // An even number, so that the newest state lands in the texture others read
      const steps = 2 * Math.floor(owed / 2);
      owed -= steps;
      pass.setPipeline(pipeline);
      for (let i = 0; i < steps; i++) {
        pass.setBindGroup(layout, i % 2 ? back : there);
        pass.dispatchWorkgroups(SIZE / WORKGROUP, SIZE / WORKGROUP);
      }
    },

    clear() {
      now.texture.clear();
      spare.texture.clear();
    },
  };
}

export type Run = ReturnType<typeof createRun>;
