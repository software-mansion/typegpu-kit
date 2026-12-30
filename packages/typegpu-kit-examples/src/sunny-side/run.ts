import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { mapUv, PAN, REACH, type Shot, YOLK } from './shot.ts';

const FORMAT = 'rgba16float';
/** Cells across the grid. */
export const RUN_SIZE = 128;
const SIZE = RUN_SIZE;
const WORKGROUP = 8;
/** Steps a frame, an even number so that the newest state lands in the texture others read. */
const STEPS = 12;
/**
 * The share of a difference in level that flows in a step, how thickness frees that, and how fast
 * a slope carries it, in cells a step for a slope of one cell's height in units of floor.
 */
const FLOW = { rate: 0.2, free: 30, fall: 5.5 };
/** Yolk that wells up from the wound in a step, in units of floor. */
const WELL = 0.0011;
/** Where the wound is, before the yolk's middle, and how wide. */
const WOUND = { at: d.vec2f(0.03, YOLK.radius * 0.72), wide: 0.13 };

/** Height of the white under a cell of the grid. */
export type Bed = (cell: d.v2i) => number;

/**
 * The broken yolk running out over the white: a thick, slow liquid on a grid, which moves between
 * neighbours by the difference of their levels and the more freely the deeper it is.
 */
export function createRun(root: TgpuRoot, shot: TgpuUniform<typeof Shot>) {
  const map = () => {
    const texture = root.createTexture({ size: [SIZE, SIZE], format: FORMAT }).$usage(
      'storage',
      'sampled',
    );
    return {
      texture,
      read: texture.createView(d.texture2d(d.f32)),
      write: texture.createView(d.textureStorage2d(FORMAT, 'write-only')),
    };
  };
  const now = map();
  const spare = map();
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const layout = tgpu.bindGroupLayout({
    from: { texture: d.texture2d(d.f32) },
    into: { storageTexture: d.textureStorage2d(FORMAT, 'write-only') },
  });

  /** Yolk that has run to a place: how deep it lies, and how long ago it came, in seconds. */
  const at = (place: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(now.read.$, smooth.$, mapUv(place), 0).xy;
  };

  const build = (bed: Bed) => {
    const flow = tgpu.computeFn({
      workgroupSize: [WORKGROUP, WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const cell = d.vec2i(gid.xy);
      const place = ((d.vec2f(gid.xy) + 0.5) / SIZE - 0.5) * (2 * REACH) + PAN.middle;
      const here = std.textureLoad(layout.$.from, cell, 0);
      const ground = bed(cell);
      const level = ground + here.x;
      let gain = d.f32(0);
      let youth = d.f32(here.y);
      for (const k of tgpu.unroll([0, 1, 2, 3])) {
        const side = d.vec2i(k < 2 ? k * 2 - 1 : 0, k < 2 ? 0 : k * 2 - 5);
        const next = std.clamp(cell + side, d.vec2i(0), d.vec2i(SIZE - 1));
        const there = std.textureLoad(layout.$.from, next, 0);
        const beside = bed(next);
        const other = beside + there.x;
        const deep = std.select(here.x, there.x, other > level);
        const falls = (beside - ground) * std.select(here.x, there.x, beside > ground) * FLOW.fall;
        const moves = (other - level) * FLOW.rate * std.saturate(deep * FLOW.free) + falls;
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
      std.textureStore(layout.$.into, gid.xy, d.vec4f(deep, std.max(0, youth - 0.0005), 0, 1));
    });
    return root.createComputePipeline({ compute: flow });
  };

  const there = root.createBindGroup(layout, { from: now.read, into: spare.write });
  const back = root.createBindGroup(layout, { from: spare.read, into: now.write });
  let pipeline: ReturnType<typeof build> | undefined;

  return {
    at,

    /** Lets it run over `bed`. Call once, before the pipelines compile. */
    over(bed: Bed) {
      pipeline = build(bed);
    },

    record(pass: TgpuComputePass) {
      pass.setPipeline(pipeline!);
      for (let i = 0; i < STEPS; i++) {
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
