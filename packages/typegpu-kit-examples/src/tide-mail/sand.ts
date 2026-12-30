import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { FINER, type BeachParts, type Plan } from './beach.ts';
import { LIFT, REST } from './strokes.ts';

/** Seconds for the mirror on wet sand to dull. */
const SHINE = 3.2;
/** How steep sand stands before it slumps, as a height gained per metre. */
const REPOSE = 1.35;
const GROUP = 8;

export const Weather = d.struct({
  /** The way to the sun. */
  sun: d.vec3f,
  step: d.f32,
  /** Seconds for wet sand to dry. */
  drying: d.f32,
  /** How fast moving water levels the sand. */
  wash: d.f32,
  /** 1 to smooth the beach afresh. */
  fresh: d.u32,
});

const turning = tgpu.bindGroupLayout({
  from: { texture: d.texture2d(d.f32) },
  to: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
  reliefTo: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
});

/** The newest sand: height over the bed, wetness, shine and smoothness. */
export const standing = tgpu.bindGroupLayout({ sand: { texture: d.texture2d(d.f32) } });

/**
 * The sand over the bed, on a finer grid than the water's: its height, how wet it is, how much
 * water still stands on it as a mirror, and how much of it was pressed smooth. Moving water
 * carries sand down every slope, so ridges fall into their grooves, and spreads the rest evenly.
 */
export function createSand(
  root: TgpuRoot,
  beach: BeachParts,
  options: {
    /** Water cells along a side; the sand has `FINER` as many. */
    readonly size: number;
    readonly pressed: { readonly $: d.texture2d<d.F32> };
    /** The water's level in x, depth in y and speed in z and w. */
    readonly water: { readonly $: d.texture2d<d.F32> };
  },
) {
  const size = options.size * FINER;
  const weather = root.createUniform(Weather);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const make = () =>
    root.createTexture({ size: [size, size], format: 'rgba16float' }).$usage('storage', 'sampled');
  const sands = [make(), make()] as const;
  const relief = make();
  const turn = [0, 1].map((i) =>
    root.createBindGroup(turning, {
      from: sands[i as 0 | 1],
      to: sands[(1 - i) as 0 | 1],
      reliefTo: relief,
    }),
  );

  const stands = sands.map((sand) => root.createBindGroup(standing, { sand }));

  const load = (cell: d.v2i) => {
    'use gpu';
    const most = d.vec2i(beach.uniform.$.cells * FINER) - 1;
    return std.textureLoad(turning.$.from, std.clamp(cell, d.vec2i(), most), 0);
  };

  /** How fast the water over a point levels its sand, from 0 to 1. */
  const washing = (cell: d.v2i) => {
    'use gpu';
    const uv = (d.vec2f(cell) + 0.5) / size;
    const water = std.textureSampleLevel(options.water.$, smooth.$, uv, 0);
    const wet = std.smoothstep(0.0006, 0.004, water.y);
    return wet * (0.06 + 0.94 * std.smoothstep(0.05, 0.75, std.length(water.zw)));
  };

  /** Sand that `here` gains from a neighbour: carried by water, and slumping where too steep. */
  const crossing = (here: number, there: number, washed: number, cell: number) => {
    'use gpu';
    const drop = there - here;
    const steep = REPOSE * cell;
    const slumping = std.max(0, std.abs(drop) - steep) * std.sign(drop) * 0.12;
    // Four neighbours may not take more than a cell holds over them
    const most = std.abs(drop) * 0.2;
    return std.clamp(drop * washed * weather.$.wash + slumping, -most, most);
  };

  const settle = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (std.any(std.ge(gid.xy, beach.uniform.$.cells * FINER))) {
      return;
    }
    const wide = beach.uniform.$.cell / FINER;
    const p = beach.uniform.$.origin + (d.vec2f(cell) + 0.5) * wide;
    const uv = (d.vec2f(cell) + 0.5) / size;
    // A fresh beach is level and dry
    const kept = d.f32(1 - weather.$.fresh);
    const here = load(cell) * kept;
    const right = load(cell + d.vec2i(1, 0)).x * kept;
    const left = load(cell - d.vec2i(1, 0)).x * kept;
    const above = load(cell + d.vec2i(0, 1)).x * kept;
    const below = load(cell - d.vec2i(0, 1)).x * kept;

    const washed = washing(cell);
    let height = here.x;
    height += crossing(here.x, right, (washed + washing(cell + d.vec2i(1, 0))) * 0.5, wide);
    height += crossing(here.x, left, (washed + washing(cell - d.vec2i(1, 0))) * 0.5, wide);
    height += crossing(here.x, above, (washed + washing(cell + d.vec2i(0, 1))) * 0.5, wide);
    height += crossing(here.x, below, (washed + washing(cell - d.vec2i(0, 1))) * 0.5, wide);
    // The sea spreads what it carries evenly, which fills what is left
    height *= std.exp(-washed * weather.$.wash * 1.6 * weather.$.step);
    // A strong wave soaks what stands high, and leaves no wall behind
    const proud = std.smoothstep(0.008, 0.02, height) * std.smoothstep(0.15, 0.5, weather.$.wash);
    height *= std.exp(-proud * 1.8 * weather.$.step);

    const marks = std.textureLoad(options.pressed.$, cell, 0);
    // A finger turns up damp sand
    let damp = d.f32(0);
    let smoothed = here.w * std.exp(-washed * weather.$.step * 0.8);
    if (marks.z > 0) {
      const target = marks.z - REST;
      height = std.mix(
        std.max(height, target),
        std.mix(height, target, marks.w),
        std.step(1e-4, marks.w),
      );
      smoothed = std.max(smoothed, marks.w);
    }
    if (marks.y > 0) {
      // A ridge stands on the sand beside a groove, never in one
      const target = marks.y - LIFT;
      const clear = std.smoothstep(-0.0085, -0.0055, height - target);
      height = std.mix(height, std.max(height, target), clear);
    }
    if (marks.x > 0) {
      const cut = std.min(height, LIFT - marks.x);
      smoothed = std.max(smoothed, std.saturate((height - cut) * 200));
      damp = std.smoothstep(0.001, 0.007, height - cut) * 0.5;
      height = cut;
    }

    const water = std.textureSampleLevel(options.water.$, smooth.$, uv, 0);
    const over = std.smoothstep(0.0001, 0.0011, water.x + beach.sunk(p) - height) * kept;
    const shine = std.max(here.z * std.exp(-weather.$.step / SHINE), over);
    // Sand stays wet at the sea's edge, where the ground is full
    const low = std.smoothstep(0.011, -0.001, beach.bed(p) + height);
    let wet = here.y * std.exp((-weather.$.step * (1 - here.z * 0.8)) / weather.$.drying);
    wet = std.max(std.max(wet, damp), std.max(over, low));
    std.textureStore(turning.$.to, gid.xy, d.vec4f(height, wet, shine, smoothed));
  });

  /** How far the sun and the sky see each grain, and the way the sand leans. */
  const light = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (std.any(std.ge(gid.xy, beach.uniform.$.cells * FINER))) {
      return;
    }
    const wide = beach.uniform.$.cell / FINER;
    const uv = (d.vec2f(cell) + 0.5) / size;
    const height = load(cell).x;
    const lean =
      d.vec2f(
        load(cell + d.vec2i(1, 0)).x - load(cell - d.vec2i(1, 0)).x,
        load(cell + d.vec2i(0, 1)).x - load(cell - d.vec2i(0, 1)).x,
      ) /
      (2 * wide);

    const flat = std.length(weather.$.sun.xy);
    const toward = weather.$.sun.xy / flat;
    const rise = weather.$.sun.z / flat;
    let lit = d.f32(1);
    let far = d.f32(0.0025);
    for (const i of std.range(0, 15)) {
      const there = std.textureSampleLevel(
        turning.$.from,
        smooth.$,
        uv + (toward * far) / (wide * size),
        0,
      ).x;
      // The sun is a disc, so shadows soften with distance
      const spare = height + far * rise - there;
      lit = std.min(lit, std.saturate(0.5 + spare / (0.0009 + far * 0.05)));
      far += 0.0028 + d.f32(i) * 0.0009;
      if (lit <= 0) {
        break;
      }
    }

    let hidden = d.f32(0);
    for (const i of std.range(0, 8)) {
      const angle = d.f32(i) * 0.7854 + 0.3;
      const way = d.vec2f(std.cos(angle), std.sin(angle));
      const near = std.textureSampleLevel(
        turning.$.from,
        smooth.$,
        uv + (way * 0.006) / (wide * size),
        0,
      ).x;
      const out = std.textureSampleLevel(
        turning.$.from,
        smooth.$,
        uv + (way * 0.017) / (wide * size),
        0,
      ).x;
      hidden += std.max(std.saturate((near - height) / 0.008), std.saturate((out - height) / 0.02));
    }
    std.textureStore(turning.$.reliefTo, gid.xy, d.vec4f(lit, 1 - (hidden / 8) * 0.75, lean));
  });

  const settling = root.createComputePipeline({ compute: settle });
  const lighting = root.createComputePipeline({ compute: light });
  let groups: readonly [number, number] = [1, 1];
  let current = 0;

  return {
    weather,
    /** The newest sand, a group of the `standing` layout. */
    get standing() {
      return stands[current]!;
    },
    /** Sunlight in x, skylight in y and the sand's lean in z and w. */
    relief: relief.createView(d.texture2d(d.f32)),

    fit(plan: Plan) {
      groups = [
        Math.ceil((plan.cells[0] * FINER) / GROUP),
        Math.ceil((plan.cells[1] * FINER) / GROUP),
      ];
    },

    step(pass: TgpuComputePass) {
      pass.setPipeline(settling);
      pass.setBindGroup(turning, turn[current]!);
      pass.dispatchWorkgroups(groups[0], groups[1]);
      current = 1 - current;
    },

    /** Works out light and shadow over the newest sand. */
    light(pass: TgpuComputePass) {
      pass.setPipeline(lighting);
      pass.setBindGroup(turning, turn[current]!);
      pass.dispatchWorkgroups(groups[0], groups[1]);
    },
  };
}

export type Sand = ReturnType<typeof createSand>;
