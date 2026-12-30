import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { backAt } from './bulk.ts';
import type { Ground } from './ground.ts';
import { CANDLE_DEPTH, DEPTH, type StageView, WIDTH } from './stage.ts';
import type { Water } from './water.ts';

const FORMAT = 'rgba16float';
/** Way to the moon, which stands low behind the mountains. */
export const MOON = std.normalize(d.vec3f(0.5, 0.62, -0.66));
/** Seconds foam and wet rock last. */
const FOAM_LIFE = 0.9;
const WET_LIFE = 7;
/** Steps towards the moon, and how far they reach in world units. */
const MARCH = 26;
const REACH = 5;

/**
 * What the water and the land look like, from what the solver left: slopes, currents, foam, wet
 * rock, moonlight and the shade in hollows.
 */
export function createSkin(root: TgpuRoot, stage: StageView, ground: Ground, water: Water) {
  const { columns, rows } = ground;
  const { cell } = water;
  const { uniform } = stage;
  const now = root.createUniform(d.vec2f);

  const texture = (across: number, down: number) =>
    root.createTexture({ size: [across, down], format: FORMAT }).$usage('storage', 'sampled');
  const reading = (from: ReturnType<typeof texture>) => from.createView(d.texture2d(d.f32));
  const writing = (to: ReturnType<typeof texture>) =>
    to.createView(d.textureStorage2d(FORMAT, 'write-only'));
  const fields = texture(columns, rows);
  const slopes = texture(columns, rows);
  const skins = [texture(columns, rows), texture(columns, rows)] as const;
  const lights = texture(columns / 2, rows / 2);
  const field = reading(fields);
  const slope = reading(slopes);
  const skin = reading(skins[0]);
  const spare = reading(skins[1]);
  const light = reading(lights);
  const fieldOut = writing(fields);
  const slopeOut = writing(slopes);
  const skinOut = writing(skins[0]);
  const spareOut = writing(skins[1]);
  const lightOut = writing(lights);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const raw = { sampleType: 'unfilterable-float' } as const;
  const heights = ground.heights.createView(d.texture2d(d.f32), raw);
  const depths = water.depth.createView(d.texture2d(d.f32), raw);
  const fluxes = water.flux.createView(d.texture2d(d.f32));

  const inside = (at: d.v2i) => {
    'use gpu';
    return std.clamp(at, d.vec2i(0), d.vec2i(columns - 1, rows - 1));
  };
  const load = (at: d.v2i) => {
    'use gpu';
    const from = inside(at);
    return d.vec2f(std.textureLoad(heights.$, from, 0).x, std.textureLoad(depths.$, from, 0).x);
  };

  const measure = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const here = load(at);
    const left = load(at - d.vec2i(1, 0));
    const right = load(at + d.vec2i(1, 0));
    const front = load(at - d.vec2i(0, 1));
    const back = load(at + d.vec2i(0, 1));

    const out = std.textureLoad(fluxes.$, at, 0);
    const fromLeft = std.textureLoad(fluxes.$, inside(at - d.vec2i(1, 0)), 0).y;
    const fromRight = std.textureLoad(fluxes.$, inside(at + d.vec2i(1, 0)), 0).x;
    const fromFront = std.textureLoad(fluxes.$, inside(at - d.vec2i(0, 1)), 0).w;
    const fromBack = std.textureLoad(fluxes.$, inside(at + d.vec2i(0, 1)), 0).z;
    const flow = d.vec2f(
      fromLeft - out.x + out.y - fromRight,
      fromFront - out.z + out.w - fromBack,
    );
    const speed = std.clamp(flow / (2 * std.max(here.y, 0.012)), d.vec2f(-7), d.vec2f(7));
    std.textureStore(fieldOut.$, gid.xy, d.vec4f(here, speed));

    // The line through nine cells each way: finer waves than the solver carries well fall away.
    // At a shore the surface runs on level, instead of up the rock
    const level = here.x + here.y;
    let rise = d.vec2f();
    for (const k of tgpu.unroll([1, 2, 3, 4])) {
      const west = load(at - d.vec2i(k, 0));
      const east = load(at + d.vec2i(k, 0));
      const south = load(at - d.vec2i(0, k));
      const north = load(at + d.vec2i(0, k));
      const wet = d.vec4f(west.y, east.y, south.y, north.y);
      const levels = d.vec4f(west.x, east.x, south.x, north.x) + wet;
      const near = std.select(d.vec4f(level), levels, std.gt(wet, d.vec4f(0.004)));
      rise += d.vec2f(near.y - near.x, near.w - near.z) * (d.f32(k) / 30);
    }
    std.textureStore(
      slopeOut.$,
      gid.xy,
      d.vec4f(rise, right.x - left.x, back.x - front.x) / (2 * cell),
    );
  });

  /** Foam rides the current, and rock the water has left dries slowly. */
  const drift = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const dt = now.$.x;
    const size = d.vec2f(columns, rows);
    const at = (d.vec2f(gid.xy) + 0.5) / size;
    const here = std.textureLoad(field.$, d.vec2i(gid.xy), 0);
    const from = at - (here.zw * dt) / d.vec2f(WIDTH, DEPTH);
    const before = std.textureSampleLevel(skin.$, smooth.$, from, 0);
    const rest = std.textureSampleLevel(skin.$, smooth.$, at, 0);

    const texel = 1.5 / size;
    const right = std.textureSampleLevel(field.$, smooth.$, at + d.vec2f(texel.x, 0), 0);
    const left = std.textureSampleLevel(field.$, smooth.$, at - d.vec2f(texel.x, 0), 0);
    const back = std.textureSampleLevel(field.$, smooth.$, at + d.vec2f(0, texel.y), 0);
    const front = std.textureSampleLevel(field.$, smooth.$, at - d.vec2f(0, texel.y), 0);
    // Where currents meet, and where they turn over
    const meeting = -(right.z - left.z + back.w - front.w) / (3 * cell);
    const speed = std.length(here.zw);
    const tilt = std.textureLoad(slope.$, d.vec2i(gid.xy), 0);
    const steep = std.length(tilt.xy);
    const made =
      std.saturate(meeting * 0.02 - 0.12) * std.saturate(speed) +
      std.saturate((steep - 0.8) * 0.5) * std.saturate(speed * 0.4 - 0.5);
    const deep = std.smoothstep(0.003, 0.03, here.y);
    const foam = std.saturate(before.x * std.exp(-dt / FOAM_LIFE) + made * dt * 5) * deep;
    const wet = std.max(rest.y * std.exp(-dt / WET_LIFE), std.saturate(here.y * 160));
    std.textureStore(spareOut.$, gid.xy, d.vec4f(foam, wet, speed, 1));
  });

  const spread = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const here = std.textureLoad(spare.$, at, 0);
    const beside =
      std.textureLoad(spare.$, inside(at + d.vec2i(1, 0)), 0) +
      std.textureLoad(spare.$, inside(at - d.vec2i(1, 0)), 0) +
      std.textureLoad(spare.$, inside(at + d.vec2i(0, 1)), 0) +
      std.textureLoad(spare.$, inside(at - d.vec2i(0, 1)), 0);
    std.textureStore(skinOut.$, gid.xy, std.mix(here, beside / 4, 0.12));
  });

  const topAt = (at: d.v2f) => {
    'use gpu';
    const here = std.textureSampleLevel(field.$, smooth.$, at, 0);
    return here.x + here.y;
  };

  /** As high as anything stands there, with the whale's back. */
  const crestAt = (at: d.v2f) => {
    'use gpu';
    const land = d.vec2f((at.x - 0.5) * WIDTH, at.y * DEPTH);
    return std.max(topAt(at), backAt(land, uniform.$.whale.xy));
  };

  /** Moonlight that arrives, and how open the sky is, at half the grid's size. */
  const shine = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = (d.vec2f(gid.xy) + 0.5) / d.vec2f(columns / 2, rows / 2);
    const start = topAt(at) + 0.02;
    const way = d.vec2f(MOON.x / WIDTH, -MOON.z / DEPTH);
    let lit = d.f32(1);
    for (let i = 1; i <= MARCH; i++) {
      const part = d.f32(i) / MARCH;
      const far = part * part * REACH + 0.02;
      const spot = at + way * far;
      if (spot.x < 0 || spot.x > 1 || spot.y > 1) {
        break;
      }
      // What stands far off throws a fainter shadow
      const faint = part * part * 0.9;
      lit = std.min(lit, 0.5 + faint + ((start + MOON.y * far - crestAt(spot)) / far) * 5);
    }
    let shut = d.f32(0);
    for (const side of tgpu.unroll([
      d.vec2f(1, 0),
      d.vec2f(-1, 0),
      d.vec2f(0, 1),
      d.vec2f(0, -1),
      d.vec2f(0.7, 0.7),
      d.vec2f(-0.7, 0.7),
      d.vec2f(0.7, -0.7),
      d.vec2f(-0.7, -0.7),
    ])) {
      let rise = d.f32(0);
      for (const far of tgpu.unroll([0.07, 0.22, 0.6, 1.3])) {
        const spot = at + (side * far) / d.vec2f(WIDTH, DEPTH);
        if (spot.y > 0) {
          rise = std.max(rise, (topAt(spot) - start) / far);
        }
      }
      shut += rise / std.sqrt(1 + rise * rise) / 8;
    }
    std.textureStore(lightOut.$, gid.xy, d.vec4f(std.smoothstep(0, 1, lit), 1 - shut, 0, 1));
  });

  const pipelines = {
    measure: root.createComputePipeline({ compute: measure }),
    drift: root.createComputePipeline({ compute: drift }),
    spread: root.createComputePipeline({ compute: spread }),
    shine: root.createComputePipeline({ compute: shine }),
  };

  return {
    field,
    /** Height of the ground, depth of the water, and its speed along the grid, by cell. */
    load: (at: d.v2i) => {
      'use gpu';
      return std.textureLoad(field.$, inside(at), 0);
    },
    fieldAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(field.$, smooth.$, uv, 0);
    },
    /** Slope of the water's surface along the grid's x and z, then the ground's. */
    slopeAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(slope.$, smooth.$, uv, 0);
    },
    /** Foam, wetness and speed. */
    skinAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(skin.$, smooth.$, uv, 0);
    },
    /** Moonlight and openness, 0 to 1. The front of the candles catches both. */
    lightAt: (uv: d.v2f) => {
      'use gpu';
      const lit = std.textureSampleLevel(light.$, smooth.$, uv, 0).xy;
      const front = 1 - std.smoothstep(0, CANDLE_DEPTH / DEPTH, uv.y);
      return std.max(lit, d.vec2f(0, 0.7 * front * uniform.$.lift));
    },
    record(pass: TgpuComputePass, dt: number) {
      now.write(d.vec2f(dt, 0));
      const across = Math.ceil(columns / 8);
      const down = Math.ceil(rows / 8);
      pipelines.measure.with(pass).dispatchWorkgroups(across, down);
      pipelines.drift.with(pass).dispatchWorkgroups(across, down);
      pipelines.spread.with(pass).dispatchWorkgroups(across, down);
      pipelines.shine.with(pass).dispatchWorkgroups(Math.ceil(across / 2), Math.ceil(down / 2));
    },
  };
}

export type Skin = ReturnType<typeof createSkin>;
