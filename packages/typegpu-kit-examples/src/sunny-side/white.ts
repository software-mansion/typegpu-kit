import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { RUN_SIZE, type Run } from './run.ts';
import { CEILING, mapUv, PAN, REACH, Shot, YOLK } from './shot.ts';

const FORMAT = 'rgba16float';
const WORKGROUP = 8;
/** Texels across the maps. */
const SIZE = 1024;
const SHADOWS = 512;
/** Where the white runs to: the middle and radius of its outline, in units of floor. */
const OUTLINE = { middle: d.vec2f(0.03, 0.2), radius: 0.79 };
/** Puffs of cloud across a unit of floor, from the largest, and how tall each kind stands. */
const PUFFS = { large: 3.6, middle: 8.5, small: 19, fine: 43 };
const TALL = { large: 0.092, middle: 0.056, small: 0.024, fine: 0.0085 };
/** Steps of a shadow from the sun to a texel. */
const SHADOW_STEPS = 36;

/** Distance to the nearest of a scatter of points, one a cell, in cells. */
const scatter = (at: d.v2f, seed: number) => {
  'use gpu';
  const cell = std.floor(at);
  let nearest = d.f32(9);
  for (const y of tgpu.unroll([-1, 0, 1])) {
    for (const x of tgpu.unroll([-1, 0, 1])) {
      const other = cell + d.vec2f(x, y);
      randf.seed3(d.vec3f(other, seed));
      const point = other + 0.5 + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 0.85;
      nearest = std.min(nearest, std.distance(at, point));
    }
  }
  return nearest;
};

/** The round top of a puff, from the distance to its middle. */
const dome = (away: number) => {
  'use gpu';
  return std.sqrt(std.max(0, 1 - away * away * 1.35));
};

const placeOf = (gid: d.v2u, size: number) => {
  'use gpu';
  return ((d.vec2f(gid) + 0.5) / size - 0.5) * (2 * REACH) + PAN.middle;
};

/**
 * The egg's white, which is a bank of cloud: a map of its height, and one of the height that the
 * yolk's light clears it at, so anything over a place can tell whether the sun reaches it.
 */
export function createWhite(root: TgpuRoot, shot: TgpuUniform<typeof Shot>, run: Run) {
  const map = (size: number) => {
    const texture = root
      .createTexture({ size: [size, size], format: FORMAT })
      .$usage('storage', 'sampled');
    return {
      read: texture.createView(d.texture2d(d.f32)),
      write: texture.createView(d.textureStorage2d(FORMAT, 'write-only')),
    };
  };
  /** Shapes that never change: puffs, their clumps, the crust's bubbles and its outline. */
  const shapes = map(SIZE);
  const relief = map(SIZE);
  /** The white alone, for the yolk to run over while the relief that holds both is bound. */
  const bed = root
    .createTexture({ size: [SIZE, SIZE], format: 'r32float' })
    .$usage('storage', 'sampled');
  const bedRead = bed.createView(d.texture2d(d.f32), { sampleType: 'unfilterable-float' });
  const bedWrite = bed.createView(d.textureStorage2d('r32float', 'write-only'));
  const shade = map(SHADOWS);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const bakeShapes = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const place = placeOf(gid.xy, SIZE);
    const warp = d.vec2f(perlin2d.sample(place * 3.1 + 7), perlin2d.sample(place * 3.1 + 31));
    const at = place + warp * 0.05;
    const large = dome(scatter(at * PUFFS.large, 1));
    const middle = dome(scatter(at * PUFFS.middle, 2));
    const small = dome(scatter(at * PUFFS.small, 3));
    const fine = dome(scatter(at * PUFFS.fine, 6));
    const clumps = std.smoothstep(-0.55, 0.3, perlin2d.sample(place * 2.3 + 4.3) + large * 0.25);
    // Small puffs ride the shoulders of the larger ones
    const puffs =
      large * TALL.large +
      middle * TALL.middle * (0.45 + large * 0.55) +
      small * TALL.small * (0.35 + middle * 0.65) +
      fine * TALL.fine * (0.25 + small * 0.75);
    const lobes =
      perlin2d.sample(place * 1.55 + 11.7) * 0.17 +
      perlin2d.sample(place * 4.2 + 5.1) * 0.055 +
      perlin2d.sample(place * 11 + 1.9) * 0.02;
    const bubbles = std.min(scatter(place * 15, 4), scatter(place * 31, 5) * 1.25);
    std.textureStore(shapes.write.$, gid.xy, d.vec4f(puffs, clumps, bubbles, lobes));
  });

  const raise = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const place = placeOf(gid.xy, SIZE);
    const time = shot.$.time;
    // The bank simmers: its puffs lean on a slow swell
    const lean = d.vec2f(
      std.sin(place.y * 5 + time * 0.7) + std.sin(place.x * 9 - time * 0.9) * 0.5,
      std.cos(place.x * 6 - time * 0.6) + std.sin(place.y * 8 + time * 1.1) * 0.5,
    );
    const still = std.textureSampleLevel(shapes.read.$, smooth.$, mapUv(place), 0);
    const shape = std.textureSampleLevel(shapes.read.$, smooth.$, mapUv(place + lean * 0.006), 0);

    const spread = shot.$.spread;
    const away = std.length(place - OUTLINE.middle * spread);
    const inside = OUTLINE.radius * spread * (1 + still.w) - away;
    // Lace: bubbles that burst in the thin crust and left pits
    const thin = 1 - std.smoothstep(0.02, 0.15, inside);
    const holes =
      (1 - std.smoothstep(0.1, 0.26, still.z)) * thin * std.smoothstep(0.035, 0.06, inside);
    const cover = std.smoothstep(0, 0.012, inside);

    const sheet = 0.026 * (1 - std.exp(-std.max(inside, 0) / 0.03));
    const curl = 0.026 * std.exp(-((inside - 0.028) ** 2) / 0.0005) * (0.6 + still.z);
    const bank = std.smoothstep(0.1, 0.36, inside) * shape.y;
    const swell = 1 + 0.08 * std.sin(time * 1.3 + place.x * 4 + place.y * 3);

    // The white climbs the yolk's side, and lies over it until the yolk tears through
    const r = std.length(place);
    const round = std.sqrt(std.max(0, 1 - (r / YOLK.radius) ** 2));
    const top = shot.$.yolk + YOLK.half * round;
    const collar = 1 - std.smoothstep(YOLK.radius - 0.02, YOLK.radius + 0.17, r);
    const near = std.smoothstep(YOLK.radius, YOLK.radius + 0.24, r);
    const puffs = shape.x * bank * swell * std.mix(0.2, 1, near);
    const climb = std.max(0, shot.$.yolk + 0.02) * collar * collar;
    const flat = (sheet + curl) * (1 - holes * 0.7) + puffs + climb;
    const film =
      shot.$.film + (shape.x * 0.35 + (shape.z - 0.4) * 0.02) + (r / YOLK.radius) ** 6 * 0.02;
    const over = std.step(r, YOLK.radius * 0.995);
    const veil = std.max(flat, top + std.max(film, 0));
    // What ran out of the yolk lies on top, over the pan's floor too, and wears its way down
    const poured = run.smoothAt(place);
    // First the rim gives way before the wound, along one long crack and two that peter out
    const wander = place.x + std.sin(place.y * 8 + 0.9) * 0.07 + std.sin(place.y * 19) * 0.022;
    const long = std.abs(wander + place.y * 0.2 + 0.02) * 0.8;
    const right = std.abs(wander - place.y * 1.05 + 0.06) + std.smoothstep(0.3, 0.5, place.y) * 0.2;
    const left =
      std.abs(wander + place.y * 1.6 - 0.2) * 0.8 + std.smoothstep(0.22, 0.4, place.y) * 0.2;
    const crack = std.min(long, std.min(right, left));
    const gives = (1 - std.smoothstep(0.02, 0.13, crack)) * std.smoothstep(0.05, 0.2, place.y);
    const slump = std.max(poured.z * 0.7, std.saturate((1 - shot.$.whole) * 1.8) * gives * 0.8);
    const height = std.mix(flat, veil, over) * cover * (1 - slump);
    // How much white the yolk's light has to cross to leave here
    const cloak = std.mix(1, std.saturate(film / 0.05), over);
    const shown = std.select(cover, cover * std.step(top + 0.0005, height), over > 0.5);
    // Iron is never quite level, so what runs onto it finds no perfect circle
    const out = std.distance(place, PAN.middle);
    const wall = std.max(0, out - PAN.floor + 0.02) * 1.5 + std.max(0, out - 0.88) * 0.12;
    const seasoned = (1 - cover) * (0.012 + still.w * 0.05) + wall;
    std.textureStore(bedWrite.$, gid.xy, d.vec4f(height * shown + seasoned, 0, 0, 1));
    // What reached the iron stays there when the egg goes
    const stuck = std.step(0.001, std.length(shot.$.carried.xyz)) * std.step(inside, 0);
    std.textureStore(
      relief.write.$,
      gid.xy,
      d.vec4f(
        std.min(height + poured.x, CEILING),
        std.max(shown, std.smoothstep(0.0015, 0.003, poured.x) * (1 - stuck)),
        cloak,
        inside,
      ),
    );
  });

  /** The white at a place: its height, cover, how much of it cloaks the yolk, and depth inside. */
  const at = (place: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(relief.read.$, smooth.$, mapUv(place), 0);
  };

  const cast = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const place = placeOf(gid.xy, SHADOWS);
    const sun = shot.$.lamp;
    const away = std.length(place);
    const first = std.min(1, (YOLK.radius * 1.03) / std.max(away, 0.001));
    randf.seed2(d.vec2f(gid.xy));
    const shift = randf.sample();
    let clears = d.f32(-1);
    let soft = d.f32(0.01);
    let around = d.f32(0);
    for (let i = d.u32(0); i < SHADOW_STEPS; i++) {
      const t = std.mix(first, 0.985, (d.f32(i) + shift) / SHADOW_STEPS);
      const height = at(place * t).x;
      // The line from the sun over this puff comes down to here
      const line = sun + (height - sun) / t;
      if (line > clears) {
        clears = line;
        soft = 0.008 + 0.05 * (1 - t);
      }
    }
    for (const k of tgpu.unroll(std.range(8))) {
      const turn = (k + shift) * (Math.PI / 4);
      const nearby = place + d.vec2f(std.cos(turn), std.sin(turn)) * (0.02 + 0.006 * k);
      around += at(nearby).x / 8;
    }
    std.textureStore(shade.write.$, gid.xy, d.vec4f(clears, soft, around, 1));
  });

  // The run flows over the white without itself
  const ratio = SIZE / RUN_SIZE;
  run.over((cell) => {
    'use gpu';
    return std.textureLoad(bedRead.$, cell * ratio + std.intdiv(ratio, 2), 0).x;
  });

  const bakePipeline = root.createComputePipeline({ compute: bakeShapes });
  const raisePipeline = root.createComputePipeline({ compute: raise });
  const castPipeline = root.createComputePipeline({ compute: cast });
  let baked = false;
  let frames = 0;

  const tiled = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'mirror-repeat',
    addressModeV: 'mirror-repeat',
  });

  /** Over a place: the height the sun clears, the depth of that edge, and the height around. */
  const shadeAt = (place: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(shade.read.$, smooth.$, mapUv(place), 0).xyz;
  };

  return {
    at,

    /** Height of the puffs without the egg's outline, over a plane that they tile. */
    puffsAt: (uv: d.v2f) => {
      'use gpu';
      const shape = std.textureSampleLevel(shapes.read.$, tiled.$, uv, 0);
      return shape.x * (0.35 + shape.y * 0.65);
    },

    shadeAt,

    /** Share of the sun that clears the clouds on its way to a point. */
    clears: (point: d.v3f) => {
      'use gpu';
      const over = shadeAt(point.xz);
      return std.smoothstep(over.x - over.y, over.x + over.y, point.y);
    },

    record(pass: TgpuComputePass) {
      if (!baked) {
        pass.setPipeline(bakePipeline);
        pass.dispatchWorkgroups(SIZE / WORKGROUP, SIZE / WORKGROUP);
        baked = true;
      }
      pass.setPipeline(raisePipeline);
      pass.dispatchWorkgroups(SIZE / WORKGROUP, SIZE / WORKGROUP);
      // Shadows this soft can lag by a frame
      if (frames++ % 2 === 0) {
        pass.setPipeline(castPipeline);
        pass.dispatchWorkgroups(SHADOWS / WORKGROUP, SHADOWS / WORKGROUP);
      }
    },
  };
}

export type White = ReturnType<typeof createWhite>;
