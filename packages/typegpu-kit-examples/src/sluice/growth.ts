// What the water leaves behind, cell by cell: damp ground that spreads from it, moss that creeps
// after the damp, foam that rides it, and mud that remembers it. Also packs what the drawings read

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { MOST } from './layout.ts';
import { gridKernel, type Stone } from './stone.ts';
import { SUBSTEPS, TICK, type Water } from './water.ts';

/** Damp lost per page unit away from the water, so about how near it has to be. */
const FADE = 0.85;
/** Damp, moss and mud lost in a second without water. */
const DRYING = 0.2;
const WILTING = 0.6;
const CAKING = 0.035;
const MOSSING = 1.05;
/** Shallowest water that counts as water, in page units. */
export const FILM = 0.0045;

/** The cells around one, those across a corner last. */
const RING = tgpu.const(d.arrayOf(d.vec2i, 8), [
  d.vec2i(-1, 0),
  d.vec2i(1, 0),
  d.vec2i(0, -1),
  d.vec2i(0, 1),
  d.vec2i(-1, -1),
  d.vec2i(1, -1),
  d.vec2i(-1, 1),
  d.vec2i(1, 1),
]);

/** Damp, moss, foam and mud, each from 0 to 1. */
const Life = d.arrayOf(d.vec4f, MOST.cells);

export function createGrowth(root: TgpuRoot, stone: Stone, water: Water) {
  const { page, rock } = stone;
  const { bed, depth, flow, indexOf, inside } = water;
  const life = root.createMutable(Life);
  const next = root.createMutable(Life);
  /** How fast everything grows and dries, 1 by default, and how fast it withers. */
  const pace = root.createUniform(d.vec2f, d.vec2f(1));

  const sheet = () => {
    const texture = root
      .createTexture({ size: [MOST.columns, MOST.rows], format: 'rgba16float' })
      .$usage('storage', 'sampled');
    return {
      writing: texture.createView(d.textureStorage2d('rgba16float')),
      reading: texture.createView(d.texture2d(d.f32)),
    };
  };
  /** Water over the stone, below 0 where the shore is higher, moss, and the surface's slopes. */
  const surface = sheet();
  /** Velocity in page units a second, foam and damp. */
  const drift = sheet();
  /** How caked the ground is. */
  const cake = sheet();
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Velocity in cells a tick. */
  const velocityAt = (at: d.v2i) => {
    'use gpu';
    let through = d.vec2f(flow.$[indexOf(at)]);
    if (inside(at + d.vec2i(-1, 0))) {
      through.x += flow.$[indexOf(at + d.vec2i(-1, 0))].x;
    }
    if (inside(at + d.vec2i(0, -1))) {
      through.y += flow.$[indexOf(at + d.vec2i(0, -1))].y;
    }
    return (through * (SUBSTEPS / 2)) / std.max(depth.$[indexOf(at)], 0.012);
  };

  const live = gridKernel(function live({ gid }) {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (!inside(at)) {
      return;
    }
    const i = indexOf(at);
    const p = (d.vec2f(gid.xy) + 0.5) / page.$.cells;
    const was = d.vec4f(life.$[i]);
    // Water in a pipe under the stone wets nothing
    const held = depth.$[i] * std.step(rock.$[i].y - 0.004, bed.$[i] + depth.$[i]);
    const patchy = perlin2d.sample(p * 1.7 + 31) + 0.6 * perlin2d.sample(p * 5.3 + 3);

    // The title and the labels keep their stone
    const named = std.smoothstep(0.1, 0, stone.wordsAway(p));
    const reach = 1 + 1.2 * named + 5 * std.step(p.y, page.$.header - 0.05);

    let near = d.f32();
    let mossy = d.f32();
    let froth = d.f32();
    const level = bed.$[i] + held;
    let highest = level;
    let lowest = level;
    for (let k = 0; k < 8; k++) {
      const there = at + RING.$[k]!;
      if (!inside(there)) {
        continue;
      }
      const other = life.$[indexOf(there)];
      const step = std.select(d.f32(1), d.f32(Math.SQRT2), k > 3);
      near = std.max(near, other.x - step * (FADE / page.$.cells) * reach * (1 + patchy * 0.9));
      mossy = std.max(mossy, other.y - step * 0.04);
      froth += other.z / 8;
      const beside = depth.$[indexOf(there)];
      if (beside > FILM) {
        highest = std.max(highest, bed.$[indexOf(there)] + beside);
        lowest = std.min(lowest, bed.$[indexOf(there)] + beside);
      }
    }

    const wet = std.smoothstep(0, FILM * 2, held);
    let damp = std.max(was.x - DRYING * TICK * pace.$.y, wet);
    damp += std.max(0, near - damp) * 0.6;

    // Moss follows its neighbours, or starts from the water's edge
    const start = std.smoothstep(0.86, 0.97, damp);
    const drowned = std.smoothstep(0.02, 0.05, held);
    const room = std.smoothstep(0.34, 0.75, damp + patchy * 0.24 - named) * (1 - drowned);
    const goal = std.min(room, std.max(start, mossy + 0.02));
    let moss = was.y;
    if (goal > moss) {
      moss = std.min(goal, moss + MOSSING * TICK * pace.$.x);
    } else {
      moss = std.max(goal, moss - WILTING * TICK * pace.$.y);
    }

    // Foam comes from where the water falls or tears, and is carried on
    const speed = velocityAt(at);
    const back = d.vec2f(at) - speed;
    const from = d.vec2i(std.round(back + (std.fract(d.vec2f(gid.yx) * 0.754877) - 0.5) * 0.5));
    let foam = d.f32();
    if (inside(from)) {
      foam = life.$[indexOf(from)].z;
    }
    const fall = std.smoothstep(0.018, 0.06, highest - lowest) * std.step(0.0008, held);
    const flood = water.controls.$.flood;
    const rush = std.smoothstep(2.6 - 0.5 * flood, 7 - 1.5 * flood, std.length(speed));
    foam = std.max(
      std.mix(foam, froth, 0.65) * 0.935 - 0.002,
      rush * std.max(fall, 0.12 + 0.16 * flood) * wet,
    );

    const pour = water.controls.$.pour;
    const beat = std.abs(std.distance(p, pour.xy) - pour.z * 0.8) / (pour.z * 0.35);
    const splash = std.smoothstep(1.2, 0.2, beat) * (0.62 + 0.5 * patchy);
    foam = std.max(foam, splash * std.step(0.001, pour.w));

    const mud = std.max(was.w - CAKING * TICK * pace.$.y, damp);
    next.$[i] = d.vec4f(std.saturate(damp), std.saturate(moss), std.saturate(foam), mud);
  });

  const levelNear = (at: d.v2i, level: number) => {
    'use gpu';
    if (!inside(at)) {
      return level;
    }
    const i = indexOf(at);
    if (depth.$[i] < FILM) {
      return level;
    }
    return bed.$[i] + depth.$[i];
  };

  const show = gridKernel(function show({ gid }) {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (!inside(at)) {
      return;
    }
    const i = indexOf(at);
    const now = d.vec4f(next.$[i]);
    life.$[i] = d.vec4f(now);

    // A dry cell on the shore takes its neighbour's level, so that the waterline falls between
    let level = bed.$[i] + depth.$[i];
    let slope = d.vec2f();
    if (bed.$[i] > rock.$[i].x + 0.12) {
      // Nothing shows of what a puck lifts as it slides under
      level = -1;
    } else if (depth.$[i] < FILM) {
      level = -1;
      for (let k = 0; k < 8; k++) {
        level = std.max(level, levelNear(at + RING.$[k]!, d.f32(-1)));
      }
    } else {
      slope = d.vec2f(
        levelNear(at + d.vec2i(1, 0), level) - levelNear(at - d.vec2i(1, 0), level),
        levelNear(at + d.vec2i(0, 1), level) - levelNear(at - d.vec2i(0, 1), level),
      );
      slope *= page.$.cells / 2;
    }
    const over = std.clamp(level - rock.$[i].y, -0.06, 2);
    std.textureStore(surface.writing.$, gid.xy, d.vec4f(over, now.y, slope));
    const speed = velocityAt(at) / TICK / page.$.cells;
    std.textureStore(drift.writing.$, gid.xy, d.vec4f(speed, now.z, now.x));
    std.textureStore(cake.writing.$, gid.xy, d.vec4f(now.w));
  });

  const wipe = gridKernel(function wipe({ gid }) {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (!inside(at)) {
      return;
    }
    life.$[indexOf(at)] = d.vec4f();
    next.$[indexOf(at)] = d.vec4f();
  });

  const noisy = root.pipe(stone.noise.inject());
  const [living, showing, wiping] = [live, show, wipe].map((compute) =>
    noisy.createComputePipeline({ compute }),
  );

  const SIZE = d.vec2f(MOST.columns, MOST.rows);
  return {
    life,
    pace,
    /** Water over the stone, moss and the surface's slopes at a place on the page. */
    surface: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(surface.reading.$, smooth.$, (p * page.$.cells) / SIZE, 0);
    },
    /** Velocity, foam and damp at a place on the page. */
    drift: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(drift.reading.$, smooth.$, (p * page.$.cells) / SIZE, 0);
    },
    /** Mud at a place on the page: how wet it has been lately. */
    mud: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(cake.reading.$, smooth.$, (p * page.$.cells) / SIZE, 0).x;
    },
    /** Turns the page back to bare stone. */
    clear(pass: TgpuComputePass) {
      wiping!.with(pass).dispatchWorkgroups(...water.groups);
    },
    /** Grows one tick, after the water's. */
    step(pass: TgpuComputePass) {
      living!.with(pass).dispatchWorkgroups(...water.groups);
      showing!.with(pass).dispatchWorkgroups(...water.groups);
    },
  };
}

export type Growth = ReturnType<typeof createGrowth>;
