// How much paper shows at a place: the ball's light and its shadows, lamps and windows, and what
// each kind of surface makes of them

import { cameras, shading, type Scope } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { KIND } from './builder.ts';
import { AVENUE } from './land.ts';
import { AHEAD, type Motion } from './motion.ts';
import { BALL } from './switchgear.ts';
import type { Glow } from './town.ts';

/** Seconds over which windows come on, one by one, once the wave has passed. */
const LIGHTING_UP = 1.1;

/** Radians between the rays round the sun. */
const RAY = (Math.PI * 2) / 20;

/** What the painter reads of a pixel. */
export const Spot = d.struct({
  world: d.vec3f,
  normal: d.vec3f,
  /** Place on the ball, from its middle. */
  local: d.vec3f,
  tone: d.f32,
  seed: d.f32,
  kind: d.u32,
  night: d.f32,
  since: d.f32,
});

/** Craters by x, y and radius on the moon's near side, in shares of its radius. */
const CRATERS = [
  [0.1, 0.42, 0.24],
  [-0.46, 0.2, 0.17],
  [0.5, 0.06, 0.2],
  [-0.12, -0.26, 0.28],
  [0.36, -0.5, 0.15],
  [-0.56, -0.34, 0.16],
  [-0.24, 0.66, 0.12],
  [0.62, 0.48, 0.11],
  [0.14, -0.74, 0.1],
  [-0.78, 0.02, 0.09],
  [0.16, 0.06, 0.08],
  [0.28, -0.14, 0.06],
  [0.93, 0.2, 0.16],
  [-0.95, 0.12, 0.14],
  [0.9, -0.36, 0.1],
  [-0.86, -0.42, 0.12],
  [-0.84, 0.46, 0.09],
] as const;

/** The moon's dark seas, in the same terms. */
const SEAS = [
  [-0.3, 0.42, 0.42],
  [-0.62, -0.1, 0.36],
  [0.34, -0.2, 0.34],
  [0.1, 0.78, 0.28],
  [-0.94, 0.3, 0.3],
] as const;

/** Whether a small light is on: each at its own moment after night's wave, off after day's. */
const lit = (seed: number, night: number, since: number, day: number) => {
  'use gpu';
  const on = std.step(0.12 + seed * LIGHTING_UP, since);
  // Out as fast as the wave, and a few early ones on at dusk
  const early = std.step(day, 0.66 - seed * 0.9);
  return std.max(std.select(d.f32(0), on, night > 0.5), early * (1 - night));
};

export type Paint = ReturnType<typeof createPaint>;

export function createPaint(root: Scope, motion: Motion, glows: readonly Glow[]) {
  const { state, rider } = motion;
  const lamps = root.createUniform(
    d.arrayOf(d.struct({ at: d.vec3f, reach: d.f32, seed: d.f32, power: d.f32 }), glows.length),
    glows.map(({ at, ...rest }) => ({ at: d.vec3f(...at), ...rest })),
  );
  const onMoon = (spots: readonly (readonly [number, number, number])[]) =>
    root.createUniform(
      d.arrayOf(d.vec4f, spots.length),
      spots.map(([x, y, r]) => d.vec4f(x, y, -Math.sqrt(Math.max(0, 1 - x * x - y * y)), r)),
    );
  const craters = onMoon(CRATERS);
  const seas = onMoon(SEAS);

  /** Light on a surface from the lamps and windows around it. */
  const lamplight = (spot: d.Infer<typeof Spot>, day: number) => {
    'use gpu';
    let sum = d.f32(0);
    // None is lit by day
    if (spot.night < 0.5 && day > 0.7) {
      return sum;
    }
    for (let i = 0; i < glows.length; i++) {
      const lamp = lamps.$[i];
      const to = lamp.at - spot.world;
      const far = std.length(to);
      if (far > lamp.reach * 1.6) {
        continue;
      }
      const share = std.saturate(1 - far / (lamp.reach * 1.6));
      const facing = std.saturate(std.dot(spot.normal, to / far) * 0.75 + 0.25);
      sum +=
        share * share * facing * lamp.power * 1.5 * lit(lamp.seed, spot.night, spot.since, day);
    }
    return sum;
  };

  /** The moon's face: pale, with dark seas and craters lit from the upper left. */
  const moon = (local: d.v3f, normal: d.v3f) => {
    'use gpu';
    let shade = d.f32(0.97);
    for (let i = 0; i < SEAS.length; i++) {
      const sea = seas.$[i];
      shade -= 0.22 * (1 - std.smoothstep(0.35, 1, std.length(local - sea.xyz) / sea.w));
    }
    for (let i = 0; i < CRATERS.length; i++) {
      const crater = craters.$[i];
      const away = local - crater.xyz;
      const r = std.length(away) / crater.w;
      if (r > 1.25) {
        continue;
      }
      // The bowl's near wall falls into shade and its far wall catches the light
      const slope = std.dot(away / crater.w, d.vec3f(0.62, -0.62, 0)) * -1;
      const bowl = 1 - std.smoothstep(0.72, 1, r);
      const rim = std.smoothstep(0.86, 1, r) * (1 - std.smoothstep(1.02, 1.25, r));
      shade = std.mix(shade, 0.62 + slope * 0.72, bowl);
      shade += rim * (0.22 - slope * 0.2);
    }
    const limb = std.saturate(
      std.dot(normal, std.normalize(d.vec3f(-0.42, 0.5, 0.8))) * 1.25 + 0.28,
    );
    return shade * std.mix(0.32, 1.08, limb);
  };

  /** The ball: the sun's blank face, the moon's, and the seam where they are joined. */
  const ball = (spot: d.Infer<typeof Spot>) => {
    'use gpu';
    const local = std.normalize(spot.local);
    const seam = 1 - std.smoothstep(0.03, 0.045, std.abs(local.z));
    if (local.z > 0) {
      // Bare paper, shaded round its lower rim so it reads as a ball
      const lower = std.dot(spot.normal, std.normalize(d.vec3f(-0.4, 0.55, 0.62)));
      return (0.5 + 0.5 * std.smoothstep(-0.32, 0.34, lower)) * (1 - seam);
    }
    // At dusk the moon is only a stippled dark side, and it brightens as it comes round
    const risen = std.mix(0.62, 1, std.smoothstep(0.1, 0.8, -state.$.shine.z));
    return moon(local, spot.normal) * risen * (1 - seam);
  };

  /** Light arriving from the ball: x from its sun, y from its moon, shadows included. */
  const ballLight = (
    world: d.v3f,
    normal: d.v3f,
    wrap: number,
    night: number,
    held: number,
    own: number,
  ) => {
    'use gpu';
    const middle = state.$.ball + d.vec3f(0, 0, AHEAD);
    const to = middle - world;
    const far = std.length(to);
    const towards = to / far;
    const facing = std.saturate((std.dot(normal, towards) + wrap) / (1 + wrap));
    let shown = d.f32(0);
    if (facing > 0) {
      shown = shading.lampShadowed(shading.pointAt(world, normal), towards, far, 0);
    }
    // Which half of the ball faces this place
    const side = -std.dot(towards, state.$.shine);
    // The hidden sun reaches round to the switch it glows in, but not over the land at night
    const spill = std.mix(-0.22, 0.2, night * (1 - own));
    const seen = std.smoothstep(spill, spill + 0.5, side);
    const bright = std.mix(std.max(seen, held), seen * (1 - held), night);
    const pale = std.smoothstep(0, 0.5, -side + 0.1);
    const fade = 1 / (1 + (far * far) / 1500);
    return d.vec2f(bright, pale) * (facing * shown * fade);
  };

  /** The light mode icon's short rays round the ball, on a glow that fades along the track. */
  const rays = (world: d.v3f) => {
    'use gpu';
    const from = world.xy - state.$.ball.xy - d.vec2f(state.$.shake, 0);
    const far = std.length(from) - BALL;
    const turn = (std.atan2(from.y, from.x) + state.$.turn * 0.5) / RAY;
    const spoke = std.round(turn);
    const aside = std.abs(turn - spoke) * RAY * (far + BALL);
    // Long and short in turn, with round ends
    const reach = std.select(d.f32(2.1), d.f32(3.4), std.fract(spoke * 0.5) < 0.25);
    const along = std.clamp(far, 1.15, reach);
    const inside = std.length(d.vec2f(far - along, aside)) - 0.34;
    const glow = std.saturate(0.62 - far * 0.075);
    return std.max(glow * glow * 1.5, 1 - std.smoothstep(-0.03, 0.03, inside));
  };

  /** Returns the share of paper, 0 to 1, that shows at `spot`. */
  const tone = (spot: d.Infer<typeof Spot>) => {
    'use gpu';
    const kind = spot.kind;
    const night = spot.night;
    const world = spot.world;
    // Night falls and day breaks with the wave: until it comes, dusk is as far as the light goes
    const waiting = std.mix(0.42, 1, state.$.held);
    const day = std.mix(
      std.max(state.$.day, waiting),
      std.min(state.$.day, 0.4 * (1 - state.$.held)),
      night,
    );

    if (kind === KIND.sky) {
      // Its height over the horizon, in radians, and the share of a picture's sky that is
      const eye = cameras.current.$.position;
      const away = world - eye;
      const up = std.saturate((std.atan2(away.y, std.length(away.xz)) + 0.26) / 0.5);
      // Blank paper by day and ink by night. In between the glow climbs from the hills
      const climbed = day * 3.8 - 0.45;
      const glow = 1 - std.smoothstep(climbed - 0.35, climbed + 0.1, up);
      const late = std.saturate(0.16 - up * 0.9);
      return std.select(glow, std.max(late, glow), night > 0.5);
    }
    if (kind === KIND.star) {
      return spot.tone;
    }
    if (kind === KIND.knob) {
      return ball(spot);
    }
    if (kind === KIND.figure) {
      return std.select(d.f32(0), spot.tone, night > 0.5);
    }
    if (kind === KIND.mark) {
      return std.select(d.f32(0), d.f32(1), night > 0.5);
    }
    if (kind === KIND.sign) {
      return std.select(d.f32(1), d.f32(0), night > 0.5);
    }
    if (kind === KIND.trim) {
      return std.select(d.f32(0), d.f32(1), night > 0.5 || day < 0.6);
    }
    if (kind === KIND.window) {
      return std.max(lit(spot.tone, night, spot.since, day), 0.03);
    }
    if (kind === KIND.lamp) {
      return std.max(lit(spot.seed * 0.5, night, spot.since, day), 0.72 * day);
    }

    if (kind === KIND.track) {
      const sun = std.smoothstep(-0.35, 0.75, state.$.shine.z);
      const halo = std.exp(-std.max(0, std.length(world.xy - state.$.ball.xy) - BALL) * 0.42);
      const dark = std.mix(0.03, 0.02, night) + halo * 0.62 * (1 - sun);
      return std.mix(dark, rays(world), sun);
    }

    const open = spot.normal.y * 0.5 + 0.5;
    if (kind === KIND.cloud) {
      return std.saturate(std.mix(0.01 + 0.23 * open, 0.54 + 0.58 * open, day));
    }

    const soft = std.select(d.f32(0.04), d.f32(0.3), kind === KIND.leaf);
    // The switch is lit at once, and by night the hidden sun still glows round the moon
    const own = std.select(d.f32(0), d.f32(1), kind === KIND.body);
    const light = ballLight(world, spot.normal, soft, night, state.$.held * (1 - own), own);
    const small = lamplight(spot, day);

    // The sky lights walls, and the land beside and behind the switch. Before it only the ball
    // does, so shadows there are solid ink
    const before = std.smoothstep(2, 9, world.z);
    const standing = std.select(d.f32(1), d.f32(0), kind === KIND.land);
    // Down the avenue, where upright pictures reach, shadows open up again
    const shade = std.mix(0.08, 0.42, std.smoothstep(14, 26, world.z));
    const airy = std.mix(
      0.94,
      std.mix(shade, 0.66 + 0.16 * open, standing),
      std.max(before, standing),
    );
    // At dusk the hills fall to silhouettes first, and walls keep the last of the light
    const left = std.mix(day * day, std.sqrt(day), standing);
    const ambient = std.mix(0.03, airy, left) * std.mix(1, 0.3, night);
    let lighting = ambient + light.x * 1.55 + light.y * 0.42 * night + small;
    if (kind === KIND.body) {
      lighting = lighting * 0.8 + std.mix(0.02, 0.42, day) * open;
    }
    if (kind === KIND.leaf) {
      // Moonlight from over the viewer's shoulder keeps trees round on the dark hills
      const high = std.dot(spot.normal, std.normalize(d.vec3f(-0.5, 0.75, 0.45)));
      lighting += std.smoothstep(0, 1, high) * 0.62 * night;
    }
    let shine = spot.tone;
    if (kind === KIND.land) {
      const aside = std.abs(world.x);
      const paved =
        std.step(aside, AVENUE.half) * std.step(AVENUE.start, world.z) * std.step(world.z, 60);
      const meadow = 0.86 + 0.24 * perlin3d.sample(d.vec3f(world.x * 0.16, 0.5, world.z * 0.16));
      shine = std.mix(meadow, 1.06, paved);
      // The rider crosses a patch of dark, to be seen against
      const beside = (world.xz - rider() - d.vec2f(0, -1.9)) / d.vec2f(1.9, 3.4);
      shine *= std.mix(1, std.smoothstep(0.1, 1.5, std.length(beside)), night);
      // Starlight shows how the hills lie
      lighting += 0.2 * night * (1 - paved);
      // A kerb of ink along both sides
      const kerb = std.step(std.abs(aside - AVENUE.half), 0.07) * std.step(AVENUE.start, world.z);
      shine *= 1 - kerb;
    }
    if (kind === KIND.roof) {
      shine *= 0.92;
    }
    const value = shine * lighting;
    return std.saturate((value - 0.09) * 1.17);
  };

  return { tone };
}
