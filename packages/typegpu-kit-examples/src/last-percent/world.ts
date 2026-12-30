// The evening inside the battery: a 160° panorama of the computed sky over hills and a lake, with
// somebody's house, tree and swing traced on the near hill and lit by that sky

import { skies, type Scope } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { opSmoothUnion, sdBezier, sdBox3d, sdCapsule, sdSphere } from '@typegpu/sdf';
import { common, d, std, tgpu, type TgpuRenderCommands } from 'typegpu';
import type { Atmosphere } from '../ocean/atmosphere.ts';
import { BOTTOM, SPAN, TOP } from './day.ts';
import { FLOCK } from './flock.ts';
import { APART, hillAt, HOUSE, JOINTS, SWING, TREE } from './life.ts';

export const World = d.struct({
  exposure: d.f32,
  time: d.f32,
  /** The window's light, from 0 to 1. */
  lamp: d.f32,
  /** 1 with somebody at the window, who leans to the right by `peek`. */
  inside: d.f32,
  peek: d.f32,
  /** How far the curtains are drawn, and the kite is up. */
  curtain: d.f32,
  kite: d.f32,
  swing: d.f32,
  /** The birds' middle, how well they hold their shape, and 0 for none. */
  birds: d.vec3f,
});

export const EYE = d.vec3f(0.05, 1.5, -2);
/** The lake lies this many metres under the eye. */
const DROP = 55;
const STEPS = 72;
const FAR = 15;
const LIFT = 0.012;

/** The sun drawn larger than it is, as a long lens would: its radius, and its light per solid angle. */
const SUN_RADIUS = 0.058;
const SUN_LIGHT = 4.5;
/** Light no sun gives: the night's airglow, and the lamp behind the window. */
const AIRGLOW = d.vec3f(5e-7, 9e-7, 2.1e-6);
const LAMP = d.vec3f(6e-4, 3.1e-4, 1e-4);

const [GRASS, WALL, ROOF, BARK, LEAF, JUMPER, SKIN, DARK] = [0, 1, 2, 3, 4, 5, 6, 7];
/** How high each range stands over the lake, as a tangent, farthest first. */
const PEAKS = tgpu.const(d.arrayOf(d.f32, 4), [0.27, 0.15, 0.075, 0.035]);

const Hit = d.struct({ distance: d.f32, kind: d.f32 });

const FLOCK_AT = tgpu.const(
  d.arrayOf(d.vec2f, FLOCK.length),
  FLOCK.map(([x, y]) => d.vec2f(x, y)),
);

const HOUSE_AT = d.vec3f(HOUSE[0], hillAt(HOUSE[0], HOUSE[1]) - 0.05, HOUSE[1]);
const HALF = d.vec3f(1.55, 0.95, 1.05);
const TURN = 0.16;
const TREE_AT = d.vec3f(TREE[0], hillAt(TREE[0], TREE[1]), TREE[1]);
const HOOK = d.vec3f(SWING.x, hillAt(SWING.x, SWING.z) + SWING.height, SWING.z);
/** The big window on the house's front: its middle and half its side, and the door's. */
const WINDOW = d.vec2f(-0.58, 1.12);
const PANE = 0.6;
const DOORWAY = d.vec2f(0.95, 0.68);
const DOOR_HALF = d.vec2f(0.34, 0.68);

const closer = tgpu.fn(
  [Hit, d.f32, d.f32],
  Hit,
)((a, distance, kind) => {
  'use gpu';
  if (distance < a.distance) {
    return Hit({ distance, kind });
  }
  return Hit(a);
});

/** Into the house's own frame, from the middle of its floor. */
const homeward = (p: d.v3f) => {
  'use gpu';
  const q = p - HOUSE_AT;
  const c = std.cos(d.f32(TURN));
  const s = std.sin(d.f32(TURN));
  return d.vec3f(c * q.x - s * q.z, q.y, s * q.x + c * q.z);
};

export function createWorld(
  root: Scope,
  {
    atmosphere,
    noise,
    format,
  }: { atmosphere: Atmosphere; noise: Inject; format: GPUTextureFormat },
) {
  const world = root.createUniform(World);
  const joints = root.createUniform(d.arrayOf(d.vec4f, JOINTS));
  /** The light from straight overhead, which every surface reads, once a pixel. */
  const overhead = tgpu.privateVar(d.vec3f);
  const starAt = skies.stars({ cells: 60, chance: 0.2, size: 1.1 });

  const person = (p: d.v3f) => {
    'use gpu';
    const middle = std.length(p - joints.$[1].xyz) - 1;
    if (middle > 0.4) return Hit({ distance: middle, kind: DARK });
    let hit = Hit({
      distance: opSmoothUnion(
        sdCapsule(p, joints.$[0].xyz, joints.$[1].xyz, 0.14),
        sdSphere(p - joints.$[0].xyz, 0.17),
        0.08,
      ),
      kind: JUMPER,
    });
    const arms = std.min(
      sdCapsule(p, joints.$[1].xyz + d.vec3f(0, 0.03, 0), joints.$[3].xyz, 0.052),
      sdCapsule(p, joints.$[1].xyz + d.vec3f(0, 0.03, 0), joints.$[4].xyz, 0.052),
    );
    hit = closer(hit, arms, JUMPER);
    const legs = std.min(
      sdCapsule(p, joints.$[0].xyz, joints.$[5].xyz, 0.062),
      sdCapsule(p, joints.$[0].xyz, joints.$[6].xyz, 0.062),
    );
    hit = closer(hit, legs, DARK);
    hit = closer(hit, sdSphere(p - joints.$[2].xyz, 0.185), SKIN);
    // A bobble hat
    const hat = std.max(
      sdSphere(p - joints.$[2].xyz - d.vec3f(0, 0.02, 0), 0.205),
      joints.$[2].y + 0.04 - p.y,
    );
    hit = closer(
      hit,
      std.min(hat, sdSphere(p - joints.$[2].xyz - d.vec3f(0, 0.25, 0), 0.07)),
      JUMPER,
    );
    return hit;
  };

  const house = (p: d.v3f) => {
    'use gpu';
    const q = homeward(p);
    const near = sdBox3d(q - d.vec3f(0, 1.6, 0), d.vec3f(1.9, 1.9, 1.5));
    if (near > 0.5) return Hit({ distance: near, kind: WALL });
    // The gable points at the eye
    const slope = d.vec2f(std.abs(q.x), q.y - 3.05);
    const rise = std.dot(slope, d.vec2f(0.6, 0.8));
    const walls = std.max(
      std.max(std.abs(q.x) - HALF.x, std.abs(q.z) - HALF.z),
      std.max(-q.y, rise),
    );
    let hit = Hit({ distance: walls, kind: WALL });
    const roof = std.max(
      std.abs(rise - 0.05) - 0.07,
      std.max(std.abs(q.z) - 1.3, std.abs(q.x) - 1.9),
    );
    hit = closer(hit, roof, ROOF);
    hit = closer(hit, sdBox3d(q - d.vec3f(0.85, 2.75, -0.35), d.vec3f(0.17, 0.62, 0.17)), ROOF);
    // The frames of the window and the door, and a sill
    const w = std.abs(q.xy - WINDOW);
    const frame = std.abs(std.max(w.x, w.y) - PANE) - 0.055;
    hit = closer(hit, std.max(frame, std.abs(q.z - HALF.z) - 0.05), DARK);
    const sill = sdBox3d(
      q - d.vec3f(WINDOW.x, WINDOW.y - PANE - 0.06, HALF.z + 0.06),
      d.vec3f(0.74, 0.04, 0.12),
    );
    hit = closer(hit, sill, DARK);
    return hit;
  };

  const tree = (p: d.v3f) => {
    'use gpu';
    const q = p - TREE_AT;
    const near = sdSphere(q - d.vec3f(-0.3, 2.9, 0), 2.6);
    if (near > 0.5 && std.length(q.xz) > 1)
      return Hit({ distance: std.min(near, std.length(q.xz) - 0.5), kind: LEAF });
    let wood = opSmoothUnion(
      sdCapsule(q, d.vec3f(0, -0.2, 0), d.vec3f(0.12, 1.7, 0), 0.17),
      sdCapsule(q, d.vec3f(0.12, 1.7, 0), d.vec3f(-0.25, 3.3, 0), 0.13),
      0.12,
    );
    wood = opSmoothUnion(
      wood,
      sdCapsule(q, d.vec3f(0, 2.75, 0.05), d.vec3f(-1.75, 3.25, 0.36), 0.075),
      0.12,
    );
    wood = opSmoothUnion(
      wood,
      sdCapsule(q, d.vec3f(0.08, 1.9, 0), d.vec3f(1.05, 3.1, 0.1), 0.08),
      0.1,
    );
    let hit = Hit({ distance: wood, kind: BARK });
    let crown = sdSphere(q - d.vec3f(-0.25, 4.1, 0), 1.02);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(1.0, 3.6, 0.1), 0.78), 0.2);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(-1.25, 3.85, 0.15), 0.72), 0.2);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(0.5, 4.55, -0.2), 0.8), 0.2);
    if (crown < 0.4) {
      const breeze = std.sin(world.$.time * 0.8) * 0.05;
      const tuft = std.sin(q * 5.3 + d.vec3f(breeze * 4, 1, 2)) + std.sin(q.yzx * 3.1) * 0.6;
      const twig = std.sin(q * 14.7 + tuft * 1.3);
      const leaves = tuft.x * tuft.y * tuft.z * 0.09 + twig.x * twig.y * twig.z * 0.07;
      crown = (crown + leaves) * 0.62;
    }
    hit = closer(hit, crown, LEAF);
    // The swing's ropes and seat
    const angle = world.$.swing;
    const seat = HOOK + d.vec3f(std.sin(angle), -std.cos(angle), 0) * SWING.rope;
    const apart = d.vec3f(APART[0], 0, APART[1]);
    const ropes = std.min(
      sdCapsule(p, HOOK + apart, seat + apart, 0.016),
      sdCapsule(p, HOOK - apart, seat - apart, 0.016),
    );
    hit = closer(hit, ropes, DARK);
    hit = closer(hit, sdCapsule(p, seat + apart * 1.5, seat - apart * 1.5, 0.06), ROOF);
    return hit;
  };

  const things = (p: d.v3f) => {
    'use gpu';
    let hit = house(p);
    const wood = tree(p);
    hit = closer(hit, wood.distance, wood.kind);
    if (world.$.inside < 0.5) {
      const who = person(p);
      hit = closer(hit, who.distance, who.kind);
    }
    return hit;
  };

  const ground = (p: d.v3f) => {
    'use gpu';
    return (p.y - hillAt(p.x, p.z)) * 0.85;
  };

  const sceneAt = (p: d.v3f) => {
    'use gpu';
    return closer(things(p), ground(p), GRASS);
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.004;
    return std.normalize(
      e.xyy * sceneAt(p + e.xyy).distance +
        e.yyx * sceneAt(p + e.yyx).distance +
        e.yxy * sceneAt(p + e.yxy).distance +
        e.xxx * sceneAt(p + e.xxx).distance,
    );
  };

  const sunShadow = (p: d.v3f, sun: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.05);
    for (let i = d.u32(0); i < 30; i++) {
      const near = things(p + sun * t).distance;
      light = std.min(light, 0.5 + (11 * near) / t);
      t += std.clamp(near, 0.05, 0.7);
      if (light < 0.02 || t > 11) {
        break;
      }
    }
    return std.smoothstep(0, 1, light);
  };

  /** Sky light on a matte surface facing `normal`: the sky it leans to, and the sky overhead. */
  const skyLight = (normal: d.v3f) => {
    'use gpu';
    const lean = std.normalize(d.vec3f(normal.x, std.max(normal.y, 0) + 0.32, normal.z));
    return (
      (atmosphere.skyRadiance(lean) * 0.55 + overhead.$ * 0.45) * (0.62 + 0.38 * normal.y) +
      AIRGLOW * 4
    );
  };

  const fbm = (p: d.v2f) => {
    'use gpu';
    return (
      perlin2d.sample(p) +
      perlin2d.sample(p * 2.03 + 7.1) * 0.5 +
      perlin2d.sample(p * 4.1 + 3.3) * 0.25 +
      perlin2d.sample(p * 8.3) * 0.12
    );
  };

  /** Four ranges of hills behind the lake, 1.4 to 38 km away, over what is behind them. */
  const ranges = (behind: d.v3f, look: d.v3f, azimuth: number, sun: d.v3f) => {
    'use gpu';
    let color = d.vec3f(behind);
    const tangent = look.y / std.max(std.length(look.xz), 1e-3);
    if (tangent > 0.36) return color;
    const edge = 0.0016;
    for (let i = d.u32(0); i < 4; i++) {
      const k = d.f32(i);
      const at = azimuth * (1.6 + 1.5 * k) + k * 13.7 + 2.3;
      // The west stays open for the sunset
      const open = std.smoothstep(-1.25, 0.5, azimuth + k * 0.12);
      const tall = std.mix(0.03, PEAKS.$[i], open);
      const crag = 1 - 2 * std.abs(perlin2d.sample(d.vec2f(at * 1.7, k * 3.1 + 0.5)));
      const height = tall * (0.5 + 0.35 * crag + 0.55 * fbm(d.vec2f(at, k * 5.3)));
      const cover = std.smoothstep(-edge, edge, height - tangent);
      if (cover > 0) {
        const distance = 38000 * std.pow(0.33, k);
        const relief = d.vec2f(at * 11 + tangent * 22, tangent * (26 + 26 * k) - at * 5);
        const facing = fbm(relief);
        const level = d.vec3f(look.x, 0, look.z);
        const side = d.vec3f(-look.z, 0, look.x);
        const normal = std.normalize(-level * 0.55 + side * (facing * 1.7) + d.vec3f(0, 0.75, 0));
        const albedo = std.mix(
          d.vec3f(0.05, 0.075, 0.03),
          d.vec3f(0.11, 0.095, 0.06),
          std.saturate(facing + 0.5),
        );
        // Peaks keep the sun after the lake has lost it
        const up = atmosphere.sunTransmittanceAt(
          200 + std.saturate(tangent / 0.3) * std.min(distance * 0.1, 3300),
        );
        const snow =
          std.smoothstep(0.075, 0.13, tangent + facing * 0.035) * std.smoothstep(1.5, 0.5, k);
        const face = std.mix(albedo, d.vec3f(0.8, 0.82, 0.88), snow);
        const lit =
          face *
          (up * std.max(std.dot(normal, sun) * 0.8 + 0.2, 0) * 0.32 + skyLight(normal) * 0.9);
        color = std.mix(
          color,
          atmosphere.aerialPerspective(lit, std.normalize(level), distance),
          cover,
        );
      }
    }
    return color;
  };

  /** What lies beyond the hill: sky, sun, stars, ranges, and the lake that mirrors them. */
  const beyond = (ray: d.v3f, azimuth: number, sun: d.v3f, light: d.v3f, stars: d.v3f) => {
    'use gpu';
    let look = d.vec3f(ray);
    const lake = ray.y < 0;
    let distance = d.f32(0);
    if (lake) {
      distance = DROP / std.max(-ray.y, 1e-3);
      const at = ray.xz * distance;
      const t = world.$.time;
      const calm = 0.05 / (1 + distance * 0.0012);
      const wave =
        d.vec2f(
          perlin2d.sample(at * d.vec2f(0.035, 0.1) + d.vec2f(t * 0.22, 0)) +
            perlin2d.sample(at * d.vec2f(0.09, 0.27) - t * 0.35) * 0.6,
          perlin2d.sample(at * d.vec2f(0.03, 0.12) + d.vec2f(9, t * 0.27)) +
            perlin2d.sample(at * d.vec2f(0.11, 0.24) + t * 0.31) * 0.6,
        ) * calm;
      look = std.normalize(
        d.vec3f(ray.x + wave.x * 0.6, -ray.y + std.abs(wave.y) * 1.6 + 0.004, ray.z),
      );
    }
    const turned = std.select(azimuth, std.atan2(look.x, -look.z), lake);
    const apart = std.acos(std.clamp(std.dot(look, sun), -1, 1));
    let color =
      atmosphere.skyRadiance(look) + AIRGLOW * (1 + 2 * std.exp(-std.max(look.y, 0) * 6)) + stars;
    // Thin high cloud, which the sun still reaches after it has set below
    const high = look.xz / (std.max(look.y, 0) + 0.09);
    const drift = d.vec2f(world.$.time * 0.012, 0);
    const streaks =
      fbm(high * d.vec2f(0.5, 0.8) + drift + 3) * 0.75 +
      fbm(high * d.vec2f(1.9, 3.1) - drift + 11) * 0.3;
    const cloud = std.smoothstep(0.02, 0.85, streaks) * std.smoothstep(0.03, 0.2, look.y) * 0.8;
    const lift =
      atmosphere.sunTransmittanceAt(9000) * (0.05 + 0.16 * std.exp(-apart * 2.2)) +
      skyLight(d.vec3f(0, 1, 0)) * 0.3;
    color = std.mix(color, lift, cloud);
    // Refraction flattens a sun near the horizon
    const low = std.smoothstep(0.12, 0, sun.y);
    const offset = d.vec2f(
      turned - std.atan2(sun.x, -sun.z),
      (look.y / std.length(look.xz) - sun.y / std.length(sun.xz)) * (1 + 0.22 * low),
    );
    const radius = std.length(offset) / SUN_RADIUS;
    const disc = std.smoothstep(1.02, 0.96, radius);
    const limb = 0.55 + 0.45 * std.sqrt(std.max(1 - radius * radius, 0));
    const deep = std.mix(
      d.vec3f(1),
      d.vec3f(1, 0.62, 0.4),
      low * std.saturate(0.5 - (offset.y / SUN_RADIUS) * 0.5),
    );
    color += light * deep * (disc * limb * SUN_LIGHT * (1 - 0.45 * low));
    // The sun's aureole in the haze, wider than the tables can hold
    color +=
      light * (0.5 * std.exp(-apart * 11) + 0.1 * std.exp(-apart * 3.5)) * (0.1 + 0.16 * low);
    color = ranges(color, look, turned, sun);
    if (lake) {
      const grazing = std.pow(1 - std.saturate(-ray.y * 1.0), 5);
      const water = skyLight(d.vec3f(0, 1, 0)) * d.vec3f(0.02, 0.055, 0.07);
      color = std.mix(water, color, 0.12 + 0.88 * grazing);
      color = atmosphere.aerialPerspective(color, ray, distance);
    }
    return color;
  };

  /** What the big window shows: a warm room, and somebody at the glass. */
  const windowAt = (pane: d.v2f) => {
    'use gpu';
    const t = world.$.time;
    let color = d.vec3f(1.05, 1.0, 0.95) * (1.25 - 0.45 * std.length(pane - d.vec2f(0.35, 0.5)));
    // A lamp's shade, and a shelf
    const shade = std.max(
      std.abs(pane.x - 0.62) - 0.2 + pane.y * 0.12,
      std.abs(pane.y - 0.52) - 0.17,
    );
    color += d.vec3f(1.3) * std.smoothstep(0.02, -0.02, shade);
    const at = d.vec2f(-0.22 + world.$.peek * 0.42, -0.12 + 0.02 * std.sin(t * 2.1));
    const tilt = (pane - at) * 0.86;
    const q = d.vec2f(tilt.x - tilt.y * world.$.peek * 0.35, tilt.y);
    const head = std.length(q - d.vec2f(0, 0.2)) - 0.23;
    const hat = std.length(q - d.vec2f(0.02, 0.5)) - 0.09;
    const body = std.length((q - d.vec2f(0, -0.72)) * d.vec2f(1, 0.72)) - 0.42;
    const hands = std.min(
      std.length(pane - at - d.vec2f(-0.42, -0.1)) - 0.085,
      std.length(pane - at - d.vec2f(0.44, -0.04)) - 0.085,
    );
    const arms = std.min(
      std.abs(std.dot(q - d.vec2f(-0.3, -0.3), d.vec2f(0.86, 0.5))) +
        std.max(std.length(q - d.vec2f(-0.34, -0.26)) - 0.2, 0),
      std.abs(std.dot(q - d.vec2f(0.3, -0.3), d.vec2f(-0.86, 0.5))) +
        std.max(std.length(q - d.vec2f(0.34, -0.26)) - 0.2, 0),
    );
    const who = std.min(std.min(std.min(head, hat), std.min(body, hands)), arms - 0.05);
    const shown = std.smoothstep(0.015, -0.015, who) * world.$.inside;
    color = std.mix(color, d.vec3f(0.05, 0.028, 0.02), shown);
    const bars = std.min(std.abs(pane.x), std.abs(pane.y - 0.1));
    color *= std.smoothstep(0.025, 0.045, bars);
    return color;
  };

  const near = (ray: d.v3f, t: number, kind: number, sun: d.v3f, light: d.v3f) => {
    'use gpu';
    const p = EYE + ray * t;
    let normal = normalAt(p);
    let albedo = d.vec3f(0.03);
    let shine = d.f32(0);
    let glow = d.vec3f();
    let through = d.f32(0);
    const lamp = LAMP * world.$.lamp;
    if (kind === GRASS) {
      const blades = perlin2d.sample(p.xz * d.vec2f(16, 5));
      const patches = perlin2d.sample(p.xz * 0.9);
      albedo = std.mix(
        d.vec3f(0.06, 0.115, 0.018),
        d.vec3f(0.17, 0.17, 0.035),
        std.saturate(patches * 0.7 + blades * 0.55 + 0.42),
      );
      const bloom = std.smoothstep(0.62, 0.7, perlin2d.sample(p.xz * 6.3 + 20));
      albedo = std.mix(albedo, d.vec3f(0.75, 0.6, 0.42), bloom);
      // The path to the door
      const path = std.abs(p.x - 3.35 + std.sin(p.z * 0.9) * 0.35) - 0.3 + patches * 0.12;
      const walked = std.smoothstep(0.12, -0.05, path) * std.smoothstep(-7.3, -6.9, p.z);
      albedo = std.mix(albedo, d.vec3f(0.3, 0.21, 0.13), walked);
      normal = std.normalize(normal + d.vec3f(blades * 0.45, 0, patches * 0.3));
      through = 0.35;
      // The window's light on the grass
      const pool = p - d.vec3f(HOUSE_AT.x - 0.75, HOUSE_AT.y + 0.7, HOUSE_AT.z + 1.2);
      const spread = std.max(
        std.dot(std.normalize(pool), std.normalize(d.vec3f(-0.15, -0.45, 1))),
        0,
      );
      glow =
        lamp *
        std.mix(albedo, d.vec3f(0.16, 0.13, 0.09), 0.7) *
        ((std.pow(spread, 3) * 4.5) / (0.5 + std.dot(pool, pool)));
    } else if (kind === WALL) {
      const q = homeward(p);
      const boards = std.smoothstep(0.02, 0.05, std.abs(std.fract(q.y * 4.2) - 0.5));
      albedo = d.vec3f(0.74, 0.68, 0.58) * (0.8 + 0.2 * boards);
      if (q.z > HALF.z - 0.03) {
        const pane = (q.xy - WINDOW) / PANE;
        if (std.max(std.abs(pane.x), std.abs(pane.y)) < 1) {
          albedo = d.vec3f(0.02);
          shine = 1;
          glow = lamp * windowAt(pane);
        }
        const door = std.abs(q.xy - DOORWAY) - DOOR_HALF;
        if (std.max(door.x, door.y) < 0) {
          albedo = d.vec3f(0.09, 0.2, 0.22);
          const small = std.length(q.xy - DOORWAY - d.vec2f(0, 0.32)) - 0.13;
          glow = lamp * (0.8 * std.smoothstep(0.02, -0.02, small));
        }
        const attic = std.length(q.xy - d.vec2f(0, 2.2)) - 0.2;
        if (attic < 0) {
          albedo = d.vec3f(0.02);
          shine = 1;
        }
      }
    } else if (kind === ROOF) {
      const q = homeward(p);
      albedo =
        d.vec3f(0.42, 0.11, 0.06) * (0.75 + 0.25 * std.smoothstep(0.1, 0.3, std.fract(q.x * 5)));
    } else if (kind === BARK) {
      albedo = d.vec3f(0.12, 0.075, 0.05);
    } else if (kind === LEAF) {
      const tint = perlin2d.sample(p.xy * 2.7 + p.z) * 0.5 + 0.5;
      const speck = std.sin(p * 31 + std.sin(p.yzx * 17) * 2);
      const leaf = speck.x * speck.y * speck.z;
      albedo = std.mix(
        d.vec3f(0.06, 0.115, 0.018),
        d.vec3f(0.25, 0.21, 0.035),
        std.saturate(tint + leaf * 0.5),
      );
      normal = std.normalize(normal + d.vec3f(leaf, -leaf * 0.5, leaf * 0.6) * 0.9);
      through = 0.8;
    } else if (kind === JUMPER) {
      albedo = d.vec3f(0.72, 0.075, 0.045);
    } else if (kind === SKIN) {
      albedo = d.vec3f(0.6, 0.36, 0.24);
    }

    // Eyes lose colour in the dark, and blue last
    const dark = std.smoothstep(6, 12, std.log2(world.$.exposure)) * 0.75;
    albedo = std.mix(
      albedo,
      d.vec3f(0.7, 0.95, 1.35) * std.dot(albedo, d.vec3f(0.25, 0.6, 0.15)),
      dark,
    );
    const facing = std.dot(normal, sun);
    const shadow = sunShadow(p + normal * LIFT, sun);
    // Leaves and grass let the light through from behind
    const back = through * std.pow(std.saturate(std.dot(ray, sun)), 4) * 0.6;
    const direct = light * shadow * (std.max(facing, 0) * 0.42 + back);
    const ambient = skyLight(normal) * 1.5;
    const occluded = 0.45 + 0.55 * std.saturate(things(p + normal * 0.35).distance / 0.35);
    let color = albedo * (direct + ambient * occluded) + glow;
    const mirrored = std.reflect(ray, normal);
    const edge = std.pow(1 - std.saturate(-std.dot(ray, normal)), 4);
    const rim = std.select(edge * 0.05, 0.12 + edge * 0.6, shine > 0.5);
    color +=
      atmosphere.skyRadiance(
        std.normalize(d.vec3f(mirrored.x, std.abs(mirrored.y) + 0.05, mirrored.z)),
      ) * rim;
    return color;
  };

  /** Where the panorama shows a point. */
  const shownAt = (p: d.v3f) => {
    'use gpu';
    const q = p - EYE;
    return d.vec2f(std.atan2(q.x, -q.z), q.y / std.max(std.length(q.xz), 1e-3));
  };

  /** What flies in front of the sky: the kite on its line, and the flock that spells the warning. */
  const flown = (color: d.v3f, view: d.v2f, light: d.v3f) => {
    'use gpu';
    let result = d.vec3f(color);
    const now = world.$.time;
    const up = world.$.kite;
    const sky = skyLight(d.vec3f(0, 0.4, 1));
    if (up > 0.02) {
      const hand = shownAt(joints.$[3].xyz);
      const sway = d.vec2f(std.sin(now * 0.9) * 0.05, std.sin(now * 1.7) * 0.03);
      const at = std.mix(hand, d.vec2f(-0.62, 0.56) + sway, up);
      const sag = std.mix(hand, at, 0.5) + d.vec2f(0.03, -0.07 * up);
      const line = sdBezier(view, hand, sag, at);
      result = std.mix(result, sky * 0.25, std.smoothstep(0.0028, 0.001, line) * 0.8);
      const q = view - at;
      const turn = 0.45 + sway.x * 4;
      const local = d.vec2f(
        q.x * std.cos(turn) + q.y * std.sin(turn),
        q.y * std.cos(turn) - q.x * std.sin(turn),
      );
      const cloth = std.abs(local.x) / 0.05 + std.max(local.y / 0.055, -local.y / 0.095) - 1;
      const tail = std.abs(local.x - std.sin(local.y * 45 + now * 6) * 0.014) - 0.004;
      const ribbon = std.max(tail, std.max(local.y + 0.08, -local.y - 0.24));
      result = std.mix(
        result,
        d.vec3f(0.9, 0.8, 0.6) * (sky + light * 0.25),
        std.smoothstep(0.0015, -0.0015, ribbon),
      );
      const halves = std.select(
        d.vec3f(0.85, 0.1, 0.05),
        d.vec3f(0.95, 0.62, 0.12),
        local.x * local.y > 0,
      );
      result = std.mix(
        result,
        halves * (sky * 1.4 + light * 0.35),
        std.smoothstep(0.03, -0.03, cloth),
      );
    }
    const flock = world.$.birds;
    if (flock.z > 0 && std.abs(view.y - 0.57) < 0.3) {
      let wings = d.f32(1);
      const drawn = flock.y;
      const middle = d.vec2f(flock.x, 0.57);
      for (let i = d.u32(0); i < FLOCK.length; i++) {
        const k = d.f32(i);
        const loose = d.vec2f(
          std.sin(k * 12.9 + now * 0.5) * 0.42,
          std.cos(k * 7.7 - now * 0.7) * 0.17,
        );
        const place =
          FLOCK_AT.$[i] + d.vec2f(std.sin(now * 2 + k), std.cos(now * 1.7 + k * 2)) * 0.004;
        const q = view - middle - std.mix(loose, place, drawn);
        const flap = std.sin(now * 13 + k * 2.4) * 0.4 + 0.2;
        const span = std.abs(q.x);
        const bird = std.max(
          std.abs(q.y - span * flap) - 0.0078 * (1 - span / 0.028),
          span - 0.027,
        );
        wings = std.min(wings, bird);
      }
      result = std.mix(result, sky * 0.05, std.smoothstep(0.0012, -0.0012, wings));
    }
    return result;
  };

  /** Curtains drawn from both sides, thin enough for the day to glow through. */
  const curtains = (color: d.v3f, uv: d.v2f, ray: d.v3f) => {
    'use gpu';
    const drawn = world.$.curtain;
    if (drawn < 0.002) return d.vec3f(color);
    const side = std.min(uv.x, 1 - uv.x) * 2;
    const hem = drawn * 1.03 + std.sin(uv.y * 5 + world.$.time) * 0.012 * (1 - drawn);
    // Drawn cloth hangs flatter than cloth gathered at the side
    const across = side / std.max(drawn, 0.12);
    const fold = across * 46 + std.sin(uv.y * 3 + across * 9) * 0.5;
    const pleat = std.sin(fold) * (1.1 - 0.35 * drawn);
    const outside = atmosphere.skyRadiance(
      std.normalize(d.vec3f(ray.x, std.max(ray.y, 0.12), ray.z)),
    );
    const sun = atmosphere.sunDirection();
    const hot = std.exp(-std.acos(std.clamp(std.dot(ray, sun), -1, 1)) * 5) * 0.5;
    const cloth = d.vec3f(0.96, 0.66, 0.1);
    const lit = outside + atmosphere.sunTransmittanceAt(60) * hot + LAMP * (0.09 * world.$.lamp);
    const glow = cloth * lit * (0.38 + 0.3 * pleat) * (0.75 + 0.25 * std.smoothstep(1, 0.8, uv.y));
    return std.mix(color, glow, std.smoothstep(hem + 0.004, hem - 0.004, side));
  };

  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    const azimuth = (uv.x - 0.5) * SPAN;
    const ray = std.normalize(
      d.vec3f(std.sin(azimuth), std.mix(TOP, BOTTOM, uv.y), -std.cos(azimuth)),
    );
    overhead.$ = atmosphere.skyRadiance(d.vec3f(0, 1, 0));
    const star = starAt(ray);
    const sun = atmosphere.sunDirection();
    const light = atmosphere.sunTransmittanceAt(60);
    const exposure = world.$.exposure;
    const twinkle = 0.75 + 0.25 * std.sin(world.$.time * (2 + star.seed.z * 5) + star.seed.y * 40);
    const stars =
      std.mix(d.vec3f(1, 0.75, 0.55), d.vec3f(0.65, 0.8, 1), star.seed.y) *
      (std.pow(star.seed.x, 5) * star.disc * twinkle * std.smoothstep(0, 0.3, ray.y) * 1.6e-4);

    let t = d.f32(1.8);
    let kind = d.f32(-1);
    // Only the near hill and what stands on it reach this high
    if (ray.y < 0.66) {
      for (let i = d.u32(0); i < STEPS; i++) {
        const hit = sceneAt(EYE + ray * t);
        if (hit.distance < 0.0012 * t) {
          kind = hit.kind;
          break;
        }
        t += hit.distance;
        if (t > FAR) {
          break;
        }
      }
    }
    const view = d.vec2f(azimuth, std.mix(TOP, BOTTOM, uv.y));
    let color = d.vec3f();
    if (kind >= 0) {
      color = near(ray, t, kind, sun, light);
    } else {
      color = flown(beyond(ray, azimuth, sun, light, stars), view, light);
    }
    color = curtains(color, uv, ray);
    return d.vec4f(std.min(color * exposure, d.vec3f(60)), 1);
  });

  const pipeline = root
    .pipe(noise)
    .createRenderPipeline({ vertex: common.fullScreenTriangle, fragment, targets: { format } });

  return {
    world,
    joints,
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(3);
    },
  };
}
