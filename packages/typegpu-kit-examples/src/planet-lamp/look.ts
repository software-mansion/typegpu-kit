import { passes } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';
import { luminance, type SkyTables } from './air.ts';
import type { Globe } from './globe.ts';
import { BRASS, FUR, LEAF, TABLE, WALLS, type Room } from './room.ts';
import { GLOBE, RADIUS, WALL, type Stage } from './stage.ts';

const STEPS = 72;
/** Where the table ends. */
const EDGE = 7;
const SHADOW_STEPS = 40;
/** Shadow sharpness: a ray that passes `d` off an edge at distance `t` keeps `SHARP × d / t`. */
const SHARP = 17;
/** Colours of the lamp's light in the room, against the sky it was summed from. */
const KEY = 5.2;
const FILL = 0.75;
/** What seeps in from the night, so a dark lamp leaves a room and not a hole. */
const NIGHT = d.vec3f(0.0035, 0.005, 0.0105);

/** Ray-marches the room by the light of the globe, and looks into the globe itself. */
export function createLook(options: {
  stage: TgpuUniform<typeof Stage>;
  air: SkyTables;
  globe: Globe;
  room: Room;
}) {
  const { stage, air, globe, room } = options;

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0012;
    return std.normalize(
      e.xyy * room.field(p + e.xyy) +
        e.yyx * room.field(p + e.yyx) +
        e.yxy * room.field(p + e.yxy) +
        e.xxx * room.field(p + e.xxx),
    );
  };

  /** Share of a sun's light that reaches a point, soft with distance from what blocks it. */
  const reaching = (from: d.v3f, to: d.v3f) => {
    'use gpu';
    const way = to - from;
    const far = std.length(way);
    const ray = way / far;
    // The glass itself is clear
    const end = far - 0.75;
    let light = d.f32(1);
    let t = d.f32(0.03);
    for (let i = d.u32(0); i < SHADOW_STEPS; i++) {
      if (t > end) break;
      const near = room.casters(from + ray * t);
      if (near < 0.0015) {
        light = d.f32(0);
        break;
      }
      light = std.min(light, (SHARP * near) / t);
      t += std.clamp(near * 0.8, 0.02, 0.6);
    }
    const s = std.saturate(light);
    return s * s * (3 - 2 * s);
  };

  const occlusion = (p: d.v3f, n: d.v3f) => {
    'use gpu';
    const a = room.field(p + n * 0.09) / 0.09;
    const b = room.field(p + n * 0.32) / 0.32;
    return std.saturate(0.3 + 0.35 * std.saturate(a) + 0.35 * std.saturate(b));
  };

  /** Diffuse and glossy light of one sun at a point. */
  const lit = (
    p: d.v3f,
    n: d.v3f,
    eye: d.v3f,
    paint: d.v4f,
    sun: d.v3f,
    color: d.v3f,
    kind: number,
  ) => {
    'use gpu';
    const way = sun - p;
    const far2 = std.dot(way, way);
    const l = way / std.sqrt(far2);
    const wrap = std.select(d.f32(0), 0.35, kind === FUR || kind === LEAF);
    const facing = std.saturate((std.dot(n, l) + wrap) / (1 + wrap));
    const back = std.select(d.f32(0), std.saturate(-std.dot(n, l)) * 0.45, kind === LEAF);
    if (facing + back <= 0) return d.vec3f();
    const shade = std.mix(reaching(p + n * 0.012, sun), 0.75, stage.$.even);
    const fall = 1 / (1.05 + far2 * 0.24);
    const half = std.normalize(l + eye);
    const tight = std.exp2(10 - paint.w * 9);
    const gloss =
      std.pow(std.saturate(std.dot(n, half)), tight) * (1 - paint.w) * (tight * 0.02 + 0.05);
    // Metal tints what it mirrors, and scatters little
    const matte = std.select(d.f32(1), 0.4, kind === BRASS);
    const shine = std.select(d.vec3f(gloss), paint.xyz * gloss * 2, kind === BRASS);
    // Fur glows where light grazes it
    const rim = std.select(
      d.f32(0),
      std.pow(1 - std.saturate(std.dot(n, eye)), 3) * 0.7,
      kind === FUR,
    );
    return (
      color *
      (paint.xyz * ((facing + back) * matte + rim * std.saturate(facing + 0.3)) + shine * facing) *
      (shade * fall * KEY)
    );
  };

  const pixelOf = ({ uv }: { readonly uv: d.v2f }) => {
    'use gpu';
    const at = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2) * stage.$.lens;
    const eye = stage.$.eye;
    const ray = std.normalize(stage.$.ahead + stage.$.right * at.x + stage.$.up * at.y);
    const glass = globe.meet(eye, ray);

    // The wall and the table are met at once, and whatever stands before them is marched to
    const wall = (WALL - eye.z) / std.min(ray.z, -1e-4);
    const top = -eye.y / std.min(ray.y, -1e-4);
    const onTable = top < wall;
    const end = std.min(wall, top);
    const far = std.select(end, std.min(end, glass), glass > 0);
    let t = std.max(stage.$.near, 0);
    let solid = false;
    for (let i = d.u32(0); i < STEPS; i++) {
      const near = room.solids(eye + ray * t);
      if (near < 0.0004 * t) {
        solid = true;
        break;
      }
      t += near;
      if (t > far) break;
    }
    if (!solid) t = far;
    const lamp = air.lamp.$;
    const power = stage.$.power * lamp.exposure;
    const key = lamp.first * power;
    const key2 = lamp.second * (power * stage.$.pair);
    const mean = lamp.sky * power;

    if (glass > 0 && !solid) {
      const enter = (eye + ray * glass - globe.globeAt()) / RADIUS;
      const edge = 1 - std.saturate(-std.dot(enter, ray));
      let light = globe.inside(enter, ray) * stage.$.inner;
      // Thick glass at the rim, and the dark room mirrored in it
      const rim = std.pow(edge, 5);
      light *= 1 - rim * 0.65;
      light +=
        (mean + key * 0.25) *
        (std.smoothstep(0.55, 0.98, edge) * 0.2 * std.smoothstep(1, 0.9, edge));
      const mirror = std.reflect(ray, enter);
      const q = std.abs(mirror.xy - d.vec2f(-0.5, 0.77));
      const pane = std.max(q.x - 0.11, q.y - 0.12);
      const bars = std.min(q.x, q.y);
      const window = std.smoothstep(0.02, -0.02, pane) * std.smoothstep(0.008, 0.02, bars);
      light += d.vec3f(0.5, 0.65, 0.95) * (window * 0.05 * std.step(0, mirror.z));
      return d.vec4f(light, 1);
    }
    const p = eye + ray * t;
    // Past the table's edge the floor is lost in the dark
    if (!solid && onTable && p.z > EDGE) return d.vec4f(NIGHT, 1);
    let kind = std.select(WALLS, TABLE, onTable);
    let n = std.select(d.vec3f(0, 0, 1), d.vec3f(0, 1, 0), onTable);
    if (solid) {
      kind = room.kindAt(p);
      n = normalAt(p);
    }
    const paint = room.paint(p, kind);
    let base = d.vec3f(paint.xyz);
    let wet = d.f32(0);
    if (kind === FUR) {
      // Hairs lie back along the body, and part the light
      const q = p * d.vec3f(14, 46, 46);
      const hair = perlin3d.sample(q);
      const hair2 = perlin3d.sample(q.zxy * 0.7 + 5.3);
      n = std.normalize(n + d.vec3f(hair * 0.12, hair * 0.32, hair2 * 0.32));
      base *= 1 + hair * 0.28;
      const look = room.eyes(p);
      base = std.mix(base, look.xyz, look.w);
      wet = look.w;
    }
    const surface = d.vec4f(base, std.mix(paint.w, 0.32, wet));
    const view = ray * -1;
    let light = lit(p, n, view, surface, stage.$.first, key, kind);
    if (stage.$.pair > 0) light += lit(p, n, view, surface, stage.$.second, key2, kind);

    // The rest of the sky fills the shadows, from the globe and off the walls
    const away = GLOBE - p;
    const far2 = std.dot(away, away);
    const open = occlusion(p, n);
    const facing = std.saturate(std.dot(n, away / std.sqrt(far2)) * 0.6 + 0.4);
    const bounce = (key + key2) * 0.16 + mean * 0.5;
    light += base * (mean * ((facing * 2) / (0.8 + far2 * 0.3)) + bounce * 0.22) * (open * FILL);
    light += base * NIGHT * open * 2;
    light = std.mix(light, base * (key + key2 + mean) * 0.7, wet * 0.95);

    // Pale fur close to the lamp keeps its hairs
    if (kind === FUR) light /= 1 + luminance(light) * 0.4;

    if (kind === TABLE || kind === BRASS) {
      // The globe again, in the varnish and the metal
      const back = std.reflect(ray, n);
      const meet = globe.meet(p + n * 0.01, back);
      const fresnel = std.pow(1 - std.saturate(std.dot(n, view)), 4);
      if (kind === BRASS) {
        const shine = std.saturate(std.dot(back, away / std.sqrt(far2)) * 0.5 + 0.5);
        const streak =
          std.pow(shine, 5) * 2 + std.smoothstep(0.55, 0.9, std.sin(back.x * 5 + 1.2)) * 0.35;
        light += base * (mean + key * 0.7) * (streak * open * 0.8);
      } else if (meet > 0) {
        const enter = p + back * meet - globe.globeAt();
        const soft = std.smoothstep(0, 0.5, std.dot(enter, back) * -1);
        const seen = air.skyAt(
          std.normalize(d.vec3f(enter.x, std.max(enter.y + 0.3, 0.02) * 0.6, enter.z - 0.6)),
        );
        light += seen * (power * (0.05 + fresnel * 0.5) * soft * 0.6);
      }
    }

    // Dust in the room's own air catches the lamp
    const along = std.dot(GLOBE - eye, ray);
    const miss = std.length(eye + ray * along - GLOBE);
    const reach = std.atan2(t - along, miss) + std.atan2(along, miss);
    light += (key + key2 + mean) * ((0.005 * reach) / std.max(miss, 0.8));
    return d.vec4f(light, 1);
  };

  return passes.drawing({ ...passes.fullScreen, label: 'bedroom', pixelOf });
}
