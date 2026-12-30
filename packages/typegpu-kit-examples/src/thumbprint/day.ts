// The day that passes while the finger holds: where the sun stands, what the sky sends down, and
// the lighthouse beam that lights the lamps as it comes round

import { d, std, type TgpuRoot } from 'typegpu';
import { lerp } from './flight.ts';
import { CORE } from './grid.ts';

export const Day = d.struct({
  sun: d.vec3f,
  /** Seconds, for what drifts and ripples. */
  time: d.f32,
  sunColor: d.vec3f,
  /** From 0 by day to 1 at night. */
  night: d.f32,
  zenith: d.vec3f,
  /** The angle the beam has come round to since it was lit, in radians. */
  swept: d.f32,
  horizon: d.vec3f,
  /** The beam's strength. */
  beam: d.f32,
  /** The finger's point on the glass. */
  touch: d.vec2f,
  /** How far from the finger the land has risen, and how high it stands. */
  front: d.f32,
  relief: d.f32,
  /** The glow of the glyph, and of the ring that spreads from a press. */
  glyph: d.f32,
  pulse: d.f32,
  /** How far from the core the unlock has turned the land back into the glyph, and how bright. */
  wave: d.f32,
  surge: d.f32,
  /** How far the glyph's valleys glow without water in them. */
  filled: d.f32,
  /** How far the padlock in the glyph's core has opened. */
  opened: d.f32,
  /** The shadow of an aeroplane: its place and heading, of no length when there is none. */
  plane: d.vec4f,
  /** The fingertip that digs: its place, and its glow in z. */
  finger: d.vec3f,
  /** How far the dam has cracked. */
  cracked: d.f32,
  /** How tall the hills stand, 1 as they were cut. */
  hills: d.f32,
});

/** The hours the light passes through. Angles in degrees. */
const HOURS = [
  {
    at: 0,
    sun: [1.5, 0.66, 0.36],
    zenith: [0.2, 0.3, 0.5],
    horizon: [0.95, 0.62, 0.45],
    up: 14,
    turn: 118,
  },
  {
    at: 0.45,
    sun: [2.45, 2.02, 1.42],
    zenith: [0.2, 0.38, 0.66],
    horizon: [0.72, 0.8, 0.86],
    up: 38,
    turn: 150,
  },
  {
    at: 1,
    sun: [2, 1.22, 0.62],
    zenith: [0.2, 0.32, 0.56],
    horizon: [0.8, 0.68, 0.55],
    up: 27,
    turn: 205,
  },
  {
    at: 1.5,
    sun: [1.7, 0.55, 0.22],
    zenith: [0.15, 0.13, 0.2],
    horizon: [0.95, 0.44, 0.26],
    up: 9,
    turn: 236,
  },
  {
    at: 2,
    sun: [0.09, 0.14, 0.26],
    zenith: [0.015, 0.032, 0.085],
    horizon: [0.04, 0.07, 0.16],
    up: 32,
    turn: 250,
  },
] as const;

/** The light at `hour`, from 0 at sunrise to 2 at night. */
export function lightAt(hour: number) {
  let i = 0;
  while (i < HOURS.length - 2 && hour > HOURS[i + 1]!.at) i++;
  const [a, b] = [HOURS[i]!, HOURS[i + 1]!];
  const t = Math.min(1, Math.max(0, (hour - a.at) / (b.at - a.at)));
  const s = t * t * (3 - 2 * t);
  const color = (from: readonly number[], to: readonly number[]) =>
    d.vec3f(lerp(from[0]!, to[0]!, s), lerp(from[1]!, to[1]!, s), lerp(from[2]!, to[2]!, s));
  const up = (lerp(a.up, b.up, s) * Math.PI) / 180;
  const turn = (lerp(a.turn, b.turn, s) * Math.PI) / 180;
  return {
    sun: d.vec3f(Math.cos(turn) * Math.cos(up), Math.sin(up), -Math.sin(turn) * Math.cos(up)),
    sunColor: color(a.sun, b.sun),
    zenith: color(a.zenith, b.zenith),
    horizon: color(a.horizon, b.horizon),
    night: Math.min(1, Math.max(0, (hour - 1.45) / 0.5)),
  };
}

export function createDay(root: TgpuRoot) {
  const uniform = root.createUniform(Day);

  /** How far the unlock's light has turned a point into the glyph. */
  const kindled = (p: d.v2f) => {
    'use gpu';
    return std.smoothstep(0, 0.6, uniform.$.wave - std.distance(p, CORE));
  };

  /** The share of the land's height that has risen at a point. */
  const risen = (p: d.v2f) => {
    'use gpu';
    const its = uniform.$;
    const rise = std.smoothstep(0, 1.6, its.front - std.distance(p, its.touch));
    return its.relief * rise * (1 - kindled(p));
  };

  /** How far the beam has turned past a point since it was lit, in radians. */
  const passed = (p: d.v2f) => {
    'use gpu';
    const to = p - CORE;
    const turn = std.atan2(to.y, to.x + 1e-4) / (Math.PI * 2);
    return uniform.$.swept - std.fract(turn + 0.72) * Math.PI * 2;
  };

  return {
    uniform,
    kindled,
    risen,
    /** The rings of light that a press and the unlock send out, `width` wide. */
    ringAt: (p: d.v2f, width: number) => {
      'use gpu';
      const its = uniform.$;
      const pressed = (std.distance(p, its.touch) - its.front * 0.8) / width;
      const unlocked = (std.distance(p, CORE) - its.wave + 0.5) / (width * 1.6);
      return std.exp(-pressed * pressed) * its.pulse + std.exp(-unlocked * unlocked) * its.surge;
    },
    /** How tall the land stands at a point, as a share of how it was cut. */
    tall: (p: d.v2f) => {
      'use gpu';
      return risen(p) * uniform.$.hills;
    },
    /** Whether the lamps at a point are lit, from 0 to 1. */
    lit: (p: d.v2f) => {
      'use gpu';
      // The lighthouse's own rock is lit from all sides
      const near = std.smoothstep(0.42, 0.3, std.distance(p, CORE));
      const its = uniform.$;
      const behind = passed(p);
      // Until it comes round again, its light fades in from where it set off
      const start = std.smoothstep(0, 0.5, its.swept - behind);
      const come =
        std.smoothstep(0, 0.45, behind) * std.max(start, std.smoothstep(6.3, 6.9, its.swept));
      return std.max(come, near * std.saturate(its.swept));
    },
    /** The beam's light at a point. */
    beamAt: (p: d.v2f) => {
      'use gpu';
      const lap = std.fract(passed(p) / (Math.PI * 2) + 0.5) - 0.5;
      const across = lap * Math.PI * 2 * 9;
      const far = std.distance(p, CORE);
      return (
        (uniform.$.beam * std.exp(-across * across) * std.smoothstep(0.3, 1, far)) /
        (0.35 + far * 0.3)
      );
    },
    /** The sky's light from a direction. */
    sky: (direction: d.v3f) => {
      'use gpu';
      const its = uniform.$;
      return std.mix(its.horizon, its.zenith, std.sqrt(std.saturate(direction.y)));
    },
  };
}
export type DayLight = ReturnType<typeof createDay>;
