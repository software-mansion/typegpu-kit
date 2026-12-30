// The window as a pane of glass with a tank behind it: how a point in the tank lands on the canvas,
// and the water's light

import { perlin2d, perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';

/** Distance from the eye to the glass, and from the glass to the tank's back, in half-heights. */
export const EYE = 2.5;
export const DEPTH = 2.6;
/** The sand's height under the middle of the glass, which stands from -1 to 1. */
export const SAND = -1.02;

const Stage = d.struct({
  /** Where the eye is in front of the glass. */
  eye: d.vec2f,
  /** The glass on the canvas: its centre and the size of a unit, in clip space. */
  centre: d.vec2f,
  scale: d.vec2f,
  /** Half the glass's width over half its height. */
  aspect: d.f32,
  /** Canvas pixels to a unit. */
  pixels: d.f32,
  time: d.f32,
  /** 0 while the window is a plain terminal, 1 once it is full of water. */
  wake: d.f32,
  /** The last tap on the glass: where, and the seconds since. */
  tap: d.vec3f,
  /** Deep, middle and lit water, and the light that falls through it, linear. */
  deep: d.vec3f,
  middle: d.vec3f,
  shallow: d.vec3f,
  beam: d.vec3f,
});

export type Stage = ReturnType<typeof createStage>;

export function createStage(root: TgpuRoot) {
  const uniform = root.createUniform(Stage);

  /** Clip-space position of a point in the tank, which a ring from a tap pushes aside. */
  const project = (point: d.v3f) => {
    'use gpu';
    const stage = uniform.$;
    const away = (EYE + point.z) / EYE;
    let glass = stage.eye + (point.xy - stage.eye) / away;
    const from = glass - stage.tap.xy;
    const far = std.length(from) + 1e-3;
    const ring = (far - stage.tap.z * 1.9) * 9;
    const push = std.exp(-ring * ring - stage.tap.z * 2.2) * 0.075;
    glass += (from / far) * push;
    return d.vec4f((stage.centre + glass * stage.scale) * away, 0.5 * away, away);
  };

  /** How much light falls down through the water at a point, 0 to about 1, in slanted shafts. */
  const shafts = (point: d.v3f) => {
    'use gpu';
    const stage = uniform.$;
    const across = point.x - point.y * 0.42 + point.z * 0.35;
    const wide = perlin2d.sample(d.vec2f(across * 1.25 + 3.7, stage.time * 0.09));
    const fine = perlin2d.sample(d.vec2f(across * 3.7 - 1.3, stage.time * 0.16 + 9));
    const beams = std.smoothstep(-0.05, 0.62, wide * 1.15 + fine * 0.42);
    return beams * std.saturate(0.62 + point.y * 0.42);
  };

  /** Light the surface gathers into moving lines on the sand and on backs. */
  const caustics = (at: d.v2f) => {
    'use gpu';
    const time = uniform.$.time * 0.32;
    const bent = at + perlin2d.sample(at * 0.9 + time * 0.4) * 0.35;
    const a = std.saturate(1 - std.abs(perlin3d.sample(d.vec3f(bent * 1.5, time))) * 4.2);
    const b = std.saturate(
      1 - std.abs(perlin3d.sample(d.vec3f(bent.yx * 2.3 + 5, time * 1.3))) * 4,
    );
    return std.saturate(a * a * a + b * b * b * 0.6 + a * b * 0.5);
  };

  /** The colour of the water at a height. */
  const water = (height: number) => {
    'use gpu';
    const stage = uniform.$;
    const up = std.saturate(height * 0.5 + 0.5);
    const low = std.mix(stage.deep, stage.middle, std.smoothstep(0, 0.62, up));
    return std.mix(low, stage.shallow, std.smoothstep(0.42, 1.08, up));
  };

  return { uniform, project, shafts, caustics, water };
}

/** The water's colours, in display values from 0 to 255: deep, middle, lit and the light. */
export const WATERS = {
  dusk: ['#0d1238', '#1b3f78', '#3fb3b5', '#ffe3b0'],
  lagoon: ['#04161f', '#0a4a5a', '#38b0a0', '#fff2c4'],
  midnight: ['#080714', '#20194a', '#51439a', '#cfd6ff'],
} as const;
export type Water = keyof typeof WATERS;
