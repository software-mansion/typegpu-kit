// What the systems share: the inks, the record's measures, and the frame's uniform

import type { text } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { dotsAt } from './dither.ts';

/** Paper and two inks, as the display shows them. */
export const PAPER = d.vec3f(0.957, 0.918, 0.835);
export const INK = d.vec3f(0.075, 0.07, 0.115);
export const RED = d.vec3f(0.925, 0.235, 0.13);

/** Radius of the first groove's outer edge and of the label, on a record of radius 1. */
export const OUTER = 0.955;
export const LABEL = 0.3;
/** Between one groove's road and the next. */
export const PITCH = 0.0625;
/** How high the loudest mountain rises at relief 1. */
export const HEIGHT = 0.085;
export const THICKNESS = 0.035;
/** World angle of the needle about the spindle, clockwise from +x as seen from above. */
export const NEEDLE = 0.2;
/** The tonearm's pivot beside the record. */
export const PIVOT = [0.96, 0.17, -0.86] as const;
const TURN = Math.PI * 2;

/** Radius of the road `turns` into the side. */
export const roadAt = (turns: number) => OUTER - PITCH * (turns + 0.5);

/** From the upper left, low enough for the ranges to shade each other. */
const length = Math.hypot(0.62, 0.5, 0.42);
export const LIGHT = d.vec3f(-0.62 / length, 0.5 / length, -0.42 / length);

/** Beats whose waves still run over the land. */
export const WAVES = 4;

const Now = d.struct({
  /** Turns into the side under the needle, wrapped to one. */
  spun: d.f32,
  /** World height of the loudest mountain, once it has risen. */
  relief: d.f32,
  /** How far the camera has dropped from the record to the country, 0 to 1. */
  country: d.f32,
  /** Pixels between dots. */
  spacing: d.f32,
  /** How hard a hand scratches the record, 0 to 1. */
  strain: d.f32,
  /** Turns into the side under the needle. */
  played: d.f32,
  /** World place of the needle's tip. */
  needle: d.vec3f,
  /** Eighths since the needle struck a note of the melody. */
  struck: d.f32,
  /** The last beats: flat place, eighths of age and strength. */
  waves: d.arrayOf(d.vec4f, WAVES),
});

/** Share of the relief that shows from above, where the record should look like one. */
const PRESSED = 0.3;
/** A beat's wave: world units an eighth it runs, its width, how fast it fades, and its height. */
const WAVE = { speed: 0.052, width: 0.019, fade: 0.5, tall: 0.013 };

/**
 * How far the land has risen `away` from the needle, when the camera has dropped by `country`: it
 * erupts as a ring that runs out from the needle, a little too high at first.
 */
export const risenAt = (away: number, country: number) => {
  'use gpu';
  const run = std.saturate((country - 0.13) / 0.82);
  // It slows down in the middle of the record, where both the vinyl and the country show
  const front = std.mix(run, 0.4 + 4.6 * (run - 0.4) ** 3, 0.4) * 2.9;
  const t = (front - away) / 0.36;
  const over = 0.2 * std.sin(Math.PI * std.saturate((t - 0.55) / 1.45));
  return std.smoothstep(0, 1, t) + over;
};

/** The share of the land's full height that shows where it has risen this far. */
export const shownAt = (risen: number) => {
  'use gpu';
  return PRESSED + (1 - PRESSED) * risen;
};

export type Stage = ReturnType<typeof createStage>;

export function createStage(root: TgpuRoot) {
  const now = root.createUniform(Now);

  /** World angle of the point `turn` along the grooves, 0 to 1 around the record. */
  const angleOf = (turn: number) => {
    'use gpu';
    return NEEDLE + (now.$.spun - turn) * TURN;
  };

  /** A point of the record in coordinates that spin with it. */
  const welded = (flat: d.v2f) => {
    'use gpu';
    const angle = now.$.spun * TURN;
    const along = d.vec2f(std.cos(angle), std.sin(angle));
    return d.vec2f(std.dot(flat, along), flat.y * along.x - flat.x * along.y);
  };

  const risen = (flat: d.v2f) => {
    'use gpu';
    return risenAt(std.distance(flat, now.$.needle.xz), now.$.country);
  };

  /** The last beats' waves at a place, which run out from the needle on the turning land. */
  const beats = (flat: d.v2f) => {
    'use gpu';
    let sum = d.f32(0);
    for (const k of tgpu.unroll(std.range(WAVES))) {
      const beat = now.$.waves[k]!;
      const front = (std.distance(flat, beat.xy) - beat.z * WAVE.speed) / WAVE.width;
      sum += beat.w * std.saturate(beat.z * 5) * std.exp(-front * front - beat.z * WAVE.fade);
    }
    return std.min(sum, 1);
  };

  /** How hard the last beat still sounds, 0 to 1. */
  const beaten = () => {
    'use gpu';
    const last = now.$.waves[0]!;
    return last.w * std.exp(-last.z * 2.2);
  };

  /** World height of land that is `height` high on the map, as it rises and as beats lift it. */
  const raised = (height: number, flat: d.v2f) => {
    'use gpu';
    const up = risen(flat);
    // The needle's own place stays, so that it never sinks into a beat
    const clear = std.smoothstep(0.012, 0.05, std.distance(flat, now.$.needle.xz));
    return height * now.$.relief * shownAt(up) + beats(flat) * WAVE.tall * up * clear;
  };

  /**
   * Dots over a surface at a pixel, as many as `tone` asks for, `size` times as far apart as the
   * scene's. `dx` and `dy` are the derivatives of `uv`, taken before any branch.
   */
  const dots = tgpu.fn(
    [d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32],
    d.f32,
  )((uv, dx, dy, tone, size) => {
    'use gpu';
    return dotsAt(uv, dx, dy, tone, now.$.spacing * size, d.vec2f());
  });

  /** Light left in the shadow of the tonearm: a thin arm, wider at its head. */
  const underArm = (point: d.v3f) => {
    'use gpu';
    const from = now.$.needle + d.vec3f(0, 0.044, 0);
    const to = d.vec3f(PIVOT[0], PIVOT[1], PIVOT[2]);
    const fall = LIGHT.xz / LIGHT.y;
    const start = from.xz - fall * (from.y - point.y);
    const end = to.xz - fall * (to.y - point.y);
    const along = end - start;
    const off = point.xz - start;
    const t = std.clamp(std.dot(off, along) / std.dot(along, along), 0, 1);
    const wide = std.mix(d.f32(0.021), d.f32(0.01), std.smoothstep(0.05, 0.07, t));
    return std.smoothstep(wide - 0.003, wide + 0.004, std.length(off - along * t));
  };

  /** Text on the desk, a little bolder than its font, gone before the desk is the horizon. */
  const printed = (fragment: d.Infer<typeof text.Fragment>) => {
    'use gpu';
    const bold = std.saturate(fragment.distance + std.min(fragment.reach * 0.32, 2.4));
    // The fourth channel has none of the specks a corner leaves in the others
    const near = std.saturate(fragment.round + 4);
    const fill = bold * near * (1 - std.smoothstep(0.02, 0.1, now.$.country));
    return d.vec4f(fragment.color.xyz * fill, fill);
  };

  return {
    now,
    printed,
    angleOf,
    underArm,
    welded,
    risen,
    beats,
    beaten,
    raised,
    dots,
    write: now.write.bind(now),
  };
}
