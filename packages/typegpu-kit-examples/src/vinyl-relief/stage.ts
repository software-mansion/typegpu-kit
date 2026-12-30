// What the systems share: the inks, the record's measures, and the frame's uniform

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
const TURN = Math.PI * 2;

/** Radius of the road `turns` into the side. */
export const roadAt = (turns: number) => OUTER - PITCH * (turns + 0.5);

/** From the upper left, low enough for the ranges to shade each other. */
const length = Math.hypot(0.62, 0.5, 0.42);
export const LIGHT = d.vec3f(-0.62 / length, 0.5 / length, -0.42 / length);

export const Stage = d.struct({
  /** Turns into the side under the needle, wrapped to one. */
  spun: d.f32,
  /** World height of the loudest mountain. */
  relief: d.f32,
  /** How far the camera has dropped from the record to the country, 0 to 1. */
  country: d.f32,
  /** Pixels between dots. */
  spacing: d.f32,
  /** Seconds, for what moves by itself. */
  time: d.f32,
  /** Turns into the side under the needle. */
  played: d.f32,
  /** World place of the needle's tip. */
  needle: d.vec3f,
  /** Turns a second, 1 at speed 1, negative backwards. */
  pace: d.f32,
  /** How hard the last kick still shakes, 0 to 1. */
  kick: d.f32,
});

export type StageBuffer = ReturnType<typeof createStage>;

export function createStage(root: TgpuRoot) {
  const now = root.createUniform(Stage);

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

  /**
   * Dots over a surface at a pixel, as many as `tone` asks for, `size` times as far apart as the
   * scene's. `dx` and `dy` are the derivatives of `uv`, taken before any branch.
   */
  const dots = tgpu.fn(
    [d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32],
    d.f32,
  )((uv, dx, dy, tone, size) => {
    'use gpu';
    return dotsAt(uv, dx, dy, tone, now.$.spacing * size);
  });

  return { now, angleOf, welded, dots, write: now.write.bind(now) };
}
