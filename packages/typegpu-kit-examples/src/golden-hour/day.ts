import { d } from 'typegpu';

/** Degrees of the sun's path from the western horizon at noon, and where the night is deep enough. */
export const NOON = 90;
export const NIGHT = -13;
/** The degrees between which the light is gold. */
export const GOLD = { high: 11, low: 0.6 };
const HOURS_A_DEGREE = 1 / 15;
const RADIANS = Math.PI / 180;

export type Mood = 'harsh' | 'melted' | 'gold' | 'late' | 'asleep';

/** Near the equator the sun falls straight down, 15 degrees an hour. */
export const hourOf = (angle: number) => 12 + (NOON - angle) * HOURS_A_DEGREE;
export const angleOf = (hour: number) => NOON - (hour - 12) / HOURS_A_DEGREE;

/** The time as a camera would stamp it, such as `17:32`. */
export function clockOf(angle: number) {
  const minutes = Math.round(hourOf(angle) * 60);
  return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, '0')}`;
}

/** A unit vector towards the sun, which sets behind the sitter and stands before it at noon. */
export function towardsSun(angle: number, azimuth: number) {
  const up = Math.sin(angle * RADIANS);
  const out = Math.cos(angle * RADIANS);
  const lean = Math.max(up - 0.3, 0) * 0.62;
  const x = Math.sin(azimuth) * out + lean * 0.55;
  const z = -Math.cos(azimuth) * out + lean;
  const length = Math.hypot(x, up, z);
  return d.vec3f(x / length, up / length, z / length);
}

export function moodAt(angle: number): Mood {
  if (angle > 58) return 'harsh';
  if (angle > GOLD.high) return 'melted';
  if (angle > GOLD.low) return 'gold';
  return angle > -4.5 ? 'late' : 'asleep';
}

/** What the camera thinks of a picture, when it is asked. */
export function verdictOf(angle: number, blink: boolean) {
  const mood = moodAt(angle);
  if (mood === 'gold') return blink ? 'Blinked.' : 'Perfect.';
  return {
    harsh: 'Too harsh.',
    melted: 'Melted.',
    late: 'Just missed it.',
    asleep: 'Do not disturb.',
  }[mood];
}

/** Degrees a second that the sun sinks by itself: it hurries to the gold, and lingers there. */
export function paceAt(angle: number) {
  if (angle > GOLD.high + 14) return 13;
  if (angle > GOLD.high) return 3 + (angle - GOLD.high) * 0.7;
  return angle > GOLD.low ? 1.7 : 2.6;
}
