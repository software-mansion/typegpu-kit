import { d } from 'typegpu';
import { NIGHT, NOON, towardsSun } from './day.ts';

/** Where the camera stands, in metres from the sitter's feet. */
const AWAY = 5.2;
const EYE = 0.92;
const TALLEST = 800;
const NARROWEST = 520;
/** The angle up to which the icon sits right on the sun. */
const EXACT = 12;
const TOP = 0.86;

export type View = ReturnType<typeof viewOf>;

/** The picture's framing for a surface, and where its controls lie, in points from the top left. */
export function viewOf(width: number, height: number) {
  const aspect = width / height;
  const tan = Math.max(0.36, 0.262 / aspect);
  const shift = aspect < 1 ? 0.06 : -0.03;
  const scale = Math.min(height / TALLEST, width / NARROWEST);
  const size = { x: width / scale, y: height / scale };
  /** Where the sun goes down, from the middle, in halves of the picture's height. */
  const across = Math.min(0.6, aspect * 0.8);
  const azimuth = Math.atan(across * tan);
  const sunAt = (angle: number) => towardsSun(angle, azimuth);
  const project = (x: number, y: number, z: number) => ({
    x: ((x / (AWAY - z) / tan / aspect) * 0.5 + 0.5) * size.x,
    y: (0.5 - ((y - EYE) / (AWAY - z) / tan + shift) * 0.5) * size.y,
  });

  const exact = (angle: number) =>
    Math.tan((angle * Math.PI) / 180) / Math.cos(azimuth) / tan + shift;
  /** Height of the icon, from -1 to 1: on the sun while it is low, and squeezed in above that. */
  const rise = (angle: number) => {
    if (angle > EXACT) {
      const low = exact(EXACT);
      return low + Math.max(TOP - low, 0.2) * ((angle - EXACT) / (NOON - EXACT)) ** 0.7;
    }
    if (angle > 0) return exact(angle);
    const down = angle / NIGHT;
    return exact(0) - 0.3 * down * (2 - down);
  };
  const rail = {
    x: (across / aspect) * 0.5 * size.x + size.x / 2,
    yOf: (angle: number) => (0.5 - rise(angle) * 0.5) * size.y,
    /** The angle whose icon is at a height in points. */
    angleAt(y: number) {
      let low = NIGHT;
      let high = NOON;
      for (let i = 0; i < 24; i++) {
        const middle = (low + high) / 2;
        if (rail.yOf(middle) > y) low = middle;
        else high = middle;
      }
      return (low + high) / 2;
    },
  };
  return {
    aspect,
    tan,
    shift,
    scale,
    size,
    eye: d.vec3f(0, EYE, AWAY),
    pixel: (2 * tan) / height,
    sunAt,
    project,
    rail,
    dial: { x: size.x / 2, y: size.y - 128, half: Math.min(200, size.x / 2 - 24), hour: 108 },
    shutter: { x: size.x / 2, y: size.y - 58, r: 32 },
    tray: { x: Math.min(100, size.x * 0.16), y: size.y - 82 },
  };
}
