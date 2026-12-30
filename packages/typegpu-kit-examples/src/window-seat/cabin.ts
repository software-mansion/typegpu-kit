import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { createDaylight } from './daylight.ts';
import { keepsake } from './keepsake.ts';
import {
  BIN,
  BLIND,
  createShape,
  LIP,
  PITCH,
  PLAQUE,
  SEAT,
  SIGN_WIDTH,
  STRIP,
  TAG,
  TICKER,
  WALL,
} from './shape.ts';
import type { Meter } from './views.ts';

export interface Signs {
  /** `'use gpu'`: coverage of the sign's text at 0 to 1 across the strip, over `wide` of it. */
  readonly header: (uv: d.v2f, wide: number) => number;
  /** `'use gpu'`: coverage of the seat, in x, and the price, in y, on a window's plaque. */
  readonly plaque: (index: number, uv: d.v2f, wide: number) => d.v2f;
}

export type Room = ReturnType<typeof createRoom>;

/** The cabin's surfaces: what each is made of, and the light that leaves it. */
export function createRoom(
  root: TgpuRoot,
  meter: Meter,
  signs: Signs,
  sample: (p: d.v3f) => d.v4f,
) {
  const shape = createShape(root, meter);
  const { cabin, placeOf, tagAt } = shape;
  const { views, lights } = meter;
  const { lightAt, shafts } = createDaylight(shape, meter, sample);

  const surface = (what: number, p: d.v3f, n: d.v3f, dir: d.v3f, open: number) => {
    'use gpu';
    const c = cabin.$;
    const place = placeOf(p.xy);
    const index = std.max(place.index, 0);
    const local = place.local;
    const view = views.$[index];
    const grain = sample(p * 6.1).w - 0.5;
    let base = d.vec3f(0.74, 0.7, 0.66);
    let gloss = d.f32(0.12);
    let glow = d.vec3f();
    if (what === WALL) {
      let paper = d.vec3f();
      const seam = std.abs(std.abs(local.x) - PITCH * 0.5);
      base *= 1 - 0.55 * std.smoothstep(0.0032, 0.001, seam);
      base *= 0.97 + grain * 0.1;
      if (c.drawing > 0) {
        const drawn = keepsake(
          (p.xy - d.vec2f(c.drawingX, -0.01)) / std.max(c.drawing * 1.24, 0.01),
        );
        base = std.mix(base * (1 - 0.5 * drawn.under), drawn.color.xyz, drawn.color.w);
        // A reading light finds it
        paper = drawn.color.xyz * (drawn.color.w * 0.16);
      }
      const dado = std.smoothstep(-0.52, -0.525, p.y);
      base = std.mix(base, d.vec3f(0.33, 0.19, 0.27) * (0.9 + grain * 0.5), dado);
      glow = paper * d.vec3f(1, 0.86, 0.68);
    }
    if (what === BLIND) {
      const rib = std.fract((p.y - view.edge) * 22);
      const crease = std.smoothstep(0.16, 0, std.min(rib, 1 - rib));
      base = d.vec3f(0.8, 0.74, 0.66) * (1 - 0.2 * crease);
      // Thin plastic: daylight behind it comes through warm, most where the sun stands
      const lamp = lights.$[index];
      const through = lamp.sun * (std.max(-view.sunIn.z, 0) * 0.024) + lamp.sky * 0.05;
      const spot = local - d.vec2f(view.sunIn.x * 0.25, view.sunIn.y * 0.3 - 0.03);
      const pool = 0.3 + 0.9 * std.exp(-std.dot(spot, spot) * 26);
      glow = through * d.vec3f(1, 0.62, 0.34) * (pool * (1 - 0.35 * crease));
    }
    if (what === LIP) {
      base = d.vec3f(0.85, 0.79, 0.71);
      gloss = 0.3;
    }
    if (what === SEAT) {
      const x = p.x - PITCH * std.round(p.x / PITCH) - (p.y + 0.6) * 0.15;
      const cover = std.smoothstep(-0.355, -0.35, p.y);
      const stitch = std.smoothstep(0.004, 0.0015, std.abs(p.y + 0.358));
      const cloth = d.vec3f(0.5, 0.42, 0.46);
      base = std.mix(
        cloth,
        d.vec3f(0.83, 0.23, 0.15),
        cover * std.smoothstep(0.151, 0.146, std.abs(p.z - 0.4)),
      );
      base *= 1 - stitch * 0.5;
      const channel = std.abs(std.fract((p.z - 0.4) * 8.4) - 0.5);
      base *=
        1 - 0.3 * std.smoothstep(0.46, 0.5, channel) * (1 - cover) * std.smoothstep(0, -0.02, x);
      base *= 0.94 + grain * 0.24;
      gloss = 0.1;
    }
    if (what === BIN) {
      base = d.vec3f(0.78, 0.74, 0.7);
      const joint = std.abs(p.x - PITCH * 2 * std.round(p.x / (PITCH * 2)));
      base *= 1 - 0.7 * std.smoothstep(0.005, 0.002, joint);
      const latch = sdRoundedBox2d(
        d.vec2f(std.abs(joint - PITCH), p.y - 0.795),
        d.vec2f(0.06, 0.013),
        0.012,
      );
      base = std.mix(base, d.vec3f(0.2, 0.16, 0.24), std.smoothstep(0.002, 0, latch));
      gloss = 0.3;
    }
    if (what === TICKER) {
      base = d.vec3f(0.035, 0.028, 0.045);
      gloss = 0.5;
      if (n.z > 0.5) {
        const at = d.vec2f(p.x - c.signX, STRIP.y - p.y) / c.signScale;
        const uv = at / d.vec2f(SIGN_WIDTH, STRIP.half * 2) + 0.5;
        const fade = std.smoothstep(0, 0.03, uv.x) * std.smoothstep(1, 0.97, uv.x);
        glow =
          d.vec3f(1.9, 0.86, 0.2) * (signs.header(uv, c.pixel / (c.signScale * SIGN_WIDTH)) * fade);
        glow += d.vec3f(0.03, 0.013, 0.004);
      }
    }
    if (what === TAG) {
      const tag = tagAt(p.x, place);
      const seat = std.max(tag.index, 0);
      const uv = d.vec2f(tag.local.x, PLAQUE.y - p.y) / (PLAQUE.half * 2) + 0.5;
      const ink = signs.plaque(seat, uv, c.pixel / (PLAQUE.half.x * 2));
      const sold = std.select(d.f32(0), c.blink, std.abs(c.sold - d.f32(seat)) < 0.5);
      const card = std.mix(d.vec3f(0.07, 0.03, 0.09), d.vec3f(0.75, 0.19, 0.1), sold);
      base = d.vec3f(card);
      gloss = 0.35;
      glow =
        card * 0.3 + d.vec3f(1.05, 0.96, 0.84) * (ink.x * 0.95) + d.vec3f(1.25, 0.72, 0.24) * ink.y;
    }

    const light = lightAt(p, n, open);
    let color = base * light;
    // A satin sheen that picks the windows out of the plastic
    const mirrored = std.reflect(dir, n);
    const rim = std.pow(1 - std.saturate(std.dot(n, dir * -1)), 5);
    color += light * (gloss * (0.05 + 0.4 * rim));
    if (what === LIP || what === TAG || what === BIN) {
      color +=
        d.vec3f(0.3, 0.2, 0.55) * (gloss * 0.35 * c.lamps * std.smoothstep(0.35, 0.9, mirrored.y));
    }
    return color + glow;
  };

  return {
    cabin,
    placeOf,
    trace: shape.trace,
    shafts,

    /** Light leaving the cabin's surface at `p`. */
    shade: (what: number, p: d.v3f, dir: d.v3f) => {
      'use gpu';
      const n = shape.normalAt(p);
      return surface(what, p, n, dir, shape.openAt(p, n));
    },
  };
}
