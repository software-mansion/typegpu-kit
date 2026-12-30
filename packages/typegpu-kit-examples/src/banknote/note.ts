// The note itself: paper on a desk, printed with ripples, lacework, a frame and a balance

import { cameras, passes, targets } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuUniform } from 'typegpu';
import { cover, hatch, over, stroke } from './engrave.ts';
import { ring, weave } from './guilloche.ts';
import type { Inks } from './inks.ts';
import type { Layout } from './layout.ts';
import type { Numerals } from './numerals.ts';
import { reachPaper, riseAt } from './paper.ts';
import type { Cut, PORTRAIT } from './portrait.ts';
import type { Stamp } from './stamp.ts';

const TAU = Math.PI * 2;
/** The dial starts at its lower left and winds clockwise three quarters of a turn. */
export const DIAL = { start: -0.75 * Math.PI, sweep: 1.5 * Math.PI };
/** From the paper's edge to its frame, and half the frame's width. */
const FRAME = { inset: 0.075, half: 0.028 };
/** Radius of the corner ornaments, and of the dial's grip as a share of the dial. */
const CORNER = 0.085;
const GRIP = 0.12;
/** How far along the dial from its grip the arrows point, in the same units. */
const ARROW = 0.24;
/** How much of the first ink the stamp's own hides. */
const CLEARED = 0.86;
/** How far the desk lies below the note, and the lamp over it. */
const DESK = 0.22;
const LAMP = std.normalize(d.vec3f(-0.4, 0.55, 0.9));

export const Print = d.struct({
  /** The note's axes in the world: right, up and out of the paper. */
  right: d.vec3f,
  up: d.vec3f,
  out: d.vec3f,
  /** How far the dial is wound, from 0 to 1, and the turn of its lace in radians. */
  wound: d.f32,
  spin: d.f32,
  /** How far each key is pressed, and how much the grip is in hand. */
  pressed: d.vec2f,
  held: d.f32,
  /** How much the arrows either side of the grip show. */
  hint: d.f32,
});

/** Fine threads in the paper, a few to a hand's breadth. */
const fibreAt = (q: d.v2f, pixel: number) => {
  'use gpu';
  const cell = std.floor(q * 5);
  randf.seed2(cell + 17);
  const middle = (cell + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) / 5;
  const angle = randf.sample() * TAU;
  const way = d.vec2f(std.cos(angle), std.sin(angle));
  const from = q - middle;
  const along = std.dot(from, way);
  const bend = (randf.sample() - 0.5) * 12;
  const away = std.abs(from.x * way.y - from.y * way.x + bend * along * along);
  return stroke(away / pixel, 0.55) * std.step(std.abs(along), 0.045);
};

/** Draws the desk, the note and all that is printed on it, over the whole pass. */
export function createNote(options: {
  portrait: targets.Target<typeof PORTRAIT>;
  layout: TgpuUniform<typeof Layout>;
  print: TgpuUniform<typeof Print>;
  inks: TgpuUniform<typeof Inks>;
  cut: TgpuUniform<typeof Cut>;
  numerals: Numerals;
  stamp: Stamp;
}) {
  const { portrait, layout, print, inks, cut, numerals, stamp } = options;

  /** A vector on the note, in the world's axes. */
  const toWorld = (v: d.v3f) => {
    'use gpu';
    return print.$.right * v.x + print.$.up * v.y + print.$.out * v.z;
  };

  const deskAt = (origin: d.v3f, toward: d.v3f) => {
    'use gpu';
    const from = toWorld(origin);
    const way = toWorld(toward);
    const p = from + way * ((-DESK - from.z) / way.z);
    const grain = perlin2d.sample(p.xy * 90) * 0.03 + perlin2d.sample(p.xy * 7) * 0.03;
    const fall = 1.06 - 0.16 * std.length(p.xy - d.vec2f(-0.6, 0.5));

    // Toward the lamp, back up to the note's plane
    const lifted = p - LAMP * (std.dot(p, print.$.out) / std.dot(LAMP, print.$.out));
    const q = d.vec2f(std.dot(lifted, print.$.right), std.dot(lifted, print.$.up));
    const edge = sdRoundedBox2d(q, layout.$.half, 0.02);
    const contact = std.smoothstep(-0.1, 0.16, edge);
    return inks.$.desk * (fall + grain) * std.mix(0.32, 1, contact);
  };

  const pixelOf = ({ uv }: { uv: d.v2f }) => {
    'use gpu';
    const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
    const t = reachPaper(ray.origin, ray.direction);
    const q = ray.origin.xy + ray.direction.xy * t;
    const pixel = t * cut.$.pixel;
    const edge = sdRoundedBox2d(q, layout.$.half, 0.018) / pixel;
    const onPaper = cover(-edge);
    if (onPaper <= 0) {
      return d.vec4f(deskAt(ray.origin, ray.direction), 1);
    }

    const spacing = cut.$.spacing;
    const weight = cut.$.weight;
    const fine = 0.5 * std.max(weight, 0.6);
    let first = d.f32(0);
    let second = d.f32(0);

    // Everything is printed on the paper as if it were flat, frame first
    const inner = layout.$.half - std.abs(q);
    const rim = std.min(inner.x, inner.y);
    const alongSide = std.select(q.x, q.y, inner.x < inner.y);
    const fromCorner = std.length(std.abs(q) - layout.$.half + FRAME.inset);
    const inFrame = (rim - FRAME.inset) / FRAME.half;
    first = weave(inFrame, alongSide * 42, pixel / FRAME.half, pixel * 42, 5, fine * 1.2);
    first = over(first, stroke(std.abs(rim - FRAME.inset + FRAME.half * 1.35) / pixel, 0.8));
    first = over(first, stroke(std.abs(rim - FRAME.inset - FRAME.half * 1.35) / pixel, 0.8));

    const fromDial = q - layout.$.dial;
    const size = layout.$.dialRadius;
    const r = std.length(fromDial) / size;
    const fromOval = q - layout.$.oval.xy;
    const oval = std.length(fromOval / layout.$.oval.zw);
    const ovalEdge =
      (oval * (oval - 1)) /
      std.max(std.length(fromOval / (layout.$.oval.zw * layout.$.oval.zw)), 1e-4);

    // Ripples run out from the dial and from the portrait over the open paper
    if (rim > FRAME.inset + FRAME.half * 1.35) {
      const angle = std.atan2(fromDial.y, fromDial.x);
      const near = std.length(fromDial) + std.sin(angle * 9) * 0.012 * r;
      second = hatch(near, pixel, spacing * 1.4, 0.085);
      const other = ovalEdge + std.sin(std.atan2(fromOval.y, fromOval.x) * 12) * 0.012;
      second = std.max(second, hatch(other, pixel, spacing * 1.4, 0.075));
    }

    // The dial's lace, wound as far as the balance goes and one bare thread from there
    if (r < 1.25) {
      const angle = std.atan2(fromDial.y, fromDial.x);
      const pixelR = pixel / size;
      const turned = std.fract((DIAL.start - angle) / TAU + 1) * TAU;
      const wound = print.$.wound * DIAL.sweep;
      const onDial = turned < DIAL.sweep;
      const full = std.select(
        d.f32(0),
        std.smoothstep(0, 0.7, wound - turned) * std.smoothstep(0, 0.35, turned),
        onDial,
      );
      const spin = angle + print.$.spin;
      const halo = std.smoothstep(1.13, 1.09, r);
      second *= 1 - halo;
      let lace = ring(r, spin, pixelR, 0.98, 0.1 * full, 18, 14, fine);
      lace = over(lace, ring(r, -spin, pixelR, 0.85, 0.085 * full, 24, 10, fine));
      lace = over(lace, ring(r, spin, pixelR, 0.915, 0.17 * full, 9, 6, fine * 1.7));
      second = std.max(second, lace);
      const bare = stroke(std.abs(r - 0.915) / pixelR, 0.9);
      if (onDial) {
        second = std.max(second, bare);
      }
      // A quiet band round the numerals
      const quiet = ring(r, angle - print.$.spin * 0.5, pixelR, 0.685, 0.045, 36, 6, fine * 0.8);
      second = std.max(second, quiet);

      // The grip, a lily pad
      const at = DIAL.start - wound;
      const grip = d.vec2f(std.cos(at), std.sin(at)) * 0.915;
      const away = fromDial / size - grip;
      const pad = std.length(away) - GRIP * (1 + print.$.held * 0.25);
      const turn = std.atan2(away.y, away.x) - at;
      const wedge = std.abs(turn - std.round(turn / TAU) * TAU) * std.length(away) - 0.03;
      const notch = std.max(pad, -wedge);
      // Arrows either way along the dial, on a patch of bare paper
      const side = std.abs(std.round((angle - at) / TAU) * TAU - (angle - at)) * 0.915;
      const off = std.abs(r - 0.915);
      const patch = sdRoundedBox2d(d.vec2f(side, off), d.vec2f(ARROW + 0.055, 0.075), 0.07);
      const arrow = std.max(std.abs(side + off - ARROW) * 0.71 - 0.011, off - 0.055);
      const clear = std.max(cover((0.035 - pad) / pixelR), cover(-patch / pixelR) * print.$.hint);
      const mark = std.max(cover(-notch / pixelR), cover(-arrow / pixelR) * print.$.hint);
      second = std.mix(second, mark, clear);
      const vein = stroke(
        (std.abs(std.fract((turn / TAU) * 9) - 0.5) * std.length(away) * (TAU / 9)) / pixelR,
        0.7,
      );
      second *= 1 - vein * cover((-pad - 0.02) / pixelR);
    }

    // The oval's ground, ruled straight across, darkest behind the lit side of the head
    if (ovalEdge < 0.05) {
      const glow = std.smoothstep(1.1, 0.1, std.length(fromOval - d.vec2f(-0.25, 0.3)));
      const tone = std.mix(0.62, 0.38, glow) * weight;
      const ground = hatch(q.y, pixel, spacing, tone);
      const ovalPixels = ovalEdge / pixel;
      first = std.max(ground * cover(-ovalPixels), stroke(std.abs(ovalPixels), 1.6));
      first = std.max(first, stroke(std.abs(ovalEdge - 0.022) / pixel, 0.7));
      second *= cover((ovalEdge - 0.035) / pixel);
    }

    // Corner ornaments
    if (fromCorner < CORNER * 1.15) {
      const c = std.abs(q) - layout.$.half + FRAME.inset;
      const angle = std.atan2(c.y, c.x);
      const inkIn = cover((CORNER * 1.1 - fromCorner) / pixel);
      first *= 1 - inkIn;
      second *= 1 - inkIn;
      first = std.max(
        first,
        ring(fromCorner, angle, pixel, CORNER * 0.6, CORNER * 0.38, 8, 6, fine * 1.2),
      );
      first = std.max(first, stroke(std.abs(fromCorner - CORNER) / pixel, 0.9));
    }

    // The sitter covers what is behind it
    const seen = std.textureLoad(
      portrait.$,
      d.vec2i(uv * d.vec2f(std.textureDimensions(portrait.$))),
      0,
    );
    first = std.mix(first, 0, seen.z);
    second = std.mix(second, 0, seen.z);
    first = std.max(first, seen.x);
    second = std.max(second, seen.y);

    // The balance: solid at the edge, ruled inside, with a shadow in the second ink
    const height = layout.$.numerals;
    const on = fromDial / height;
    if (std.abs(on.y) < 0.8 && std.abs(on.x) < 2.2) {
      const px = height / pixel;
      const face = numerals.balanceAt(on);
      const cast = numerals.balanceAt(on + d.vec2f(-0.045, 0.05));
      const cleared = 1 - cover((face - 0.05) * px);
      second *= 1 - cleared;
      second = std.max(second, cover(-cast * px));
      const solid = cover(-face * px);
      second *= 1 - cover((0.014 - face) * px);
      const ruled = hatch(q.y, pixel, spacing * 0.8, 0.72);
      const inside = cover((-face - 0.02) * px);
      first = std.max(first, solid * std.mix(1, ruled, inside));
    }

    // The keys, and the plate with the sitter's name
    const spend = sdRoundedBox2d(q - layout.$.spend, layout.$.key, layout.$.key.y) / pixel;
    const deposit = sdRoundedBox2d(q - layout.$.deposit, layout.$.key, layout.$.key.y) / pixel;
    const keys = std.min(spend, deposit);
    first *= 1 - cover(5 - keys);
    second *= 1 - cover(5 - keys);
    second = std.max(second, cover(-spend), stroke(std.abs(spend - 3.5), 0.6));
    first = std.max(first, cover(-deposit), stroke(std.abs(deposit - 3.5), 0.6));
    second *= 1 - print.$.pressed.x * cover(-spend - 3) * 0.35;
    first *= 1 - print.$.pressed.y * cover(-deposit - 3) * 0.35;
    const foot = d.vec2f(layout.$.oval.x, layout.$.oval.y - layout.$.oval.w);
    const plate = sdRoundedBox2d(q - foot, d.vec2f(0.4, 0.062), 0.01) / pixel;
    first = std.max(first * (1 - cover(-plate)), stroke(std.abs(plate), 1.2));
    first = std.max(first, stroke(std.abs(plate + 5), 0.5));
    second *= 1 - cover(-plate);

    const verdict = stamp.stampAt(q, pixel);
    first *= 1 - verdict.x * CLEARED;
    second = std.max(second * (1 - verdict.x), verdict.y);

    // Laid paper: faint wires, soft clouds, a few threads, and the lamp over its curl
    const wires = std.sin(q.y * 260) * 0.006 * std.smoothstep(0.012, 0.004, pixel);
    const chains = std.exp(-((std.fract(q.x * 4.5) - 0.5) ** 2) * 900) * 0.012;
    const clouds = perlin2d.sample(q * 3) * 0.014 + perlin2d.sample(q * 60) * 0.014;
    const slope = (riseAt(q + d.vec2f(0.01, 0)) - riseAt(q - d.vec2f(0.01, 0))) / 0.02;
    const normal = toWorld(std.normalize(d.vec3f(-slope, 0, 1)));
    const lamp = std.dot(normal, LAMP);
    const lit = 0.56 + 0.5 * lamp + wires - chains + clouds;
    let color = inks.$.paper * lit;
    const fibre = fibreAt(q, pixel) * 0.13;
    color = std.mix(color, inks.$.first, fibre);
    const sheen = 0.85 + 0.15 * lamp;
    color = std.mix(color, inks.$.second * sheen, second);
    color = std.mix(color, inks.$.first * sheen, first);
    // The cut edge catches the lamp
    color += 0.06 * stroke(std.abs(edge + 1), 0.8);
    if (onPaper < 1) {
      color = std.mix(deskAt(ray.origin, ray.direction), color, onPaper);
    }
    return d.vec4f(color, 1);
  };

  return passes.drawing({ ...passes.fullScreen, label: 'note', pixelOf });
}
