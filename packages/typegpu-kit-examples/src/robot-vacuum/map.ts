// The app's page: the flat in its disk, the swept floor and the route, the pin, the robot, and the
// progress bar and endless time beside it, in one full-screen pass

import { randf } from '@typegpu/noise';
import { passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { pair, Pose } from './cat.ts';
import { cover, dot, floorAt, fold, lift, TABLE, tangent, View } from './flat.ts';
import { AHEAD, TRAIL } from './robot.ts';
import type { Frame, Vec } from './plane.ts';

/** The robot's radius, and half the width it sweeps. */
export const ROBOT = 0.3;
const SWEEP = 0.29;
const LINKS = TRAIL + AHEAD;
/** Towards the light, up and to the left. */
const LIGHT = d.vec2f(-0.6, 0.8);
const INK = d.vec3f(0.17, 0.19, 0.33);
const MINT = d.vec3f(0.12, 0.76, 0.6);
const CORAL = d.vec3f(1, 0.36, 0.36);

/** The endless sign, in units of type: its loops, and the lines from its middle to them. */
const LOOP = (() => {
  const [centre, radius] = [31, 19];
  const tilt = Math.asin(radius / centre);
  const cross = Math.sqrt(centre ** 2 - radius ** 2);
  return {
    centre,
    radius,
    cross,
    along: d.vec2f(Math.cos(tilt), Math.sin(tilt)),
    /** The angle where the arc begins, and the length of one line, its arc and the line back. */
    start: Math.PI / 2 + tilt,
    half: 2 * cross + radius * (Math.PI + 2 * tilt),
  };
})();

/** One leg of the route: a geodesic from `a` to `b`. */
const Link = d.struct({
  a: d.vec3f,
  /** The route's length up to `a`. */
  before: d.f32,
  b: d.vec3f,
  /** How visible it is, below 0 for a leg still ahead. */
  shown: d.f32,
  /** The normal of the geodesic's plane, and its directions at each end. */
  normal: d.vec3f,
  out: d.vec3f,
  into: d.vec3f,
});

/** Where things are on the page, in pixels from the top left. */
export const Page = d.struct({
  centre: d.vec2f,
  radius: d.f32,
  /** The bar's left end and length, and the middle of the endless time. */
  bar: d.vec3f,
  endless: d.vec2f,
  /** Pixels per unit of the page's type. */
  unit: d.f32,
  progress: d.f32,
  time: d.f32,
});

const Now = d.struct({
  view: View,
  robot: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  pin: d.vec3f,
  pinned: d.f32,
  /** The tick over the room finished last, with its own right and up, and its size. */
  tick: d.vec3f,
  tickRight: d.vec3f,
  tickUp: d.vec3f,
  ticked: d.f32,
  links: d.u32,
  pose: d.align(16, Pose),
});

/** A room by its whole hash, and how clean it is, 0 to 1. */
const Clean = d.struct({ room: d.u32, level: d.f32 });

const v = ([x, y, t]: Vec) => d.vec3f(x, y, t);
const inner = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] - a[2] * b[2];

/** What the shader needs of the leg from `a` to `b`, worked out once here instead of per pixel. */
const link = (a: Vec, b: Vec, from: number, shown: number) => {
  const c = Math.max(1 + 1e-12, -inner(a, b));
  const s = Math.sqrt(c * c - 1);
  const along = (i: 0 | 1 | 2) => [(b[i] - a[i] * c) / s, (b[i] * c - a[i]) / s] as const;
  const [x, y, t] = [along(0), along(1), along(2)];
  const n: Vec = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[1] * b[0] - a[0] * b[1]];
  const size = Math.sqrt(Math.max(1e-12, inner(n, n)));
  return {
    a: v(a),
    before: from,
    b: v(b),
    shown,
    normal: d.vec3f(n[0] / size, n[1] / size, n[2] / size),
    out: d.vec3f(x[0], y[0], t[0]),
    into: d.vec3f(x[1], y[1], t[1]),
  };
};

/** An unused place in the list. */
const NONE = link([0, 0, 1], [Math.sinh(1), 0, Math.cosh(1)], 0, 0);

export function createMap(root: TgpuRoot) {
  const page = root.createUniform(Page);
  const now = root.createUniform(Now);
  const links = root.createReadonly(d.arrayOf(Link, LINKS));
  /** The rooms swept so far, by the low bits of their hash. */
  const cleaned = root.createReadonly(d.arrayOf(Clean, TABLE));

  /** The swept floor at `p` in x, the line behind the robot in y and the beads ahead in z. */
  const passed = (p: d.v3f, size: number) => {
    'use gpu';
    let swept = d.f32(0);
    let drawn = d.f32(0);
    let ahead = d.f32(0);
    for (let i = d.u32(0); i < now.$.links; i++) {
      const leg = links.$[i]!;
      const start = dot(p, leg.out);
      const end = dot(p, leg.into);
      let gap = std.abs(dot(p, leg.normal));
      if (start < 0) gap = std.acosh(std.max(-dot(p, leg.a), 1));
      if (end > 0) gap = std.acosh(std.max(-dot(p, leg.b), 1));
      if (leg.shown > 0) {
        swept = std.max(swept, cover(gap - SWEEP, size + 0.012) * leg.shown);
        drawn = std.max(drawn, cover(gap - 0.014, size) * leg.shown * 0.85);
      } else {
        const beads = (std.fract((leg.before + std.asinh(start)) / 0.15) - 0.5) * 0.15;
        const bead = std.length(d.vec2f(beads, gap)) - 0.026;
        ahead = std.max(ahead, cover(bead, size) * -leg.shown);
      }
    }
    return d.vec3f(swept, drawn, ahead);
  };

  /** The bar, the green light and the endless time on the page. */
  const chrome = (under: d.v3f, pixel: d.v2f) => {
    'use gpu';
    const at = page.$;
    let color = d.vec3f(under);
    const bar = pixel - at.bar.xy;
    const thick = 7 * at.unit;
    const track = std.length(d.vec2f(bar.x - std.clamp(bar.x, 0, at.bar.z), bar.y)) - thick;
    color = std.mix(color, d.vec3f(0.88, 0.85, 0.83), cover(track, 1));
    const filled = std.length(d.vec2f(bar.x - std.clamp(bar.x, 0, at.bar.z * at.progress), bar.y));
    color = std.mix(color, MINT, cover(filled - thick, 1));

    const e = (pixel - at.endless) / at.unit;
    // The endless time: two arcs and the lines that cross between them
    const q = std.abs(e);
    const arc = std.abs(std.length(q - d.vec2f(LOOP.centre, 0)) - LOOP.radius);
    const on = std.dot(q, LOOP.along);
    const line = std.length(q - LOOP.along * std.clamp(on, 0, LOOP.cross));
    const endless = std.select(line, arc, on > LOOP.cross) - 5;
    color = std.mix(color, INK, cover(endless * at.unit, 1));

    // A bead runs along it for ever
    const lap = std.fract(at.time * 0.22) * 2;
    const run = std.fract(lap) * LOOP.half;
    const angle = LOOP.start - (run - LOOP.cross) / LOOP.radius;
    let bead = d.vec2f(LOOP.centre, 0) + d.vec2f(std.cos(angle), std.sin(angle)) * LOOP.radius;
    if (run < LOOP.cross) bead = LOOP.along * run;
    if (run > LOOP.half - LOOP.cross) bead = LOOP.along * d.vec2f(1, -1) * (LOOP.half - run);
    bead.x *= std.select(d.f32(1), d.f32(-1), lap >= 1);
    return std.mix(color, MINT, cover((std.length(e - bead) - 7.5) * at.unit, 1));
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    label: 'robot vacuum map',
    pixelOf: ({ uv }) => {
      'use gpu';
      const at = page.$;
      const pixel = uv * passes.viewport.$.size;
      const z = ((pixel - at.centre) * d.vec2f(1, -1)) / at.radius;
      const r = std.length(z);

      randf.seed2(uv);
      const grain = randf.sample() - 0.5;

      // The page, with the disk's rim standing on it
      const drop = std.length(z - d.vec2f(0.012, -0.035));
      let back = std.mix(
        d.vec3f(0.975, 0.95, 0.915),
        d.vec3f(0.94, 0.905, 0.9),
        std.saturate(r * 0.42 + grain * 0.02),
      );
      back = std.mix(back, d.vec3f(0.62, 0.53, 0.6), std.smoothstep(1.13, 0.98, drop) * 0.6);
      back = std.mix(back, d.vec3f(1, 0.995, 0.985), cover((r - 1.03) * at.radius, 1));
      if (r > 1.002) return d.vec4f(chrome(back, pixel), 1);

      const inside = z * std.min(1, 0.9995 / std.max(r, 1e-6));
      const rest = 1 - std.dot(inside, inside);
      // A pixel's width in the plane, where the fold's scale 2 / (1 - r²) has grown it
      const size = 2 / (at.radius * rest);
      const p = lift(inside);
      const folded = fold(now.$.view, p, tangent(inside, LIGHT));
      const marks = passed(p, size);
      const known = cleaned.$[folded.room & (TABLE - 1)]!;
      const clean = known.level * std.select(d.f32(0), d.f32(1), known.room === folded.room);
      let color = floorAt(folded, clean, marks.x, size);
      color = std.mix(color, d.vec3f(1), marks.y * (1 - clean));
      color = std.mix(color, INK, marks.z);

      // The pin's ripples lie on the floor. Its marker is measured in pixels, never fewer than a
      // few, so that a far one is still seen
      const away = std.acosh(std.max(-dot(p, now.$.pin), 1));
      const wave = std.fract(at.time * 0.9);
      const ripple = std.abs(away - wave * 0.5) - 0.022;
      color = std.mix(color, CORAL, cover(ripple, size) * (1 - wave) * now.$.pinned);
      const mark = std.length(inside - now.$.pin.xy / (1 + now.$.pin.z)) * at.radius;
      const blob = std.max(6, (0.13 * at.radius) / (1 + now.$.pin.z));
      color = std.mix(color, d.vec3f(1), cover(mark - blob * 1.3, 1) * now.$.pinned);
      color = std.mix(color, CORAL, cover(mark - blob, 1) * now.$.pinned);
      color = std.mix(color, d.vec3f(1), cover(mark - blob * 0.42, 1) * now.$.pinned);

      const across = d.vec2f(dot(p, now.$.right), dot(p, now.$.up));
      const near = (across * 2) / (1 - dot(p, now.$.robot)) / ROBOT;
      if (std.length(near) < 1.8) color = pair(color, near, now.$.pose, size / ROBOT);

      const badge = d.vec2f(dot(p, now.$.tickRight), dot(p, now.$.tickUp));
      const b = (badge * 2) / (1 - dot(p, now.$.tick)) / std.max(now.$.ticked, 1e-3);
      if (std.dot(b, b) < 0.25) {
        const px = size / now.$.ticked;
        color = std.mix(color, d.vec3f(1), cover(std.length(b) - 0.32, px));
        color = std.mix(color, MINT, cover(std.length(b) - 0.275, px));
        const short = d.vec2f(b.x + 0.035, b.y + 0.105);
        const s = std.dot(short, d.vec2f(-Math.SQRT1_2, Math.SQRT1_2));
        const l = std.dot(short, d.vec2f(Math.SQRT1_2, Math.SQRT1_2));
        const stem = std.length(d.vec2f(s, l - std.clamp(l, 0, 0.255)));
        const foot = std.length(d.vec2f(l, s - std.clamp(s, 0, 0.115)));
        color = std.mix(color, d.vec3f(1), cover(std.min(stem, foot) - 0.033, px));
      }

      // The dish darkens under its rim
      color *= 1 - 0.2 * std.smoothstep(0.9, 1.0, r) * d.vec3f(0.8, 1, 0.7);
      return d.vec4f(std.mix(color, back, cover((1 - r) * at.radius, 1.5)), 1);
    },
    only: 'color',
  });

  return {
    page,
    drawing,
    /** Marks how clean the rooms with this hash are, 0 to 1. */
    polish: (hash: number, level: number) =>
      cleaned.patch({ [hash % TABLE]: { room: hash, level } }),

    /** Uploads the frame: the room in the middle, the robot's own frame, its trail and its route. */
    write(state: {
      middle: { frame: Frame; name: readonly number[] };
      robot: Frame;
      trail: readonly Vec[];
      ahead: readonly Vec[];
      pin: Vec | undefined;
      tick: { at: Frame; size: number };
      pose: d.InferInput<typeof Pose>;
    }) {
      const { middle, robot, trail, ahead, pin, tick } = state;
      const legs: ReturnType<typeof link>[] = [];
      let from = 0;
      const chain = (points: readonly Vec[], shownAt: (i: number) => number) => {
        points.slice(1).forEach((b, i) => {
          const a = points[i]!;
          const gap = Math.acosh(Math.max(1, -inner(a, b)));
          if (gap > 1e-4) legs.push(link(a, b, from, shownAt(i)));
          from += gap;
        });
      };
      chain([...trail, ahead[0]!], (i) => Math.min(1, (i + 1 + TRAIL - trail.length) / 8));
      from = 0;
      // Counted from its far end, so the beads stand still while the robot eats them
      const route = [...ahead];
      route.reverse();
      chain(route, (i) => -Math.min(1, (i + 1) / 6) * 0.9);
      const count = Math.min(legs.length, LINKS);
      legs.length = count;
      while (legs.length < LINKS) legs.push(NONE);
      links.write(legs);
      const [a, b, c, e, f, g] = middle.name as [number, number, number, number, number, number];
      now.write({
        view: {
          x: v(middle.frame[0]),
          y: v(middle.frame[1]),
          t: v(middle.frame[2]),
          low: d.vec3u(a, b, c),
          high: d.vec3u(e, f, g),
        },
        right: v(robot[0]),
        up: v(robot[1]),
        robot: v(robot[2]),
        pin: v(pin ?? [0, 0, 1]),
        pinned: pin ? 1 : 0,
        tick: v(tick.at[2]),
        tickRight: v(tick.at[0]),
        tickUp: v(tick.at[1]),
        ticked: tick.size,
        links: count,
        pose: state.pose,
      });
    },
  };
}
