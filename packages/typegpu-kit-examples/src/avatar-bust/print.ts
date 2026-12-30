// The prints: every ring's niche with its bust marched in it, lit from the upper left as in a
// museum, in two inks of dots that stay on the marble

import { passes, pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { createAtlas } from './atlas.ts';
import { createModel, EYE, Eyes, FOLLOW, Kinds, REST, RING, TRUST, type Busts } from './bust.ts';
import { dotted, wrapped } from './dots.ts';

export const Look = d.struct({
  /** The surface's size in pixels, pixels per point, and a dot's radius in pixels. */
  size: d.vec2f,
  scale: d.f32,
  dot: d.f32,
  /** Toward the light. */
  light: d.vec3f,
  /** How far the light is pushed to black and white, 0 to 1. */
  contrast: d.f32,
  /** Linear inks: the dark one, the marble's, the wall's, the accent and presence's. */
  ink: d.vec4f,
  marble: d.vec4f,
  wall: d.vec4f,
  accent: d.vec4f,
  present: d.vec4f,
});

/** The deepest and nearest a resting bust reaches from the wall. */
const BACK = -1.35;
const FRONT = 1.35;
const STEPS = 60;
/** Radii of the pixel's cone that count as a hit. */
const HIT = 0.3;
/** Shadow steps, their reach, and how sharp shadows are. */
const SHADOW = { steps: 30, reach: 6.5 };
/** The same on the marble and its niche, and on the wall. */
const SOFT = 7;
const HARD = 140;
/** How deep the niche is, and the sphere it is a cap of. */
const DEEP = 0.95;
const BOWL = (RING * RING + DEEP * DEEP) / (2 * DEEP);
/** The ink line round the marble, in points. */
const LINE = 1.1;
/** The brightest the marble gets: short of bare stone, so that dots show everywhere. */
const BRIGHT = 0.95;
/** The farthest a bust draws over its ring's centre and toward the light, in head units. */
const OVER = 3.8;
/** The highlight round a hovered ring: its distance from the ring and its width, in points. */
const HALO = d.vec2f(5, 2.5);
/** The middles the dots are wrapped round: a head's, and the shoulders'. */
const HEAD = d.vec3f(0, -0.05, -0.12);
const CHEST = d.vec3f(0, -1.3, -0.4);
/** The least a pixel's step may graze the surface at, so the dots at an outline don't race off. */
const GRAZE = 0.22;

/** The bust a pixel draws. */
const busted = tgpu.privateVar(d.u32);

const Varying = d.struct({ position: d.vec4f, at: d.vec2f, index: d.u32 });

/** How far a direction is off an eye's gaze, by the shape of its pupil. */
const offGaze = (off: d.v3f, kind: d.v4f) => {
  'use gpu';
  const slit = std.abs(off.x) * 1.7 + off.y * off.y * 1.1;
  const bar = std.abs(off.y) * 1.7 + off.x * off.x * 1.1;
  return std.length(off) * kind.x + slit * kind.y + bar * kind.z;
};

/** Where the surface under the next pixel lies from the one under this: along `step`. */
const slid = (step: d.v3f, ray: d.v3f, normal: d.v3f) => {
  'use gpu';
  return step - ray * (std.dot(step, normal) / std.min(std.dot(ray, normal), -GRAZE));
};

/** Draws the first `count` busts of `busts`, the later ones over the earlier. */
export function createPrints(options: {
  readonly atlas: ReturnType<typeof createAtlas>;
  readonly busts: TgpuUniform<typeof Busts>;
  readonly look: TgpuUniform<typeof Look>;
  readonly count: number;
}) {
  const { atlas, busts, look, count } = options;
  const { choose, turned, headward, relaxed, glassesAt, bustAt, normalAt } = createModel(
    atlas,
    busts,
  );

  /** The light that gets past the bust to `p`. */
  const lightAt = (p: d.v3f, sharp: number) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.05);
    for (let i = 0; i < SHADOW.steps; i++) {
      const near = bustAt(p + look.$.light * t).x;
      light = std.min(light, 0.5 + (0.5 * near * sharp) / t);
      t += std.clamp(near, 0.04, 0.9);
      if (light < 0.01 || t > SHADOW.reach) {
        break;
      }
    }
    return std.smoothstep(0, 1, std.saturate(light));
  };

  /** The marble's tone at a point, from 0 for ink to 1 for bare stone. */
  const marbleAt = (p: d.v3f, ray: d.v3f, pixel: number) => {
    'use gpu';
    const seen = bustAt(p);
    // As coarse as the dots, which can't show more: finer, and they crumble
    const n = normalAt(p, std.clamp(pixel * look.$.dot * 1.25, 0.02, 0.05));
    const h = headward(p);
    const facing = std.dot(n, look.$.light);
    let shade = d.f32(0);
    if (facing > 0) {
      shade = lightAt(p + n * 0.02, d.f32(SOFT));
    }

    // A key light, what the room gives back, a rim from behind and the polish of the stone
    const key = std.saturate(facing) * shade * 1.05;
    const fill = 0.16 + 0.1 * n.y + 0.08 * std.saturate(-n.x);
    const edge = 1 - std.saturate(-std.dot(n, ray));
    const rim = edge * edge * edge * std.saturate(n.x * 0.8 + 0.2) * 0.55;
    const glancing = std.saturate(std.dot(n, std.normalize(look.$.light - ray)));
    const polish = std.pow(glancing, 40) * shade * 0.35;
    const even = std.saturate((key + fill + rim) * std.mix(0.35, 1, seen.y) + polish);
    const light = std.mix(even, std.smoothstep(0.03, 0.8, even), look.$.contrast) * BRIGHT;

    // The dots, held to the still marble the bent face came from
    const right = slid(d.vec3f(pixel, 0, 0), ray, n);
    const down = slid(d.vec3f(0, -pixel, 0), ray, n);
    const b = busts.$[busted.$];
    let footing = wrapped(p - REST - b.shift * FOLLOW - CHEST, right, down);
    if (seen.z > 0.5) {
      footing = wrapped(relaxed(h) - HEAD, turned(right), turned(down));
    }
    let tone = dotted(footing, light, look.$.dot);

    // The eyes stay clear of dots: pale, with a drilled pupil and one glint
    const eye = Eyes.$[b.who];
    const e = d.vec3f(std.abs(h.x), h.y, h.z) - eye.xyz;
    if (std.length(e) < eye.w + 0.008) {
      const toward = std.normalize(d.vec3f(e.x * std.sign(h.x), e.yz));
      const gaze = b.gaze.xyz;
      const ahead = std.dot(toward, gaze);
      const away = offGaze(toward - gaze * ahead, Kinds.$[b.who]) + (1 - std.sign(ahead));
      const pixels = eye.w / pixel;
      const glint = std.length(toward - std.normalize(gaze + d.vec3f(-0.22, 0.24, 0)));
      tone = std.max(tone, std.saturate((seen.y * 1.2 - 0.1 + facing * 0.6) * 8));
      tone *= 1 - std.saturate((b.gaze.w - away) * pixels + 0.5);
      tone = std.max(tone, std.saturate((0.13 - glint) * pixels + 0.5));
    }
    if (b.extra.y > 0.5) {
      const worn = glassesAt(h);
      if (worn < 0.012) {
        // Black lacquer with two strokes of window across each lens
        const g = d.vec3f(std.abs(h.x) - eye.x, h.y - b.extra.z - eye.y, 0) / eye.w;
        const stroke = g.x * std.sign(h.x) + g.y * 0.8 + 0.25;
        const band = std.min(std.abs(stroke + 0.12) - 0.17, std.abs(stroke - 0.26) - 0.06);
        const inside = std.max(std.abs(g.x) - 0.95, std.abs(g.y) - 0.62);
        tone = std.saturate((-std.max(band, inside) * eye.w) / pixel + 0.5) * std.step(0.4, n.z);
        tone = std.max(tone, std.step(0.62, polish + rim));
      }
    }
    return tone;
  };

  /** The niche: a bowl cut into the wall, lit where the marble turns from the light. */
  const nicheAt = (eye: d.v3f, ray: d.v3f, pixel: number) => {
    'use gpu';
    const middle = d.vec3f(0, 0, BOWL - DEEP);
    const off = eye - middle;
    const along = std.dot(off, ray);
    const t = -along + std.sqrt(std.max(along * along - std.dot(off, off) + BOWL * BOWL, 0));
    const p = eye + ray * t;
    const n = (middle - p) / BOWL;
    const facing = std.saturate(std.dot(n, look.$.light));
    // The wall's edge keeps the near side dark
    const out = p + look.$.light * (-p.z / look.$.light.z);
    const open = std.smoothstep(RING * 1.05, RING * 0.72, std.length(out.xy));
    let light = 0.05 + 0.62 * facing * open;
    light *= 0.15 + 0.85 * lightAt(p + n * 0.03, d.f32(SOFT));
    const step = pixel * t;
    const right = slid(d.vec3f(step, 0, 0), ray, n);
    const down = slid(d.vec3f(0, -step, 0), ray, n);
    return dotted(wrapped(p - middle, right, down), light, look.$.dot);
  };

  const shaded = (at: d.v2f, which: number) => {
    'use gpu';
    choose(which);
    busted.$ = which;
    const b = busts.$[which];
    const unit = b.place.z;
    const flat = d.vec2f(at.x - b.place.x, b.place.y - at.y) / unit;
    const eye = d.vec3f(0, 0, EYE);
    const ray = std.normalize(d.vec3f(flat, 0) - eye);
    /** A pixel's width per unit travelled. */
    const cone = 1 / (unit * EYE);

    let t = (EYE - FRONT - b.shift.z) / -ray.z;
    const last = (EYE - BACK) / -ray.z;
    let hit = false;
    /** The nearest the ray came to the marble, in pixels. */
    let missed = d.f32(99);
    for (let i = 0; i < STEPS; i++) {
      const near = bustAt(eye + ray * t).x;
      if (near < HIT * cone * t) {
        hit = true;
        break;
      }
      missed = std.min(missed, near / (cone * t));
      t += near * TRUST;
      if (t > last) {
        break;
      }
    }

    // Heads stand over the ring; shoulders stay inside, and come out through it as it opens
    const from = std.length(flat);
    const opened = 2.6 * std.max(b.shift.z - 0.1, 0) + 9 * std.smoothstep(-0.25, 0.1, flat.y);
    const shown = from < RING + opened;
    if (hit && shown) {
      // Settle on the surface: the march stops a hair short of it, by a different hair each pixel
      t += bustAt(eye + ray * t).x;
      t += bustAt(eye + ray * t).x;
      const tone = marbleAt(eye + ray * t, ray, cone * t);
      return d.vec4f(std.mix(look.$.ink.rgb, look.$.marble.rgb, tone), 1);
    }

    const inside = std.saturate((RING - from) * unit + 0.5);
    let color = d.vec4f();
    if (inside < 1) {
      // The wall, with the shadow of whoever leans out of it, and the highlight round the ring
      const p = d.vec3f(flat, 0);
      let shadow = d.f32(0);
      if (b.shift.z > 0.55) {
        // From just past what still stands in the wall
        const fall =
          (1 - lightAt(p + look.$.light * 0.9, d.f32(HARD))) * std.smoothstep(0.55, 1.1, b.shift.z);
        const grid = wrapped(d.vec3f(flat, 2.2), d.vec3f(1 / unit, 0, 0), d.vec3f(0, -1 / unit, 0));
        shadow = 1 - dotted(grid, 1 - 0.62 * fall, look.$.dot);
      }
      const points = ((from - RING) * unit) / look.$.scale;
      const halo = std.abs(points - HALO.x) - HALO.y / 2;
      const turn = std.fract(std.atan2(flat.x, flat.y) / (2 * Math.PI) + 1);
      const drawn = std.saturate((b.extra.w * 1.02 - turn) * 60);
      const ringed = std.saturate(0.5 - halo * look.$.scale) * drawn;
      color = d.vec4f(look.$.ink.rgb, 1) * shadow;
      color = std.mix(color, d.vec4f(look.$.accent.rgb, 1), ringed);
    }
    if (inside > 0) {
      const tone = nicheAt(eye, ray, cone);
      color = std.mix(color, d.vec4f(std.mix(look.$.ink.rgb, look.$.marble.rgb, tone), 1), inside);
    }
    // A line round the marble, which would be lost on the wall without
    if (!hit && shown) {
      const line = std.saturate(LINE * look.$.scale - missed + 0.5);
      color = std.mix(color, d.vec4f(look.$.ink.rgb, 1), line);
    }
    return color;
  };

  return passes.drawing({
    label: 'busts',
    Vertex: Varying,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const b = busts.$[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      // Only the shadow reaches far, and it falls away from the light
      const reach = d.vec2f(
        std.select(b.place.w, std.min(b.place.w, OVER), corner.x * look.$.light.x > 0),
        b.place.w,
      );
      const high = std.select(reach.y, std.min(reach.y, OVER), corner.y < 0);
      const at = b.place.xy + corner * d.vec2f(reach.x, high) * b.place.z;
      const clip = (at / look.$.size) * 2 - 1;
      return Varying({ position: d.vec4f(clip.x, -clip.y, 0, 1), at, index: instanceIndex });
    },
    pixelOf: (vertex) => {
      'use gpu';
      return shaded(vertex.at, vertex.index);
    },
    interpolate: { at: 'linear' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => pass.draw(4, count),
  });
}
