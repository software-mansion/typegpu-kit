// The picture: the page as a height field that a ray per pixel walks into, and the water over it,
// which bends the ray, colours it by the way it went and mirrors the room

import { cameras, passes } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Letters } from './letters.ts';
import { LIP } from './layout.ts';
import { roundedBox, type Relief } from './relief.ts';
import { THICK, type SheetState } from './sheet.ts';
import { RIDGE, type Water } from './water.ts';

const hex = (rgb: number) => srgbToLinear(hexToRgb(rgb));

const PAPER = hex(0xf6f4ef);
const BLACK = hex(0x101216);
const ACCENT = hex(0xf0442c);
const DESK = hex(0xdfe3e6);
/** Light each unit of water takes from red, green and blue. */
const ABSORB = d.vec3f(27, 5, 2.4);
/** What deep water scatters back. */
const SCATTER = hex(0x0a6fae);
const SUN = d.vec3f(2.5, 2.32, 2.05);
const SKY = d.vec3f(0.46, 0.53, 0.62);
/** Highest point a ray can meet. */
const TOP = 0.072;
/** Where letters that float reach up to. */
const AFLOAT = 0.042;
/** Highest thing that casts a shadow. */
const CASTS = 0.05;
/** Most of the relief lies between these heights, and the print under the middle one. */
const UPPER = 0.018;
const PRINT = 0.007;
const LOWER = -0.034;
const STEPS = 50;
const SHADOWS = 40;
const WATER_IOR = 1.33;

export const Look = d.struct({
  /** Towards the sun, in page space with y up the page. */
  sun: d.vec3f,
  ripples: d.f32,
  time: d.f32,
  /** How far the glass lid has closed, and how far it bulges. */
  lid: d.f32,
  bulge: d.f32,
  /** The field's middle and half size. */
  field: d.vec4f,
});

/** The room water mirrors: a bright window over the page's head, and pale walls. */
const room = (way: d.v3f) => {
  'use gpu';
  const wall = std.mix(d.vec3f(0.34, 0.4, 0.47), d.vec3f(0.86, 0.93, 1), std.saturate(way.z));
  const at = way.xy / std.max(way.z, 0.05) - d.vec2f(-0.42, 0.62);
  const frame = std.abs(at) - d.vec2f(0.34, 0.26);
  const pane = std.smoothstep(0.09, -0.09, std.max(frame.x, frame.y));
  return wall + d.vec3f(3.2, 3.3, 3.4) * pane;
};

export function createGlaze(
  root: TgpuRoot,
  options: { sheet: SheetState; relief: Relief; water: Water; letters: Letters },
) {
  const { sheet, relief, water, letters } = options;
  const look = root.createUniform(Look);
  const sheetU = sheet.uniform;

  /** From the world, with the page's middle at 0 and y up, to page units with y down. */
  const pageOf = (p: d.v3f) => {
    'use gpu';
    return d.vec2f(p.x, -p.y) + sheetU.$.size * 0.5;
  };
  const onPage = (p: d.v2f) => {
    'use gpu';
    return std.all(std.ge(p, d.vec2f(0))) && std.all(std.le(p, sheetU.$.size));
  };

  /** The dry ground under a page point. */
  const groundAt = (p: d.v2f) => {
    'use gpu';
    if (!onPage(p)) return d.f32(-THICK);
    return relief.at(p).x + water.marks(p).z;
  };
  /** The top of whatever is solid: ground or a letter. */
  const solidAt = (p: d.v2f) => {
    'use gpu';
    if (!onPage(p)) return d.f32(-THICK);
    return std.max(relief.at(p).x + water.marks(p).z, letters.topAt(p).x);
  };

  /** Whether a point lies in the ground, in a letter or under the water. */
  const meets = (p: d.v3f) => {
    'use gpu';
    const q = pageOf(p);
    if (!onPage(q)) return p.z < -THICK;
    const letter = letters.topAt(q);
    if (p.z < letter.x && p.z > letter.y) return true;
    const ground = relief.at(q).x;
    // Past the page's rounded corners there is no water
    if (ground < -0.07) return p.z < ground;
    return p.z < std.max(ground + water.marks(q).z, water.skin(q).x);
  };

  /** Small waves the grid is too coarse for, as a slope. */
  const ripple = (p: d.v2f) => {
    'use gpu';
    const t = look.$.time;
    let slope = d.vec2f(0);
    slope += d.vec2f(0.82, 0.57) * std.cos(std.dot(p, d.vec2f(0.82, 0.57)) * 88 + t * 2.3);
    slope += d.vec2f(-0.45, 0.89) * std.cos(std.dot(p, d.vec2f(-0.45, 0.89)) * 113 + t * 2.9);
    slope += d.vec2f(0.98, -0.2) * std.cos(std.dot(p, d.vec2f(0.98, -0.2)) * 151 - t * 3.3);
    slope += d.vec2f(-0.71, -0.7) * std.cos(std.dot(p, d.vec2f(-0.71, -0.7)) * 67 - t * 1.9);
    return slope * (0.021 * look.$.ripples);
  };
  /** Slope of the water's surface along x and y of the page. */
  const slopeAt = (p: d.v2f) => {
    'use gpu';
    const skin = water.skin(p);
    return skin.yz + ripple(p) * std.smoothstep(0.002, 0.03, skin.w);
  };

  /** How much of the sun reaches a point, past the relief and the letters. */
  const sunAt = (from: d.v3f) => {
    'use gpu';
    const way = look.$.sun;
    const drift = d.vec2f(way.x, -way.y) / way.z;
    let open = d.f32(1);
    const rise = std.max(CASTS - from.z, 0.004);
    for (let i = 0; i < SHADOWS; i++) {
      const t = (d.f32(i) + 0.6) / SHADOWS;
      const up = rise * t + 0.0004;
      const height = solidAt(from.xy + drift * up);
      open = std.min(open, 0.5 + (from.z + up - height) / (up * 0.17 + 0.0018));
      if (open <= 0) return d.f32(0);
    }
    return std.smoothstep(0, 1, open);
  };

  /** The slope that bends sunlight, with small waves that gather it into a net on a deep floor. */
  const swellAt = (p: d.v2f) => {
    'use gpu';
    const skin = water.skin(p);
    const bend = ripple(p * 0.6 + ripple(p * 0.35) * 0.5) * 8;
    return skin.yz + bend * std.smoothstep(0.006, 0.036, skin.w);
  };

  /** Light that waves gather on the ground `under` the surface: how much they squeeze a beam. */
  const caustic = (p: d.v2f, under: number) => {
    'use gpu';
    const drift = d.vec2f(look.$.sun.x, -look.$.sun.y) * (under * 0.75);
    const spot = p + drift;
    const e = 0.0048;
    const dx = swellAt(spot + d.vec2f(e, 0)) - swellAt(spot - d.vec2f(e, 0));
    const dy = swellAt(spot + d.vec2f(0, e)) - swellAt(spot - d.vec2f(0, e));
    const k = (under * 0.4 + 0.0042 * std.smoothstep(0, 0.004, under)) / (2 * e);
    const area = (1 + dx.x * k) * (1 + dy.y * k) - dx.y * dy.x * k * k;
    return std.clamp(1 / (std.abs(area) + 0.16), 0.3, 5);
  };

  const Hit = d.struct({ at: d.vec3f, wet: d.u32 });

  /** Walks a ray down until it meets the relief, a letter or the water. */
  const walk = (origin: d.v3f, way: d.v3f) => {
    'use gpu';
    let near = (TOP - origin.z) / way.z;
    let far = (-THICK - 0.001 - origin.z) / way.z;
    for (let i = 1; i <= STEPS; i++) {
      const k = d.f32(i);
      let height = std.mix(TOP, AFLOAT, k / 5);
      if (k > 5) height = std.mix(AFLOAT, UPPER, (k - 5) / 10);
      if (k > 15) height = std.mix(UPPER, PRINT, (k - 15) / 7);
      if (k > 22) height = std.mix(PRINT, d.f32(0), (k - 22) / 8);
      if (k > 30) height = std.mix(d.f32(0), LOWER, (k - 30) / 14);
      if (k > 44) height = std.mix(LOWER, d.f32(-THICK - 0.001), (k - 44) / 6);
      const t = (height - origin.z) / way.z;
      const p = origin + way * t;
      if (meets(p)) {
        far = t;
        break;
      }
      near = t;
    }
    for (let i = 0; i < 6; i++) {
      const t = (near + far) * 0.5;
      const p = origin + way * t;
      if (meets(p)) {
        far = t;
      } else {
        near = t;
      }
    }
    const p = origin + way * far;
    const q = pageOf(p);
    let wet = d.u32(0);
    const letter = letters.topAt(q);
    const solid = std.select(groundAt(q), letter.x, letter.x > p.z && letter.y < p.z);
    if (onPage(q) && water.skin(q).x > solid + 0.00005 && groundAt(q) > -0.07) wet = 1;
    return Hit({ at: p, wet });
  };

  /** Walks a bent ray through the water to the ground, or to a letter that floats in it. */
  const dive = (from: d.v3f, way: d.v3f) => {
    'use gpu';
    let near = d.f32(0);
    let far = (from.z + 0.08) / -way.z;
    const reach = far;
    for (let i = 1; i <= 14; i++) {
      const t = (d.f32(i) / 14) * reach;
      const p = from + way * t;
      const q = pageOf(p);
      const letter = letters.topAt(q);
      if (p.z < groundAt(q) || (p.z < letter.x && p.z > letter.y)) {
        far = t;
        break;
      }
      near = t;
    }
    for (let i = 0; i < 5; i++) {
      const t = (near + far) * 0.5;
      const p = from + way * t;
      const q = pageOf(p);
      const letter = letters.topAt(q);
      if (p.z < groundAt(q) || (p.z < letter.x && p.z > letter.y)) {
        far = t;
      } else {
        near = t;
      }
    }
    return far;
  };

  /** Light off the solid page at a point, `under` units below the water's surface. */
  const lit = (p: d.v3f, view: d.v3f, under: number) => {
    'use gpu';
    const q = pageOf(p);
    const soil = relief.at(q);
    if (!onPage(q) || soil.x < -0.07) {
      const shade = sunAt(d.vec3f(q, p.z));
      const gap = -std.max(
        std.max(-q.x, q.x - sheetU.$.size.x),
        std.max(-q.y, q.y - sheetU.$.size.y),
      );
      const close = 1 - 0.55 * std.exp(gap / 0.05);
      // The slab's sides are paper, the rest is desk
      const base = std.mix(DESK, PAPER, std.step(-THICK + 0.003, p.z));
      return base * (SUN * (0.62 * shade) + SKY * close);
    }
    const e = sheetU.$.texel * 1.5;
    const dx = solidAt(q + d.vec2f(e, 0)) - solidAt(q - d.vec2f(e, 0));
    const dy = solidAt(q + d.vec2f(0, e)) - solidAt(q - d.vec2f(0, e));
    let steep = d.vec2f(dx, dy) / (2 * e);
    const letter = letters.topAt(q);
    // A letter's face is flat, finer than its texture says
    if (letter.x > -0.5) steep *= std.smoothstep(0.03, 0.16, std.length(steep));
    const normal = std.normalize(d.vec3f(-steep.x, steep.y, 1));
    const marks = water.marks(q);

    const width = 0.75;
    let color = std.mix(PAPER, BLACK, std.smoothstep(-width, width, soil.y));
    color = std.mix(color, ACCENT, std.smoothstep(-width, width, soil.z));
    // Where water stood the page is darker, and a fine line shows how far it came
    const damp = marks.x * std.select(d.f32(1), 0, under > 0);
    color *= std.mix(d.vec3f(1), d.vec3f(0.86, 0.91, 0.95), damp);
    color *= std.mix(d.vec3f(1), d.vec3f(0.74, 0.84, 0.9), marks.y * 0.8);
    // The ridge a finger raises shows by its flanks
    const raised = marks.z / RIDGE;
    color *= 1 - 0.5 * std.saturate(raised) * std.saturate(1 - raised);
    let gloss = 0.12 + 0.6 * damp;
    let floats = d.f32(0);
    if (letter.x > groundAt(q) + 0.0002) {
      color = std.mix(BLACK, ACCENT, letters.tintAt(q));
      gloss = 0.7;
      floats = 1;
    }

    const open = std.mix(relief.openAt(q), 1, floats);
    const facing = std.saturate(std.dot(normal, look.$.sun));
    const shone = sunAt(d.vec3f(q, p.z) + d.vec3f(0, 0, 0.0004));
    let sun = SUN * (facing * shone);
    if (under <= 0) {
      // Water that stands higher towards the sun takes some of its light
      const near = q + d.vec2f(look.$.sun.x, -look.$.sun.y) * 0.013;
      const over = water.skin(near).x - std.max(groundAt(near), p.z);
      sun *= 1 - 0.62 * std.smoothstep(0.0003, 0.008, over);
    }
    if (under > 0) {
      sun *= caustic(q, under) * std.exp(ABSORB * (-under / look.$.sun.z));
    }
    const sky = SKY * (open * (0.6 + 0.4 * normal.z));
    // White walls light each other, so a dry engraving hardly shows until water darkens it
    const pit = std.smoothstep(-0.001, -0.014, p.z) * std.exp(-under * 900) * (1 - 0.85 * marks.x);
    const bounce = PAPER * (0.6 * (1 - open)) + SUN * (0.27 * pit * (1 - shone * facing));
    let light = color * (sun + (sky + bounce) * std.exp(ABSORB * -under));

    const mirror = std.reflect(view, normal);
    const rim = (1 - std.saturate(-std.dot(view, normal))) ** 5;
    if (under <= 0) {
      light += room(mirror) * (gloss * (0.016 + 0.4 * rim) * open);
      const glint = std.saturate(std.dot(mirror, look.$.sun)) ** 60;
      light += SUN * (glint * gloss * std.mix(0.5, 0.06, floats) * facing);
    }
    return light;
  };

  /** The glass lid's height over a page point, below the page where there is none. */
  const domeAt = (q: d.v2f) => {
    'use gpu';
    const field = look.$.field;
    const p = (q - field.xy) / (field.zw + 0.012);
    const cap = std.saturate((1 - p.x * p.x) * (1 - p.y * p.y));
    const edge = roundedBox(q - field.xy, field.zw + 0.012, 0.05);
    const shoulder = std.sqrt(std.saturate(-edge / 0.02));
    return LIP + (0.012 * shoulder + look.$.bulge * std.sqrt(cap)) * look.$.lid;
  };

  /** Adds the glass lid over what lies under it. */
  const glazed = (under: d.v3f, origin: d.v3f, way: d.v3f) => {
    'use gpu';
    let t = (LIP + 0.01 - origin.z) / way.z;
    for (let i = 0; i < 4; i++) {
      const p = origin + way * t;
      t = (domeAt(pageOf(p)) - origin.z) / way.z;
    }
    const q = pageOf(origin + way * t);
    const edge = roundedBox(q - look.$.field.xy, look.$.field.zw + 0.012, 0.05);
    const e = 0.002;
    const dx = domeAt(q + d.vec2f(e, 0)) - domeAt(q - d.vec2f(e, 0));
    const dy = domeAt(q + d.vec2f(0, e)) - domeAt(q - d.vec2f(0, e));
    const normal = std.normalize(d.vec3f(-dx, dy, 2 * e));
    const mirror = std.reflect(way, normal);
    const rim = (1 - std.saturate(-std.dot(way, normal))) ** 4;
    let glass = under * std.mix(d.vec3f(0.93, 0.97, 0.96), d.vec3f(0.55, 0.72, 0.7), rim);
    glass += room(mirror) * (0.035 + 0.6 * rim);
    glass += SUN * (std.saturate(std.dot(mirror, look.$.sun)) ** 300 * 6);
    return std.mix(under, glass, std.smoothstep(0.001, -0.001, edge) * std.saturate(look.$.lid));
  };

  const under = (origin: d.v3f, way: d.v3f) => {
    'use gpu';
    const hit = walk(origin, way);
    if (hit.wet === 0) return lit(hit.at, way, d.f32(0));

    const q = pageOf(hit.at);
    const slope = slopeAt(q);
    const normal = std.normalize(d.vec3f(-slope.x, slope.y, 1));
    // Thin water lies on what is printed there, too close to bend it
    const flat = slope * std.smoothstep(0.002, 0.014, water.skin(q).w);
    const bent = std.refract(way, std.normalize(d.vec3f(-flat.x, flat.y, 1)), 1 / WATER_IOR);
    const path = dive(hit.at, bent);
    const floor = hit.at + bent * path;
    const below = std.max(hit.at.z - floor.z, 0.00005);

    // Shallow water would hardly show on white, so it colours light as if it were deeper
    const through = std.exp(ABSORB * -(path + std.min(path, 0.018) * 0.8));
    let color = lit(floor, bent, below) * through;
    const cloud = 1 - std.exp(-path * 13);
    color += SCATTER * (SUN * 0.42 + SKY) * (cloud * 0.4);

    const facing = std.saturate(-std.dot(way, normal));
    const fresnel = 0.03 + 0.97 * (1 - facing) ** 5;
    const mirror = std.reflect(way, normal);
    color = std.mix(color, room(mirror), fresnel);
    const glint = std.saturate(std.dot(mirror, look.$.sun));
    color += SUN * (glint ** 420 * 9 + glint ** 60 * 0.12);
    return color;
  };

  const shade = (origin: d.v3f, way: d.v3f) => {
    'use gpu';
    const color = under(origin, way);
    if (look.$.lid < 0.01) return color;
    return glazed(color, origin, way);
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const ndc = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
      const ray = cameras.rayOf(cameras.current.$, ndc);
      return d.vec4f(shade(ray.origin, ray.direction), 1);
    },
    label: 'glaze',
  });

  return { look, drawing };
}
