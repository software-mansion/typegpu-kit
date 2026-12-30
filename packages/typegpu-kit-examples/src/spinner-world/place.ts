import { passes, type targets } from '@typegpu/kit';
import { opSmoothUnion, sdBox3d, sdCapsule, sdRoundedBox3d, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Veil, type Atmosphere } from './air.ts';
import { BASE, PHONE, PHONE_FACES } from './journey.ts';
import type { Noise } from './land.ts';
import { rayOf, type Eye } from './planet.ts';

// The one place on the planet: an islet with a bench, a lamp and somebody waiting, in metres
// from the bench with the sea at 0, as a distance field

/** The islet's middle, south of the bench, its radius, and how high it stands. */
const ISLE = d.vec3f(0, 0, 25);
const ISLE_RADIUS = 38;
const BENCH_EDGE = ISLE_RADIUS * (1 + 0.09 * Math.cos(0.6) + 0.05);
const ISLE_HEIGHT = BASE / (1 - (ISLE.z / BENCH_EDGE) ** 2);

/** What light the stars and the air give at night, once the eye has opened to it. */
const NIGHT = d.vec3f(0.1, 0.17, 0.36);
/** Metres beyond which nothing here can be hit. */
const BOUND = 56;
const STEPS = 88;
const SHADE_STEPS = 36;
/** Metres a shadow falls. */
const SHADE_FAR = 40.5;

const [SOIL, JACKET, DENIM, WOOD, SHOE, SKIN, IRON, LAMP, PHONES, LEAF, HAT, BOBBLE] = [
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
];
const Hit = d.struct({ distance: d.f32, kind: d.i32 });

const LAMP_AT = d.vec3f(-1.32, 2.79, 0.02);
const LAMP_LIGHT = d.vec3f(1, 0.62, 0.34);
const HEAD = d.vec3f(0.02, 1.265, -0.05);
const NECK = d.vec3f(0, 1.15, 0);

const { cos, sin } = Math;
const middle = d.vec3f(...PHONE.middle);
const face = d.vec3f(...PHONE_FACES);
const across = d.vec3f(cos(PHONE.yaw), 0, -sin(PHONE.yaw));
const along = d.vec3f(
  -sin(PHONE.pitch) * sin(PHONE.yaw),
  cos(PHONE.pitch),
  -sin(PHONE.pitch) * cos(PHONE.yaw),
);
/** The phone's half depth, and how far its body reaches around the screen. */
const THICK = 0.004;
const BEZEL = 0.0035;
const CORNER = 0.011;

/**
 * The phone's half size as it is held, and the page it shows, which fills a stretch of its plane
 * `span` metres wide and high with `rows` pixels. `tap` is how far a thumb is down on the glass,
 * `parted` how far both have left it, and `glance`
 * how far its reader has looked up at the sun.
 */
export const Shown = d.struct({
  half: d.vec2f,
  span: d.vec2f,
  rows: d.f32,
  tap: d.f32,
  parted: d.f32,
  glance: d.f32,
});

/** Whether a ray from the eye, in kilometres, surely ends on the islet's soil. */
export const onIslet = (eye: d.v3f, dir: d.v3f) => {
  'use gpu';
  // A dome inside the real one, `y = top - bend * |q|^2`
  const top = ISLE_HEIGHT - 0.12;
  const bend = ISLE_HEIGHT / (ISLE_RADIUS * 0.84) ** 2;
  const origin = eye * 1000 - ISLE;
  const a = bend * std.dot(dir.xz, dir.xz);
  const b = bend * std.dot(origin.xz, dir.xz) + dir.y / 2;
  const c = bend * std.dot(origin.xz, origin.xz) + origin.y - top;
  const inside = b * b - a * c;
  const t = (std.sqrt(std.max(inside, 0)) * -1 - b) / std.max(a, 1e-9);
  return inside > 0 && c > 0 && t > 0 && origin.y + dir.y * t > 0.05 && std.length(eye) < 2;
};

const nearer = (a: d.Infer<typeof Hit>, distance: number, kind: number) => {
  'use gpu';
  if (distance < a.distance) {
    return Hit({ distance, kind });
  }
  return Hit(a);
};

/** A pine: a cone of drooping tiers. */
const pine = tgpu.fn(
  [d.vec3f, d.f32],
  d.f32,
)((p, height) => {
  'use gpu';
  const out = std.length(p.xz);
  const bound = std.max(out - height * 0.28, p.y - height);
  if (bound > 0.5) {
    return bound;
  }
  const up = p.y / height;
  const tier = std.fract(up * 7);
  const turn = std.sin(std.atan2(p.z, p.x) * 9 + std.floor(up * 7) * 2.4) * 0.09;
  const radius = std.saturate(1 - up) * height * 0.24 * (1.06 - tier * 0.42 + turn);
  const cone = std.max((out - radius) * 0.6, std.max(0.9 - p.y, p.y - height));
  return std.min(cone, std.max(out - 0.13, p.y - 1.4));
});

/** A point in the phone's frame: across its screen, up it, and out of it. */
const onPhone = (p: d.v3f) => {
  'use gpu';
  const q = p - middle;
  return d.vec3f(std.dot(q, across), std.dot(q, along), std.dot(q, face));
};

/** A quilted sleeve or side: a capsule with a seam every `every` metres along it. */
const quilt = (p: d.v3f, a: d.v3f, b: d.v3f, radius: number, every: number) => {
  'use gpu';
  const way = b - a;
  const share = std.dot(p - a, way) / std.dot(way, way);
  const puff = std.abs(std.sin((share * std.length(way) * Math.PI) / every));
  return sdCapsule(p, a, b, radius) - std.sqrt(puff) * 0.008 + 0.004;
};

/** A point in the head's frame, which looks up at the sun and nods with each tap. */
const headOf = (p: d.v3f, held: d.Infer<typeof Shown>) => {
  'use gpu';
  const angle = 0.16 + held.tap * 0.13 - held.glance * 0.85;
  const c = std.cos(angle);
  const s = std.sin(angle);
  const q = p - NECK;
  return d.vec3f(q.x, q.y * c - q.z * s, q.y * s + q.z * c) + NECK - HEAD;
};

/** Somebody in a quilted jacket and a bobble hat, bent over a phone. */
const person = (p: d.v3f, before: d.Infer<typeof Hit>, held: d.Infer<typeof Shown>) => {
  'use gpu';
  const half = held.half;
  // Hands go where the phone's lower corners are, upright or on its side
  const apart = across * (half.x - PHONE.short / 2);
  const raised = along * (PHONE.long / 2 - half.y);
  let hit = Hit(before);
  const side = d.vec3f(std.abs(p.x), p.yz);
  const wide = p * d.vec3f(0.76, 1, 0.98);
  let jacket = quilt(wide, d.vec3f(0, 0.56, 0.06), d.vec3f(0, 0.97, 0.02), 0.165, 0.078);
  const sleeves = std.min(
    std.min(
      quilt(p, d.vec3f(0.205, 0.985, 0.02), d.vec3f(0.31, 0.77, -0.12) + apart * 0.6, 0.07, 0.07),
      quilt(
        p,
        d.vec3f(0.31, 0.77, -0.12) + apart * 0.6,
        d.vec3f(0.245, 0.9, -0.345) + apart + raised,
        0.056,
        0.07,
      ),
    ),
    std.min(
      quilt(p, d.vec3f(-0.205, 0.985, 0.02), d.vec3f(-0.25, 0.75, -0.14), 0.07, 0.07),
      quilt(
        p,
        d.vec3f(-0.25, 0.75, -0.14),
        d.vec3f(0.09, 0.89, -0.335) - apart + raised,
        0.056,
        0.07,
      ),
    ),
  );
  jacket = opSmoothUnion(jacket, sleeves, 0.03);
  const collar = sdCapsule(p, d.vec3f(0, 1.1, 0.02), d.vec3f(0, 1.14, 0.0), 0.082);
  jacket = opSmoothUnion(jacket, collar, 0.03);
  hit = nearer(hit, jacket, JACKET);

  const head = headOf(p, held);
  hit = nearer(hit, sdSphere(head * d.vec3f(1.1, 0.88, 1), 0.098), SKIN);
  // The hat: ribs, a turned-up brim and its bobble
  const tip = d.vec3f(head.x, head.y - 0.03 - head.z * 0.18, head.z);
  const ribs = std.sin(std.atan2(tip.x, tip.z) * 34) * 0.0016;
  let hat = std.max(sdSphere(tip * d.vec3f(1.05, 0.86, 1), 0.108), -tip.y) + ribs;
  hat = opSmoothUnion(
    hat,
    std.length(d.vec2f(std.length(tip.xz) - 0.1, std.max(std.abs(tip.y - 0.012) - 0.022, 0))) -
      0.012 +
      ribs,
    0.008,
  );
  hit = nearer(hit, hat, HAT);
  hit = nearer(
    hit,
    sdSphere(tip - d.vec3f(held.tap * 0.012, 0.145 - held.tap * 0.008, held.tap * -0.02), 0.036),
    BOBBLE,
  );

  const legs = std.min(
    sdCapsule(side, d.vec3f(0.09, 0.53, 0.02), d.vec3f(0.11, 0.55, -0.4), 0.075),
    sdCapsule(side, d.vec3f(0.11, 0.55, -0.4), d.vec3f(0.13, 0.12, -0.44), 0.056),
  );
  hit = nearer(hit, legs, DENIM);
  hit = nearer(
    hit,
    sdCapsule(side, d.vec3f(0.13, 0.055, -0.42), d.vec3f(0.14, 0.045, -0.58), 0.05),
    SHOE,
  );
  // Mittens around the phone, in its own frame: palms behind it and thumbs before
  const q = onPhone(p);
  const h = d.vec3f(std.abs(q.x) - half.x + PHONE.short / 2, q.y + half.y - PHONE.long / 2, q.z);
  const taps = held.tap * std.step(0, q.x);
  const thumb = d.vec3f(
    0.045 - taps * 0.026 + held.parted * 0.024,
    -0.062 + taps * 0.024,
    0.026 - taps * 0.016 - held.parted * 0.02,
  );
  let mittens = sdCapsule(h, d.vec3f(0.062, -0.115, -0.03), d.vec3f(0.036, -0.04, -0.034), 0.027);
  mittens = opSmoothUnion(
    mittens,
    sdCapsule(h, d.vec3f(0.058, -0.088, -0.012), thumb, 0.0125),
    0.016,
  );
  return nearer(hit, mittens, HAT);
};

export function createPlace(
  root: TgpuRoot,
  options: {
    eye: TgpuUniform<typeof Eye>;
    shown: TgpuUniform<typeof Shown>;
    page: targets.Target<{ format: 'rgba16float'; sampled: true; storage: true; mips: number }>;
    air: Atmosphere;
    noise: Noise;
  },
) {
  const { eye, shown, page, air, noise } = options;
  const linear = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const soil = (at: d.v2f, y: number) => {
    'use gpu';
    const q = at - ISLE.xz;
    const turn = std.atan2(q.y, q.x);
    const edge = ISLE_RADIUS * (1 + 0.09 * std.sin(turn * 3 + 0.6) + 0.05 * std.sin(turn * 7));
    const out = std.dot(q, q) / (edge * edge);
    const dome = ISLE_HEIGHT * (1 - out);
    if (y > dome + 0.4) {
      return dome;
    }
    const bump = noise.level(at / 9, 1).x * 0.08 * std.saturate((1 - out) * 4);
    return dome + bump * std.smoothstep(0.6, 3, std.length(at));
  };

  /** All that stands on the soil, which alone casts shadows: the soil is a dome. */
  const standing = (p: d.v3f, before: d.Infer<typeof Hit>) => {
    'use gpu';
    let hit = nearer(
      before,
      std.min(
        pine(p - d.vec3f(-9, 0.8, 7), 7.5),
        std.min(pine(p - d.vec3f(11, 0.8, 13), 6), pine(p - d.vec3f(-14, 0.6, 21), 9)),
      ),
      LEAF,
    );

    const q = p - d.vec3f(0, BASE, 0);
    const bound = std.length(q - d.vec3f(-0.3, 1.3, 0)) - 1.9;
    if (bound > 0.5) {
      return nearer(hit, bound, IRON);
    }
    // The bench: three slats to sit on, two to lean on, and its iron legs
    const seat = q - d.vec3f(0.12, 0.43, 0.02);
    const slat = d.vec3f(seat.xy, seat.z - std.clamp(std.round(seat.z / 0.14), -1, 1) * 0.14);
    hit = nearer(hit, sdRoundedBox3d(slat, d.vec3f(0.82, 0.018, 0.058), 0.012), WOOD);
    const back = q - d.vec3f(0.12, 0.76, 0.26);
    const rest = d.vec3f(back.x, std.abs(back.y) - 0.075, back.z - back.y * 0.18);
    hit = nearer(hit, sdRoundedBox3d(rest, d.vec3f(0.82, 0.052, 0.016), 0.012), WOOD);
    const leg = d.vec3f(std.abs(seat.x) - 0.66, seat.yz);
    const legs = std.min(
      sdBox3d(leg - d.vec3f(0, -0.22, -0.13), d.vec3f(0.018, 0.21, 0.02)),
      sdCapsule(leg, d.vec3f(0, -0.42, 0.16), d.vec3f(0, 0.43, 0.27), 0.02),
    );
    hit = nearer(hit, legs, IRON);
    // The lamp: a post that bends over the bench
    const post = std.min(
      sdCapsule(q, d.vec3f(-1.62, 0, 0.3), d.vec3f(-1.62, 2.86, 0.3), 0.026),
      sdCapsule(q, d.vec3f(-1.62, 2.86, 0.3), d.vec3f(LAMP_AT.x, 2.9, LAMP_AT.z), 0.02),
    );
    hit = nearer(hit, post, IRON);
    hit = nearer(hit, sdSphere(q - LAMP_AT, 0.1), LAMP);
    const cap = q - LAMP_AT - d.vec3f(0, 0.015, 0);
    hit = nearer(hit, std.max(std.abs(sdSphere(cap, 0.13)) - 0.008, 0.02 - cap.y), IRON);

    const body = std.length(q - d.vec3f(0, 0.8, -0.15)) - 0.85;
    if (body > 0.2) {
      return nearer(hit, body, JACKET);
    }
    const held = onPhone(q) + d.vec3f(0, 0, THICK + shown.$.tap * 0.005);
    const size = d.vec3f(shown.$.half + BEZEL, THICK);
    hit = nearer(hit, sdRoundedBox3d(held, size, 0.0038), PHONES);
    return person(q, hit, shown.$);
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const floor = soil(p.xz, p.y);
    return standing(p, Hit({ distance: (p.y - floor) * 0.7, kind: SOIL }));
  };

  const normalAt = (p: d.v3f, step: number) => {
    'use gpu';
    const e = d.vec2f(1, -1) * step;
    return std.normalize(
      e.xyy * field(p + e.xyy).distance +
        e.yyx * field(p + e.yyx).distance +
        e.yxy * field(p + e.yxy).distance +
        e.xxx * field(p + e.xxx).distance,
    );
  };

  const shadow = (p: d.v3f, sun: d.v3f, far: number) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.03);
    for (let i = 0; i < SHADE_STEPS; i++) {
      const near = standing(p + sun * t, Hit({ distance: 4, kind: SOIL })).distance;
      light = std.min(light, (18 * near) / t);
      t += std.clamp(near, 0.02, 4);
      if (light < 0.01 || t > far) {
        break;
      }
    }
    return std.saturate(light);
  };

  /** What the phone shows at a point of its plane: the next spinner, as its own page is drawn. */
  const screen = (q: d.v2f, footprint: number) => {
    'use gpu';
    const uv = (q / shown.$.span) * d.vec2f(1, -1) + 0.5;
    const level = std.log2(std.max((footprint * shown.$.rows) / shown.$.span.y, 1));
    return std.textureSampleLevel(page.$, linear.$, uv, level).xyz;
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const dir = rayOf(eye.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
      const origin = eye.$.position * 1000;
      const pixel = eye.$.pixel;
      const toward = ISLE - origin;
      const b = std.dot(toward, dir);
      const inside = b * b - std.dot(toward, toward) + BOUND * BOUND;
      let t = std.max(b - std.sqrt(std.max(inside, 0)), 0.001);
      const end = std.min(b + std.sqrt(std.max(inside, 0)), origin.y / std.max(-dir.y, 1e-5));
      let closest = d.f32(1e9);
      let best = t;
      let kind = d.i32(SOIL);
      let found = false;
      if (inside > 0) {
        for (let i = 0; i < STEPS; i++) {
          const hit = field(origin + dir * t);
          const wide = hit.distance / (t * pixel);
          if (wide < closest) {
            closest = wide;
            best = t;
            kind = hit.kind;
          }
          if (wide < 0.35) {
            found = true;
            break;
          }
          t += hit.distance;
          if (t > end) {
            break;
          }
        }
      }
      const cover = std.select(std.saturate(1.2 - closest), 1, found);
      // The air around the lamp shines at night
      const bulb = LAMP_AT + d.vec3f(0, BASE, 0) - origin;
      const past = std.max(std.dot(bulb, dir), 0);
      const beside = bulb - dir * past;
      const halo = LAMP_LIGHT * ((0.035 * eye.$.night) / (std.dot(beside, beside) + 0.03));
      if (inside < 0 || cover <= 0 || best > end) {
        return d.vec4f(halo, 0);
      }

      const p = origin + dir * best;
      const q = p - d.vec3f(0, BASE, 0);
      let normal = normalAt(p, std.max(best * pixel, 0.0006));
      if (kind === JACKET || kind === DENIM) {
        // Creases in the cloth
        const wide = std.log2(std.max(best * pixel, 1e-6) * 1024);
        const folds = noise.level(
          d.vec2f(q.x + q.z * 0.7, q.y * 1.7 - q.x * 0.3) / 0.9,
          wide + 0.15,
        );
        normal = std.normalize(normal + folds.xyw * d.vec3f(0.5, 0.35, 0.3));
      } else if (kind === HAT || kind === BOBBLE) {
        const wool = noise.level(
          d.vec2f(q.x - q.z, q.y) / 0.06,
          std.log2(std.max(best * pixel, 1e-6) * 1024) + 4,
        );
        normal = std.normalize(normal + wool.wxy * 0.45);
      }
      const sun = eye.$.sun;
      const lamps = 1 / eye.$.exposure;

      if (kind === PHONES) {
        const held = onPhone(q);
        const corner = std.abs(held.xy) - shown.$.half + CORNER;
        const edge = std.length(std.max(corner, d.vec2f())) - CORNER;
        const glass =
          std.saturate(0.5 - edge / (best * pixel)) * std.step(0.5, std.dot(normal, face));
        const frame = d.vec3f(0.003) + air.ambient(0, sun.y) * eye.$.exposure * 0.03;
        return (
          d.vec4f(
            std.mix(
              frame,
              screen(held.xy, best * pixel) *
                (1 + (d.vec3f(0.9) + d.vec3f(1.1, 1.6, 2.4) * eye.$.night) * (1 - shown.$.parted)),
              glass,
            ),
            1,
          ) * cover
        );
      }
      if (kind === LAMP) {
        return d.vec4f(LAMP_LIGHT * (0.35 + 9 * eye.$.night), 1) * cover;
      }

      let albedo = d.vec3f(0.05, 0.055, 0.02);
      if (kind === SOIL) {
        const patchy = noise.level(p.xz / 14, 0);
        const fine = std.log2(std.max(best * pixel, 1e-6) * 1024);
        // Blades: streaks along the view's depth, without the tile's own large shapes
        const tuft = noise.level(p.xz / 5.3, fine - 2.4);
        const askew = d.vec2f(p.x + tuft.x * 0.05, p.z * 0.75 + p.x * 0.12) / 0.5;
        const streak = noise.level(askew, fine + 1) - noise.level(askew, 6);
        const blades = tuft * 0.6 + streak * 1.1;
        const sand = std.smoothstep(0.55, 0.2, p.y + patchy.x * 0.4);
        const green = std.mix(
          d.vec3f(0.045, 0.08, 0.035),
          d.vec3f(0.095, 0.105, 0.055),
          std.saturate(patchy.y + 0.5),
        );
        albedo = std.mix(
          green * std.max(1 + blades.z * 1.1 + blades.w * 0.7, 0.16),
          d.vec3f(0.1, 0.095, 0.085) * (1 + patchy.w),
          sand,
        );
        // Foam where the sea comes and goes
        const wash = p.y - 0.05 - tuft.x * 0.07 - std.sin(eye.$.time * 0.9 + patchy.z * 5) * 0.02;
        albedo += d.vec3f(0.5) * std.smoothstep(0.05, 0.01, std.abs(wash));
        normal = std.normalize(normal + d.vec3f(blades.x, 0.4, blades.y) * (0.8 * (1 - sand)));
      } else if (kind === JACKET) {
        albedo = d.vec3f(0.62, 0.3, 0.05);
      } else if (kind === HAT) {
        albedo = d.vec3f(0.035, 0.16, 0.17);
      } else if (kind === BOBBLE) {
        albedo = d.vec3f(0.62, 0.58, 0.5);
      } else if (kind === LEAF) {
        albedo = d.vec3f(0.03, 0.06, 0.03);
      } else if (kind === DENIM) {
        albedo = d.vec3f(0.035, 0.05, 0.1);
      } else if (kind === WOOD) {
        const grain = noise.level(d.vec2f(q.x * 0.4, q.z * 3 + q.y * 3), 2);
        albedo = d.vec3f(0.27, 0.15, 0.075) * (1 + grain.x * 0.6);
      } else if (kind === SHOE) {
        albedo = d.vec3f(0.6, 0.58, 0.54);
      } else if (kind === SKIN) {
        albedo = d.vec3f(0.5, 0.27, 0.17);
        // Hair under the hat, all but the face
        const hair = headOf(q, shown.$);
        const strand = noise.level(d.vec2f(std.atan2(hair.x, hair.z) * 0.5, hair.y * 0.2), 2).z;
        albedo = std.mix(
          albedo,
          d.vec3f(0.11, 0.05, 0.025) * (1 + strand * 1.2),
          std.smoothstep(-0.03, 0, hair.z + hair.y * 0.35 + strand * 0.02),
        );
      } else if (kind === IRON) {
        albedo = d.vec3f(0.03);
      }

      let lit = std.saturate(std.dot(normal, sun));
      let shade = d.f32(0);
      if (sun.y > -0.03) {
        shade = shadow(p + normal * 0.012, sun, SHADE_FAR);
        lit *= shade;
      }
      const direct = air.sunlight(0, sun.y);
      // The same sky that is behind it, gathered from where the surface faces
      const up = std.normalize(normal + d.vec3f(0, 0.55, 0));
      const start = d.vec3f(0, 0.002, 0);
      const open = d.vec3f(up.x, std.abs(up.y) + 0.08, up.z);
      const way = std.normalize(open);
      const none = Veil({ at: 1e9, light: d.vec3f(), opacity: 0 });
      const sky =
        air.along(start, way, 0, air.span(start, way).y, sun, none, 6).light +
        air.ambient(0, sun.y) * 0.35;
      const crease = std.saturate(field(p + normal * 0.14).distance / 0.14) * 0.75 + 0.25;
      let light = direct * lit + sky * (Math.PI * 1.5 * crease);
      light += NIGHT * (eye.$.night * lamps * crease * (1.4 + normal.y));
      const toLamp = d.vec3f(LAMP_AT) - q;
      const lampFar = std.dot(toLamp, toLamp);
      let lamp = std.saturate(std.dot(normal, toLamp) / std.sqrt(lampFar)) * crease;
      if (eye.$.night > 0.02 && lamp > 0) {
        lamp *= shadow(p + normal * 0.012, std.normalize(toLamp), std.sqrt(lampFar) - 0.3);
      }
      light += LAMP_LIGHT * ((lamp * 30 * eye.$.night * lamps) / (0.4 + lampFar));
      // The phone's own light on whoever holds it
      const toPhone = middle + face * 0.03 - q;
      const phoneFar = std.dot(toPhone, toPhone);
      const phone =
        std.saturate(std.dot(normal, toPhone) / std.sqrt(phoneFar)) *
        std.saturate(-std.dot(face, toPhone) / std.sqrt(phoneFar));
      light +=
        d.vec3f(0.75, 0.86, 1) * ((phone * (0.3 + 0.6 * eye.$.night) * lamps) / (0.015 + phoneFar));
      let color = (albedo / Math.PI) * light;
      // Light round the edges of what stands before the sun
      const rim =
        std.pow(1 - std.saturate(-std.dot(normal, dir)), 3) *
        std.pow(std.saturate(std.dot(dir, sun)), 5);
      if (kind === SOIL || kind === LEAF) {
        // Leaves and blades let a low sun through
        color +=
          direct *
          albedo *
          d.vec3f(0.75, 1, 0.3) *
          (0.3 * shade * std.pow(std.saturate(std.dot(dir, sun)), 4));
      } else if (kind !== IRON) {
        color += direct * (albedo * 0.5 + 0.04) * (rim * 0.28 * (0.3 + 0.7 * shade));
      }
      return d.vec4f(color * eye.$.exposure, 1) * cover + d.vec4f(halo * std.step(past, best), 0);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    label: 'place',
  });
  return { drawing };
}
