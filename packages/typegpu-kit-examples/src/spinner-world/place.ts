import { passes, type targets } from '@typegpu/kit';
import { opSmoothUnion, sdBox3d, sdCapsule, sdRoundedBox3d, sdSphere } from '@typegpu/sdf';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Veil, type Atmosphere } from './air.ts';
import { BASE, PHONE, PHONE_FACES } from './journey.ts';
import type { Noise } from './land.ts';
import { rayOf, type Eye } from './planet.ts';

// The one place on the planet: an islet with a bench, a lamp and somebody waiting, in metres
// from the bench with the sea at 0, as a distance field

/** The islet's middle, south of the bench, its radius, and how high it stands. */
const ISLE = d.vec3f(0, 0, 25);
const ISLE_RADIUS = 38;
const ISLE_HEIGHT = BASE / (1 - (ISLE.z / ISLE_RADIUS) ** 2);

/** Metres beyond which nothing here can be hit. */
const BOUND = 56;
const STEPS = 88;
const SHADE_STEPS = 24;

const [SOIL, HOOD, DENIM, WOOD, SHOE, SKIN, IRON, LAMP, PHONES, LEAF] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const Hit = d.struct({ distance: d.f32, kind: d.i32 });

const LAMP_AT = d.vec3f(-1.32, 2.72, 0.02);
const LAMP_LIGHT = d.vec3f(1, 0.6, 0.26);
const HEAD = d.vec3f(0.03, 1.27, -0.07);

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

/** The page the phone shows, which fills a stretch of its plane as wide and high as `span` metres. */
export const Shown = d.struct({ span: d.vec2f, rows: d.f32 });

const nearer = (a: d.Infer<typeof Hit>, distance: number, kind: number) => {
  'use gpu';
  if (distance < a.distance) {
    return Hit({ distance, kind });
  }
  return Hit(a);
};

/** A point in the phone's frame: across its screen, up it, and out of it. */
const onPhone = (p: d.v3f) => {
  'use gpu';
  const q = p - middle;
  return d.vec3f(std.dot(q, across), std.dot(q, along), std.dot(q, face));
};

/** Somebody in a hood, bent over a phone. */
const person = (p: d.v3f, before: d.Infer<typeof Hit>) => {
  'use gpu';
  let hit = Hit(before);
  const side = d.vec3f(std.abs(p.x), p.yz);
  const flat = p * d.vec3f(0.84, 1, 1);
  let cloth = sdCapsule(flat, d.vec3f(0, 0.62, 0.05), d.vec3f(0, 0.94, 0.02), 0.15);
  cloth = opSmoothUnion(cloth, sdCapsule(p, d.vec3f(-0.13, 1.03, 0.02), d.vec3f(0.13, 1.03, 0.02), 0.075), 0.09);
  // The hood, its peak and the fold down the back
  const head = p - HEAD;
  cloth = opSmoothUnion(cloth, sdSphere(head * d.vec3f(1.06, 0.94, 0.96), 0.122), 0.07);
  cloth = opSmoothUnion(cloth, sdCapsule(p, d.vec3f(0.01, 1.3, 0.02), d.vec3f(0, 1.13, 0.1), 0.05), 0.07);
  const right = std.min(
    sdCapsule(p, d.vec3f(0.19, 1.01, 0.01), d.vec3f(0.29, 0.79, -0.14), 0.054),
    sdCapsule(p, d.vec3f(0.29, 0.79, -0.14), d.vec3f(0.215, 0.93, -0.36), 0.043),
  );
  const left = std.min(
    sdCapsule(p, d.vec3f(-0.19, 1.01, 0.01), d.vec3f(-0.25, 0.77, -0.16), 0.054),
    sdCapsule(p, d.vec3f(-0.25, 0.77, -0.16), d.vec3f(0.09, 0.91, -0.36), 0.043),
  );
  cloth = opSmoothUnion(cloth, std.min(right, left), 0.045);
  hit = nearer(hit, cloth, HOOD);
  const legs = std.min(
    sdCapsule(side, d.vec3f(0.09, 0.53, 0.02), d.vec3f(0.11, 0.55, -0.4), 0.075),
    sdCapsule(side, d.vec3f(0.11, 0.55, -0.4), d.vec3f(0.13, 0.12, -0.44), 0.056),
  );
  hit = nearer(hit, legs, DENIM);
  hit = nearer(hit, sdCapsule(side, d.vec3f(0.13, 0.055, -0.42), d.vec3f(0.14, 0.045, -0.58), 0.05), SHOE);
  const hands = std.min(
    sdCapsule(p, d.vec3f(0.215, 0.945, -0.37), d.vec3f(0.222, 0.985, -0.395), 0.021),
    sdCapsule(p, d.vec3f(0.1, 0.925, -0.37), d.vec3f(0.118, 0.965, -0.392), 0.021),
  );
  return nearer(hit, hands, SKIN);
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
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });

  const soil = (at: d.v2f) => {
    'use gpu';
    const q = at - ISLE.xz;
    const turn = std.atan2(q.y, q.x);
    const edge = ISLE_RADIUS * (1 + 0.09 * std.sin(turn * 3 + 0.6) + 0.05 * std.sin(turn * 7));
    const out = std.dot(q, q) / (edge * edge);
    const bump = noise.level(at / 9, 1).x * 0.09 * std.saturate((1 - out) * 4);
    return ISLE_HEIGHT * (1 - out) + bump * std.smoothstep(0.6, 3, std.length(at));
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const floor = soil(p.xz);
    let hit = Hit({ distance: (p.y - floor) * 0.7, kind: SOIL });
    // Round trees behind the bench
    const crowns = std.min(
      sdSphere((p - d.vec3f(-7.5, 4.6, 9)) * d.vec3f(1, 0.85, 1), 2.1),
      std.min(
        sdSphere(p - d.vec3f(9.5, 4.2, 14), 1.9),
        sdSphere((p - d.vec3f(-13, 4.4, 24)) * d.vec3f(1, 0.8, 1), 2.4),
      ),
    );
    if (crowns < 1) {
      const leaves = noise.level(p.xz / 5 + p.y / 7, 2);
      hit = nearer(hit, crowns + leaves.x * 0.5, LEAF);
    } else {
      hit = nearer(hit, crowns - 0.4, LEAF);
    }
    const trunks = std.min(
      sdCapsule(p, d.vec3f(-7.5, 1, 9), d.vec3f(-7.4, 4, 9), 0.16),
      std.min(
        sdCapsule(p, d.vec3f(9.5, 1, 14), d.vec3f(9.4, 4, 14), 0.15),
        sdCapsule(p, d.vec3f(-13, 1, 24), d.vec3f(-13, 4, 24), 0.18),
      ),
    );
    hit = nearer(hit, trunks, WOOD);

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
    hit = nearer(hit, sdSphere(q - LAMP_AT, 0.115), LAMP);

    const body = std.length(q - d.vec3f(0, 0.8, -0.15)) - 0.85;
    if (body > 0.2) {
      return nearer(hit, body, HOOD);
    }
    const held = onPhone(q) + d.vec3f(0, 0, THICK);
    const size = d.vec3f(PHONE.width / 2 + BEZEL, PHONE.height / 2 + BEZEL, THICK);
    hit = nearer(hit, sdRoundedBox3d(held, size, 0.0038), PHONES);
    return person(q, hit);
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

  const shadow = (p: d.v3f, sun: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.03);
    for (let i = 0; i < SHADE_STEPS; i++) {
      const near = field(p + sun * t).distance;
      light = std.min(light, (18 * near) / t);
      t += std.clamp(near, 0.02, 1.2);
      if (light < 0.01 || t > 14) {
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
      if (inside < 0 || cover <= 0 || best > end) {
        return d.vec4f();
      }

      const p = origin + dir * best;
      const q = p - d.vec3f(0, BASE, 0);
      const normal = normalAt(p, std.max(best * pixel, 0.0006));
      const sun = eye.$.sun;
      const lamps = 1 / eye.$.exposure;

      if (kind === PHONES) {
        const held = onPhone(q);
        const corner = std.abs(held.xy) - d.vec2f(PHONE.width, PHONE.height) / 2 + CORNER;
        const edge = std.length(std.max(corner, d.vec2f())) - CORNER;
        const glass = std.saturate(0.5 - edge / (best * pixel)) * std.step(0.5, std.dot(normal, face));
        const frame = d.vec3f(0.012) + air.ambient(0, sun.y) * eye.$.exposure * 0.12;
        return d.vec4f(std.mix(frame, screen(held.xy, best * pixel), glass), 1) * cover;
      }
      if (kind === LAMP) {
        return d.vec4f(LAMP_LIGHT * 9, 1) * cover;
      }

      let albedo = d.vec3f(0.05, 0.055, 0.02);
      if (kind === SOIL) {
        const patchy = noise.level(p.xz / 14, 0);
        const blades = noise.level(p.xz / 0.9, std.log2(std.max((best * pixel) / 0.9, 1e-6) * 1024));
        const sand = std.smoothstep(0.75, 0.35, p.y + patchy.x * 0.5);
        const green = std.mix(d.vec3f(0.075, 0.095, 0.03), d.vec3f(0.15, 0.13, 0.05), std.saturate(patchy.y + 0.5));
        albedo = std.mix(green * (1 + blades.x), d.vec3f(0.42, 0.33, 0.22), sand);
      } else if (kind === HOOD) {
        albedo = d.vec3f(0.62, 0.11, 0.045);
      } else if (kind === DENIM) {
        albedo = d.vec3f(0.035, 0.05, 0.1);
      } else if (kind === WOOD) {
        const grain = noise.level(d.vec2f(q.x * 0.4, q.z * 3 + q.y * 3), 2);
        albedo = d.vec3f(0.27, 0.15, 0.075) * (1 + grain.x * 0.6);
      } else if (kind === SHOE) {
        albedo = d.vec3f(0.6, 0.58, 0.54);
      } else if (kind === SKIN) {
        albedo = d.vec3f(0.5, 0.27, 0.17);
      } else if (kind === IRON) {
        albedo = d.vec3f(0.03);
      }

      const lit = std.saturate(std.dot(normal, sun)) * shadow(p + normal * 0.012, sun);
      const direct = air.sunlight(0, sun.y);
      // The same sky that is behind it, gathered from where the surface faces
      const up = std.normalize(normal + d.vec3f(0, 0.55, 0));
      const start = d.vec3f(0, 0.002, 0);
      const open = d.vec3f(up.x, std.abs(up.y) + 0.08, up.z);
      const way = std.normalize(open);
      const none = Veil({ at: 1e9, light: d.vec3f(), opacity: 0 });
      const sky = air.along(start, way, 0, air.span(start, way).y, sun, none, 6).light;
      const crease = std.saturate(field(p + normal * 0.14).distance / 0.14) * 0.75 + 0.25;
      let light = direct * lit + sky * (Math.PI * 0.75 * crease);
      const toLamp = d.vec3f(LAMP_AT) - q;
      const lampFar = std.dot(toLamp, toLamp);
      const lamp = std.saturate(std.dot(normal, toLamp) / std.sqrt(lampFar)) * crease;
      light += LAMP_LIGHT * ((lamp * 3.4 * lamps) / (0.4 + lampFar));
      // The phone's own light on whoever holds it
      const toPhone = middle + face * 0.03 - q;
      const phoneFar = std.dot(toPhone, toPhone);
      const phone = std.saturate(std.dot(normal, toPhone) / std.sqrt(phoneFar)) * std.saturate(-std.dot(face, toPhone) / std.sqrt(phoneFar));
      light += d.vec3f(0.75, 0.86, 1) * ((phone * 0.12 * lamps) / (0.015 + phoneFar));
      let color = (albedo / Math.PI) * light;
      // Light round the edges of what stands before the sun
      const rim = std.pow(1 - std.saturate(-std.dot(normal, dir)), 3) * std.pow(std.saturate(std.dot(dir, sun)), 5);
      if (kind !== SOIL && kind !== IRON) {
        color += direct * (albedo * 0.5 + 0.04) * (rim * 0.9);
      }
      return d.vec4f(color * eye.$.exposure, 1) * cover;
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    label: 'place',
  });
  return { drawing };
}
