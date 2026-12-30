import { cameras, passes, pipelines, text, type Font } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { opSmoothUnion, sdBox2d, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot, type TgpuTextureView } from 'typegpu';
import { PITCH } from './reel.ts';

/** World units from the board's lower edge to the floor. */
export const DROP = 2.6;
/** The sign over the board: how far its middle is above the board's edge, and its height. */
export const SIGN = { up: 3, height: 3.4 };
/** The casing round the modules, in world units. */
const CASING = 0.55;
/** How far behind the board's face the wall is. */
const WALL = -2.4;
/** Rays a floor pixel gathers its reflection with. */
const RAYS = 10;
/** Quads for people: each stands and is mirrored in the floor. */
const PEOPLE = 7;

const SIGN_LIGHT = d.vec3f(1.45, 0.47, 0.04);
const LAMPS = d.vec3f(1, 0.86, 0.66);
const DUSK = d.vec3f(0.1, 0.2, 0.3);

const Room = d.struct({
  /** Half the board's size, in world units. */
  half: d.vec2f,
  /** Modules across and down. */
  grid: d.vec2f,
  signHalf: d.f32,
  seconds: d.f32,
  /** How bright the sign burns. */
  sign: d.f32,
  /** How struck the people are, from 0 to 1. */
  awe: d.f32,
});

/** Who stands where: across the hall and out from the board, in world units, and their height. */
const CROWD: readonly (readonly [x: number, z: number, height: number, kind: number])[] = [
  [-0.78, 26, 6.3, 0],
  [-0.47, 10, 5.8, 1],
  [-0.41, 10.4, 3.7, 2],
  [0.13, 9, 6.3, 3],
  [0.52, 8, 6, 4],
  [0.6, 8.6, 6.4, 0],
  [0.62, 29, 6.6, 3],
];

const limb = (p: d.v2f, a: d.v2f, b: d.v2f, ra: number, rb: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - std.mix(ra, rb, t);
};

/** The hand of the one who films it, which rises with the phone. */
const handOf = (awe: number) => {
  'use gpu';
  return std.mix(d.vec2f(0.14, 0.46), d.vec2f(0.17, 0.99), awe);
};

const person = (p: d.v2f, kind: number, sway: number, awe: number) => {
  'use gpu';
  const q = d.vec2f(p.x - sway * p.y * p.y, p.y);
  let shape = std.length((q - d.vec2f(0.004, 0.925)) * d.vec2f(1.12, 0.92)) - 0.062;
  shape = opSmoothUnion(shape, limb(q, d.vec2f(0, 0.87), d.vec2f(0, 0.8), 0.03, 0.045), 0.02);
  const hips = std.select(d.f32(0.082), d.f32(0.125), kind === 1 || kind === 3);
  const hem = std.select(d.f32(0.5), d.f32(0.34), kind === 1 || kind === 3);
  shape = opSmoothUnion(shape, limb(q, d.vec2f(0, 0.735), d.vec2f(0, hem), 0.092, hips), 0.03);
  shape = std.min(shape, limb(q, d.vec2f(-0.045, 0.45), d.vec2f(-0.06, 0.03), 0.052, 0.03));
  shape = std.min(shape, limb(q, d.vec2f(0.05, 0.45), d.vec2f(0.075, 0.03), 0.052, 0.03));
  shape = std.min(shape, limb(q, d.vec2f(-0.095, 0.75), d.vec2f(-0.135, 0.45), 0.034, 0.024));
  if (kind === 0) {
    // A case on wheels, held by its handle
    shape = std.min(shape, limb(q, d.vec2f(0.095, 0.75), d.vec2f(0.17, 0.46), 0.034, 0.022));
    shape = std.min(shape, limb(p, d.vec2f(0.17, 0.46), d.vec2f(0.24, 0.3), 0.008, 0.008));
    shape = std.min(shape, sdRoundedBox2d(p - d.vec2f(0.265, 0.17), d.vec2f(0.085, 0.14), 0.02));
  } else if (kind === 2) {
    // A child, who points at it
    shape = std.min(shape, std.length(q - d.vec2f(0, 0.9)) - 0.1);
    shape = std.min(
      shape,
      limb(
        q,
        d.vec2f(0.09, 0.72),
        std.mix(d.vec2f(0.15, 0.4), d.vec2f(0.3, 0.98), awe),
        0.038,
        0.026,
      ),
    );
  } else if (kind === 4) {
    shape = std.min(shape, limb(q, d.vec2f(0.095, 0.75), handOf(awe), 0.034, 0.024));
    shape = std.min(shape, sdRoundedBox2d(q - d.vec2f(0.02, 0.66), d.vec2f(0.1, 0.13), 0.05));
  } else {
    shape = std.min(shape, limb(q, d.vec2f(0.095, 0.75), d.vec2f(0.12, 0.45), 0.034, 0.024));
    shape = std.min(shape, sdRoundedBox2d(q - d.vec2f(0.145, 0.33), d.vec2f(0.07, 0.085), 0.02));
  }
  return shape;
};

const Standing = d.struct({ position: d.vec4f, at: d.vec2f, who: d.u32, mirrored: d.u32 });

export type Hall = ReturnType<typeof createHall>;

/** The hall round the board: its wall, polished floor and lit sign, and the people looking up. */
export function createHall(
  root: TgpuRoot,
  font: Font,
  glow: TgpuTextureView<d.WgslTexture2d<d.F32>>,
  [glowWide, glowHigh]: readonly [number, number],
) {
  const hall = root.createUniform(Room);
  const crowd = root.createReadonly(
    d.arrayOf(d.vec4f, PEOPLE),
    CROWD.map((one) => d.vec4f(...one)),
  );
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** The light that leaves the board's plane at a point, blurred to a module. */
  const frontAt = (at: d.v2f) => {
    'use gpu';
    const half = hall.$.half;
    const sign = sdRoundedBox2d(
      at - d.vec2f(0, half.y + SIGN.up),
      d.vec2f(hall.$.signHalf, SIGN.height / 2),
      0.3,
    );
    if (sign < 0) return SIGN_LIGHT * hall.$.sign;
    const inside = sdBox2d(at, half);
    if (inside > CASING) return d.vec3f(0.008, 0.012, 0.018);
    if (inside > 0) return d.vec3f(0.01);
    const cell = ((at / half) * d.vec2f(0.5, -0.5) + 0.5) * hall.$.grid;
    const uv = std.clamp(cell, d.vec2f(0.5), hall.$.grid - 0.5) / d.vec2f(glowWide, glowHigh);
    return std.textureSampleLevel(glow.$, sampler.$, uv, 0).xyz * 0.36 + 0.015;
  };

  const wallAt = (at: d.v2f) => {
    'use gpu';
    const half = hall.$.half;
    const panel = d.vec2f(9.2, 6.4);
    const cell = at / panel;
    const seam = std.abs(std.fract(cell) - 0.5) * panel;
    const joint = std.smoothstep(0.02, 0.09, std.min(panel.x / 2 - seam.x, panel.y / 2 - seam.y));
    randf.seed2(std.floor(cell) * 0.013 + 0.5);
    const tone = 0.8 + 0.4 * randf.sample();
    // Washed by the sign and the lamps, and by the dusk from the left
    const sign = std.length(
      std.max(std.abs(at - d.vec2f(0, half.y + SIGN.up)) - d.vec2f(hall.$.signHalf, 1), d.vec2f()),
    );
    const wash = SIGN_LIGHT * (0.05 * hall.$.sign * std.exp(-sign * 0.2));
    const lamps = LAMPS * 0.028 * std.exp(-std.max(half.y + 8 - at.y, 0) * 0.05);
    const dusk = DUSK * 0.12 * std.exp(-std.max(at.x + half.x * 1.35, 0) * 0.06);
    const side = std.max(std.abs(at.x) - half.x, std.abs(at.y) - half.y);
    const shadow = std.mix(0.25, 1, std.smoothstep(0, 4, side));
    return (wash + lamps + dusk + 0.004) * tone * (0.35 + 0.65 * joint) * shadow;
  };

  const room = passes.drawing({
    label: 'hall',
    ...passes.fullScreen,
    only: 'color',
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
    pixelOf: ({ uv }) => {
      'use gpu';
      const half = hall.$.half;
      const camera = cameras.current.$;
      const ray = cameras.rayOf(camera, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
      const floor = -half.y - DROP;
      const toWall = (WALL - ray.origin.z) / ray.direction.z;
      const toFloor = (floor - ray.origin.y) / ray.direction.y;
      const front = ray.origin.xy + ray.direction.xy * (-ray.origin.z / ray.direction.z);
      const pixel = std.max(std.fwidth(front.y), 1e-4);

      if (toFloor > 0 && toFloor < toWall) {
        const at = ray.origin + ray.direction * toFloor;
        const grazing = std.pow(1 - std.saturate(-ray.direction.y), 5);
        const mirror = 0.42 + 0.58 * grazing;
        randf.seed2(uv + 0.13);
        const start = randf.sample();
        let sum = d.vec3f();
        for (let i = 0; i < RAYS; i++) {
          // Polished stone smears a reflection along the view
          const spread = (d.f32(i) + start) / RAYS - 0.5;
          const tilt = d.vec3f((randf.sample() - 0.5) * 0.035, 0, spread * 0.11);
          const out = std.normalize(ray.direction * d.vec3f(1, -1, 1) + tilt);
          const reach = -at.z / std.min(out.z, -0.01);
          const hit = at.xy + out.xy * reach;
          sum += std.min(frontAt(hit), d.vec3f(1.6)) * std.saturate(1.25 - reach * 0.012);
        }
        const slab = d.vec2f(at.x, at.z) / 7;
        const seam =
          std.min(std.abs(std.fract(slab.x) - 0.5), std.abs(std.fract(slab.y) - 0.5)) * 7;
        const joint = 0.55 + 0.45 * std.smoothstep(0, 0.12 + toFloor * 0.002, seam);
        const stone = d.vec3f(0.006, 0.009, 0.013) + LAMPS * 0.02 * std.exp(-at.z * 0.04);
        return d.vec4f(((sum / RAYS) * mirror + stone) * joint, 1);
      }

      const signed = sdRoundedBox2d(
        front - d.vec2f(0, half.y + SIGN.up),
        d.vec2f(hall.$.signHalf, SIGN.height / 2),
        0.3,
      );
      const casing = sdRoundedBox2d(front, half + CASING, 0.12);
      let color = wallAt(ray.origin.xy + ray.direction.xy * toWall);
      const steel =
        d.vec3f(0.016, 0.018, 0.022) +
        LAMPS * 0.05 * std.saturate(1 - std.abs(casing + 0.06) / 0.06);
      color = std.mix(color, steel, std.saturate(0.5 - casing / pixel));
      // Tubes behind the sign's face light it unevenly
      const tubes = 0.86 + 0.14 * std.cos((front.y - half.y - SIGN.up) * 4.2);
      const face = SIGN_LIGHT * hall.$.sign * tubes * std.smoothstep(0.02, 0.5, 0.12 - signed);
      color = std.mix(color, face, std.saturate(0.5 - (signed + 0.12) / pixel));
      const rim = std.saturate(0.5 - (std.abs(signed + 0.06) - 0.06) / pixel);
      color = std.mix(color, d.vec3f(0.02), rim);
      return d.vec4f(color, 1);
    },
  });

  const letters = text.create(root, font, {
    capacity: 1,
    length: 16,
    label: 'sign',
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0.02));
    },
  });
  letters.labels.patch({ 0: { color: d.vec4f(0.012, 0.008, 0.004, 1) } });

  const people = passes.drawing({
    label: 'people',
    draw: (pass) => {
      pass.draw(6, PEOPLE * 2);
    },
    Vertex: Standing,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const who = std.intdiv(instanceIndex, 2);
      const mirrored = instanceIndex % 2;
      const k = std.select(vertexIndex, 6 - vertexIndex, vertexIndex > 2);
      const unit = d.vec2f(d.f32(k & 1), d.f32((k >>> 1) & 1));
      const place = crowd.$[who];
      const at = d.vec2f((unit.x - 0.5) * 1.1, unit.y * 1.16 - 0.06);
      const up = std.select(at.y, -at.y, mirrored === 1) * place.z;
      const floor = -hall.$.half.y - DROP;
      return Standing({
        position: cameras.toClip(
          d.vec3f(place.x * std.max(hall.$.half.x, 14) + at.x * place.z, floor + up, place.y),
        ),
        at,
        who,
        mirrored,
      });
    },
    pixelOf: ({ at, who, mirrored }) => {
      'use gpu';
      const w = d.f32(who);
      const sway = 0.012 * std.sin(hall.$.seconds * (0.5 + w * 0.07) + w * 2.1);
      const kind = d.u32(crowd.$[who].w);
      const awe = std.smoothstep(0, 1, hall.$.awe);
      const shape = person(at, kind, sway, awe);
      const far = d.f32(mirrored);
      const blur = 0.006 + 0.03 * far * (0.3 + at.y);
      const cover = std.smoothstep(blur, -blur, shape) * (1 - 0.5 * far);
      // The board lights their outlines
      const rim = std.smoothstep(-0.022, 0, shape) * std.smoothstep(0.45, 1, at.y);
      const color = d.vec3f(0.003, 0.004, 0.006) + d.vec3f(0.07, 0.055, 0.036) * rim * (1 - far);
      if (kind === 4) {
        // The screen of a phone held up to film it
        const held = at - handOf(awe) - d.vec2f(0, 0.05);
        const phone = sdRoundedBox2d(held, d.vec2f(0.05, 0.075), 0.008);
        if (phone < 0 && awe > 0.3) {
          const edge = std.smoothstep(-0.004, -0.012, phone);
          const seen = 0.5 + 0.5 * std.sin(held.x * 160) * std.sin(held.y * 120);
          return d.vec4f(d.vec3f(0.5, 0.42, 0.28) * edge * (0.35 + seen) * (1 - 0.8 * far), 1);
        }
      }
      return d.vec4f(color * cover, cover);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
  });

  return {
    room,
    letters: letters.drawing,
    people,

    /** Fits the hall to a board. */
    fit(columns: number, rows: number) {
      const half = d.vec2f((columns * PITCH.x) / 2, rows / 2);
      const em = 2.5;
      const { width } = letters.write(0, 'DEPARTURES', { em, tracking: 0.12 });
      hall.patch({ half, grid: d.vec2f(columns, rows), signHalf: width / 2 + 1.6 });
      letters.labels.patch({ 0: { position: d.vec3f(0, half.y + SIGN.up, 0) } });
    },

    update(seconds: number, sign: number, awe: number) {
      hall.patch({ seconds, sign, awe });
    },
  };
}
