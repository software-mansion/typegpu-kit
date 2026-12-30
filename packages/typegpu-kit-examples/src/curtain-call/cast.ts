import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { FLOOR, HAT, type Cast, type Figure } from './act.ts';
import type { V3 } from './math.ts';

/** A performer's joints, with the frame of the head worked out. */
const Body = d.struct({
  hips: d.vec3f,
  scale: d.f32,
  chest: d.vec3f,
  wide: d.f32,
  head: d.vec3f,
  mouth: d.f32,
  face: d.vec3f,
  side: d.vec3f,
  up: d.vec3f,
  gaze: d.vec3f,
  /** Tips of the nose and ears, in the world. */
  nose: d.vec3f,
  hands: d.arrayOf(d.vec4f, 2),
  feet: d.arrayOf(d.vec4f, 2),
  ears: d.arrayOf(d.vec4f, 2),
  girth: d.f32,
  /** 1 while it is in the hat, which hides all below its brim. */
  tucked: d.f32,
  /** A sphere that holds all of it. */
  bounds: d.vec4f,
});
const Troupe = d.struct({
  magician: Body,
  rabbit: Body,
  hatLean: d.f32,
  hatSquash: d.f32,
  /** How far back the hat's table stands. */
  hatBack: d.f32,
});

/** What a point of the cast is made of. */
export const SKIN = 1;
export const COAT = 2;
export const WHITE = 3;
export const BLACK = 4;
export const RED = 5;
export const FUR = 6;
export const PINK = 7;
export const GOLD = 8;
export const EYE = 9;
export const PAPER = 10;

/** Distance to the nearest surface and what it is made of. */
export const Near = d.struct({ far: d.f32, stuff: d.f32 });

const union = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

/** A capsule from `a` to `b` whose radius runs from `r` to `s`. */
const limb = (p: d.v3f, a: d.v3f, b: d.v3f, r: number, s: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.max(std.dot(along, along), 1e-6));
  return std.length(p - a - along * t) - std.mix(r, s, t);
};

/** A disc of radius `r` and half thickness `h` lying level, its rim rounded. */
const disc = (p: d.v3f, r: number, h: number, round: number) => {
  'use gpu';
  const q = d.vec2f(std.length(p.xz) - r + round, std.abs(p.y) - h + round);
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
};

const nearer = tgpu.fn(
  [Near, d.f32, d.f32],
  Near,
)((a, far, stuff) => {
  'use gpu';
  if (far < a.far) {
    return Near({ far, stuff });
  }
  return Near(a);
});

const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (v: V3): V3 => {
  const l = Math.hypot(...v) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

const at = (v: V3) => d.vec3f(...v);
/** A performer's joints as the shader reads them. */
const bodyOf = (f: Figure) => {
  const face = unit(f.face);
  const side = unit(cross([0, 1, 0], face));
  const up = cross(face, side);
  const off = (v: V3) => d.vec4f(f.head[0] + v[0], f.head[1] + v[1], f.head[2] + v[2], 0);
  const joints: V3[] = [f.hips, f.chest, f.head, ...f.hands, ...f.feet];
  const tips = [f.nose, ...f.ears].map((v): V3 => [
    f.head[0] + v[0],
    f.head[1] + v[1],
    f.head[2] + v[2],
  ]);
  const all = [...joints, ...tips];
  const middle = [0, 1, 2].map((k) => {
    const values = all.map((v) => v[k]!);
    return (Math.min(...values) + Math.max(...values)) / 2;
  }) as V3;
  const reach = Math.max(
    ...all.map((v) => Math.hypot(v[0] - middle[0], v[1] - middle[1], v[2] - middle[2])),
  );
  return {
    hips: at(f.hips),
    scale: f.scale,
    chest: at(f.chest),
    wide: f.wide,
    head: at(f.head),
    mouth: f.mouth,
    face: at(face),
    side: at(side),
    up: at(up),
    gaze: at(unit(f.gaze)),
    nose: off(f.nose).xyz,
    hands: f.hands.map((v) => d.vec4f(...v, 0)),
    feet: f.feet.map((v) => d.vec4f(...v, 0)),
    ears: f.ears.map(off),
    girth: f.girth,
    tucked: f.tucked ? 1 : 0,
    bounds: d.vec4f(...middle, reach + 0.2),
  };
};

/** The performers, their hat and its stand, as a distance field posed from the CPU. */
export function createCast(root: TgpuRoot) {
  const troupe = root.createUniform(Troupe);

  const magician = (p: d.v3f) => {
    'use gpu';
    const him = troupe.$.magician;
    const outside = std.length(p - him.bounds.xyz) - him.bounds.w;
    if (outside > 0.12 || him.scale <= 0) {
      return Near({ far: std.select(outside + 0.05, d.f32(1e3), him.scale <= 0), stuff: SKIN });
    }
    const q = p - him.head;
    const local = d.vec3f(std.dot(q, him.side), std.dot(q, him.up), std.dot(q, him.face));
    // Coat: a pear of a man in tails
    let coat = union(
      std.length(p - him.hips) - 0.17 * him.girth,
      std.length(p - him.chest) - 0.125 * him.girth,
      0.16,
    );
    const shoulder = him.side * 0.12 + d.vec3f(0, 0.03, 0);
    const l = him.hands[0].xyz;
    const r = him.hands[1].xyz;
    const swing = d.vec3f(0, -0.05, -0.02);
    const elbowL = (him.chest - shoulder + l) * 0.5 + swing;
    const elbowR = (him.chest + shoulder + r) * 0.5 + swing;
    coat = union(coat, limb(p, him.chest - shoulder, elbowL, 0.055, 0.045), 0.05);
    coat = union(coat, limb(p, elbowL, l, 0.045, 0.045), 0.02);
    coat = union(coat, limb(p, him.chest + shoulder, elbowR, 0.055, 0.045), 0.05);
    coat = union(coat, limb(p, elbowR, r, 0.045, 0.045), 0.02);
    const footL = him.feet[0].xyz;
    const footR = him.feet[1].xyz;
    coat = std.min(coat, limb(p, him.hips - him.side * 0.07, footL, 0.055, 0.042));
    coat = std.min(coat, limb(p, him.hips + him.side * 0.07, footR, 0.055, 0.042));
    let near = Near({ far: coat, stuff: COAT });

    const shirt =
      std.length((p - him.chest - d.vec3f(0, 0.02, 0.055)) * d.vec3f(1.25, 0.8, 1)) - 0.085;
    near = nearer(near, shirt, WHITE);
    const toe = d.vec3f(0, 0, 0.07);
    near = nearer(
      near,
      std.min(limb(p, footL, footL + toe, 0.045, 0.04), limb(p, footR, footR + toe, 0.045, 0.04)),
      BLACK,
    );
    // Gloves, each with a thumb turned to the other
    const thumb = him.side * 0.045 + d.vec3f(0, 0.038, 0.02);
    const other = him.side * -0.045 + d.vec3f(0, 0.038, 0.02);
    const gloves = std.min(
      union(std.length(p - l) - 0.06, std.length(p - l - thumb) - 0.026, 0.012),
      union(std.length(p - r) - 0.06, std.length(p - r - other) - 0.026, 0.012),
    );
    near = nearer(near, gloves, WHITE);

    // Bow tie
    const knot = p - him.chest - d.vec3f(0, 0.115, 0.115);
    const wing = d.vec3f(std.abs(knot.x) - 0.045, knot.yz);
    near = nearer(
      near,
      std.length(wing * d.vec3f(0.8, 1 + std.saturate(0.05 - std.abs(knot.x)) * 14, 1.4)) - 0.034,
      RED,
    );

    // Head: a tall egg with ears, tufts of hair, a moustache and the nose
    const skull = std.length(local * d.vec3f(1, 0.86, 1)) - 0.155;
    const lug = d.vec3f(std.abs(local.x) - 0.155, local.y + 0.01, local.z);
    let skin = union(skull, std.length(lug * d.vec3f(1.2, 0.8, 1)) - 0.034, 0.02);
    const bridge = him.head + him.face * 0.12 - him.up * 0.02;
    skin = union(skin, limb(p, bridge, him.nose, 0.05, 0.036), 0.03);
    skin = union(skin, std.length(p - him.nose) - 0.07, 0.022);
    near = nearer(near, skin, SKIN);
    if (him.mouth > 0.01) {
      // A cry: a dark round mouth, under a moustache that turns down at its ends
      const open = him.mouth;
      const cry =
        (local - d.vec3f(0, -0.115 - 0.012 * open, 0.112)) * d.vec3f(1.15, 1.25 - 0.45 * open, 2.1);
      near = nearer(near, (std.length(cry) - 0.02 - 0.045 * open) * 0.45, BLACK);
      const tongue = (local - d.vec3f(0, -0.15 - 0.014 * open, 0.122)) * d.vec3f(1, 1.5, 1.6);
      near = nearer(near, (std.length(tongue) - 0.034 * open) * 0.6, RED);
    }
    const tuft = d.vec3f(std.abs(local.x) - 0.15, local.y - 0.075, local.z + 0.03);
    const curl = std.min(
      std.length(tuft) - 0.045,
      std.length(tuft - d.vec3f(0.025, -0.045, -0.01)) - 0.04,
    );
    const lip = d.vec3f(
      std.abs(local.x),
      local.y + 0.075 - 0.02 * him.mouth - std.abs(local.x) ** 2 * std.mix(5, -4.5, him.mouth),
      local.z - 0.135 + local.x * local.x * 3,
    );
    const whisker = limb(lip, d.vec3f(0.01, 0, 0), d.vec3f(0.105, 0.012, 0), 0.024, 0.006);
    const brow = d.vec3f(
      std.abs(local.x) - 0.06,
      local.y - 0.115 - him.wide * 0.018,
      local.z - 0.115,
    );
    const brows = limb(brow, d.vec3f(-0.03, 0.006, 0), d.vec3f(0.032, -0.006, -0.02), 0.012, 0.008);
    near = nearer(near, std.min(curl, whisker, brows), BLACK);
    const eye = d.vec3f(std.abs(local.x) - 0.057, local.y - 0.048, local.z - 0.118);
    near = nearer(near, std.length(eye) - 0.036 - 0.01 * std.max(him.wide - 1, 0) * 2, EYE);
    return near;
  };

  const rabbit = (p: d.v3f) => {
    'use gpu';
    const it = troupe.$.rabbit;
    const outside = std.length(p - it.bounds.xyz) - it.bounds.w;
    if (outside > 0.12) {
      return Near({ far: outside + 0.05, stuff: FUR });
    }
    const q = p - it.head;
    const local = d.vec3f(std.dot(q, it.side), std.dot(q, it.up), std.dot(q, it.face));
    let fur = union(
      std.length(p - it.hips) - 0.15 * it.girth,
      std.length(p - it.chest) - 0.105 * it.girth,
      0.12,
    );
    const l = it.hands[0].xyz;
    const r = it.hands[1].xyz;
    fur = union(fur, limb(p, it.chest - it.side * 0.08, l, 0.045, 0.045), 0.03);
    fur = union(fur, limb(p, it.chest + it.side * 0.08, r, 0.045, 0.045), 0.03);
    const footL = it.feet[0].xyz;
    const footR = it.feet[1].xyz;
    const toe = d.vec3f(0, 0, 0.09);
    fur = union(
      fur,
      std.min(limb(p, footL, footL + toe, 0.05, 0.042), limb(p, footR, footR + toe, 0.05, 0.042)),
      0.03,
    );
    const legs = std.min(
      limb(p, it.hips - it.side * 0.06, footL, 0.07, 0.045),
      limb(p, it.hips + it.side * 0.06, footR, 0.07, 0.045),
    );
    fur = union(fur, legs, 0.03);
    const skull = std.length(local * d.vec3f(1, 1.02, 1.05)) - 0.135;
    const cheek = d.vec3f(std.abs(local.x) - 0.04, local.y + 0.045, local.z - 0.1);
    fur = union(fur, union(skull, std.length(cheek) - 0.052, 0.03), 0.04);
    const crown = it.head + it.up * 0.09;
    const one = it.ears[0].xyz;
    const two = it.ears[1].xyz;
    const earL = limb(p, crown - it.side * 0.05, one, 0.03, 0.046);
    const earR = limb(p, crown + it.side * 0.05, two, 0.03, 0.046);
    fur = union(fur, std.min(earL, earR), 0.03);
    let near = Near({ far: fur, stuff: FUR });
    const fore = d.vec3f(0, 0, 0.024);
    const inL = limb(p, crown - it.side * 0.05 + fore, one + fore, 0.012, 0.027);
    const inR = limb(p, crown + it.side * 0.05 + fore, two + fore, 0.012, 0.027);
    const snout = std.length((local - d.vec3f(0, -0.012, 0.148)) * d.vec3f(0.8, 1.2, 1)) - 0.019;
    near = nearer(near, std.min(inL, inR, snout), PINK);
    const pad = d.vec3f(0, 0.008, 0.032);
    near = nearer(near, std.min(std.length(p - l - pad), std.length(p - r - pad)) - 0.024, PINK);
    const eye = d.vec3f(std.abs(local.x) - 0.056, local.y - 0.035, local.z - 0.103);
    near = nearer(near, std.length(eye) - 0.034, EYE);
    const teeth = std.abs(local - d.vec3f(0, -0.095, 0.132)) - d.vec3f(0.017, 0.02, 0.006);
    near = nearer(near, std.length(std.max(teeth, d.vec3f())) - 0.005, WHITE);
    // It takes his bow tie with the stage
    // Under his chin, wherever that is
    const chin = it.head - it.chest;
    const knot =
      (p - it.chest - d.vec3f(0, std.min(chin.y - 0.13, 0.1), 0.112 + chin.z * 0.95)) * 0.74;
    const wing = d.vec3f(std.abs(knot.x) - 0.045, knot.yz);
    return nearer(
      near,
      std.length(wing * d.vec3f(0.8, 1 + std.saturate(0.05 - std.abs(knot.x)) * 14, 1.4)) * 1.3 -
        0.0442,
      RED,
    );
  };

  const home = d.vec3f(...HAT);
  /** The middle of the hat's mouth. */
  const rim = () => {
    'use gpu';
    return home - d.vec3f(0, 0, troupe.$.hatBack);
  };
  /** The hat, mouth up on its stand. */
  const hat = (p: d.v3f) => {
    'use gpu';
    const foot = rim() - d.vec3f(0, 0.27, 0);
    const outside = std.length(p.xz - foot.xz) - 0.36;
    if (outside > 0.1) {
      return Near({ far: outside + 0.02, stuff: BLACK });
    }
    const lean = troupe.$.hatLean;
    let q = p - foot;
    q = d.vec3f(q.x + q.y * lean, q.y * (1 + troupe.$.hatSquash), q.z);
    const flare = 0.165 + q.y * q.y * 0.45;
    const radial = std.length(q.xz);
    const wall = std.max(std.abs(radial - flare) - 0.012, std.abs(q.y - 0.135) - 0.135);
    const brim = disc(q - d.vec3f(0, 0.27, 0), 0.262, 0.014, 0.013);
    const mouth = radial - 0.185;
    let near = Near({ far: std.min(wall, std.max(brim, -mouth)) * 0.85, stuff: BLACK });
    near = nearer(near, disc(q - d.vec3f(0, 0.012, 0), 0.165, 0.012, 0.008), BLACK);
    near = nearer(
      near,
      std.max(std.abs(radial - flare) - 0.018, std.abs(q.y - 0.2) - 0.032) * 0.85,
      RED,
    );
    // A little gilt table
    const top = foot.y - 0.014;
    const stand = std.min(
      disc(p - d.vec3f(foot.x, top, foot.z), 0.27, 0.014, 0.012),
      limb(p, d.vec3f(foot.x, top, foot.z), d.vec3f(foot.x, FLOOR, foot.z), 0.022, 0.03),
      disc(p - d.vec3f(foot.x, FLOOR + 0.02, foot.z), 0.15, 0.02, 0.018),
    );
    return nearer(near, stand, GOLD);
  };

  /** Distance into what the hat hides of whoever is in it: all below its brim but down its mouth. */
  const hidden = (p: d.v3f) => {
    'use gpu';
    const deep = home.y - 0.005 - p.y;
    const out = std.length(p.xz - rim().xz) - 0.165;
    return std.max(std.min(deep, out), deep - 0.24);
  };

  const field = (p: d.v3f) => {
    'use gpu';
    let near = hat(p);
    const behind = hidden(p);
    const him = magician(p);
    near = nearer(
      near,
      std.select(him.far, std.max(him.far, behind), troupe.$.magician.tucked > 0.5),
      him.stuff,
    );
    const it = rabbit(p);
    return nearer(
      near,
      std.select(it.far, std.max(it.far, behind), troupe.$.rabbit.tucked > 0.5),
      it.stuff,
    );
  };

  /** Linear colour of what a point is made of. */
  const paint = (p: d.v3f, stuff: number) => {
    'use gpu';
    const him = troupe.$.magician;
    if (stuff < SKIN + 0.5) {
      const nose = 1 - std.smoothstep(0.068, 0.12, std.distance(p, him.nose));
      const q = p - him.head;
      const cheek =
        1 -
        std.smoothstep(
          0.02,
          0.07,
          std.distance(
            d.vec3f(std.abs(std.dot(q, him.side)), std.dot(q, him.up), std.dot(q, him.face)),
            d.vec3f(0.1, -0.03, 0.12),
          ),
        );
      return std.mix(
        d.vec3f(0.86, 0.5, 0.33),
        d.vec3f(0.9, 0.06, 0.05),
        std.max(nose, cheek * 0.35),
      );
    }
    if (stuff < COAT + 0.5) return d.vec3f(0.018, 0.075, 0.095);
    if (stuff < WHITE + 0.5) return d.vec3f(0.86, 0.82, 0.74);
    if (stuff < BLACK + 0.5) return d.vec3f(0.016, 0.013, 0.02);
    if (stuff < RED + 0.5) return d.vec3f(0.6, 0.02, 0.035);
    if (stuff < FUR + 0.5) return d.vec3f(0.84, 0.8, 0.74);
    if (stuff < PINK + 0.5) return d.vec3f(0.9, 0.3, 0.32);
    if (stuff < GOLD + 0.5) return d.vec3f(0.85, 0.46, 0.12);
    if (stuff < EYE + 0.5) {
      const his = std.distance(p, him.head) < std.distance(p, troupe.$.rabbit.head);
      const head = std.select(troupe.$.rabbit.head, him.head, his);
      const side = std.select(troupe.$.rabbit.side, him.side, his);
      const up = std.select(troupe.$.rabbit.up, him.up, his);
      const face = std.select(troupe.$.rabbit.face, him.face, his);
      const gaze = std.select(troupe.$.rabbit.gaze, him.gaze, his);
      const wide = std.select(troupe.$.rabbit.wide, him.wide, his);
      const q = p - head;
      const sign = std.select(d.f32(-1), d.f32(1), std.dot(q, side) > 0);
      const place = std.select(d.vec3f(0.056, 0.035, 0.103), d.vec3f(0.057, 0.048, 0.118), his);
      const ball = head + side * (place.x * sign) + up * place.y + face * place.z;
      const out = std.normalize(p - ball);
      const lid = std.dot(out, up);
      const shut = wide * 1.9 - 1;
      if (lid > shut) return std.select(d.vec3f(0.8, 0.76, 0.7), d.vec3f(0.8, 0.44, 0.3), his);
      const seen = std.dot(out, std.normalize(gaze + face * 0.6));
      const small = std.select(d.f32(0.7), d.f32(0.86), wide > 1.05);
      if (seen > small) return d.vec3f(0.012, 0.009, 0.014);
      return d.vec3f(0.9, 0.88, 0.84);
    }
    return d.vec3f(0.95, 0.86, 0.6);
  };

  return {
    troupe,
    field,
    paint,
    pose(cast: Cast) {
      troupe.write({
        magician: bodyOf(cast.magician),
        rabbit: bodyOf(cast.rabbit),
        hatLean: cast.hat.lean,
        hatSquash: cast.hat.squash,
        hatBack: cast.back,
      });
    },
  };
}

export type Players = ReturnType<typeof createCast>;
