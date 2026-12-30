// The beaver: a distance field of simple shapes in a fur coat, marched inside its bounding box and
// posed by the CPU

import { cameras, passes, shading } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin3d } from '@typegpu/noise';
import { opSmoothUnion, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { roomIn } from './land.ts';

/** Its height in world units, without the hat. */
export const TALL = 1.92;
/** How much larger its head is than a real beaver's. */
export const HEAD = 1.3;
/** The box round it in its own units: middle height and half size. */
const BOX = { middle: 0.68, half: d.vec3f(0.68, 0.8, 0.72) } as const;

export const Pose = d.struct({
  /** From the world into its own frame, a unit tall, feet on y = 0 and facing +z. */
  body: d.mat4x4f,
  /** From its own frame into the head's and the tail's. */
  head: d.mat4x4f,
  tail: d.mat4x4f,
  /** Hips and chest, with their radii. */
  hips: d.vec4f,
  chest: d.vec4f,
  /** Shoulder, elbow and hand, left on the screen first. */
  arms: d.arrayOf(d.vec4f, 6),
  feet: d.arrayOf(d.vec4f, 2),
  /** Lids down, mouth open, brows down or up, and cheeks up. */
  face: d.vec4f,
  /** Where the eyes look, across and up; then the hat's lift, and how wet its coat is. */
  look: d.vec4f,
});

const Corner = d.struct({ position: d.vec4f, world: d.vec3f });
const Marched = d.struct({ color: d.vec4f, depth: d.f32 });
/** What a point belongs to: distance, which part, and where on that part. */
const Part = d.struct({ away: d.f32, kind: d.i32, at: d.vec3f });

const FUR = 0;
const PAW = 1;
const TAIL = 2;
const TOOTH = 3;
const EYE = 4;
const NOSE = 5;
const HAT = 6;
const MOUTH = 7;
const BROW = 8;

const STEPS = 56;
/** Steps enough for a shadow. */
const SHADOW_STEPS = 26;
const HIT = 0.0011;

const COAT = [d.vec3f(0.17, 0.062, 0.022), d.vec3f(0.44, 0.19, 0.07)] as const;
const BELLY = d.vec3f(0.62, 0.36, 0.17);
const SKIN = d.vec3f(0.075, 0.035, 0.022);
const ENAMEL = d.vec3f(0.98, 0.83, 0.5);
const YELLOW = d.vec3f(1, 0.56, 0.008);

const capsule = (p: d.v3f, a: d.v3f, b: d.v3f, radius: number) => {
  'use gpu';
  const pa = p - a;
  const ba = b - a;
  const h = std.saturate(std.dot(pa, ba) / std.max(std.dot(ba, ba), 1e-6));
  return std.length(pa - ba * h) - radius;
};

/** Close to an ellipsoid's distance. */
const ellipsoid = (p: d.v3f, size: d.v3f) => {
  'use gpu';
  const k0 = std.length(p / size);
  const k1 = std.length(p / (size * size));
  return (k0 * (k0 - 1)) / std.max(k1, 1e-4);
};

const strandsAt = (p: d.v3f, h: d.v3f) => {
  'use gpu';
  // The coat hangs down, so its strands are long that way
  const q = std.select(p, h * HEAD + d.vec3f(3, 0, 0), h.y > -0.17);
  return (
    perlin3d.sample(q * d.vec3f(38, 11, 38)) * 0.65 +
    perlin3d.sample(q * d.vec3f(80, 24, 80)) * 0.35
  );
};

const tailOf = (t: d.v3f) => {
  'use gpu';
  // A paddle, narrow at the root and round at the end, that thins towards its rim
  const along = std.saturate(-t.z / 0.62);
  const wide = std.mix(0.075, 0.185, std.smoothstep(0, 0.55, along));
  const q = d.vec3f(t.x, t.y, t.z + 0.34);
  const plate = ellipsoid(q, d.vec3f(wide, 0.042, 0.36));
  return plate * 0.7;
};

export function createBeaver(root: TgpuRoot, { noise }: { noise: { inject(): Inject } }) {
  const pose = root.createUniform(Pose);

  const headAt = (p: d.v3f) => {
    'use gpu';
    return (pose.$.head * d.vec4f(p, 1)).xyz;
  };
  const tailAt = (p: d.v3f) => {
    'use gpu';
    return (pose.$.tail * d.vec4f(p, 1)).xyz;
  };

  /** Everything under fur, without the fur. */
  const skinOf = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    const hips = pose.$.hips;
    const chest = pose.$.chest;
    let body = ellipsoid(p - hips.xyz, d.vec3f(1.06, 1.05, 0.98) * hips.w);
    body = opSmoothUnion(body, sdSphere(p - chest.xyz, chest.w), 0.14);
    for (const k of tgpu.unroll([0, 1])) {
      const foot = pose.$.feet[k].xyz;
      const knee = std.mix(foot, hips.xyz, 0.42) + d.vec3f(foot.x * 0.42, 0.03, 0.07);
      body = opSmoothUnion(body, sdSphere(p - knee, 0.115), 0.07);
      const shoulder = pose.$.arms[k * 3].xyz;
      const elbow = pose.$.arms[k * 3 + 1].xyz;
      const hand = pose.$.arms[k * 3 + 2].xyz;
      const arm = std.min(capsule(p, shoulder, elbow, 0.066), capsule(p, elbow, hand, 0.052));
      body = opSmoothUnion(body, arm, 0.05);
    }
    const m = d.vec3f(std.abs(h.x), h.yz);
    let head = ellipsoid(m - d.vec3f(0, 0.045, 0), d.vec3f(0.212, 0.19, 0.195));
    // Cheeks, which rise when it smiles, and a blunt muzzle
    const cheek = d.vec3f(0.088, -0.045 + pose.$.face.w * 0.018, 0.105);
    head = opSmoothUnion(head, sdSphere(m - cheek, 0.098 + pose.$.face.w * 0.008), 0.05);
    head = opSmoothUnion(
      head,
      ellipsoid(m - d.vec3f(0, -0.012, 0.165), d.vec3f(0.08, 0.066, 0.075)),
      0.04,
    );
    // The chin drops as the mouth opens
    const chin = d.vec3f(0, -0.085 - pose.$.face.y * 0.095, 0.128);
    head = opSmoothUnion(head, ellipsoid(m - chin, d.vec3f(0.072, 0.042, 0.07)), 0.035);
    head = opSmoothUnion(head, sdSphere(m - d.vec3f(0.186, 0.125, -0.035), 0.043), 0.03);
    return opSmoothUnion(body, head * HEAD, 0.055);
  };

  const furry = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    let skin = skinOf(p, h);
    if (skin < 0.025) {
      skin -= strandsAt(p, h) * 0.0125 * (1 - pose.$.look.w * 0.6);
    }
    return skin;
  };

  /** Hat: a dome over a brim, with three ribs. */
  const hatOf = (h: d.v3f) => {
    'use gpu';
    const p = h - d.vec3f(0, 0.17 + pose.$.look.z, -0.012);
    const dome = std.max(ellipsoid(p, d.vec3f(0.205, 0.165, 0.215)), -p.y);
    const brim = ellipsoid(p - d.vec3f(0, 0.004, 0.035), d.vec3f(0.243, 0.019, 0.275));
    const beside = std.min(std.abs(p.x), std.abs(std.abs(p.x) - 0.095));
    // Rounded over, so the ribs swell out of the dome
    const rib = std.max(
      opSmoothUnion(ellipsoid(p, d.vec3f(0.22, 0.184, 0.23)) * -1, 0.014 - beside, 0.016) * -1,
      -p.y,
    );
    return opSmoothUnion(opSmoothUnion(dome, brim, 0.02), rib, 0.012);
  };

  /** The nearest part that has no fur. */
  const partsOf = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    const part = Part({ away: 10, kind: FUR, at: h });
    for (const k of tgpu.unroll([0, 1])) {
      const hand = pose.$.arms[k * 3 + 2].xyz;
      const q = p - hand;
      const palm = opSmoothUnion(
        sdSphere(q, 0.055),
        std.min(
          sdSphere(q - d.vec3f(-0.034, 0.028, 0.03), 0.024),
          std.min(
            sdSphere(q - d.vec3f(0, 0.036, 0.036), 0.024),
            sdSphere(q - d.vec3f(0.034, 0.028, 0.03), 0.024),
          ),
        ),
        0.018,
      );
      if (palm < part.away) {
        part.away = palm;
        part.kind = PAW;
      }
      // Webbed feet, scalloped at the toes
      const f = p - pose.$.feet[k].xyz;
      const toes = 1 - 0.13 * std.abs(std.sin(f.x * 46)) * std.smoothstep(0.02, 0.12, f.z);
      const foot =
        ellipsoid(f - d.vec3f(0, 0.004, 0.05), d.vec3f(0.098, 0.036, 0.145 * toes)) * 0.8;
      if (foot < part.away) {
        part.away = foot;
        part.kind = PAW;
      }
    }
    const t = tailAt(p);
    const tail = tailOf(t);
    if (tail < part.away) {
      part.away = tail;
      part.kind = TAIL;
      part.at = d.vec3f(t);
    }

    const m = d.vec3f(std.abs(h.x), h.yz);
    const jaw = pose.$.face.y;
    const gape =
      ellipsoid(
        m - d.vec3f(0, -0.092 - jaw * 0.05, 0.176),
        d.vec3f(0.05 + pose.$.face.w * 0.018, 0.014 + jaw * 0.062, 0.036),
      ) * HEAD;
    if (gape < part.away) {
      part.away = gape;
      part.kind = MOUTH;
      part.at = d.vec3f(h);
    }
    // Two proud incisors, a hair apart
    const b = std.abs(m - d.vec3f(0.0265, -0.108, 0.224)) - d.vec3f(0.018, 0.037, 0.004);
    const tooth =
      (std.length(std.max(b, d.vec3f())) + std.min(std.max(b.x, std.max(b.y, b.z)), 0) - 0.0065) *
      HEAD;
    if (tooth < part.away) {
      part.away = tooth;
      part.kind = TOOTH;
      part.at = d.vec3f(h);
    }
    const nose = ellipsoid(m - d.vec3f(0, 0.024, 0.236), d.vec3f(0.041, 0.028, 0.026)) * HEAD;
    if (nose < part.away) {
      part.away = nose;
      part.kind = NOSE;
      part.at = d.vec3f(h);
    }
    const eye = sdSphere(m - d.vec3f(0.077, 0.083, 0.17), 0.041) * HEAD;
    if (eye < part.away) {
      part.away = eye;
      part.kind = EYE;
      part.at = d.vec3f(h);
    }
    const angry = pose.$.face.z;
    const brow =
      capsule(
        m,
        d.vec3f(0.034, 0.138 - angry * 0.024, 0.207),
        d.vec3f(0.118, 0.136 + angry * 0.012, 0.172),
        0.0125,
      ) * HEAD;
    if (brow < part.away) {
      part.away = brow;
      part.kind = BROW;
    }
    const hat = hatOf(h) * HEAD * 0.9;
    if (hat < part.away) {
      part.away = hat;
      part.kind = HAT;
      part.at = d.vec3f(h);
    }
    return part;
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const h = headAt(p);
    if (passes.depthOnly.$) {
      return std.min(skinOf(p, h), std.min(hatOf(h) * HEAD * 0.9, tailOf(tailAt(p))));
    }
    return std.min(furry(p, h), partsOf(p, h).away);
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0018;
    return std.normalize(
      e.xyy * field(p + e.xyy) +
        e.yyx * field(p + e.yyx) +
        e.yxy * field(p + e.yxy) +
        e.xxx * field(p + e.xxx),
    );
  };

  const shadeAt = (p: d.v3f, world: d.v3f, turn: d.m4x4f) => {
    'use gpu';
    const h = headAt(p);
    const part = partsOf(p, h);
    const skin = furry(p, h);
    const local = normalAt(p);
    // The body's frame is turned and scaled alike in every direction
    const normal = std.normalize((std.transpose(turn) * d.vec4f(local, 0)).xyz);
    const view = cameras.towards(cameras.current.$, world);
    const env = shading.settings();
    const sun = shading.towardsSun();
    const sunlit = shading.sunShare(shading.pointAt(world, normal));
    const facing = std.saturate(std.dot(normal, view));
    const half = std.normalize(view + sun);
    const nh = std.saturate(std.dot(normal, half));

    // How close other parts crowd the point
    let open = d.f32(0);
    for (const k of tgpu.unroll([1, 2, 3])) {
      const out = k * 0.045;
      open += (out - field(p + local * out)) * (0.55 / k);
    }
    const ambient = std.exp(std.max(open, 0) * -7);
    const sky =
      std.mix(env.skyBottom, env.skyTop, normal.y * 0.5 + 0.5) * (env.skyIntensity * ambient);
    const lambert = std.dot(normal, sun);
    const beam = env.sunColor * (env.sunIntensity * 0.318 * sunlit);

    if (skin < part.away) {
      const strand = strandsAt(p, h);
      const inHead = h.y > -0.16;
      const mask = std.select(
        std.smoothstep(0.02, 0.16, p.z - pose.$.hips.z) *
          std.smoothstep(0.17, 0.08, std.abs(p.x)) *
          0.85,
        std.smoothstep(0.115, 0.2, h.z) * std.smoothstep(0.055, -0.02, h.y) * 0.9,
        inHead,
      );
      let color = std.mix(COAT[0], COAT[1], std.saturate(0.54 + strand * 1.05));
      color = std.mix(color, BELLY * (0.8 + strand * 0.8), mask);
      color = color * std.mix(1, 0.5, pose.$.look.w * std.smoothstep(0.5, 0.2, p.y));
      // Light leaks through a coat's edge
      const wrapped = std.saturate((lambert + 0.28) / 1.28);
      const sheen = std.pow(1 - facing, 3) * (0.35 + 0.65 * std.saturate(lambert + 0.4));
      return (
        color * (beam * wrapped + sky) +
        d.vec3f(1, 0.62, 0.32) * (sheen * 0.42 * (0.35 + sunlit)) * ambient +
        beam * (std.pow(nh, 14) * 0.05)
      );
    }

    let color = d.vec3f(SKIN);
    let gloss = d.f32(0.25);
    let power = d.f32(24);
    if (part.kind === TAIL) {
      // Scales in a diamond weave
      const t = part.at;
      const u = d.vec2f(t.x + t.z, t.x - t.z) * 26;
      const scale = std.abs(std.fract(u) - 0.5);
      const groove = std.smoothstep(0.4, 0.49, std.max(scale.x, scale.y));
      color = std.mix(d.vec3f(0.15, 0.082, 0.055), d.vec3f(0.03, 0.016, 0.012), groove);
      gloss = 0.5;
    }
    if (part.kind === TOOTH) {
      color = d.vec3f(ENAMEL);
      gloss = 0.7;
      power = 90;
    }
    if (part.kind === NOSE) {
      color = d.vec3f(0.018, 0.012, 0.012);
      gloss = 1;
      power = 60;
    }
    if (part.kind === MOUTH) {
      color = std.mix(
        d.vec3f(0.022, 0.004, 0.004),
        d.vec3f(0.42, 0.075, 0.065),
        std.smoothstep(-0.158, -0.18, part.at.y),
      );
      gloss = 0.1;
    }
    if (part.kind === BROW) {
      color = COAT[0] * 0.45;
      gloss = 0;
    }
    if (part.kind === HAT) {
      color = d.vec3f(YELLOW);
      gloss = 1;
      power = 160;
    }
    if (part.kind === EYE) {
      const m = part.at;
      const side = std.sign(m.x);
      const from = std.normalize(m - d.vec3f(0.077 * side, 0.083, 0.17));
      // A touch cross-eyed, so both eyes meet yours
      const gaze = std.normalize(d.vec3f(pose.$.look.x - side * 0.1, pose.$.look.y, 1));
      const off = std.acos(std.clamp(std.dot(from, gaze), -1, 1));
      color = std.mix(
        d.vec3f(0.012, 0.007, 0.006),
        d.vec3f(0.95, 0.93, 0.88),
        std.smoothstep(0.56, 0.62, off),
      );
      const glance = std.acos(
        std.clamp(std.dot(from, std.normalize(gaze + d.vec3f(-0.24, 0.3, 0))), -1, 1),
      );
      color = std.mix(d.vec3f(2.4), color, std.smoothstep(0.13, 0.19, glance));
      // They hold their own under the hat's brim
      color += color * 0.3;
      gloss = 1;
      power = 300;
      const lid = std.mix(0.9, -1.05, pose.$.face.x);
      const shut = std.max(
        std.step(lid, from.y),
        std.step(from.y, std.mix(-1.1, -0.3, pose.$.face.w)),
      );
      if (shut > 0.5) {
        // Shut, the lids meet in a dark curve
        const seam = std.abs(from.y + 0.42 - from.x * from.x * 0.5);
        const closed = std.smoothstep(0.75, 0.95, pose.$.face.x);
        color = std.mix(COAT[0], COAT[1], 0.35);
        color = std.mix(color, COAT[0] * 0.12, std.smoothstep(0.17, 0.08, seam) * closed);
        gloss = 0;
      }
    }
    const fresnel = (0.04 + 0.7 * std.pow(1 - facing, 5)) * gloss * ambient;
    const mirror = roomIn(std.reflect(view * -1, normal)) * fresnel;
    return (
      color * (beam * std.saturate(lambert) + sky) +
      mirror +
      beam * (std.pow(nh, power) * gloss * power * 0.011)
    );
  };

  const drawing = passes
    .drawing({
      label: 'beaver',
      primitive: { cullMode: 'front' },
      Vertex: Corner,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        // A box from the bits of 14 strip corners, drawn as triangles
        const strip = std.intdiv(vertexIndex, 3) + (vertexIndex % 3);
        const flip = std.intdiv(vertexIndex, 3) % 2;
        const corner = std.select(
          strip,
          std.intdiv(vertexIndex, 3) + 2 - (vertexIndex % 3),
          flip === 1,
        );
        const bit = d.u32(1) << corner;
        const unit = d.vec3f(
          std.select(d.f32(-1), 1, (0x287a & bit) !== 0),
          std.select(d.f32(-1), 1, (0x02af & bit) !== 0),
          std.select(d.f32(-1), 1, (0x31e3 & bit) !== 0),
        );
        const local = unit * BOX.half + d.vec3f(0, BOX.middle, 0);
        const m = pose.$.body;
        // Back out of the body's frame: its rows are its axes over its size
        const rows = std.transpose(m);
        const size = std.dot(rows.columns[0].xyz, rows.columns[0].xyz);
        const world =
          (rows.columns[0].xyz * (local.x - m.columns[3].x) +
            rows.columns[1].xyz * (local.y - m.columns[3].y) +
            rows.columns[2].xyz * (local.z - m.columns[3].z)) /
          size;
        return Corner({ position: cameras.toClip(world), world });
      },
      pixelOf: (corner) => {
        'use gpu';
        const eye = cameras.current.$;
        const m = pose.$.body;
        const toEye = cameras.towards(eye, corner.world);
        const size = std.length(m.columns[0].xyz);
        const start = (m * d.vec4f(corner.world, 1)).xyz;
        const back = std.normalize((m * d.vec4f(toEye, 0)).xyz);
        // From the box's far side to its near one, then forwards through it
        const slab = BOX.half * std.sign(back) - (start - d.vec3f(0, BOX.middle, 0));
        const reach3 = slab / (back + d.vec3f(1e-5));
        const reach = std.max(std.min(reach3.x, std.min(reach3.y, reach3.z)), 0);
        const origin = start + back * reach;
        const direction = back * -1;
        // Across the box's own edges the derivative means nothing
        const pixel = std.min(std.length(std.fwidth(corner.world)) * size * 0.35, 0.008);

        let t = d.f32(0);
        let nearest = d.f32(1);
        let best = d.f32(0);
        let hit = false;
        for (let i = 0; i < STEPS; i++) {
          const away = field(origin + direction * t);
          if (away < nearest) {
            nearest = away;
            best = t;
          }
          if (away < HIT) {
            hit = true;
            break;
          }
          t += away * 0.86;
          if (t > reach || (passes.depthOnly.$ && i > SHADOW_STEPS)) {
            break;
          }
        }
        const alpha = std.select(std.saturate(1 - nearest / std.max(pixel, 1e-4)), 1, hit);
        if (alpha < 0.03) {
          std.discard();
        }
        const at = origin + direction * best;
        const world = corner.world + toEye * ((reach - best) / size);
        const clip = eye.viewProjection * d.vec4f(world, 1);
        const depth = clip.z / clip.w;
        if (passes.depthOnly.$) {
          return Marched({ color: d.vec4f(), depth });
        }
        return Marched({ color: d.vec4f(shadeAt(at, world, m), 1) * alpha, depth });
      },
      depthStencil: { depthWriteEnabled: true, depthCompare: 'less' },
      depthOf: (marched) => {
        'use gpu';
        return marched.depth;
      },
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      },
      draw(pass) {
        pass.draw(36);
      },
    })
    .pipe(noise.inject());

  return { pose, drawing };
}

export type Beaver = ReturnType<typeof createBeaver>;
