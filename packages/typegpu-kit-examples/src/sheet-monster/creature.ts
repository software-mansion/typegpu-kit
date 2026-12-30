import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { LEFT, Page, PITCH, ROW, TOP } from './layout.ts';
import { BONES, HEAD, type Pose, type Stance, type Vec } from './pose.ts';

/** The creature's picture: ink, height towards the reader, whether it is there, and what of it. */
export const PICTURE = 'rgba16float';
/** Parts of the creature with colours of their own, in the picture's fourth channel. */
export const [FUR, EYE, MOUTH] = [0, 1, 2];

/** How far the reader looks down on the ground it walks. */
const DOWN = 0.36;
const VIEW = d.vec3f(0, Math.sin(DOWN), Math.cos(DOWN));
const UP = d.vec3f(0, Math.cos(DOWN), -Math.sin(DOWN));
const LIGHT = std.normalize(d.vec3f(-0.45, 0.8, 0.55));
/** Steps along a ray, and how close counts as a hit. */
const STEPS = 56;
const HIT = 0.004;
/** Units from the creature's middle that its rays start at and give up at. */
const NEAR = 2.6;

const Link = d.struct({ a: d.vec4f, b: d.vec4f, slope: d.vec4f });
const Cat = d.struct({
  links: d.arrayOf(Link, BONES),
  headAt: d.vec4f,
  forward: d.vec4f,
  up: d.vec4f,
  right: d.vec4f,
  /** The way to its body's right. */
  side: d.vec4f,
  /** Where its feet are in points, and points to a unit. */
  root: d.vec2f,
  scale: d.f32,
  count: d.u32,
  /** The box it is in, in units about its feet: left, bottom, right and top. */
  box: d.vec4f,
  jaw: d.f32,
  eyes: d.f32,
  /** Where the pupils look from straight ahead, and how wide they are open. */
  gaze: d.vec2f,
  pupil: d.f32,
  /** How much of its body shows, and of its eyes. */
  ink: d.f32,
  glow: d.f32,
});

const melt = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

const limb = (p: d.v3f, a: d.v3f, b: d.v3f, ra: number, rb: number) => {
  'use gpu';
  const ab = b - a;
  const h = std.saturate(std.dot(p - a, ab) / std.dot(ab, ab));
  return std.length(p - a - ab * h) - std.mix(ra, rb, h);
};

const oval = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const k = std.length(p / r);
  return (k * (k - 1)) / std.max(std.length(p / (r * r)), 1e-4);
};

const turned = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(p.x * c - p.y * s, p.x * s + p.y * c);
};

/** Where an eye is on the right of a head of size 1, its size, and how far a whisker reaches. */
const EYE_AT = d.vec3f(0.66, 0.12, 0.4);
const EYE_SIZE = 0.27;

/** A cat as a distance field, drawn with parallel rays into a small picture of ink and height. */
export function createCreature(root: TgpuRoot, page: TgpuUniform<typeof Page>) {
  const cat = root.createUniform(Cat);

  const bodyAt = (p: d.v3f) => {
    'use gpu';
    let near = d.f32(1e3);
    for (let i = d.u32(0); i < cat.$.count; i++) {
      const link = cat.$.links[i];
      const from = p - link.a.xyz;
      const h = std.saturate(std.dot(from, link.slope.xyz));
      const far = std.length(from - (link.b.xyz - link.a.xyz) * h) - std.mix(link.a.w, link.b.w, h);
      near = melt(near, far, link.slope.w);
    }
    return near;
  };

  /** A point in the head's space: ahead, up and to its right, in heads. */
  const inHead = (p: d.v3f) => {
    'use gpu';
    const q = (p - cat.$.headAt.xyz) / HEAD;
    return d.vec3f(
      std.dot(q, cat.$.forward.xyz),
      std.dot(q, cat.$.up.xyz),
      std.dot(q, cat.$.right.xyz),
    );
  };

  /** The skull, cheeks, muzzle, jaw and ears, in heads. */
  const headAt = (q: d.v3f) => {
    'use gpu';
    const m = d.vec3f(q.xy, std.abs(q.z));
    let near = oval(q - d.vec3f(0, 0.05, 0), d.vec3f(0.86, 0.8, 0.95));
    near = melt(near, oval(m - d.vec3f(0.22, -0.28, 0.5), d.vec3f(0.5, 0.42, 0.46)), 0.2);
    near = melt(near, oval(m - d.vec3f(0.78, -0.27, 0.17), d.vec3f(0.3, 0.23, 0.27)), 0.1);
    // The jaw hangs from below the ears
    const hinge = d.vec2f(0.1, -0.3);
    const swung = turned(q.xy - hinge, cat.$.jaw * 0.75) + hinge;
    const chin = oval(d.vec3f(swung, q.z) - d.vec3f(0.55, -0.5, 0), d.vec3f(0.44, 0.15, 0.3));
    near = melt(near, chin, 0.07);
    // Ears: cones pressed flat, hollow in front
    const e = m - d.vec3f(-0.08, 0.66, 0.55);
    const lean = turned(e.zy, 0.34);
    const ear = d.vec3f(e.x, lean.y, lean.x);
    const h = std.saturate(ear.y / 0.78);
    const wide = std.mix(0.42, 0.03, h);
    const flat = std.length(d.vec3f(ear.x * 2.1, std.max(std.abs(ear.y - 0.39) - 0.39, 0), ear.z));
    near = melt(near, (flat - wide) * 0.5, 0.06);
    return near;
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const body = bodyAt(p);
    const off = std.length(p - cat.$.headAt.xyz) - HEAD * 1.75;
    if (off > 0.25) {
      return std.min(body, off);
    }
    return melt(body, headAt(inHead(p)) * HEAD, 0.12);
  };

  const slopeAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.012;
    return std.normalize(
      e.xyy * field(p + e.xyy) +
        e.yyx * field(p + e.yyx) +
        e.yxy * field(p + e.yxy) +
        e.xxx * field(p + e.xxx),
    );
  };

  /** What is painted on the face at `q`: its ink, and which part it is. */
  const faceAt = (q: d.v3f, ink: number) => {
    'use gpu';
    const m = d.vec3f(q.xy, std.abs(q.z));
    let shade = d.f32(ink);
    let part = d.f32(FUR);
    if (q.x > 0.1) {
      // Eyes: almonds of light with a pupil, under lids
      const side = std.sign(q.z);
      const e = turned((m.zy - EYE_AT.zy) / EYE_SIZE, -0.16);
      const lid = std.max(cat.$.eyes, 0.02);
      const almond = std.length(d.vec2f(e.x, e.y / lid)) - 1;
      const rim = std.length(d.vec2f(e.x, e.y / (lid + 0.1)) / 1.11) - 1;
      if (rim < 0) {
        part = EYE;
        shade = 1;
      }
      if (almond < 0) {
        part = EYE;
        const look = e - d.vec2f(cat.$.gaze.x * side, cat.$.gaze.y);
        const pupil = std.length(look / d.vec2f(cat.$.pupil, 0.78)) - 1;
        const glint = std.length(look - d.vec2f(-0.18 * side, 0.34)) - 0.17;
        shade = std.select(d.f32(0.05), d.f32(1), pupil < 0 && glint > 0);
      }
      // The nose, and the mouth's line under it
      const nose = d.vec2f(std.abs(q.z), q.y + 0.1);
      if (q.x > 0.7 && nose.y < 0.09 && nose.y > -0.12 && nose.x < 0.09 + nose.y) {
        part = MOUTH;
        shade = 1;
      }
      if (q.x > 0.7 && std.abs(q.z) < 0.025 && q.y < -0.18 && q.y > -0.36) {
        shade = 1;
      }
      const smile = std.abs(q.y + 0.36 + 0.12 * std.cos(m.z * 9));
      if (q.x > 0.55 && smile < 0.03 && m.z < 0.42 && cat.$.jaw < 0.15) {
        shade = 1;
      }
    }
    // A white muzzle
    const pale = std.length((m - d.vec3f(0.95, -0.36, 0.14)) / d.vec3f(0.6, 0.3, 0.34)) - 1;
    if (part === FUR && q.x > 0.4 && shade < 1) {
      shade *= std.mix(0.2, 1, std.smoothstep(-0.25, 0.05, pale));
    }
    // Inside of the open mouth, with a row of teeth
    if (cat.$.jaw > 0.12 && q.x > 0.3 && q.y < -0.36 && q.y > -0.42 - cat.$.jaw * 0.6 && m.z < 0.34) {
      part = MOUTH;
      shade = 0.95;
      const tooth = std.abs(m.z - 0.2) * 3.2 + (q.y + 0.36) * -1;
      if (tooth < 0.2) {
        part = FUR;
        shade = 0;
      }
    }
    // Ears are pale inside
    if (m.y > 0.72 && q.x > -0.02) {
      shade = std.min(shade, 0.34);
    }
    return d.vec2f(shade, part);
  };

  /** Whiskers, as strokes to either side of the muzzle. Returns the distance in heads. */
  const whiskersAt = (q: d.v3f) => {
    'use gpu';
    const m = d.vec3f(q.xy, std.abs(q.z));
    const from = d.vec3f(0.86, -0.24, 0.3);
    let near = limb(m, from, d.vec3f(0.62, -0.08, 1.5), 0.02, 0.012);
    near = std.min(near, limb(m, from, d.vec3f(0.62, -0.34, 1.55), 0.02, 0.012));
    return near;
  };

  /**
   * The eyes at a point of the sheet, as sharp as the page: their light, their ink and how much of
   * the point they cover. `soft` is the size of a pixel in points.
   */
  const eyesAt = (point: d.v2f, soft: d.v2f) => {
    'use gpu';
    let light = d.f32(0);
    let dark = d.f32(0);
    for (const k of tgpu.unroll(std.range(4))) {
      const off = d.vec2f(k % 2 === 0 ? -0.125 : 0.375, k < 2 ? -0.375 : 0.125);
      const at = point + d.vec2f(off.x, k % 3 === 0 ? off.y : -off.y) * soft;
      const plane = ((at - cat.$.root) / cat.$.scale) * d.vec2f(1, -1);
      const start = d.vec3f(plane.x, 0, 0) + UP * plane.y;
      const q = inHead(start + VIEW * std.dot(cat.$.headAt.xyz, VIEW));
      const way = d.vec3f(
        std.dot(cat.$.forward.xyz, VIEW),
        std.dot(cat.$.up.xyz, VIEW),
        std.dot(cat.$.right.xyz, VIEW),
      );
      let t = d.f32(1.3);
      let near = d.f32(1);
      for (let i = d.u32(0); i < 18; i++) {
        near = headAt(q + way * t);
        if (near < 0.008 || t < -0.5) {
          break;
        }
        t -= near * 0.95;
      }
      if (near < 0.05) {
        const face = faceAt(q + way * t, d.f32(0));
        if (face.y === EYE) {
          light += (1 - face.x) / 4;
          dark += face.x / 4;
        }
      }
    }
    return d.vec2f(light, dark) * cat.$.glow;
  };

  const place = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex },
    out: { position: d.builtin.position, plane: d.vec2f },
  })(({ corner }) => {
    'use gpu';
    const at = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const box = cat.$.box;
    const plane = std.mix(box.xy, box.zw, at);
    const points = cat.$.root + d.vec2f(plane.x, -plane.y) * cat.$.scale;
    const sheet = d.vec2f(page.$.slots) * d.vec2f(PITCH, ROW);
    const uv = (points - d.vec2f(LEFT, TOP)) / sheet;
    return { position: d.vec4f(uv * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1), plane };
  });

  const draw = tgpu.fragmentFn({ in: { plane: d.vec2f }, out: d.vec4f })(({ plane }) => {
    'use gpu';
    const start = d.vec3f(plane.x, 0, 0) + UP * plane.y + VIEW * NEAR;
    let t = d.f32(0);
    let hit = false;
    for (let i = d.u32(0); i < STEPS; i++) {
      const near = field(start - VIEW * t);
      if (near < HIT) {
        hit = true;
        break;
      }
      t += near * 0.92;
      if (t > NEAR * 2) {
        break;
      }
    }
    // Whiskers cross the page in front of whatever they pass
    const q = inHead(start - VIEW * std.dot(start - cat.$.headAt.xyz, VIEW));
    const ahead = d.vec3f(
      std.dot(cat.$.forward.xyz, VIEW),
      std.dot(cat.$.up.xyz, VIEW),
      std.dot(cat.$.right.xyz, VIEW),
    );
    let hair = false;
    if (std.length(q) < 1.7) {
      let s = d.f32(1.6);
      for (let i = d.u32(0); i < 24; i++) {
        const far = whiskersAt(q + ahead * s);
        if (far < 0.012) {
          hair = NEAR - t < std.dot(cat.$.headAt.xyz, VIEW) + s * HEAD + 0.02 || !hit;
          break;
        }
        s -= std.max(far, 0.012);
        if (s < -1.6) {
          break;
        }
      }
    }
    if (!hit) {
      if (hair) {
        return d.vec4f(0.8, 0.12, 0.8, FUR) * cat.$.ink;
      }
      std.discard();
      return d.vec4f();
    }

    const p = start - VIEW * t;
    const n = slopeAt(p);
    const facing = std.saturate(std.dot(n, VIEW));
    const lit = std.saturate(std.dot(n, LIGHT));
    const sky = 0.5 + 0.5 * n.y;
    let ink = 1 - 0.62 * std.pow(lit, 1.6) - 0.14 * sky;
    ink = std.mix(1, ink, std.smoothstep(0.1, 0.5, facing));
    // Paler limbs on the far side stay apart from the near ones
    const behind = std.dot(cat.$.side.xyz, p) * std.sign(cat.$.side.z) < -0.05;
    if (behind && p.y < 0.62) {
      ink *= 0.42;
    }
    let painted = d.vec2f(ink, FUR);
    const face = inHead(p);
    if (std.length(face) < 1.75) {
      painted = faceAt(face, ink);
    }
    if (hair) {
      painted = d.vec2f(0, FUR);
    }
    const height = 0.3 + 0.32 * std.saturate(0.5 + std.dot(p, VIEW) * 0.5);
    const there = std.select(cat.$.ink, cat.$.glow, painted.y === EYE);
    if (there < 0.004) {
      std.discard();
    }
    return d.vec4f(painted.x * there, height * there, there, painted.y);
  });

  const pipeline = root.createRenderPipeline({
    vertex: place,
    fragment: draw,
    primitive: { topology: 'triangle-strip' },
    targets: { format: PICTURE },
  });

  const boneOf = ({ a, ra, b, rb, blend }: Pose['bones'][number]) => {
    const ab = b.map((v, n) => v - a[n]!) as unknown as Vec;
    const k = 1 / Math.max(1e-6, ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2);
    return {
      a: d.vec4f(...a, ra),
      b: d.vec4f(...b, rb),
      slope: d.vec4f(ab[0] * k, ab[1] * k, ab[2] * k, blend),
    };
  };
  const onPage = (p: Vec) => ({
    x: p[0],
    y: p[1] * Math.cos(DOWN) - p[2] * Math.sin(DOWN),
  });

  return {
    /** Sets the pose, with the feet at `x` and `y` points on the page. */
    set(
      posed: Pose,
      stance: Stance,
      shown: {
        x: number;
        y: number;
        scale: number;
        ink: number;
        glow: number;
        gaze: { x: number; y: number };
        pupil: number;
      },
    ) {
      const { head, bones } = posed;
      const middle = onPage(head.at);
      // Ears and whiskers reach past the head
      const room = HEAD * 1.85;
      const box = [middle.x - room, middle.y - room, middle.x + room, middle.y + room];
      for (const { a, ra, b, rb } of bones) {
        for (const [at, r] of [
          [onPage(a), ra],
          [onPage(b), rb],
        ] as const) {
          box[0] = Math.min(box[0]!, at.x - r - 0.05);
          box[1] = Math.min(box[1]!, at.y - r - 0.05);
          box[2] = Math.max(box[2]!, at.x + r + 0.05);
          box[3] = Math.max(box[3]!, at.y + r + 0.05);
        }
      }
      cat.patch({
        links: Object.fromEntries(bones.map((bone, i) => [i, boneOf(bone)])),
        headAt: d.vec4f(...head.at, 1),
        forward: d.vec4f(...head.forward, 0),
        up: d.vec4f(...head.up, 0),
        right: d.vec4f(...head.right, 0),
        side: d.vec4f(-Math.sin(stance.yaw), 0, Math.cos(stance.yaw), 0),
        root: d.vec2f(shown.x, shown.y),
        scale: shown.scale,
        count: bones.length,
        box: d.vec4f(box[0]!, box[1]!, box[2]!, box[3]!),
        jaw: stance.jaw,
        eyes: stance.eyes,
        gaze: d.vec2f(shown.gaze.x, shown.gaze.y),
        pupil: shown.pupil,
        ink: shown.ink,
        glow: shown.glow,
      });
    },
    eyesAt,
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(4);
    },
  };
}

export type Creature = ReturnType<typeof createCreature>;
