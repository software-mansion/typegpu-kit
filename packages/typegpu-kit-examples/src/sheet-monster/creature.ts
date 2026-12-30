import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { LEFT, Page, PITCH, ROW, TOP } from './layout.ts';
import { Cat, createHead, EYE, FUR, GLINT, melt, NOSE, whiskersAt } from './head.ts';
import { DOWN, HEAD, onPage, type Pose, type Stance, type Vec } from './pose.ts';

/** The creature's picture: ink, height towards the reader, whether it is there, and what of it. */
export const PICTURE = 'rgba16float';
const VIEW = d.vec3f(0, Math.sin(DOWN), Math.cos(DOWN));
const UP = d.vec3f(0, Math.cos(DOWN), -Math.sin(DOWN));
const LIGHT = std.normalize(d.vec3f(-0.45, 0.8, 0.55));
/** Steps along a ray, and how close counts as a hit. */
const STEPS = 56;
const HIT = 0.004;
/** Units from the creature's middle that its rays start at and give up at. */
const NEAR = 2.6;

const boneOf = ({ a, ra, b, rb, blend }: Pose['bones'][number]) => {
  const ab = b.map((v, n) => v - a[n]!) as unknown as Vec;
  const k = 1 / Math.max(1e-6, ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2);
  return {
    a: d.vec4f(...a, ra),
    b: d.vec4f(...b, rb),
    slope: d.vec4f(ab[0] * k, ab[1] * k, ab[2] * k, blend),
  };
};

/** A cat as a distance field, drawn with parallel rays into a small picture of ink and height. */
export function createCreature(root: TgpuRoot, page: TgpuUniform<typeof Page>) {
  const cat = root.createUniform(Cat);
  const { inHead, headAt, faceAt } = createHead(cat);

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

  const field = (p: d.v3f) => {
    'use gpu';
    const body = bodyAt(p);
    const off = std.length(p - cat.$.headAt.xyz) - HEAD * 1.95;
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

  /**
   * The eyes and nose at a point of the sheet, as sharp as the page: how much of it the eyes' light,
   * their ink, the nose and the eyes' glint cover. `soft` is the size of a pixel in points.
   */
  const eyesAt = (point: d.v2f, soft: d.v2f) => {
    'use gpu';
    let light = d.f32(0);
    let dark = d.f32(0);
    let nose = d.f32(0);
    let glint = d.f32(0);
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
        const face = faceAt(q + way * t, way, d.f32(0));
        if (face.y === EYE) {
          light += (1 - face.x) / 4;
          dark += face.x / 4;
        }
        if (face.y === GLINT) {
          glint += 0.25;
        }
        if (face.y === NOSE) {
          nose += 0.25;
        }
      }
    }
    return d.vec4f(d.vec2f(light, dark) * cat.$.glow, nose * cat.$.ink, glint * cat.$.glow);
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
    // The head's outline is darker, so that it stays a head over the body
    const face = inHead(p);
    if (std.length(face) < 1.9) {
      ink = std.mix(1, ink, std.smoothstep(0.2, 0.62, facing));
    }
    // Paler limbs on the far side stay apart from the near ones
    const behind = std.dot(cat.$.side.xyz, p) * std.sign(cat.$.side.z) < -0.05;
    if (behind && p.y < 0.62) {
      ink *= 0.42;
    }
    let painted = d.vec2f(ink, FUR);
    if (std.length(face) < 1.95) {
      painted = faceAt(face, ahead, ink);
    }
    if (hair) {
      painted = d.vec2f(0, FUR);
    }
    const height = 0.3 + 0.32 * std.saturate(0.5 + std.dot(p, VIEW) * 0.5);
    const there = std.select(cat.$.ink, cat.$.glow, painted.y === EYE || painted.y === GLINT);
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

  return {
    /** Sets the pose, with the feet at `x` and `y` points on the page. */
    write(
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
      const room = HEAD * 2;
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
    draw(pass: TgpuRenderCommands, shows: boolean) {
      pipeline.with(pass).draw(4, shows ? 1 : 0);
    },
  };
}

export type Creature = ReturnType<typeof createCreature>;
