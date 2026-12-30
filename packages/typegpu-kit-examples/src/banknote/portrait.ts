// The portrait: marches the sitter and draws it in lines alone

import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { cover, hatch, over, stroke } from './engrave.ts';
import type { Layout } from './layout.ts';
import { reachPaper } from './paper.ts';
import { LID_RIM, PART, TURN, type Toad } from './toad.ts';

/** Red holds the first ink, green the second, blue where the sitter hides what is behind it. */
export const PORTRAIT = { format: 'rgba8unorm', sampled: true } as const;

const STEPS = 72;
/** Surface-hit tolerance and normal offset, in the sitter's units. Up close a hit is within `NEAR_HIT` pixels. */
const HIT = 0.0015;
const NEAR_HIT = 0.35;
const NORMAL_STEP = 0.004;
/** The share of its spacing the finest line takes. */
const FINEST = 0.2;
/** A sphere round the sitter. */
const BOUND = { middle: d.vec3f(0, -0.75, 0), radius: 2.75 };
/** The lamp, high on the left. */
const LAMP = std.normalize(d.vec3f(-0.62, 0.66, 0.62));
/** How light each part is before the lamp, in the order of `PART`. */
const TONES = [0.7, 1.1, 0.7, 1, 1, 0.36, 1.1, 0.6];
/** The least tone a part prints, in the same order: hair shows its strands in full light too. */
const FLOORS = [0.04, 0.1, 0.1, 0.22, 0.2, 0, 0.1, 0.2];

export const Cut = d.struct({
  /** Pixels between hatches, and how heavy they print. */
  spacing: d.f32,
  weight: d.f32,
  /** Angle a pixel spans, in radians. */
  pixel: d.f32,
});

/** Draws the sitter into a target like `PORTRAIT`, through the pass's camera. */
export function createPortrait(options: {
  toad: Toad;
  layout: TgpuUniform<typeof Layout>;
  cut: TgpuUniform<typeof Cut>;
}) {
  const { toad, layout, cut } = options;
  const tones = tgpu.const(d.arrayOf(d.f32, TONES.length), TONES);
  const floors = tgpu.const(d.arrayOf(d.f32, FLOORS.length), FLOORS);

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * NORMAL_STEP;
    return std.normalize(
      e.xyy * toad.distance(p + e.xyy) +
        e.yyx * toad.distance(p + e.yyx) +
        e.yxy * toad.distance(p + e.yxy) +
        e.xxx * toad.distance(p + e.xxx),
    );
  };

  const shadowAt = (p: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.06);
    for (let i = d.u32(0); i < 12; i++) {
      const near = toad.distance(p + LAMP * t);
      light = std.min(light, (7 * near) / t);
      t += std.clamp(near, 0.05, 0.3);
      if (light < 0.01 || t > 2.2) {
        break;
      }
    }
    return std.smoothstep(0, 1, std.saturate(light));
  };

  const hollowAt = (p: d.v3f, normal: d.v3f) => {
    'use gpu';
    const near = toad.distance(p + normal * 0.07) / 0.07;
    const far = toad.distance(p + normal * 0.26) / 0.26;
    return std.saturate(near * 0.45 + far * 0.6);
  };

  const pixelOf = ({ uv }: { uv: d.v2f }) => {
    'use gpu';
    const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
    const size = layout.$.sitterSize;
    const origin = (ray.origin - layout.$.sitter) / size;
    const toward = ray.direction;

    // The oval crops the coat; above its middle the sitter may outgrow it
    const paper = ray.origin.xy + toward.xy * reachPaper(ray.origin, toward);
    const fromOval = (paper - layout.$.oval.xy) / layout.$.oval.zw;
    if (fromOval.y < -0.1 && std.length(fromOval) > 1) {
      return d.vec4f();
    }

    const middle = origin - BOUND.middle;
    const along = std.dot(middle, toward);
    const inside = along * along - std.dot(middle, middle) + BOUND.radius * BOUND.radius;
    if (inside < 0) {
      return d.vec4f();
    }

    const half = std.sqrt(inside);
    const far = half - along;
    let t = std.max(-along - half, 0);
    let last = d.f32(1e3);
    /** The nearest the ray passed an edge it cleared, in pixels. */
    let brushed = d.f32(1e3);
    let hit = false;
    for (let i = d.u32(0); i < STEPS; i++) {
      const near = toad.distance(origin + toward * t);
      if (near < std.min(HIT, NEAR_HIT * t * cut.$.pixel)) {
        hit = true;
        break;
      }
      if (near > last) {
        brushed = std.min(brushed, last / (t * cut.$.pixel));
      }
      last = near;
      t += near * 0.92;
      if (t > far) {
        break;
      }
    }
    const outline = stroke(brushed, 0.8 * cut.$.weight);
    if (!hit) {
      return d.vec4f(outline, 0, std.saturate(2.5 - brushed), 1);
    }

    const p = origin + toward * t;
    const nearest = toad.partAt(p);
    const part = d.i32(nearest.x);
    const normal = normalAt(p);

    // How far a step of one pixel right and up goes along the surface
    const facing = std.min(std.dot(toward, normal), -0.06);
    const reach = t * cut.$.pixel;
    const right = cameras.current.$.right * reach;
    const up = cameras.current.$.up * reach;
    const stepX = right - toward * (std.dot(right, normal) / facing);
    const stepY = up - toward * (std.dot(up, normal) / facing);
    const at = toad.grain(part, p);
    let dx = toad.grain(part, p + stepX) - at;
    let dy = toad.grain(part, p + stepY) - at;
    // The spiral of a roll wraps
    dx -= std.round(dx / TURN) * TURN;
    dy -= std.round(dy / TURN) * TURN;
    const slope = std.sqrt(dx * dx + dy * dy);

    const lit = std.saturate(std.dot(normal, LAMP) * 0.8 + 0.2) * shadowAt(p + normal * 0.01);
    const hollow = hollowAt(p, normal);
    const back = std.saturate(-normal.x * 0.4 + normal.y * 0.3) * 0.1;
    let light = tones.$[part] * (0.2 * hollow + 0.95 * lit * (0.5 + 0.5 * hollow) + back);

    if (part === PART.hair) {
      // Powder is pale in the shade too
      light = std.max(light, 0.42);
    }

    if (part === PART.sash && p.y > -0.95) {
      // The hat and the bow are dyed deep
      light *= 0.6;
    }

    let solid = d.f32(0);
    let glint = d.f32(0);
    if (part === PART.eye) {
      const e = toad.onEye(toad.toHead(p));
      const wide = reach / 0.28;
      const pupil = (1 - std.length(e.xy / d.vec2f(0.44, 0.22))) * 0.22;
      const rim = std.abs(std.length(e.xy) - 0.8);
      if (e.z > 0) {
        solid = cover(pupil / wide);
        glint = cover((0.1 - std.length(e.xy - d.vec2f(-0.2, 0.13))) / wide);
        solid = std.max(solid, stroke(rim / wide, 0.9 * cut.$.weight));
        light =
          std.clamp(light + 0.3, 0.72, 1.05) - 0.42 * std.smoothstep(0.82, 0.76, std.length(e.xy));
      }
    }

    if (part === PART.lid) {
      // The lid's thickness, seen from the front, is one dark stroke
      const eye = toad.toEye(toad.toHead(p));
      const outward = std.abs(
        std.dot(
          toad.toHead(normal),
          std.normalize(d.vec3f(eye.x * std.sign(toad.toHead(p).x), eye.yz)),
        ),
      );
      const within = std.length(eye) - LID_RIM;
      solid = std.max(std.smoothstep(0.75, 0.6, outward), std.smoothstep(0.008, 0, within));
    }
    if (part === PART.skin) {
      // The mouth is cut as one line, broad in the middle
      const h = toad.toHead(p);
      const wide = std.abs(h.x) / toad.pose.$.cheeks;
      const line = std.abs(toad.mouthAt(h)) - 0.024 * std.smoothstep(1, 0.4, wide);
      if (h.z > 0 && wide < 1) {
        solid = cover(-line / reach);
      }
    }

    // Dark enough for a second and a third family of lines to cross the first
    const tone = std.max(1 - std.smoothstep(-0.12, 0.88, light), floors.$[part]) * cut.$.weight;
    const spacing = cut.$.spacing;
    const first = std.smoothstep(0.02, 0.1, tone) * std.mix(0.12, 0.7, tone);
    // On the thin strip of a lid they would be a row of ticks
    const crossed = std.select(d.f32(1), d.f32(0), part === PART.lid);
    const second = std.smoothstep(0.5, 0.9, tone) * 0.5 * crossed;
    const third = std.smoothstep(0.76, 1, tone) * 0.45 * crossed;
    // A line can be cut only so fine. Lighter than that, it breaks into dashes, then dots
    const dashed = std.saturate(first / FINEST);
    let ink = hatch(at.x, slope.x, spacing, std.max(first, FINEST));
    ink *= std.max(hatch(at.y, slope.y, spacing * 1.6, dashed), std.step(1, dashed));
    ink = over(ink, hatch(at.y, slope.y, spacing, second));
    ink = over(ink, hatch(at.z, slope.z, spacing, third));
    // A stroke where one part meets another
    const seam = stroke(nearest.y / reach, 1.1 * cut.$.weight);
    ink = std.max(ink, solid) * (1 - glint);
    ink = std.max(ink, outline, seam);

    if (part === PART.sash) {
      const band = cover(toad.inBand(p) / reach);
      return d.vec4f(std.max(outline, seam, band), ink * (1 - band), 1, 1);
    }
    return d.vec4f(ink, 0, 1, 1);
  };

  return passes.drawing({ ...passes.fullScreen, label: 'portrait', pixelOf });
}
