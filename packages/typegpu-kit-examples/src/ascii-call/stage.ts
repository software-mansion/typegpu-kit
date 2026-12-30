// The picture the glyphs are matched to: each member ray-marched into a corner of one texture, as
// ink and shade, at a few texels a cell

import { passes, pipelines, targets, type Scope } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { ACROSS, ASPECT, DOWN } from './alphabet.ts';
import type { Rgb } from './cast.ts';
import { me, Pose } from './clay.ts';
import { onPage, type Page } from './page.ts';
import { RADIUS } from './tiles.ts';

/** Texels a region of a cell is drawn with, each way. */
export const FINE = 2;
export const TEXELS = [ACROSS * FINE, DOWN * FINE] as const;
/** How wide a texel is on the page against its height. */
export const NARROW = (ASPECT * DOWN) / ACROSS;
/** The stage's size in texels, which fits every tile's cells at the finest setting. */
export const STAGE = [1536, 1024] as const;

/** The height of what is in the air, which tells it from a body. */
export const AIR = -1;

/** From the eye to the plane members stand in. */
export const EYE = 8;
const NEAR = 5.6;
const FAR = 10.6;
const STEPS = 56;
/** How much of a distance is stepped, since smooth unions and squashed shapes overstate it. */
const TRUST = 0.86;
const LIGHT = std.normalize(d.vec3f(-0.5, 0.72, 0.62));

/** A filtering sampler, which every pass that reads between texels shares. */
export type Sampler = ReturnType<TgpuRoot['createSampler']>;

export type Sculpt = (p: d.v3f) => d.v2f;
export type Inks = readonly [d.v3f, d.v3f, d.v3f, d.v3f, d.v3f, d.v3f, d.v3f];

/** A point of a tile, in pixels from its top left. */
const Bare = d.struct({ position: d.vec4f, at: d.vec2f });
const Corner = d.struct({ position: d.vec4f, at: d.vec2f });
/**
 * What a texel of the stage holds: an ink, with 1 in w where a body starts from and half on a
 * feature that wants detail, and how lit it is and how far out of the tile, in tile heights.
 */
export const Seen = d.struct({ color: d.vec4f, form: d.vec4f });

export function createStage(root: Scope) {
  const size = { width: STAGE[0], height: STAGE[1] };
  const screen = targets.create(root, size, {
    ink: { format: 'rgba8unorm', sampled: true },
    form: { format: 'rg16float', sampled: true },
  });
  const pass = passes.create(root, {
    color: screen.ink,
    outputs: {
      form: {
        target: screen.form,
        write: (_color: d.v4f, _vertex: unknown, pixel: { readonly form: d.v4f }) => {
          'use gpu';
          return d.vec4f(pixel.form);
        },
      },
    },
    label: 'stage',
  });
  return { ...screen, pass };
}

/** The corners of what is drawn of member `who`, with `at` from -1 to 1, y up. */
export const cornersOf = (poses: TgpuUniform<d.WgslArray<typeof Pose>>, who: number) => ({
  Vertex: Corner,
  at: (vertexIndex: number) => {
    'use gpu';
    const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
    const stage = poses.$[who].stage;
    const at = (stage.xy + corner * stage.zw) / d.vec2f(STAGE[0], STAGE[1]);
    return Corner({
      position: d.vec4f(at.x * 2 - 1, 1 - at.y * 2, 0, 1),
      at: d.vec2f(corner.x * 2 - 1, 1 - corner.y * 2),
    });
  },
  primitive: { topology: 'triangle-strip' } as const,
});

interface OnTile {
  readonly page: TgpuUniform<typeof Page>;
  readonly paper: Rgb;
  readonly visible: () => boolean;
}

/** What a material is to the glyphs: 1 where a body starts from, half on features. */
const partOf = (kind: number) => {
  'use gpu';
  let part = d.f32(0);
  if (kind === 1 || kind === 4) {
    part = 1;
  }
  if (kind === 2 || kind === 3 || kind === 6) {
    part = 0.5;
  }
  return part;
};

/** Member `who` as `sculpt` shapes it, in `inks` by material, for the matcher and as it is. */
export function createPortrait(options: {
  readonly who: number;
  readonly sculpt: Sculpt;
  readonly inks: Inks;
  readonly poses: TgpuUniform<d.WgslArray<typeof Pose>>;
  /** What fills the air round the member: how much ink at a point from -1 to 1. */
  readonly air: (at: d.v2f, time: number) => number;
}) {
  const { who, sculpt, inks, poses, air } = options;
  const [body, accent, white, dark, extra, trim, lash] = inks;

  const inkOf = (material: number) => {
    'use gpu';
    const kind = d.u32(material + 0.5);
    let ink = d.vec3f(body);
    if (kind === 1) {
      ink = d.vec3f(accent);
    }
    if (kind === 2) {
      ink = d.vec3f(white);
    }
    if (kind === 3) {
      ink = d.vec3f(dark);
    }
    if (kind === 4) {
      ink = d.vec3f(extra);
    }
    if (kind === 5) {
      ink = d.vec3f(trim);
    }
    if (kind === 6) {
      ink = d.vec3f(lash);
    }
    return ink;
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.012;
    return std.normalize(
      e.xyy * sculpt(p + e.xyy).x +
        e.yyx * sculpt(p + e.yyx).x +
        e.yxy * sculpt(p + e.yxy).x +
        e.xxx * sculpt(p + e.xxx).x,
    );
  };

  const lightAt = (p: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.08);
    for (let i = 0; i < 14; i++) {
      const near = sculpt(p + LIGHT * t).x;
      light = std.min(light, 0.5 + (near * 5) / t);
      t += std.clamp(near, 0.05, 0.35);
      if (light < 0.02) {
        break;
      }
    }
    return std.saturate(light);
  };

  /** What of the member is seen at a point of its picture, from -1 to 1, y up. */
  const seenAt = (at: d.v2f) => {
    'use gpu';
    me.$ = Pose(poses.$[who]);
    const frame = me.$.frame;
    const stage = me.$.stage;
    const flat = frame.xy + at * d.vec2f((stage.z / stage.w) * NARROW, 1) * frame.z;
    const eye = d.vec3f(frame.xy, EYE);
    const ray = std.normalize(d.vec3f(flat, 0) - eye);

    let t = d.f32(NEAR);
    let hit = false;
    let found = d.vec2f();
    for (let i = 0; i < STEPS; i++) {
      found = sculpt(eye + ray * t);
      if (found.x < 0.004) {
        hit = true;
        break;
      }
      t += found.x * TRUST;
      if (t > FAR) {
        break;
      }
    }
    if (!hit) {
      const some = air(at, me.$.right.w);
      return Seen({ color: d.vec4f(body, 0), form: d.vec4f(some, AIR, 0, 1) });
    }

    const p = eye + ray * t;
    const n = normalAt(p);
    const kind = d.u32(found.y + 0.5);
    const open = std.saturate(0.35 + (sculpt(p + n * 0.22).x / 0.22) * 0.65);
    const facing = std.saturate(-std.dot(n, ray));
    const key = std.saturate(std.dot(n, LIGHT)) * lightAt(p + n * 0.03);
    const rim = std.pow(1 - facing, 3) * std.saturate(n.x * 0.7 + 0.3) * 0.35;
    // Dark lines where the surface turns away give the matcher contours inside the body
    const line = std.smoothstep(0.02, 0.36, facing);
    let light = (0.3 + 0.12 * n.y + 0.68 * key) * open * std.mix(0.35, 1, line) + rim;
    if (kind === 2) {
      light = 0.85 + 0.15 * light;
    }
    if (kind === 3 || kind === 6) {
      light = 0.85;
    }
    // Where ink stands for shade, a lit body still keeps enough of it to be read
    const shade = std.mix(0.24, 1, std.saturate(1.2 - light * 1.15));
    let tone = std.mix(std.saturate(light), shade, frame.w);
    if (kind === 2) {
      tone = std.mix(tone, 0.04, frame.w);
    }
    if (kind === 3 || kind === 6) {
      tone = 1;
    }
    return Seen({
      color: d.vec4f(inkOf(found.y), partOf(kind)),
      form: d.vec4f(tone, (p.z + 0.6) / (2 * frame.z), 0, 1),
    });
  };

  return {
    /** Draws the member into the stage, for the matcher. */
    onStage: (visible: () => boolean) =>
      passes.drawing({
        label: 'portrait',
        ...cornersOf(poses, who),
        pixelOf: ({ at }) => {
          'use gpu';
          return seenAt(at);
        },
        draw: (pass) => {
          if (visible()) pass.draw(4);
        },
      }),

    /** Draws the member on its tile in every pixel, as far as that is wiped clear of glyphs. */
    onTile({ page, paper, visible }: OnTile) {
      const clip = onPage(page);
      const ground = d.vec3f(...paper);
      return passes.drawing({
        label: 'reveal',
        Vertex: Bare,
        at: (vertexIndex) => {
          'use gpu';
          const pose = poses.$[who];
          const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
          // It stops short of the line at its edge
          const line = std.select(d.f32(1.5), d.f32(0), pose.bare > 0.999) * page.$.scale;
          const at = corner * d.vec2f(std.max(pose.tile.z * pose.bare - line, 0), pose.tile.w);
          return Bare({ position: clip(d.vec3f(pose.tile.xy + at, pose.lift)), at });
        },
        pixelOf: ({ at }) => {
          'use gpu';
          const half = poses.$[who].tile.zw / 2;
          const radius = std.min(RADIUS * page.$.scale, std.min(half.x, half.y));
          const edge = sdRoundedBox2d(at - half, half, radius);
          const inside = std.saturate(0.5 - edge / std.max(std.fwidth(edge), 0.001));
          const across = std.dpdx(at);
          const down = std.dpdy(at);
          let color = d.vec3f();
          for (let i = d.u32(0); i < 2; i++) {
            const side = d.f32(i) - 0.5;
            const spot = (at + (across - down) * side * 0.5) / half - 1;
            const seen = seenAt(d.vec2f(spot.x, -spot.y));
            color += std.mix(ground, seen.color.rgb, seen.form.x) / 2;
          }
          return d.vec4f(color, 1) * inside;
        },
        primitive: { topology: 'triangle-strip' },
        blend: pipelines.blend.over,
        draw: (pass) => {
          if (visible()) pass.draw(4);
        },
      });
    },
  };
}
