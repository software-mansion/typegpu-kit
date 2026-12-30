// The sun as a lamp in the room: its shadow map, drawn over the wall it shines on, and the tone it
// leaves on a surface, printed in ink dots

import { cameras, passes, targets, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import { inkAt } from './dither.ts';
import type { Box } from './layout.ts';
import type { Vec3 } from './stones.ts';

/** What prints the picture, written when a setting changes. */
export const Look = d.struct({
  paper: d.vec3f,
  /** Pixels between dots where they are densest. */
  spacing: d.f32,
  ink: d.vec3f,
  /** 0 spreads one size of dot for light tones, 1 shrinks them in place. */
  grow: d.f32,
  accent: d.vec3f,
});

/** Where the sun is, and how far its light goes before it fades to 1, in world units. */
const Lamp = d.struct({ position: d.vec3f, reach: d.f32 });

/** Texels of the shadow map. */
const MAP = { width: 3072, height: 2560 };
/** Distances from the sun the map holds. */
const CLIP = { near: 0.4, far: 40 };
/** How far a shaded point moves along its normal before the comparison, in world units. */
const LIFT = 0.012;

/** Share of the light a white surface keeps in full shade, and what the wall sends back. */
const SHADE = { sky: 0.01, up: 0.008, wall: 0.1 };
/** Strength of the sun on a surface that faces it from `reach` away. */
const SUNLIGHT = 1.1;
/** Most the sun gains close by, so stones near it keep their dots. */
const BRIGHTEST = 1.25;
/** Share of ink in the shadow of the stone in hand. */
const TORN = 0.15;
/** How fast light bleaches the ink: a print's response, which never quite reaches bare paper. */
const BLEACH = 2.5;

/** Prints a surface, as `createLight` returns it. */
export type Print = (world: d.v3f, normal: d.v3f, uv: d.v2f, tone: number, inHand: number) => d.v4f;

/** Makes the sun's light and the pass that draws the shadow map. */
export function createLight(root: TgpuRoot, look: { readonly $: d.Infer<typeof Look> }) {
  const lamp = root.createUniform(Lamp);
  const view = cameras.custom(root);
  const map = targets.create(root, MAP, {
    depth: { format: 'depth32float', sampled: true },
    /** 1 where the stone in hand is the first the light meets. */
    held: { format: 'r8unorm', sampled: true },
  });
  const comparing = root.createComparisonSampler({
    compare: 'less',
    magFilter: 'linear',
    minFilter: 'linear',
  });
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const pass = passes.create(root, {
    color: map.held,
    depth: map.depth,
    camera: view,
    bias: { constant: 2, slope: 1.5 },
    label: 'shadow',
  });

  /** Returns light that arrives, and how much of the shade is the held stone's. */
  const shadowAt = (world: d.v3f, normal: d.v3f) => {
    'use gpu';
    const clip = view.uniform.$.viewProjection * d.vec4f(world + normal * LIFT, 1);
    const at = clip.xyz / clip.w;
    const uv = at.xy * d.vec2f(0.5, -0.5) + 0.5;
    const texel = 1 / d.vec2f(MAP.width, MAP.height);
    let lit = d.f32(0);
    for (const y of tgpu.unroll([-0.5, 0.5])) {
      for (const x of tgpu.unroll([-0.5, 0.5])) {
        lit += std.textureSampleCompareLevel(
          map.depth.$,
          comparing.$,
          uv + d.vec2f(x, y) * texel,
          at.z,
        );
      }
    }
    const held = std.textureSampleLevel(map.held.$, smooth.$, uv, 0).x;
    const outside = clip.w <= CLIP.near || std.any(std.gt(std.abs(at.xy), d.vec2f(1)));
    // Steeper than the filter, so no dot grows along a shadow's edge
    return std.select(d.vec2f(std.smoothstep(0.25, 0.75, lit / 4), held), d.vec2f(1, 0), outside);
  };

  /**
   * Prints a surface: its tone under the sun as ink dots at `uv`, in world units along it.
   *
   * @param tone the share of light it reflects
   * @param inHand 1 for the stone in hand, which prints on the accent colour
   */
  const print = tgpu.fn(
    [d.vec3f, d.vec3f, d.vec2f, d.f32, d.f32],
    d.vec4f,
  )((world, normal, uv, tone, inHand) => {
    'use gpu';
    const dx = std.dpdx(uv);
    const dy = std.dpdy(uv);

    const toLamp = lamp.$.position - world;
    const far = std.length(toLamp);
    const facing = std.saturate(std.dot(normal, toLamp / far));
    const lit = shadowAt(world, normal);
    const direct = SUNLIGHT * facing * std.min((lamp.$.reach / far) ** 0.85, BRIGHTEST);
    const shade =
      SHADE.sky + SHADE.up * (normal.y * 0.5 + 0.5) + SHADE.wall * std.saturate(-normal.z);
    const light = tone * (shade + direct * lit.x);

    // The stone in hand and its shadow print on the sun's colour
    const torn = lit.y * (1 - lit.x) * std.saturate(facing * 8);
    const tint = std.exp(-BLEACH * light) * (1 - 0.6 * inHand);
    const ink = std.mix(tint, TORN, torn);
    const paper = std.mix(look.$.paper, look.$.accent, std.max(inHand, torn));
    const covered = inkAt(uv, dx, dy, ink, look.$.spacing, look.$.grow);
    return d.vec4f(std.mix(paper, look.$.ink, covered), 1);
  });

  const eye = mat4.identity(d.mat4x4f());
  const projection = d.mat4x4f();

  return {
    print,
    /** What a pass that prints shares with its pipelines. */
    shared: [map.depth, map.held],
    /** Draws the stones' depth from the sun. */
    pass,

    /** Hangs the lamp, for the shadows on the part `wall` of the wall z = 0. */
    place([x, y, z]: Vec3, reach: number, wall: Box) {
      lamp.write({ position: d.vec3f(x, y, z), reach });
      mat4.translation([-x, -y, -z], eye);
      const s = CLIP.near / z;
      mat4.frustum(
        (wall.left - x) * s,
        (wall.right - x) * s,
        (wall.low - y) * s,
        (wall.high - y) * s,
        CLIP.near,
        CLIP.far,
        projection,
      );
      view.write(eye, projection);
    },

    record(frame: Frame) {
      pass.record(frame);
    },
  };
}
