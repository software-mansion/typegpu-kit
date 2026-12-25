import * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import type { Frame } from '../frames.ts';
import * as history from '../history.ts';
import type { Produces } from '../inject.ts';
import * as targets from '../targets.ts';
import type { Depth, SizeSource } from '../targets.ts';
import { octDecode } from './shading.ts';
import { UNWRITTEN } from './shared.ts';
import {
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuCommandEncoder,
  type TgpuRenderPassDescriptor,
  type TgpuRenderPipeline,
  type TgpuRoot,
  type TgpuTexture,
  type WithBinding,
} from 'typegpu';

/** This type accepts the sampled `rg16float` target that `ao.normal` writes. */
export type Normal = TgpuTexture<{
  size: readonly number[];
  format: 'rg16float';
  sampleCount?: 1;
}> &
  SampledFlag;

/** What a camera saw, drawn before shading. */
export interface Prepass {
  readonly camera: cameras.View;
  readonly depth: Produces<Depth> & { readonly region?: SizeSource | undefined };
  readonly normal?: Produces<Normal> | undefined;
  readonly region?: SizeSource | undefined;
}

const State = d.struct({
  /** Measures the drawn region in texels. */
  region: d.vec2f,
  /** Differs between frames, for noise that averages out over them. */
  frame: d.u32,
  /** Holds 1 while the last picture may count, or 0. */
  settled: d.u32,
});

const depthLayout = /* @__PURE__ */ bindings.layout({ depth: { texture: d.textureDepth2d() } });
const normalLayout = /* @__PURE__ */ bindings.layout({ normal: { texture: d.texture2d(d.f32) } });

/** Steps to the four pixels around a place, from the one up and left of it. */
export const CORNERS = [d.vec2f(), d.vec2f(1, 0), d.vec2f(0, 1), d.vec2f(1)];

/** Returns how much of a pixel's square around `place` covers the pixel a step away. */
export const overlap = (place: d.v2f, corner: d.v2f) => {
  'use gpu';
  const across = std.abs(1 - corner - std.fract(place - 0.5));
  return across.x * across.y;
};

/**
 * Reads the surfaces that a prepass drew and keeps a picture of them that each frame draws from the
 * last. Occlusion and the shadows of area lights both send a few rays from each pixel, then average
 * them over neighbours on the same surface and over frames.
 */
export function createScreen<const S extends targets.PersistentSpec>(
  root: TgpuRoot,
  prepass: Prepass,
  spec: S,
) {
  const { camera, depth, normal } = prepass;
  const size: SizeSource = {
    get width() {
      return depth.output.props.size[0];
    },
    get height() {
      return depth.output.props.size[1] ?? 1;
    },
  };
  const picture = history.picture(root, size, spec);
  const state = root.createUniform(State);
  const depths = depthLayout.bind({ depth });
  const normals = normal && normalLayout.bind({ normal });
  const faced = normals !== undefined;

  const clamped = (pixel: d.v2i) => {
    'use gpu';
    return std.clamp(pixel, d.vec2i(), d.vec2i(state.$.region) - 1);
  };

  const depthAt = (pixel: d.v2i) => {
    'use gpu';
    return std.textureLoad(depths.$.depth, pixel, 0);
  };

  /** Returns the vector from the eye to what a pixel shows at a depth. */
  const pointAt = (pixel: d.v2i, z: number) => {
    'use gpu';
    const ndc = ((d.vec2f(pixel) + 0.5) / state.$.region) * d.vec2f(2, -2) + d.vec2f(-1, 1);
    return cameras.fromEye(cameras.current.$, ndc, z);
  };

  /** Returns the normal of what a pixel shows from the depth around it. */
  const flatAt = (pixel: d.v2i, toEye: d.v3f) => {
    'use gpu';
    // At the edge of the picture, the pixel next to it has a neighbour on each side
    const middle = std.clamp(pixel, d.vec2i(1), d.vec2i(state.$.region) - 2);
    const z = depthAt(middle);
    const at = pointAt(middle, z);
    const sides = d.arrayOf(d.vec3f, 2)();
    for (const i of tgpu.unroll([0, 1])) {
      const next = d.vec2i(1 - i, i);
      const after = depthAt(middle + next);
      const before = depthAt(middle - next);
      // The nearer in depth is more likely on the same surface
      const forward = std.abs(after - z) < std.abs(before - z);
      const way = std.select(d.i32(-1), d.i32(1), forward);
      sides[i] =
        (pointAt(middle + next * way, std.select(before, after, forward)) - at) * d.f32(way);
    }
    const across = std.cross(sides[1], sides[0]);
    const squared = std.dot(across, across);
    if (!(squared > 1e-20)) return d.vec3f(toEye);
    return across * std.inverseSqrt(squared);
  };

  /** Returns the normal the prepass wrote, folded, or `UNWRITTEN`. */
  const foldedAt = (pixel: d.v2i) => {
    'use gpu';
    if (normals === undefined) return d.vec2f(UNWRITTEN);
    return std.textureLoad(normals.$.normal, pixel, 0).xy;
  };

  /** Returns the prepass's normal, or the depth's where the prepass wrote none. */
  const normalAt = (pixel: d.v2i, toEye: d.v3f) => {
    'use gpu';
    const folded = foldedAt(pixel);
    if (folded.x < UNWRITTEN / 2) return octDecode(folded);
    return flatAt(pixel, toEye);
  };

  /** Returns where a view shows a world point, in pixels, and its distance ahead of the eye. */
  const placeOf = (view: cameras.Camera, at: d.v3f) => {
    'use gpu';
    const clip = view.viewProjection * d.vec4f(at, 1);
    const place = ((clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5) * state.$.region;
    return d.vec3f(place, std.dot(at - view.position, cameras.forwardOf(view)));
  };

  /** Returns whether a place that `placeOf` gave lies in the picture, give or take a pixel. */
  const shows = (place: d.v3f) => {
    'use gpu';
    const past = std.abs(place.xy * 2 - state.$.region) - state.$.region;
    return place.z > 0 && std.max(past.x, past.y) < 2;
  };

  const region = d.vec2f();
  return {
    size,
    picture,
    state,
    region: {
      get width() {
        return region.x;
      },
      get height() {
        return region.y;
      },
    } as SizeSource,
    faced,
    clamped,
    depthAt,
    pointAt,
    foldedAt,
    normalAt,
    placeOf,
    shows,

    /** Creates a pass over every pixel, whose fragment may also read `parts`. */
    pass(parts: readonly bindings.Shareable[], create: (cfg: WithBinding) => TgpuRenderPipeline) {
      const shared = bindings.share(root, [depths, ...(normals ? [normals] : []), ...parts]);
      const pipeline = create(root.pipe(camera.inject()).pipe(shared.inject()));
      return {
        pipeline,
        record(encoder: TgpuCommandEncoder, into: TgpuRenderPassDescriptor) {
          const pass = encoder.beginRenderPass(into);
          pass.setViewport(0, 0, region.x, region.y, 0, 1);
          pass.setPipeline(pipeline);
          shared.bind(pass);
          pass.draw(3);
          pass.end();
        },
      };
    },

    /** Starts a frame's picture, before its passes. */
    turn(target: Frame | TgpuCommandEncoder) {
      const active = prepass.region ?? depth.region ?? size;
      const width = Math.min(size.width, targets.pixels(active.width));
      const height = Math.min(size.height, targets.pixels(active.height));
      if (width !== region.x || height !== region.y) picture.reset();
      region.x = width;
      region.y = height;
      const frame = picture.count % 0x10000;
      state.write({ region, frame, settled: picture.turn(target) ? 1 : 0 });
    },
  };
}
