import * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import { encoderOf, onSettle, type Frame } from '../frames.ts';
import { memo, passInto } from '../memo.ts';
import * as pipelines from '../pipelines.ts';
import * as profiler from '../profiler.ts';
import * as targets from '../targets.ts';
import type { Depth } from '../targets.ts';
import type { Normal } from './screen.ts';
import type { AreaShadowOptions } from './areaShadow.ts';
import { octDecode } from './shading.ts';
import { UNWRITTEN } from './shared.ts';
import {
  common,
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuCommandEncoder,
  type TgpuRenderPipeline,
  type TgpuRoot,
  type TgpuTexture,
} from 'typegpu';

/** The formats for one, two or up to four panels, a channel each. */
const FORMATS = [
  { rays: 'r8unorm', shares: 'r16float' },
  { rays: 'rg8unorm', shares: 'rg16float' },
  { rays: 'rgba8unorm', shares: 'rgba16float' },
] as const;
type Format = (typeof FORMATS)[number];
type Picture<F extends GPUTextureFormat> = TgpuTexture<{ size: [number, number]; format: F }> &
  SampledFlag;

/** Pixels a side of the square whose every pixel sends another ray, a power of two. */
const TILE = 64;
/** Rays between one frame and the next, so far that each pixel's own rays spread out fast. */
const FRAME = 323 * TILE * TILE;
/** Rays from a pixel beside a soft edge, where one alone leaves blotches in a moving shadow. */
const MORE = 3;
/** Where the last frame is searched for a soft edge, in pixels around each one. */
const AROUND = [d.vec2f(), d.vec2f(-10), d.vec2f(10), d.vec2f(10, -10), d.vec2f(-10, 10)];
/** A share this close to 0 or 1 is all shadow or all light. */
const PLAIN = 0.02;
/** Shadows with more rows than this are smoothed over a wider square. */
const LARGE = 1000;
/** Each frame counts for this much of the mean. */
const BLEND = 0.05;
/** One frame strays from the truth about as much as the mean of this many random rays, and more. */
const RAYS = 450;
const FLOOR = 0.01;

/** A pixel's own mean weighs this much beside up to 1 for each of those around it. */
const ALONE = 1e-3;
/** Standard depth is this uncertain, which far from the camera is a long way. */
const ROUNDED = 4e-7;

/** Pixels off a surface's plane by more than this many times a pixel's width are another surface. */
const SAME = 6;
/** What a pixel shows may lie this many widths from the point that shading asks about. */
const NEAR = 4;

const State = d.struct({
  /** Measures the drawn region of the depth in texels. */
  region: d.vec2f,
  /** Holds 1 when the frame before still counts, or 0. */
  settled: d.u32,
  frame: d.u32,
});

const surfaceLayout = tgpu.bindGroupLayout({
  depth: { texture: d.textureDepth2d() },
  normal: { texture: d.texture2d(d.f32) },
});
const blurLayout = tgpu.bindGroupLayout({ open: { texture: d.texture2d(d.f32) } });
const historyLayout = tgpu.bindGroupLayout({ shares: { texture: d.texture2d(d.f32) } });

/** Holds what shading reads, shared with the pipelines that shade. */
const shown = /* @__PURE__ */ bindings.layout({
  shares: { texture: d.texture2d(d.f32) },
  distances: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
  normal: { texture: d.texture2d(d.f32) },
});

const rayAt = (pixel: d.v2f, region: d.v2f) => {
  'use gpu';
  return cameras.rayOf(cameras.current.$, (pixel / region) * d.vec2f(2, -2) + d.vec2f(-1, 1));
};

const pointAt = (pixel: d.v2f, z: number, region: d.v2f) => {
  'use gpu';
  const eye = cameras.current.$;
  const ray = rayAt(pixel, region);
  const distance = cameras.distanceOf(eye, z);
  return ray.origin + ray.direction * (distance / std.dot(ray.direction, cameras.forwardOf(eye)));
};

/** Returns the normal of what a pixel shows from the depth around it. */
const flatAt = (pixel: d.v2i, toEye: d.v3f, region: d.v2f) => {
  'use gpu';
  // At the edge of the picture, the pixel next to it has a neighbour on each side
  const middle = std.clamp(pixel, d.vec2i(1), d.vec2i(region) - 2);
  const z = std.textureLoad(surfaceLayout.$.depth, middle, 0);
  const at = pointAt(d.vec2f(middle) + 0.5, z, region);
  const sides = d.arrayOf(d.vec3f, 2)();
  for (const i of tgpu.unroll([0, 1])) {
    const next = d.vec2i(1 - i, i);
    const after = std.textureLoad(surfaceLayout.$.depth, middle + next, 0);
    const before = std.textureLoad(surfaceLayout.$.depth, middle - next, 0);
    // The nearer in depth is more likely on the same surface
    const forward = std.abs(after - z) < std.abs(before - z);
    const way = std.select(d.i32(-1), d.i32(1), forward);
    const beside = d.vec2f(middle + next * way) + 0.5;
    sides[i] = (pointAt(beside, std.select(before, after, forward), region) - at) * d.f32(way);
  }
  const normal = std.cross(sides[0], sides[1]);
  const squared = std.dot(normal, normal);
  if (!(squared > 1e-20)) return d.vec3f(toEye);
  return normal * std.inverseSqrt(squared);
};

/**
 * Returns the prepass's normal, or the depth's where the prepass wrote none, turned to the side of
 * the surface that the camera sees.
 */
const facingAt = (pixel: d.v2i, folded: d.v2f, at: d.v3f, region: d.v2f) => {
  'use gpu';
  const toEye = cameras.towards(cameras.current.$, at);
  let normal = octDecode(folded);
  if (folded.x > UNWRITTEN / 2) normal = flatAt(pixel, toEye, region);
  return std.select(normal, normal * -1, std.dot(normal, toEye) < 0);
};

const distanceTo = (view: cameras.Camera, at: d.v3f) => {
  'use gpu';
  return std.dot(at - view.position, cameras.forwardOf(view));
};

/** Returns how wide a pixel is where a view shows a point, in world units. */
const widthAt = (view: cameras.Camera, at: d.v3f, region: d.v2f) => {
  'use gpu';
  const w = (view.viewProjection * d.vec4f(at, 1)).w;
  return (w * 2) / (cameras.lensOf(view).y * region.y);
};

/** Returns the depth where the view through a pixel meets a plane. */
const depthOn = (pixel: d.v2f, at: d.v3f, facing: d.v3f, region: d.v2f) => {
  'use gpu';
  const ray = rayAt(pixel, region);
  const slant = std.min(std.dot(ray.direction, facing), -1e-3);
  const point = ray.origin + ray.direction * (std.dot(at - ray.origin, facing) / slant);
  const clip = cameras.current.$.viewProjection * d.vec4f(point, 1);
  return clip.z / clip.w;
};

/** What the passes read of the shadows that they trace. */
interface Traced {
  readonly count: number;
  /** Sends one ray to a panel and returns 1 when it gets through, or 0. */
  readonly probe: (at: d.v3f, normal: d.v3f, index: number, k: number) => number;
}

const passOf = <T>(fragment: T) => ({ vertex: common.fullScreenTriangle, fragment });
const attach = () => ({
  view: undefined as never as GPUTextureView,
  loadOp: 'clear' as const,
  storeOp: 'store' as const,
});

/**
 * Creates the passes that send rays from each pixel to each shadowed panel and average what they
 * find, over neighbouring pixels and over frames, a channel for each panel.
 */
export function createAreaSmooth(root: TgpuRoot, options: AreaShadowOptions, shadows: Traced) {
  const { camera, depth, normal } = options;
  const { count } = shadows;
  const size = {
    get width() {
      return depth.output.props.size[0];
    },
    get height() {
      return depth.output.props.size[1] ?? 1;
    },
  };
  const formats: Format = FORMATS[count <= 2 ? count - 1 : 2];
  const maps = targets.create(root, size, {
    rays: { format: formats.rays, sampled: true },
    /** The mean of the 4 × 4 rays around each pixel. */
    open: { format: formats.rays, sampled: true },
    /** The share of each panel that a pixel sees. Each frame reads one and writes the other. */
    sharesA: { format: formats.shares, sampled: true },
    sharesB: { format: formats.shares, sampled: true },
    /** How far each pixel is from the eye. */
    distances: { format: 'r32float', sampled: true },
  });
  const history = targets.pair(maps.sharesA, maps.sharesB);
  const state = root.createUniform(State);
  const part = shown.bind(
    {
      shares: history.read,
      distances: maps.distances,
      normal,
    },
    'Share the smoothed shadows before creating pipelines that read them.',
  );

  const clamped = (pixel: d.v2i) => {
    'use gpu';
    return std.clamp(pixel, d.vec2i(), d.vec2i(state.$.region) - 1);
  };

  /** Returns the place of a pixel's ray: any square of 4, 16 or 64 pixels holds one whole run. */
  const rayOf = (pixel: d.v2i) => {
    'use gpu';
    const y = d.u32(pixel.y);
    const cross = d.u32(pixel.x) ^ y;
    let rank = d.u32(0);
    for (const bit of tgpu.unroll([0, 1, 2, 3, 4, 5])) {
      rank |= ((cross >>> d.u32(bit)) & 1) << d.u32(bit * 2);
      rank |= ((y >>> d.u32(bit)) & 1) << d.u32(bit * 2 + 1);
    }
    return rank + state.$.frame * MORE * FRAME;
  };

  /** Returns where a view shows a point, in pixels, and the clip w. */
  const screenOf = (view: cameras.Camera, at: d.v3f) => {
    'use gpu';
    const clip = view.viewProjection * d.vec4f(at, 1);
    return d.vec3f(((clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5) * state.$.region, clip.w);
  };

  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** Returns the shares of the frame before at a place in pixels. Nothing drew past its region. */
  const sharesBefore = (place: d.v2f) => {
    'use gpu';
    const whole = d.vec2f(std.textureDimensions(historyLayout.$.shares));
    const uv = std.clamp(place, d.vec2f(0.5), state.$.region - 0.5) / whole;
    return std.textureSampleLevel(historyLayout.$.shares, linear.$, uv, 0);
  };

  /** Sends rays to each panel, more beside a soft edge, and keeps the share that got through. */
  const trace = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = std.textureLoad(surfaceLayout.$.depth, pixel, 0);
    if (z === cameras.farDepth()) return d.vec4f(1);
    // Started under the surface, a ray would hit it
    const over = std.select(z - ROUNDED, z, cameras.reversed.$);
    const at = pointAt(position.xy, over, state.$.region);
    const folded = std.textureLoad(surfaceLayout.$.normal, pixel, 0).xy;
    const facing = facingAt(pixel, folded, at, state.$.region);
    const index = rayOf(pixel);

    const before = screenOf(cameras.previous.$, at).xy;
    let least = d.vec4f(1);
    let most = d.vec4f();
    for (const away of tgpu.unroll(AROUND)) {
      const seen = sharesBefore(before + away);
      least = std.min(least, seen);
      most = std.max(most, seen);
    }
    let open = d.vec4f(1);
    for (const k of tgpu.unroll(std.range(count))) {
      let through = shadows.probe(at, facing, index, k);
      if (least[k] < 1 - PLAIN && most[k] > PLAIN) {
        for (let ray = d.u32(1); ray < MORE; ray++) {
          through += shadows.probe(at, facing, index + ray * FRAME, k);
        }
        through /= MORE;
      }
      open[k] = through;
    }
    return open;
  });

  /**
   * Averages a square of `side` pixels a side on the surface at a pixel, `stride` apart and from
   * `first` before it. With a `fade` of 1 it counts less towards the edges, which hides the square.
   */
  const averaged = (
    pixel: d.v2i,
    z: number,
    at: d.v3f,
    side: number,
    stride: number,
    first: number,
    fade: number,
  ) => {
    'use gpu';
    const region = state.$.region;
    const eye = cameras.current.$;
    const folded = std.textureLoad(surfaceLayout.$.normal, pixel, 0).xy;
    const facing = facingAt(pixel, folded, at, region);
    // Depth runs evenly across the screen on a plane
    const middle = d.vec2f(pixel) + 0.5;
    const slope =
      d.vec2f(
        depthOn(middle + d.vec2f(1, 0), at, facing, region),
        depthOn(middle + d.vec2f(0, 1), at, facing, region),
      ) - z;
    const beyond = at + cameras.forwardOf(eye) * (widthAt(eye, at, region) * SAME);
    const clip = eye.viewProjection * d.vec4f(beyond, 1);
    const slack = std.abs(clip.z / clip.w - z);
    // On something too thin for the others to fall on it, the pixel's own counts
    let sum = std.textureLoad(blurLayout.$.open, pixel, 0) * ALONE;
    let total = d.f32(ALONE);
    for (let i = d.i32(0); i < d.i32(side * side); i++) {
      const place = d.vec2i(i % d.i32(side), d.i32(i / d.i32(side)));
      const near = clamped(pixel + place * d.i32(stride) - d.i32(first));
      const there = std.textureLoad(surfaceLayout.$.depth, near, 0);
      const off = std.abs(there - z - std.dot(slope, d.vec2f(near - pixel))) / slack;
      const turned = std.abs(std.textureLoad(surfaceLayout.$.normal, near, 0).xy - folded);
      const inner = 1 - (std.abs(d.vec2f(place) * 2 + 1 - d.f32(side)) / d.f32(side)) * fade;
      const weight =
        inner.x * inner.y * std.saturate(2 - off) * std.saturate(2 - (turned.x + turned.y) * 6);
      sum += std.textureLoad(blurLayout.$.open, near, 0) * weight;
      total += weight;
    }
    return sum / total;
  };

  /** Averages the 4 × 4 rays around each pixel, all different ones. */
  const average = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = std.textureLoad(surfaceLayout.$.depth, pixel, 0);
    if (z === cameras.farDepth()) return d.vec4f(1);
    // The middle of an even square is between pixels, so it falls on either side in turn
    const first = d.i32(2 - (state.$.frame & 1));
    return averaged(pixel, z, pointAt(position.xy, z, state.$.region), 4, 1, first, d.f32(0));
  });

  /** Averages those means again, then over the frames. */
  const smooth = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: { shares: d.location(0, d.vec4f), distance: d.location(1, d.vec4f) },
  })(({ position }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = std.textureLoad(surfaceLayout.$.depth, pixel, 0);
    if (z === cameras.farDepth()) return { shares: d.vec4f(1), distance: d.vec4f() };
    const region = state.$.region;
    const at = pointAt(position.xy, z, region);
    // The same rays leave broader blotches in the wider soft edges of a larger picture. The step
    // divides the 4 pixels of a mean, as any other counts some rays more and draws a grid
    const side = std.select(d.f32(4), d.f32(6), region.y > LARGE);
    let now = averaged(pixel, z, at, side, 4, side * 2 - 2, d.f32(1));
    const last = cameras.previous.$;
    const before = screenOf(last, at);
    if (before.z > 0 && state.$.settled === 1) {
      // Shares of another light or view can stray no further than the noise does
      const noise = std.sqrt(std.max(now * (1 - now), d.vec4f()) / RAYS) + FLOOR;
      now = std.mix(std.clamp(sharesBefore(before.xy), now - noise, now + noise), now, BLEND);
    }
    return { shares: now, distance: d.vec4f(distanceTo(cameras.current.$, at), 0, 0, 0) };
  });

  const withCamera = root.pipe(camera.inject());
  const traced = withCamera.createRenderPipeline({
    ...passOf(trace),
    targets: { format: formats.rays },
  });
  const blurred = withCamera.createRenderPipeline({
    ...passOf(average),
    targets: { format: formats.rays },
  });
  const smoothed = withCamera.createRenderPipeline({
    ...passOf(smooth),
    targets: { shares: { format: formats.shares }, distance: { format: 'r32float' } },
  });
  const surfaceGroup = memo((deep: Depth, faced: Normal) =>
    root.createBindGroup(surfaceLayout, {
      depth: deep.createView(d.textureDepth2d()),
      normal: faced,
    }),
  );
  const blurGroup = memo((open: Picture<Format['rays']>) =>
    root.createBindGroup(blurLayout, { open }),
  );
  const historyGroup = memo((shares: Picture<Format['shares']>) =>
    root.createBindGroup(historyLayout, { shares }),
  );
  const into = passInto();
  const intoBoth = {
    colorAttachments: [attach(), attach()],
    timestampWrites: undefined as GPURenderPassTimestampWrites | undefined,
  };

  /** Returns the shares of every panel at a point, from the four nearest pixels of its surface. */
  const shares = tgpu
    .fn(
      [d.vec3f, d.vec3f],
      d.vec4f,
    )((position, facing) => {
      'use gpu';
      const eye = cameras.current.$;
      const region = state.$.region;
      const spot = screenOf(eye, position);
      // Another camera, such as a mirror's, sees points that the depth doesn't show
      const outside = std.any(std.lt(spot.xy, d.vec2f(-1))) || std.any(std.gt(spot.xy, region + 1));
      if (spot.z <= 0 || outside) return d.vec4f(1);

      const distance = distanceTo(eye, position);
      const slack = widthAt(eye, position, region) * NEAR;
      const corner = std.floor(spot.xy - 0.5);
      const f = spot.xy - 0.5 - corner;
      let sum = d.vec4f();
      let total = d.f32(0);
      for (const y of tgpu.unroll([0, 1])) {
        for (const x of tgpu.unroll([0, 1])) {
          const near = clamped(d.vec2i(corner) + d.vec2i(x, y));
          const folded = std.textureLoad(part.$.normal, near, 0).xy;
          const turned = 1 - std.abs(std.dot(octDecode(folded), facing));
          const off =
            std.abs(std.textureLoad(part.$.distances, near, 0).x - distance) / slack +
            std.select(turned * 4, 0, folded.x > UNWRITTEN / 2);
          const overlap = (x === 1 ? f.x : 1 - f.x) * (y === 1 ? f.y : 1 - f.y);
          // At an edge none may match, and then the closest counts
          const weight = overlap * std.saturate(2 - off) + 1e-4 / (1 + off * off);
          sum += std.textureLoad(part.$.shares, near, 0) * weight;
          total += weight;
        }
      }
      return sum / total;
    })
    .pipe(camera.inject());

  let frame = 0;
  let fresh = true;
  const region = d.vec2f();
  /** Writes the frame's number, its region, and whether it may read the one before. */
  const advance = () => {
    const { width, height } = depth.region ?? size;
    const across = Math.min(size.width, targets.pixels(width));
    const down = Math.min(size.height, targets.pixels(height));
    if (across !== region.x || down !== region.y) fresh = true;
    region.x = across;
    region.y = down;
    state.write({ region, settled: fresh ? 0 : 1, frame });
    fresh = false;
    frame = (frame + 1) % 0x10000;
  };
  const draw = (
    encoder: TgpuCommandEncoder,
    pass: typeof intoBoth | ReturnType<typeof into>,
    pipeline: TgpuRenderPipeline,
    open?: Picture<Format['rays']>,
    before?: Picture<Format['shares']>,
  ) => {
    const drawing = encoder.beginRenderPass(pass);
    drawing.setViewport(0, 0, region.x, region.y, 0, 1);
    drawing.setPipeline(pipeline);
    drawing.setBindGroup(surfaceGroup(depth.output, normal.output));
    if (open) drawing.setBindGroup(blurGroup(open));
    if (before) drawing.setBindGroup(historyGroup(before));
    drawing.draw(3);
    drawing.end();
  };

  return {
    /** Holds what `shares` reads, for the passes that shade. */
    part,

    shares,

    initAsync: (compile: pipelines.Compile = pipelines.compile) =>
      compile([traced, blurred, smoothed]),

    /** Keeps the textures that shading binds while no shadow draws. */
    rest() {
      maps.fit();
      fresh = true;
    },

    /** Records the passes, the first with `opening` and the last with `closing`. */
    record(
      target: Frame | TgpuCommandEncoder,
      opening: profiler.Split['opening'],
      closing: profiler.Split['closing'],
    ) {
      if (maps.fit()) fresh = true;
      advance();

      const encoder = encoderOf(target);
      const before = history.read.output;
      draw(encoder, into(maps.rays.view, opening), traced, undefined, before);
      draw(encoder, into(maps.open.view), blurred, maps.rays.output);

      intoBoth.colorAttachments[0].view = history.write.view;
      intoBoth.colorAttachments[1].view = maps.distances.view;
      intoBoth.timestampWrites = closing;
      draw(encoder, intoBoth, smoothed, maps.open.output, before);
      history.swap();
      onSettle(target, (outcome) => {
        if (outcome === 'submitted') return;
        history.swap();
        fresh = true;
      });
    },

    destroy: () => maps.destroy(),
  };
}
