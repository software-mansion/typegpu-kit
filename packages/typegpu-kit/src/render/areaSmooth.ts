import * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import { encoderOf, type Frame } from '../frames.ts';
import { passInto } from '../memo.ts';
import * as pipelines from '../pipelines.ts';
import type * as profiler from '../profiler.ts';
import * as targets from '../targets.ts';
import type { AreaShadowOptions } from './areaShadow.ts';
import { CORNERS, createScreen, overlap } from './screen.ts';
import { octDecode } from './shading.ts';
import { UNWRITTEN } from './shared.ts';
import { common, d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';

/** The formats for one, two or up to four panels, a channel each. */
const FORMATS = [
  { rays: 'r8unorm', shares: 'r16float' },
  { rays: 'rg8unorm', shares: 'rg16float' },
  { rays: 'rgba8unorm', shares: 'rgba16float' },
] as const;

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

/** Holds what shading reads, shared with the pipelines that shade. */
const shown = /* @__PURE__ */ bindings.layout({
  shares: { texture: d.texture2d(d.f32) },
  distances: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
  normal: { texture: d.texture2d(d.f32) },
});

/** What the passes read of the shadows that they trace. */
interface Traced {
  readonly count: number;
  /** Sends one ray to a panel and returns 1 when it gets through, or 0. */
  readonly probe: (at: d.v3f, normal: d.v3f, index: number, k: number) => number;
}

const depthOf = (at: d.v3f) => {
  'use gpu';
  const clip = cameras.current.$.viewProjection * d.vec4f(at, 1);
  return clip.z / clip.w;
};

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
  const { count, probe } = shadows;
  const formats = FORMATS[count <= 2 ? count - 1 : 2];
  // The share of each panel that a pixel sees
  const screen = createScreen(root, options, { format: formats.shares, sampled: true });
  const { picture, state, clamped, depthAt, pointAt, foldedAt, placeOf } = screen;
  const maps = targets.create(root, screen.size, {
    rays: { format: formats.rays, sampled: true },
    /** The mean of the 4 × 4 rays around each pixel. */
    open: { format: formats.rays, sampled: true },
    /** How far each pixel is from the eye. */
    distances: { format: 'r32float', sampled: true },
  });
  const part = shown.bind(
    { shares: picture.now, distances: maps.distances, normal: options.normal },
    'Share the smoothed shadows before creating pipelines that read them.',
  );

  /** Returns the normal on the side of a surface that the camera sees. */
  const facingAt = (pixel: d.v2i, at: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$;
    const toEye = cameras.towards(eye, eye.position + at);
    const normal = screen.normalAt(pixel, toEye);
    return std.select(normal, normal * -1, std.dot(normal, toEye) < 0);
  };

  /** Returns how wide a pixel is where the camera shows a point, in world units. */
  const widthAt = (at: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$;
    const w = (eye.viewProjection * d.vec4f(at, 1)).w;
    return (w * 2) / (cameras.lensOf(eye).y * state.$.region.y);
  };

  /** Returns the depth where the view through a pixel meets the plane of a point at depth `z`. */
  const depthOn = (pixel: d.v2i, z: number, at: d.v3f, facing: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$;
    const beside = pointAt(pixel, z);
    const toEye = cameras.towards(eye, eye.position + beside);
    const rise = std.dot(at - beside, facing) / std.max(std.dot(toEye, facing), 1e-3);
    return depthOf(eye.position + beside + toEye * rise);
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

  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** Returns the shares of the frame before at a place in pixels. Nothing drew past its region. */
  const sharesBefore = (place: d.v2f) => {
    'use gpu';
    const whole = d.vec2f(std.textureDimensions(picture.before.$));
    const uv = std.clamp(place, d.vec2f(0.5), state.$.region - 0.5) / whole;
    return std.textureSampleLevel(picture.before.$, linear.$, uv, 0);
  };

  /** Sends rays to each panel, more beside a soft edge, and keeps the share that got through. */
  const trace = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = depthAt(pixel);
    if (z === cameras.farDepth()) return d.vec4f(1);
    // Started under the surface, a ray would hit it
    const from = pointAt(pixel, std.select(z - ROUNDED, z, cameras.reversed.$));
    const at = cameras.current.$.position + from;
    const facing = facingAt(pixel, from);
    const index = rayOf(pixel);

    const before = placeOf(cameras.previous.$, at).xy;
    let least = d.vec4f(1);
    let most = d.vec4f();
    for (const away of tgpu.unroll(AROUND)) {
      const seen = sharesBefore(before + away);
      least = std.min(least, seen);
      most = std.max(most, seen);
    }
    let open = d.vec4f(1);
    for (const k of tgpu.unroll(std.range(count))) {
      let through = probe(at, facing, index, k);
      if (least[k] < 1 - PLAIN && most[k] > PLAIN) {
        for (let ray = d.u32(1); ray < MORE; ray++) {
          through += probe(at, facing, index + ray * FRAME, k);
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
  const averageOf =
    (open: { readonly $: d.texture2d<d.F32> }) =>
    (pixel: d.v2i, z: number, side: number, stride: number, first: number, fade: number) => {
      'use gpu';
      const eye = cameras.current.$;
      const at = pointAt(pixel, z);
      const facing = facingAt(pixel, at);
      const folded = foldedAt(pixel);
      // Depth runs evenly across the screen on a plane
      const right = depthOn(pixel + d.vec2i(1, 0), z, at, facing);
      const down = depthOn(pixel + d.vec2i(0, 1), z, at, facing);
      const slope = d.vec2f(right, down) - z;
      const point = eye.position + at;
      const beyond = point + cameras.forwardOf(eye) * (widthAt(point) * SAME);
      const slack = std.abs(depthOf(beyond) - z);
      // On something too thin for the others to fall on it, the pixel's own counts
      let sum = std.textureLoad(open.$, pixel, 0) * ALONE;
      let total = d.f32(ALONE);
      for (let i = d.i32(0); i < d.i32(side * side); i++) {
        const place = d.vec2i(i % d.i32(side), d.i32(i / d.i32(side)));
        const near = clamped(pixel + place * d.i32(stride) - d.i32(first));
        const off = std.abs(depthAt(near) - z - std.dot(slope, d.vec2f(near - pixel))) / slack;
        const turned = std.abs(foldedAt(near) - folded);
        const inner = 1 - (std.abs(d.vec2f(place) * 2 + 1 - d.f32(side)) / d.f32(side)) * fade;
        const weight =
          inner.x * inner.y * std.saturate(2 - off) * std.saturate(2 - (turned.x + turned.y) * 6);
        sum += std.textureLoad(open.$, near, 0) * weight;
        total += weight;
      }
      return sum / total;
    };
  const averageRays = averageOf(maps.rays);
  const averageMeans = averageOf(maps.open);

  /** Averages the 4 × 4 rays around each pixel, all different ones. */
  const average = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = depthAt(pixel);
    if (z === cameras.farDepth()) return d.vec4f(1);
    // The middle of an even square is between pixels, so it falls on either side in turn
    const first = d.i32(2 - (state.$.frame & 1));
    return averageRays(pixel, z, 4, 1, first, d.f32(0));
  });

  /** Averages those means again, then over the frames. */
  const smooth = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: { shares: d.location(0, d.vec4f), distance: d.location(1, d.vec4f) },
  })(({ position }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = depthAt(pixel);
    if (z === cameras.farDepth()) return { shares: d.vec4f(1), distance: d.vec4f() };
    // The same rays leave broader blotches in the wider soft edges of a larger picture. The step
    // divides the 4 pixels of a mean, as any other counts some rays more and draws a grid
    const side = std.select(d.f32(4), d.f32(6), state.$.region.y > LARGE);
    let now = averageMeans(pixel, z, side, 4, side * 2 - 2, d.f32(1));
    const at = pointAt(pixel, z);
    const before = placeOf(cameras.previous.$, cameras.current.$.position + at);
    if (before.z > 0 && state.$.settled === 1) {
      // Shares of another light or view can stray no further than the noise does
      const noise = std.sqrt(std.max(now * (1 - now), d.vec4f()) / RAYS) + FLOOR;
      now = std.mix(std.clamp(sharesBefore(before.xy), now - noise, now + noise), now, BLEND);
    }
    const distance = std.dot(at, cameras.forwardOf(cameras.current.$));
    return { shares: now, distance: d.vec4f(distance, 0, 0, 0) };
  });

  const vertex = common.fullScreenTriangle;
  const rays = { format: formats.rays };
  const tracing = screen.pass([...screen.seen, picture.before], (cfg) =>
    cfg.createRenderPipeline({ vertex, fragment: trace, targets: rays }).$name('panel rays'),
  );
  const averaging = screen.pass([...screen.seen, maps.rays], (cfg) =>
    cfg.createRenderPipeline({ vertex, fragment: average, targets: rays }).$name('panel average'),
  );
  const smoothing = screen.pass([...screen.seen, maps.open, picture.before], (cfg) =>
    cfg
      .createRenderPipeline({
        vertex,
        fragment: smooth,
        targets: { shares: { format: formats.shares }, distance: { format: 'r32float' } },
      })
      .$name('panel smooth'),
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
      const place = placeOf(cameras.current.$, position);
      // Another camera, such as a mirror's, sees points that the depth doesn't show
      if (!screen.shows(place)) return d.vec4f(1);

      const slack = widthAt(position) * NEAR;
      let sum = d.vec4f();
      let total = d.f32(0);
      for (const corner of tgpu.unroll(CORNERS)) {
        const near = clamped(d.vec2i(std.floor(place.xy - 0.5) + corner));
        const folded = std.textureLoad(part.$.normal, near, 0).xy;
        const turned = 1 - std.abs(std.dot(octDecode(folded), facing));
        const off =
          std.abs(std.textureLoad(part.$.distances, near, 0).x - place.z) / slack +
          std.select(turned * 4, 0, folded.x > UNWRITTEN / 2);
        // At an edge none may match, and then the closest counts
        const weight = overlap(place.xy, corner) * std.saturate(2 - off) + 1e-4 / (1 + off * off);
        sum += std.textureLoad(part.$.shares, near, 0) * weight;
        total += weight;
      }
      return sum / total;
    })
    .pipe(options.camera.inject());

  return {
    /** Holds what `shares` reads, for the passes that shade. */
    part,

    shares,

    initAsync: (compile: pipelines.Compile = pipelines.compile) =>
      compile([tracing.pipeline, averaging.pipeline, smoothing.pipeline]),

    /** Keeps the textures that shading binds while no shadow draws. */
    rest() {
      maps.fit();
      picture.fit();
      picture.reset();
    },

    /** Records the passes, the first with `opening` and the last with `closing`. */
    record(
      target: Frame | TgpuCommandEncoder,
      opening: profiler.Split['opening'],
      closing: profiler.Split['closing'],
    ) {
      maps.fit();
      screen.turn(target);
      const encoder = encoderOf(target);
      tracing.record(encoder, into(maps.rays.view, opening));
      averaging.record(encoder, into(maps.open.view));
      intoBoth.colorAttachments[0].view = picture.now.view;
      intoBoth.colorAttachments[1].view = maps.distances.view;
      intoBoth.timestampWrites = closing;
      smoothing.record(encoder, intoBoth);
    },

    destroy() {
      maps.destroy();
      picture.destroy();
    },
  };
}
