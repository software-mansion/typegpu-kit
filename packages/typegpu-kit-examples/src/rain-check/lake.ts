import { cameras, passes, pipelines, shading, type targets } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { TICK } from './cells.ts';
import { EDGE } from './edge.ts';
import { DRY, type Water } from './water.ts';
import { CELL, CELLS, PAGE } from './week.ts';

/** The mesh of the surface: a vertex every other cell. */
const NET = { x: CELLS.x / 2, z: CELLS.z / 2 };
/** The corner of a quad each of its six vertices is: bit 0 to the right, bit 1 to the front. */
const QUAD_CORNERS = tgpu.const(d.arrayOf(d.u32, 6), [0, 2, 1, 1, 2, 3]);

/** What water takes out of light over one day column of it, so that deep water is turquoise. */
const ABSORB = d.vec3f(4.6, 0.78, 0.5);
/** Light the water scatters back, per depth. */
const SCATTER = d.vec3f(0.004, 0.17, 0.22);
const FOAM = d.vec3f(0.95, 0.98, 1);
const REFLECTANCE = 0.025;

/** The waterfall: how long it falls, its rows and how fast. */
const FALLS = { seconds: 1.6, rows: 46, columns: EDGE.columns, gravity: 9 };

type Sampled = targets.Target<{ format: 'rgba16float'; sampled: true }>;
type Far = targets.Target<{ format: 'depth32float'; sampled: true }>;

/**
 * Draws the water: a surface through its heights that bends, tints and mirrors what the opaque
 * pass drew behind it, and the sheet that pours over the front edge.
 */
export function createLake(
  root: TgpuRoot,
  {
    water,
    behind,
    far,
    sky,
  }: {
    readonly water: Water;
    /** The picture without water, and how far its surfaces are. */
    readonly behind: Sampled;
    readonly far: Far;
    /** The light from a direction above the week. */
    readonly sky: (direction: d.v3f) => d.v3f;
  },
) {
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Where the opaque picture lies at `uv`, as a vector from the eye. */
  const behindAt = (uv: d.v2f) => {
    'use gpu';
    const size = d.vec2f(std.textureDimensions(far.$));
    const depth = std.textureLoad(far.$, d.vec2i(std.saturate(uv) * (size - 1)), 0);
    const ndc = (uv * 2 - 1) * d.vec2f(1, -1);
    return cameras.fromEye(cameras.current.$, ndc, depth);
  };

  /** Light off the water: the bent picture through it, the sky off it, foam on it and air in it. */
  const shaded = (world: d.v3f, normal: d.v3f, foam: number, thick: number, air: number) => {
    'use gpu';
    const eye = cameras.current.$;
    const toEye = eye.position - world;
    const distance = std.length(toEye);
    const view = toEye / distance;
    const clip = cameras.toClip(world);
    const uv = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;

    const bend = d.vec2f(std.dot(normal, eye.right), -std.dot(normal - d.vec3f(0, 1, 0), eye.up));
    const reach = std.min(thick, 0.5) * 0.34;
    let through = uv - bend * (reach / distance);
    let seen = behindAt(through);
    if (std.length(seen) < distance) {
      // What stands in front of the water is not behind it
      through = d.vec2f(uv);
      seen = behindAt(uv);
    }
    const path = std.clamp(std.length(seen) - distance, 0, std.max(thick * 2.2, 0.02));
    const deep = std.min(path, 1.2);
    const picture = std.textureSampleLevel(behind.$, smooth.$, through, 0).xyz;
    const kept = std.exp(ABSORB * -deep);

    const point = shading.pointAt(world, normal);
    const sun = shading.settings();
    // The air in falling water spreads the light, shadows and all
    const lit = std.mix(shading.sunShadow.$(point), 1, air);
    const bright =
      sun.sunColor * (sun.sunIntensity * lit * 0.75) + sun.skyTop * sun.skyIntensity * 0.9;
    let color =
      picture * kept * (1 - air) + SCATTER * (1 + air * 3) * bright * (1 - std.exp(-deep * 1.7));

    const cosine = std.saturate(std.dot(normal, view));
    const fresnel = REFLECTANCE + (1 - REFLECTANCE) * std.pow(1 - cosine, 5);
    const mirrored = std.reflect(view * -1, normal);
    color = std.mix(color, sky(mirrored), fresnel);
    const toSun = std.normalize(sun.sunDirection);
    const glint = std.pow(std.saturate(std.dot(mirrored, toSun)), 900);
    const sheen = std.pow(std.saturate(std.dot(mirrored, toSun)), 60);
    color += sun.sunColor * (sun.sunIntensity * lit * (glint * 26 + sheen * 0.12));
    // Foam is lit by its slope, or steep foam looks like broken ice
    const faces = 0.62 + 0.38 * std.saturate(std.dot(normal, toSun));
    return std.mix(color, FOAM * bright * 1.25 * faces, foam);
  };

  const Skin = d.struct({ position: d.vec4f, world: d.vec3f });
  const surface = passes.drawing({
    label: 'water surface',
    Vertex: Skin,
    at: (vertex, _instance) => {
      'use gpu';
      const quad = std.intdiv(vertex, 6);
      const corner = QUAD_CORNERS.$[vertex % 6]!;
      const column = (quad % NET.x) + (corner & 1);
      const row = std.intdiv(quad, NET.x) + (corner >>> 1);
      const at =
        (d.vec2f(d.f32(column) / NET.x, d.f32(row) / NET.z) - 0.5) *
        d.vec2f(PAGE.width, PAGE.depth);
      const here = water.surfaceAt(at);
      const world = d.vec3f(at.x, here.x, at.y);
      return Skin({ position: cameras.toClip(world), world });
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
    pixelOf: ({ world }) => {
      'use gpu';
      const at = world.xz;
      const here = water.surfaceAt(at);
      const trace = water.traceAt(at);
      const soft = std.max(std.fwidth(here.y), 1e-5);
      // The mesh hangs down the sides of what stands in the water: nothing is wet there
      const face = std.normalize(std.cross(std.dpdx(world), std.dpdy(world)));
      const cliff = std.smoothstep(0.26, 0.12, std.abs(face.y)) * std.smoothstep(0.2, 0.1, here.y);
      const film = std.smoothstep(DRY * 1.5, 0.011, here.y);
      const shore = std.min(std.saturate((here.y - DRY * 1.6) / soft + 0.5), film) * (1 - cliff);
      if (shore <= 0) {
        std.discard();
      }
      const fine =
        d.vec2f(
          perlin2d.sample(at * 21 + water.weather.$.seconds * 1.3),
          perlin2d.sample(at * 23 - 7),
        ) *
        (0.02 + std.min(trace.w, 2) * 0.05);
      // A film lies flat: its steep last cell would draw a dotted rim
      const lies = std.smoothstep(DRY, 0.035, here.y);
      const slope = (std.clamp(here.zw, d.vec2f(-1.4), d.vec2f(1.4)) + fine) * lies;
      const normal = std.normalize(d.vec3f(-slope.x, 1, -slope.y));
      const bubbles = perlin2d.sample(at * 19) * 0.55 + perlin2d.sample(at * 43) * 0.3 + 0.5;
      const lace = std.smoothstep(bubbles * 0.6, bubbles * 0.6 + 0.7, trace.x);
      const foam = lace * 0.7 * std.smoothstep(0.006, 0.05, here.y);
      return d.vec4f(shaded(world, normal, foam, here.y, d.f32(0)) * shore, shore);
    },
    draw(pass) {
      pass.draw(NET.x * NET.z * 6);
    },
  });

  const Sheet = d.struct({ position: d.vec4f, world: d.vec3f, fall: d.vec4f });
  const falls = passes.drawing({
    label: 'waterfall',
    Vertex: Sheet,
    at: (vertex, _instance) => {
      'use gpu';
      const quad = std.intdiv(vertex, 6);
      const corner = QUAD_CORNERS.$[vertex % 6]!;
      const column = d.f32((quad % FALLS.columns) + (corner & 1));
      const row = d.f32(std.intdiv(quad, FALLS.columns) + (corner >>> 1));
      const x = (column / FALLS.columns - 0.5) * (PAGE.width - 2 * CELL);
      const t = (row / FALLS.rows) * FALLS.seconds;
      // What is down here now went over the edge a while ago
      // Some strands run ahead, so that no pulse falls as one straight edge
      const ahead = perlin2d.sample(d.vec2f(x * 5.3, 0.4)) + perlin2d.sample(d.vec2f(x * 17, 3.7));
      const ago = d.u32((t * (1 + ahead * 0.35)) / TICK);
      const here = water.edgeAt(d.u32(column), ago);
      // A pulse loosens on its way down, so its ends thin out instead of being cut
      const loose = 2 + std.intdiv(ago, 5);
      const older = water.edgeAt(d.u32(column), ago + loose).y;
      const newer = water.edgeAt(d.u32(column), ago - std.min(ago, loose)).y;
      const side = d.u32(1 + std.intdiv(ago, 12));
      const left = water.edgeAt(d.u32(column) - std.min(d.u32(column), side), ago).y;
      const right = water.edgeAt(d.u32(column) + side, ago).y;
      const deep = (here.y * 2 + older + newer + left + right) / 6;
      const speed = here.z;
      const out = std.clamp(speed * 0.5, 0.3, 1.3);
      const world = d.vec3f(
        x,
        here.x - 0.5 * FALLS.gravity * t * t - t * 0.3,
        PAGE.depth / 2 + out * t,
      );
      return Sheet({
        position: cameras.toClip(world),
        world,
        fall: d.vec4f(x, t, deep, out),
      });
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
    pixelOf: ({ world, fall }) => {
      'use gpu';
      const time = water.weather.$.seconds;
      const x = fall.x;
      const t = fall.y;
      const deep = fall.z;
      // Strands, set when they left the edge, stretch as they fall and tear the sheet
      const left = time - t;
      const strand =
        perlin2d.sample(d.vec2f(x * 11, left * 7)) * 0.6 +
        perlin2d.sample(d.vec2f(x * 27, left * 19)) * 0.4;
      const full = std.smoothstep(0.002, 0.075, deep);
      const torn = std.saturate(full * 1.5 - t * 0.5 + strand * (0.55 + t * 1.4) - 0.04);
      const cover = std.smoothstep(0, 0.8, torn) * std.smoothstep(0.004, 0.03, deep);
      if (cover <= 0.003) {
        std.discard();
      }
      const lean = perlin2d.sample(d.vec2f(x * 17 + 3, left * 12)) * 0.5;
      const normal = std.normalize(d.vec3f(lean, 0.5 - t * 0.3, 0.9));
      const foam = std.saturate(0.22 + t * 0.6 + strand * 0.9);
      const color = shaded(world, normal, foam * 0.7, 0.34 * full, 0.6 * full);
      // A trickle is spray before it is far down
      const lasts = FALLS.seconds * std.mix(0.3, 1, full);
      const fade = std.smoothstep(lasts, lasts * 0.45, t);
      return d.vec4f(color, 1) * (cover * fade);
    },
    draw(pass) {
      pass.draw(FALLS.columns * FALLS.rows * 6);
    },
  });

  return { surface, falls };
}
