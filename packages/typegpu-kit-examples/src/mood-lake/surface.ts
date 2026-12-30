import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';
import { glint, ink, lightOn, studio } from './light.ts';
import { EYE, eyeAt, type Faces } from './relief.ts';
import type { Water } from './water.ts';

const PAINT = {
  low: ink('#ffb31a'),
  high: ink('#ffd23a'),
  mouth: ink('#a83a1c'),
  sand: ink('#fff0c4'),
  eye: ink('#2b1420'),
  blush: ink('#ff7a5c'),
  brow: ink('#5f9e3a'),
  line: ink('#e8890c'),
};
/** Light water takes from each colour per unit of depth, and the blue it gives back. */
const ABSORB = d.vec3f(17, 4.2, 1.1);
const SCATTER = ink('#1aa7f5');
const DEEP = ink('#0a53d8');
const FOAM = d.vec3f(0.95, 0.99, 1);
/** Depth at which water covers its bed. */
const SHORE = 0.0042;

export const normalOf = (slope: d.v2f) => {
  'use gpu';
  return std.normalize(d.vec3f(-slope.x, 1, -slope.y));
};

/**
 * Shades water over a bed. `bed` is the bed's own colour where the bent view meets it, already
 * lit, and `dye` how blue the water there is, less over an eye.
 */
export const waterOver = (
  world: d.v3f,
  bed: d.v3f,
  normal: d.v3f,
  view: d.v3f,
  depth: number,
  sun: number,
  open: number,
  foam: number,
  dark: number,
) => {
  'use gpu';
  const facing = std.saturate(std.dot(normal, view));
  const path = depth * (1 + 0.6 * (1 - facing)) + 0.002;
  const through = std.exp(ABSORB * -path);
  const murk = 1 - std.exp(-path * 260);
  const light = lightOn(normal, sun, open);
  const body = std.mix(SCATTER, DEEP, std.smoothstep(0.02, 0.16, path)) * std.mix(1, 0.14, dark);
  let color = std.mix(bed * through, body * light, murk * std.mix(0.94, 0.8, dark));
  color = std.mix(color, FOAM * light, foam);
  const fresnel = 0.03 + 0.97 * (1 - facing) ** 5;
  const mirrored = std.reflect(view * -1, normal);
  return (
    color +
    studio(world, mirrored) * (fresnel * open * (1 - dark)) +
    glint(normal, view, d.f32(420)) * (sun * 5 * (1 - dark)) +
    glint(normal, view, d.f32(50)) * (sun * 0.12 * (1 - dark))
  );
};

/**
 * The top of an island and the water on it, for a pixel of either: painted ground, its wet and dry
 * parts, and water that bends the view of its bed, dyes it with depth and mirrors the studio.
 */
export function createSurface(water: Water, faces: Faces, clock: TgpuUniform<d.F32>) {
  /** The colour of an island's dry ground at `p`. */
  const paintAt = (p: d.v2f, tile: number, height: number, wet: number, steep: number) => {
    'use gpu';
    const marks = water.marksAt(p, tile);
    const grain = perlin2d.sample(p * 31) * 0.05 + perlin2d.sample(p * 90) * 0.035;
    let color = std.mix(PAINT.low, PAINT.high, std.smoothstep(0.34, 0.72, height + grain * 0.6));
    // Printed contour lines
    const step = height / 0.045;
    const line = std.abs(std.fract(step) - 0.5) / std.max(steep / 0.045, 0.02);
    color = std.mix(color, PAINT.line, (1 - std.smoothstep(0.5, 1.5, line)) * 0.5);
    const cheek = d.vec2f(std.abs(p.x) - 0.74, p.y - 0.12) / d.vec2f(0.15, 0.13);
    color = std.mix(color, PAINT.blush, std.exp(-(std.dot(cheek, cheek) ** 2)) * 0.55);
    color = std.mix(color, PAINT.brow, std.smoothstep(0.35, 0.55, marks.z + grain) * 0.95);
    // Shores, and beds that streams washed clean
    color = std.mix(color, PAINT.sand, marks.w);
    color = std.mix(color, PAINT.mouth, std.smoothstep(0.2, 0.75, marks.y));
    color = std.mix(color, PAINT.eye, std.smoothstep(0.15, 0.5, marks.x));
    return color * (1 + grain) * std.mix(1, 0.88, wet);
  };

  /** Ripples carried along by the flow: slopes to add to the surface's own. */
  const ripplesAt = (p: d.v2f, velocity: d.v2f, depth: number) => {
    'use gpu';
    const time = clock.$;
    let slope = d.vec2f();
    for (let k = d.u32(0); k < 2; k++) {
      const phase = std.fract(time * 1.4 + d.f32(k) * 0.5);
      const weight = 1 - std.abs(phase * 2 - 1);
      const q = p - velocity * ((phase - 0.5) * 0.7);
      slope += perlin2d.sampleWithGradient(q * 26 + d.f32(k) * 17).yz * weight;
    }
    const still = perlin2d.sampleWithGradient(p * 11 + d.vec2f(time * 0.5, time * 0.35)).yz;
    const still2 = perlin2d.sampleWithGradient(p * 17 - d.vec2f(time * 0.4, time * 0.6)).yz;
    const speed = std.length(velocity);
    return (
      slope * (0.08 * std.saturate(speed * 1.6)) +
      (still + still2) * (0.03 * std.smoothstep(0.004, 0.04, depth))
    );
  };

  /** Foam in patches that a flow carries, two sets of them taking turns. */
  const patchesAt = (p: d.v2f, velocity: d.v2f) => {
    'use gpu';
    let patches = d.f32(0);
    for (let k = d.u32(0); k < 2; k++) {
      const phase = std.fract(clock.$ * 1.7 + d.f32(k) * 0.5);
      const q = p - velocity * ((phase - 0.5) * 0.55);
      const weight = 1 - std.abs(phase * 2 - 1);
      patches += perlin2d.sample(q * d.vec2f(24, 13) + d.f32(k) * 31) * weight;
    }
    return patches;
  };

  /**
   * An island's top at `p`, whose place in the world is `world`, from what `skinAt` says there and
   * how much of that changes from pixel to pixel.
   */
  const topAt = (
    p: d.v2f,
    tile: number,
    world: d.v3f,
    view: d.v3f,
    here: d.v4f,
    change: d.v4f,
    sun: number,
  ) => {
    'use gpu';
    const slopes = water.slopesAt(p, tile);
    const drift = water.driftAt(p, tile);
    const depth = here.y;
    const soft = change.y + 0.0002;
    // What drains leaves a film, and no hollow outline
    const film = std.smoothstep(0.86, 0.97, here.z) * std.smoothstep(0.0016, 0.003, depth);
    const body = std.smoothstep(SHORE - soft, SHORE + soft, depth);
    const cover = std.max(body, film * 0.8);

    const groundNormal = normalOf(slopes.xy);
    const open = drift.z;
    if (cover <= 0.001) {
      const ground = paintAt(p, tile, here.x, here.z, change.x);
      const shine = glint(groundNormal, view, d.f32(40)) * sun * (0.12 + here.z * 0.25);
      return ground * lightOn(groundNormal, sun, open) + shine;
    }
    const own = faces.$[tile]!;
    const ripple = ripplesAt(p, drift.xy, depth);
    const surfaceNormal = normalOf(std.clamp(slopes.zw, d.vec2f(-1.2), d.vec2f(1.2)) + ripple);
    const bent = std.refract(view * -1, surfaceNormal, 1 / 1.33);
    const under = p + (bent.xz / std.max(-bent.y, 0.2)) * (depth * cover);
    const bedSkin = water.skinAt(under, tile);
    const bedNormal = normalOf(std.mix(slopes.xy, water.slopesAt(under, tile).xy, cover));
    const bed = paintAt(under, tile, bedSkin.x, bedSkin.z, change.x);

    const normal = std.normalize(std.mix(groundNormal, surfaceNormal, cover));
    // Light gathers where the surface curves up between ripples
    const wave = perlin2d.sample(under * 19 + ripple * 6 + clock.$ * 0.35);
    const web = std.saturate(1 - std.abs(wave) * 5) ** 2;
    const caustic = 1 + web * 0.9 * std.smoothstep(0.004, 0.03, depth) * sun;
    const litBed = bed * lightOn(bedNormal, sun, open) * std.mix(1, caustic, cover);
    const sheen = here.z * 0.25 * (1 - cover);
    const dry = litBed + glint(groundNormal, view, d.f32(40)) * sun * (0.12 + sheen);
    // An eye stays dark all over while its lids are closing
    const pupil = (p - eyeAt(std.sign(p.x + 1e-6), own.look)) / d.vec2f(EYE.rx, EYE.rz);
    const eyed = std.max(
      std.smoothstep(0.2, 0.6, water.marksAt(p, tile).x),
      own.shut * std.smoothstep(1.4, 1.1, std.length(pupil)),
    );
    const patches = patchesAt(p, drift.xy);
    const foamy =
      std.smoothstep(0.02, 0.34, patches * 1.3 + here.w * 0.34 - 0.2) *
      std.smoothstep(0.1, 0.5, here.w) *
      0.75;
    // A white seam where water ends, on its steep edge alone
    const brink = std.length(slopes.zw - slopes.xy);
    const seam =
      std.smoothstep(SHORE * 3, SHORE * 1.4, depth) *
      std.smoothstep(0.12, 0.4, brink) *
      (1 - eyed) *
      body *
      0.7;
    let wet = waterOver(
      world,
      litBed,
      normal,
      view,
      depth,
      sun,
      open,
      std.max(foamy * (1 - eyed), seam) * cover,
      eyed,
    );
    // A bright spark in each eye, which its ripples shake
    const eye = eyeAt(std.sign(p.x + 1e-6), own.look);
    const spark = (p - eye + d.vec2f(0.035, 0.065) + ripple * 0.03) / d.vec2f(0.036, 0.044);
    const second = (p - eye - d.vec2f(0.04, 0.05) + ripple * 0.03) / d.vec2f(0.017, 0.02);
    const bright = std.max(
      std.smoothstep(1.1, 0.8, std.length(spark)),
      std.smoothstep(1.2, 0.7, std.length(second)) * 0.6,
    );
    wet += d.vec3f(1.1) * (bright * eyed * (1 - own.shut) ** 4);
    return std.mix(dry, wet, cover);
  };

  return { topAt, ripplesAt, patchesAt };
}

export type Surfaces = ReturnType<typeof createSurface>;
